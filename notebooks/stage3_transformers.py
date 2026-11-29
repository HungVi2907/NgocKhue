"""Fine-tune the Stage 3 transformer baselines on the local GPU."""

from __future__ import annotations

import argparse
import json
import math
from itertools import islice
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch
from huggingface_hub import snapshot_download
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
    set_seed,
)
from transformers.trainer_pt_utils import LengthGroupedSampler

from stage1_eda import LABELS
from stage3_baselines import (
    ROOT, SEED, baseline_config, existing_run, load_train_validation, model_run_id,
    publish_summary, run_directory, save_run,
)


CHECKPOINTS = {
    "bert": ("google-bert/bert-base-uncased", "86b5e0934494bd15c9632b12f734a8a67f723594", "model.safetensors"),
    "twitter_roberta": ("cardiffnlp/twitter-roberta-base", "cbb417e9647b51504caf68cbe1af6bbf56da06b7", "pytorch_model.bin"),
}
STAGE3_CHECKPOINTS = {
    **CHECKPOINTS,
    "twitter_roberta_2022": (
        "cardiffnlp/twitter-roberta-base-2022-154m",
        "646b337456c22aad0cea05ab13ae59c7c90754f4",
        "pytorch_model.bin",
    ),
}
MAX_LENGTH = 128
LEARNING_RATE = 2e-5
CONTINUATION_LEARNING_RATE = 1e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.06
EFFECTIVE_BATCH = 16
EPOCHS = 1
BATCH_SIZE = 16


def local_checkpoint(root: Path, key: str) -> Path:
    repo, revision, weight = STAGE3_CHECKPOINTS[key]
    directory = root / ".cache/stage3" / key
    # Snapshot metadata records the upstream revision for files downloaded to local_dir.
    metadata = directory / ".cache/huggingface/download" / f"{weight}.metadata"
    if metadata.is_file() and (directory / weight).is_file():
        if metadata.read_text(encoding="utf-8").splitlines()[0] == revision:
            return directory
    snapshot_download(
        repo, revision=revision, local_dir=directory, max_workers=2,
        allow_patterns=[
            weight, "config.json", "tokenizer.json", "tokenizer_config.json",
            "special_tokens_map.json", "added_tokens.json", "vocab.txt", "vocab.json", "merges.txt",
        ],
    )
    return directory


def make_loader(frame: pd.DataFrame, tokenizer, batch_size: int, *, training: bool) -> DataLoader:
    encoded = tokenizer(frame["text"].tolist(), truncation=True, max_length=MAX_LENGTH)
    examples = [
        {**dict(zip(encoded.keys(), tokens, strict=True)), "labels": label}
        for tokens, label in zip(zip(*encoded.values(), strict=True), frame["label"], strict=True)
    ]
    generator = torch.Generator().manual_seed(SEED)
    sampler = LengthGroupedSampler(
        batch_size, lengths=[len(tokens) for tokens in encoded["input_ids"]], generator=generator,
    ) if training else None
    return DataLoader(
        examples, batch_size=batch_size, sampler=sampler, num_workers=0,
        collate_fn=DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8),
        generator=generator, pin_memory=True,
    )


def validate(model, loader: DataLoader, dtype: torch.dtype) -> list[int]:
    model.eval()
    predictions = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=dtype):
        for batch in loader:
            inputs = {name: tensor.to("cuda", non_blocking=True)
                      for name, tensor in batch.items() if name != "labels"}
            predicted = model(**inputs).logits.argmax(dim=-1).cpu().tolist()
            predictions.extend(predicted)
    return predictions


def fine_tune(
    root: Path, key: str, train: pd.DataFrame, validation: pd.DataFrame, manifest: dict,
    *, batch_size: int = BATCH_SIZE, epochs: int = EPOCHS, probe: bool = False,
    baseline: Path | None = None,
) -> dict | None:
    if not torch.cuda.is_available():
        raise RuntimeError("The local PyTorch installation cannot access CUDA.")
    if batch_size < 1 or epochs < 1 or EFFECTIVE_BATCH % batch_size:
        raise ValueError("Batch size must divide the effective batch size, and epochs must be positive")

    repo, revision, weights = STAGE3_CHECKPOINTS[key]
    accumulation = EFFECTIVE_BATCH // batch_size
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    learning_rate = LEARNING_RATE if baseline is None else CONTINUATION_LEARNING_RATE
    parameters = {
        "checkpoint_repo": repo, "checkpoint_revision": revision, "max_length": MAX_LENGTH,
        "learning_rate": learning_rate, "weight_decay": WEIGHT_DECAY, "warmup_ratio": WARMUP_RATIO,
        "batch_size": batch_size, "grad_accumulation": accumulation, "epochs": epochs,
        "scheduler": "linear", "optimizer": "AdamW", "mixed_precision": str(dtype),
        "checkpoint_selection": "highest_validation_macro_f1",
        "train_batching": "length_grouped", "padding_multiple": 8,
    }
    if baseline is not None:
        parent = json.loads((baseline / "run.json").read_text(encoding="utf-8"))
        if (parent["config"]["run_id"] != model_run_id(key, manifest)
                or parent["config"]["train_sha256"] != manifest["files"]["train"]["sha256"]
                or parent["config"]["validation_sha256"] != manifest["files"]["validation"]["sha256"]):
            raise ValueError(f"Unexpected baseline provenance: {baseline}")
        parameters.update(
            continued_from=baseline.name, previous_epochs=parent["training"]["epochs_completed"],
            optimizer_state="reset",
        )
    config = baseline_config(
        key, manifest, parameters, "transformer",
        ("torch", "transformers", "tokenizers", "safetensors", "scikit-learn"),
        tag="tuned-001" if baseline is not None else "baseline-001",
    )
    if not probe and existing_run(root, config):
        print(f"Reusing {config['run_id']}", flush=True)
        return None

    set_seed(SEED)
    torch.set_float32_matmul_precision("high")
    checkpoint = local_checkpoint(root, key) if baseline is None else baseline
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint, local_files_only=True,
        use_safetensors=baseline is not None or weights.endswith(".safetensors"),
        num_labels=len(LABELS), id2label=LABELS, label2id={name: label for label, name in LABELS.items()},
    ).to("cuda")
    train_loader = make_loader(train.iloc[:512] if probe else train, tokenizer, batch_size, training=True)
    val_loader = None if probe else make_loader(validation, tokenizer, batch_size, training=False)

    regularized, unregularized = [], []
    for parameter in model.parameters():
        (regularized if parameter.ndim > 1 else unregularized).append(parameter)
    optimizer = torch.optim.AdamW(
        [{"params": regularized, "weight_decay": WEIGHT_DECAY},
         {"params": unregularized, "weight_decay": 0.0}],
        lr=learning_rate, fused=True,
    )
    updates = math.ceil(len(train_loader) / accumulation) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, round(updates * WARMUP_RATIO), updates)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)

    def train_epoch(epoch: int, limit: int | None = None) -> float:
        model.train()
        optimizer.zero_grad(set_to_none=True)
        steps = min(limit, len(train_loader)) if limit else len(train_loader)
        loss_sum = torch.zeros((), device="cuda")
        for step, batch in enumerate(islice(train_loader, steps), start=1):
            transferred = {name: tensor.to("cuda", non_blocking=True) for name, tensor in batch.items()}
            window_size = min(accumulation, steps - ((step - 1) // accumulation) * accumulation)
            with torch.autocast("cuda", dtype=dtype):
                loss = model(**transferred).loss
            scaler.scale(loss / window_size).backward()
            loss_sum += loss.detach()
            if step % accumulation == 0 or step == steps:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                previous_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= previous_scale:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            if not probe and (step == 50 or step % 500 == 0 or step == steps):
                print(f"{key} epoch {epoch}/{epochs} batch {step}/{steps} "
                      f"loss={loss_sum.item() / step:.4f}", flush=True)
        return loss_sum.item() / steps

    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    if probe:
        probe_steps = min(40, len(train_loader))
        train_epoch(1, probe_steps)
        torch.cuda.synchronize()
        return {
            "model_key": key, "batch_size": batch_size, "batches": probe_steps,
            "seconds": perf_counter() - started, "precision": str(dtype),
            "peak_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2,
            "peak_reserved_mib": torch.cuda.max_memory_reserved() / 1024**2,
            "gpu": torch.cuda.get_device_name(),
        }

    print(f"{key}: {len(train):,} train rows, {len(validation):,} validation rows, "
          f"{epochs} epochs, batch {batch_size} × {accumulation}, {dtype}", flush=True)
    history = []
    best_score = -1.0
    with run_directory(root, config["run_id"]) as directory:
        for epoch in range(1, epochs + 1):
            epoch_started = perf_counter()
            loss = train_epoch(epoch)
            predicted = validate(model, val_loader, dtype)
            score = float(f1_score(validation["label"], predicted, labels=list(LABELS),
                                  average="macro", zero_division=0))
            if score > best_score:
                best_score, best_epoch, best_predictions = score, epoch, predicted
                model.save_pretrained(directory, safe_serialization=True)
                tokenizer.save_pretrained(directory)
            history.append({"epoch": epoch, "train_loss": loss, "validation_macro_f1": score,
                            "seconds": perf_counter() - epoch_started})
            print(f"{key} epoch {epoch} validation Macro F1={score:.6f} "
                  f"({history[-1]['seconds']:.1f} s)", flush=True)
        save_run(
            directory, config, validation, best_predictions, model_entry="model.safetensors",
            hardware={
                "device": "cuda", "gpu": torch.cuda.get_device_name(), "cuda": torch.version.cuda,
                "peak_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2,
                "peak_reserved_mib": torch.cuda.max_memory_reserved() / 1024**2,
            },
            train_seconds=perf_counter() - started, training={
                "train_rows": len(train), "epochs_completed": epochs,
                "best_epoch": best_epoch, "history": history,
            },
        )
    print(f"Finished {config['run_id']}", flush=True)
    return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=[*STAGE3_CHECKPOINTS, "all"])
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--continue-baseline", action="store_true")
    args = parser.parse_args()
    train, validation, manifest = load_train_validation(ROOT)
    checkpoints = CHECKPOINTS if args.continue_baseline else STAGE3_CHECKPOINTS
    for key in checkpoints if args.model == "all" else (args.model,):
        baseline = ROOT / "artifacts" / model_run_id(key, manifest) if args.continue_baseline else None
        outcome = fine_tune(ROOT, key, train, validation, manifest, batch_size=args.batch_size,
                            epochs=args.epochs, probe=args.probe, baseline=baseline)
        if args.probe:
            print(json.dumps(outcome), flush=True)
        elif not args.continue_baseline:
            publish_summary(ROOT, manifest, validation)
