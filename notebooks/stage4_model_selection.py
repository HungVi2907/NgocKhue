"""Freeze Stage 4 choices from validation before opening the official test set."""

from __future__ import annotations

import json
import platform
from datetime import datetime, timezone
from hashlib import file_digest
from pathlib import Path
from time import perf_counter_ns
from uuid import uuid4

import joblib
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from stage1_eda import LABELS
from stage2_preprocessing import PROCESSED_DIR, normalize_text
from stage3_baselines import MODELS, SEED, classification_metrics, model_run_id
from stage3_transformers import make_loader, validate


RESULTS_DIR = Path("results/04_model_selection")
EXTENDED_RESULTS_DIR = RESULTS_DIR / "extension_2022"
LOCK_NAME = "selection_lock.json"
CLOSE_F1 = 0.005
CPU_THREADS = 4
LATENCY_SAMPLES = 120
LATENCY_REPEATS = 2
WARMUP = 20
TRAIN_SPLITS = ("train", "validation")


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def save_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(f".{path.name}-{uuid4().hex}.tmp")
    try:
        frame.to_csv(pending, index=False, float_format="%.8f", encoding="utf-8-sig")
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def reported_parameters(record: dict, baseline: dict) -> dict:
    config = record["config"]
    params = config["parameters"]
    if config["family"] == "transformer":
        return {"epochs": params["epochs"] + params.get("previous_epochs", 0),
                "learning_rate": params["learning_rate"], "batch_size": params["batch_size"]}

    chosen = record["training"].get("best_parameters", {})
    classifier = baseline["classifier"]
    return {
        "ngram_range": chosen.get("tfidf__ngram_range", baseline["tfidf"]["ngram_range"]),
        **{name: chosen.get(f"classifier__{name}", classifier[name])
           for name in ("alpha", "C", "class_weight") if name in classifier},
    }


def validation_comparison(
    root: Path, manifest: dict, validation: pd.DataFrame,
    *, models: dict[str, str] = MODELS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    candidates, comparison = [], []
    for key, model in models.items():
        variants = {}
        baseline_parameters = None
        for variant, tag in (("baseline", "baseline-001"), ("tuned", "tuned-001")):
            run_id = model_run_id(key, manifest, tag)
            artifact = root / "artifacts" / run_id
            record = json.loads((artifact / "run.json").read_text(encoding="utf-8"))
            config = record["config"]
            if (config["run_id"] != run_id
                    or any(config[f"{split}_sha256"] != manifest["files"][split]["sha256"]
                           for split in TRAIN_SPLITS)):
                raise ValueError(f"Unexpected candidate provenance: {artifact}")
            if variant == "baseline":
                baseline_parameters = config["parameters"]
            predicted = pd.read_csv(artifact / "validation_predictions.csv")
            if (predicted["validation_row_index"].tolist() != validation.index.tolist()
                    or predicted["true_label"].tolist() != validation["label"].tolist()
                    or not predicted["predicted_label"].isin(LABELS).all()):
                raise ValueError(f"Candidate uses different validation rows or labels: {artifact}")

            metrics, _, _ = classification_metrics(predicted["true_label"], predicted["predicted_label"])
            row = {
                "model_key": key, "model": model, "family": config["family"], "variant": variant,
                "run_id": run_id, "validation_rows": len(predicted),
                **metrics, "model_size_mib": record["model_bytes"] / 1024**2,
                "parameters": json.dumps(reported_parameters(record, baseline_parameters)),
                "train_seconds": record["train_seconds"],
            }
            variants[variant] = row
            candidates.append(row)

        before, after = variants["baseline"], variants["tuned"]
        chosen = after if after["macro_f1"] > before["macro_f1"] else before
        comparison.append({
            "model_key": key, "model": model, "family": chosen["family"],
            "baseline_run_id": before["run_id"], "tuned_run_id": after["run_id"],
            "baseline_parameters": before["parameters"], "tuned_parameters": after["parameters"],
            "baseline_macro_f1": before["macro_f1"], "tuned_macro_f1": after["macro_f1"],
            "tuned_delta_macro_f1": after["macro_f1"] - before["macro_f1"],
            "selected_variant": chosen["variant"], "selected_run_id": chosen["run_id"],
            "selected_macro_f1": chosen["macro_f1"], "model_size_mib": chosen["model_size_mib"],
        })
    return pd.DataFrame(candidates), pd.DataFrame(comparison)


def load_model(artifact: Path, family: str, device: str):
    if family == "classical_ml":
        return joblib.load(artifact / "pipeline.joblib"), None
    tokenizer = AutoTokenizer.from_pretrained(artifact, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        artifact, local_files_only=True, use_safetensors=True,
    ).to(device).eval()
    return model, tokenizer


def benchmark_cpu(
    root: Path, output: Path, selections: pd.DataFrame, validation: pd.DataFrame,
) -> tuple[pd.DataFrame, list[int]]:
    workload = validation.sample(n=LATENCY_SAMPLES, random_state=SEED)["text"]
    torch.set_num_threads(CPU_THREADS)
    summary, observations = [], []
    with threadpool_limits(limits=CPU_THREADS), torch.inference_mode():
        for row in selections.itertuples():
            artifact = root / "artifacts" / row.selected_run_id
            record = json.loads((artifact / "run.json").read_text(encoding="utf-8"))
            started = perf_counter_ns()
            model, tokenizer = load_model(artifact, row.family, "cpu")
            load_ms = (perf_counter_ns() - started) / 1e6

            def predict(text: str) -> None:
                text = normalize_text(text)
                if tokenizer is None:
                    model.predict([text])
                else:
                    inputs = tokenizer(text, return_tensors="pt", truncation=True,
                                       max_length=record["config"]["parameters"]["max_length"])
                    model(**inputs).logits.argmax(dim=-1).item()

            for text in workload.iloc[:WARMUP]:
                predict(text)
            durations = []
            for repetition in range(1, LATENCY_REPEATS + 1):
                for index, text in workload.items():
                    started = perf_counter_ns()
                    predict(text)
                    elapsed_ms = (perf_counter_ns() - started) / 1e6
                    durations.append(elapsed_ms)
                    observations.append({
                        "model_key": row.model_key, "run_id": row.selected_run_id,
                        "repetition": repetition, "validation_row_index": index, "latency_ms": elapsed_ms,
                    })
            times = pd.Series(durations)
            model_entry = artifact / record["model_entry"]
            tokenizer_mib = sum(
                path.stat().st_size for path in artifact.iterdir()
                if path.name.startswith(("tokenizer", "special_tokens", "vocab", "merges", "added_tokens"))
            ) / 1024**2
            weight_mib = model_entry.stat().st_size / 1024**2
            pipeline_mib = weight_mib if tokenizer is None else 0.0
            weights_mib = weight_mib if tokenizer is not None else 0.0
            summary.append({
                "model_key": row.model_key, "model": row.model, "run_id": row.selected_run_id,
                "device": "cpu", "cpu_threads": CPU_THREADS, "batch_size": 1,
                "measured_requests": len(times), "warmup_requests": WARMUP, "load_ms": load_ms,
                "mean_ms": times.mean(), "p50_ms": times.median(), "p95_ms": times.quantile(0.95),
                "samples_per_second": 1000 / times.mean(), "model_size_mib": row.model_size_mib,
                "weights_mib": weights_mib, "tokenizer_mib": tokenizer_mib, "pipeline_mib": pipeline_mib,
                "auxiliary_mib": row.model_size_mib - weights_mib - tokenizer_mib - pipeline_mib,
            })
            print(f"CPU benchmark {row.model_key}: p50 {times.median():.3f} ms, "
                  f"p95 {times.quantile(0.95):.3f} ms", flush=True)
            del model, tokenizer

    measurement = pd.DataFrame(summary)
    save_csv(measurement, output / "cpu_latency.csv")
    save_csv(pd.DataFrame(observations), output / "cpu_latency_samples.csv")
    return measurement, workload.index.tolist()


def verify_lock(
    root: Path, manifest: dict, lock: dict, *, result_dir: Path = RESULTS_DIR,
    models: dict[str, str] = MODELS,
) -> None:
    if (lock["dataset_revision"] != manifest["dataset_revision"]
            or lock["preprocess_version"] != manifest["preprocess_version"]
            or lock["split_sha256"] != {name: entry["sha256"] for name, entry in manifest["files"].items()}
            or {row["model_key"] for row in lock["models"]} != set(models)
            or len(lock["models"]) != len(models)):
        raise ValueError("Stage 4 selection lock does not match the Stage 2 dataset and planned models")
    if lock["selected_model_key"] not in models:
        raise ValueError("The locked application model is invalid")
    selected = next(row for row in lock["models"] if row["model_key"] == lock["selected_model_key"])
    if selected["run_id"] != lock["selected_run_id"]:
        raise ValueError("The application run ID does not match the selection lock")
    for row in lock["models"]:
        if row["artifact"] != (Path("artifacts") / row["run_id"]).as_posix():
            raise ValueError(f"Unexpected artifact path in lock: {row['model_key']}")
        directory = root / "artifacts" / row["run_id"]
        actual = {path.name: sha256(path) for path in directory.iterdir() if path.is_file()}
        if actual != row["artifact_sha256"]:
            raise ValueError(f"Locked artifact changed: {directory}")
    for name, expected in lock["validation_evidence_sha256"].items():
        if sha256(root / result_dir / name) != expected:
            raise ValueError(f"Locked validation evidence changed: {name}")
    parent = lock.get("parent_round")
    if parent and sha256(root / parent["lock_path"]) != parent["lock_sha256"]:
        raise ValueError("The original Stage 4 selection lock has changed")


def freeze_selection(
    root: Path, manifest: dict, validation: pd.DataFrame, *, result_dir: Path = RESULTS_DIR,
    models: dict[str, str] = MODELS, parent_result_dir: Path | None = None,
) -> dict:
    if parent_result_dir == result_dir:
        raise ValueError("An extension must use a separate results directory")
    output = root / result_dir
    lock_path = output / LOCK_NAME
    if lock_path.is_file():
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        verify_lock(root, manifest, lock, result_dir=result_dir, models=models)
        print(f"Reusing the validation selection lock: {lock['selected_model_key']}", flush=True)
        return lock

    candidates, comparison = validation_comparison(root, manifest, validation, models=models)
    if parent_result_dir is not None:
        parent_lock_path = parent_result_dir / LOCK_NAME
        parent_lock = json.loads((root / parent_lock_path).read_text(encoding="utf-8"))
        verify_lock(root, manifest, parent_lock, result_dir=parent_result_dir)
        selected_ids = comparison.set_index("model_key")["selected_run_id"]
        if any(selected_ids.get(row["model_key"]) != row["run_id"] for row in parent_lock["models"]):
            raise ValueError("The extension must retain each original model's frozen configuration")
    save_csv(candidates, output / "validation_candidates.csv")
    save_csv(comparison, output / "validation_comparison.csv")
    cv_trials = [
        pd.read_csv(root / "artifacts" / row.tuned_run_id / "search_trials.csv")
        for row in comparison.itertuples() if row.family == "classical_ml"
    ]
    save_csv(pd.concat(cv_trials, ignore_index=True), output / "search_trials.csv")

    latency, validation_indices = benchmark_cpu(root, output, comparison, validation)
    decisions = comparison.merge(
        latency[["model_key", "p50_ms", "p95_ms"]], on="model_key", validate="one_to_one",
    )
    peak_f1 = decisions["selected_macro_f1"].max()
    eligible = decisions.loc[decisions["selected_macro_f1"].ge(peak_f1 - CLOSE_F1)]
    ranked = eligible.sort_values(
        ["p95_ms", "model_size_mib", "selected_macro_f1", "model_key"],
        ascending=[True, True, False, True],
    )
    selected = ranked.iloc[0]
    lock = {
        "locked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset_revision": manifest["dataset_revision"],
        "preprocess_version": manifest["preprocess_version"],
        "split_sha256": {name: entry["sha256"] for name, entry in manifest["files"].items()},
        "validation_rows": len(validation), "seed": SEED,
        "selection_rule": {
            "within_model": "highest validation macro F1; prefer baseline in an exact tie",
            "cross_model": "within threshold of best validation macro F1, then lowest CPU p95, size, higher macro F1",
            "near_best_macro_f1_threshold": CLOSE_F1,
            "eligible_model_keys": ranked["model_key"].tolist(),
        },
        "cpu_latency_protocol": {
            "processor": platform.processor(), "threads": CPU_THREADS, "batch_size": 1,
            "repetitions": LATENCY_REPEATS, "warmup_requests": WARMUP,
            "validation_row_indices": validation_indices,
            "includes": ["Stage 2 text normalization", "TF-IDF or tokenization", "prediction"],
        },
        "selected_model_key": selected["model_key"],
        "selected_run_id": selected["selected_run_id"],
        "validation_evidence_sha256": {
            name: sha256(output / name) for name in (
                "validation_candidates.csv", "validation_comparison.csv", "search_trials.csv",
                "cpu_latency.csv", "cpu_latency_samples.csv",
            )
        },
        "models": [],
    }
    if parent_result_dir is not None:
        parent_predictions = {}
        for row in parent_lock["models"]:
            key = row["model_key"]
            path = parent_result_dir / "predictions" / f"{key}.csv"
            parent_predictions[key] = {"path": path.as_posix(), "sha256": sha256(root / path)}
        lock["parent_round"] = {
            "lock_path": parent_lock_path.as_posix(),
            "lock_sha256": sha256(root / parent_lock_path),
            "predictions": parent_predictions,
        }
    for row in decisions.itertuples():
        artifact = root / "artifacts" / row.selected_run_id
        metadata = json.loads((artifact / "run.json").read_text(encoding="utf-8"))
        lock["models"].append({
            "model_key": row.model_key, "model": row.model, "family": row.family,
            "run_id": row.selected_run_id, "variant": row.selected_variant,
            "artifact": artifact.relative_to(root).as_posix(),
            "validation_macro_f1": row.selected_macro_f1,
            "cpu_p50_ms": row.p50_ms, "cpu_p95_ms": row.p95_ms, "model_size_mib": row.model_size_mib,
            "model_entry": metadata["model_entry"],
            "parameters": metadata["config"]["parameters"],
            "best_parameters": metadata["training"].get("best_parameters"),
            "artifact_sha256": {
                path.name: sha256(path) for path in sorted(artifact.iterdir()) if path.is_file()
            },
        })

    pending = lock_path.with_name(f".{LOCK_NAME}-{uuid4().hex}.tmp")
    try:
        pending.write_text(json.dumps(lock, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        pending.rename(lock_path)
    finally:
        pending.unlink(missing_ok=True)
    print(f"Selection frozen before test: {lock['selected_run_id']}", flush=True)
    return lock


def evaluate_locked_test(
    root: Path, manifest: dict, *, result_dir: Path = RESULTS_DIR,
    models: dict[str, str] = MODELS,
) -> pd.DataFrame:
    output = root / result_dir
    lock_path = output / LOCK_NAME
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    verify_lock(root, manifest, lock, result_dir=result_dir, models=models)
    lock_hash = sha256(lock_path)
    path = root / PROCESSED_DIR / "test.parquet"
    test_info = manifest["files"]["test"]
    if sha256(path) != test_info["sha256"] or test_info["sha256"] != manifest["source_sha256"]["test"]:
        raise ValueError("The Stage 2 test file differs from the official snapshot")
    test = pd.read_parquet(path)
    if len(test) != test_info["rows"] or not test["label"].isin(LABELS).all():
        raise ValueError("Official test rows or labels do not match the Stage 2 manifest")
    test["text"] = test["text"].map(normalize_text)
    torch.set_float32_matmul_precision("high")

    scores, class_rows, matrices = [], [], []
    parent = lock.get("parent_round", {})
    for row in lock["models"]:
        key, run_id, family = row["model_key"], row["run_id"], row["family"]
        target = output / "predictions" / f"{key}.csv"
        source = parent.get("predictions", {}).get(key)
        expected_lock_hash = lock_hash
        if source:
            target = root / source["path"]
            if sha256(target) != source["sha256"]:
                raise ValueError(f"Original archived test predictions changed: {target}")
            prediction = pd.read_csv(target)
            expected_lock_hash = parent["lock_sha256"]
            print(f"Reusing test predictions from the initial Stage 4 round: {key}", flush=True)
        elif target.is_file():
            print(f"Reusing archived test predictions: {key}", flush=True)
            prediction = pd.read_csv(target)
        else:
            artifact = root / row["artifact"]
            if family == "transformer" and not torch.cuda.is_available():
                raise RuntimeError("CUDA is required to match the locked Transformer validation precision")
            model, tokenizer = load_model(artifact, family, "cuda" if family == "transformer" else "cpu")
            if family == "transformer":
                parameters = row["parameters"]
                loader = make_loader(test, tokenizer, parameters["batch_size"], training=False)
                dtype = getattr(torch, parameters["mixed_precision"].removeprefix("torch."))
                predicted = validate(model, loader, dtype)
                del loader
            else:
                with threadpool_limits(limits=CPU_THREADS):
                    predicted = model.predict(test["text"])
            del model, tokenizer
            if family == "transformer":
                torch.cuda.empty_cache()
            if len(predicted) != len(test):
                raise ValueError(f"Wrong number of test predictions for {key}")
            prediction = pd.DataFrame({
                "test_row_index": test.index, "true_label": test["label"],
                "predicted_label": predicted, "run_id": run_id, "selection_lock_sha256": lock_hash,
            })
            if not prediction["predicted_label"].isin(LABELS).all():
                raise ValueError(f"Unknown test prediction label for {key}")
            save_csv(prediction, target)
            print(f"Test predictions recorded and frozen: {key}", flush=True)

        if (prediction["test_row_index"].tolist() != test.index.tolist()
                or prediction["true_label"].tolist() != test["label"].tolist()
                or not prediction["selection_lock_sha256"].eq(expected_lock_hash).all()
                or not prediction["run_id"].eq(run_id).all()
                or not prediction["predicted_label"].isin(LABELS).all()):
            raise ValueError(f"Archived test predictions do not match the Stage 4 lock: {target}")
        metrics, by_class, confusion = classification_metrics(prediction["true_label"], prediction["predicted_label"])
        scores.append({
            "model_key": key, "model": row["model"], "run_id": run_id,
            "selected_variant": row["variant"], "test_rows": len(prediction), **metrics,
            "validation_macro_f1": row["validation_macro_f1"], "cpu_p50_ms": row["cpu_p50_ms"],
            "cpu_p95_ms": row["cpu_p95_ms"], "model_size_mib": row["model_size_mib"],
            "selected_for_app": key == lock["selected_model_key"],
        })
        if parent:
            scores[-1]["predictions_path"] = target.relative_to(root).as_posix()
            scores[-1]["test_round"] = "initial" if source else "extension_2022"
        class_rows.extend({"model_key": key, "run_id": run_id, **entry} for entry in by_class)
        matrices.extend({"model_key": key, "run_id": run_id, **entry} for entry in confusion)
    summary = pd.DataFrame(scores)
    save_csv(summary, output / "test_metrics.csv")
    save_csv(pd.DataFrame(class_rows), output / "test_by_class.csv")
    save_csv(pd.DataFrame(matrices), output / "test_confusion.csv")
    return summary
