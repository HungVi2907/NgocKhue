"""Run Stage 3 (Frozen Backbone + Linear Probing) and Stage 4 (3-Fold CV Fine-Tuning + Refit) on Modal L4."""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import modal

APP_NAME = "tweeteval-sentiment-frozen-cv"
DATA_DIR = Path("data/processed/tweeteval_sentiment/v1")
RESULTS_STAGE3 = Path("results/03_baselines_frozen")
RESULTS_STAGE4 = Path("results/04_model_selection_cv")

MODEL_SPECS = {
    "bert": {
        "name": "BERT Base Uncased",
        "repo": "google-bert/bert-base-uncased",
        "revision": "86b5e0934494bd15c9632b12f734a8a67f723594",
    },
    "twitter_roberta": {
        "name": "Twitter-RoBERTa Base",
        "repo": "cardiffnlp/twitter-roberta-base",
        "revision": "cbb417e9647b51504caf68cbe1af6bbf56da06b7",
    },
    "twitter_roberta_2022": {
        "name": "Twitter-RoBERTa 2022-154M",
        "repo": "cardiffnlp/twitter-roberta-base-2022-154m",
        "revision": "646b337456c22aad0cea05ab13ae59c7c90754f4",
    },
}

LABELS = {0: "negative", 1: "neutral", 2: "positive"}
SEED = 42
MAX_LENGTH = 128
FOLDS = 3

SEARCH_CONFIGS = [
    {"learning_rate": 2e-5, "epochs": 1, "batch_size": 32, "weight_decay": 0.01, "warmup_ratio": 0.06},
    {"learning_rate": 2e-5, "epochs": 2, "batch_size": 32, "weight_decay": 0.01, "warmup_ratio": 0.06},
    {"learning_rate": 3e-5, "epochs": 2, "batch_size": 32, "weight_decay": 0.01, "warmup_ratio": 0.06},
    {"learning_rate": 1e-5, "epochs": 2, "batch_size": 32, "weight_decay": 0.01, "warmup_ratio": 0.06},
]

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.6.0",
        "transformers==4.57.6",
        "scikit-learn==1.6.1",
        "pandas==2.2.3",
        "pyarrow==19.0.1",
        "regex==2024.11.6",
        "numpy==2.2.3",
    )
    .add_local_dir(str(DATA_DIR), remote_path="/data")
)

app = modal.App(APP_NAME)


def _normalize_text(text: str) -> str:
    import regex

    url_re = regex.compile(
        r"(?i)(?<![\w@])(?:https?://|www\.)[^\s<>\p{Extended_Pictographic}\p{Regional_Indicator}\u20e3]+"
    )
    mention_re = regex.compile(r"(?<![\w@])@[A-Za-z0-9_]+")
    trailing_punct = ".,!?;:)]}'\"…"

    def replace_url(match):
        token = match.group()
        trailing = token[len(token.rstrip(trailing_punct)):]
        return "http" + trailing

    text = " ".join(str(text).split())
    return mention_re.sub("@user", url_re.sub(replace_url, text))


def _compute_all_metrics(y_true, y_pred) -> dict:
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        f1_score,
        precision_recall_fscore_support,
        precision_score,
        recall_score,
    )

    label_ids = [0, 1, 2]
    p, r, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=label_ids, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=label_ids).tolist()
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_precision": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "weighted_recall": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "per_class": [
            {
                "label": LABELS[i],
                "precision": float(p[i]),
                "recall": float(r[i]),
                "f1": float(f1[i]),
                "support": int(sup[i]),
            }
            for i in label_ids
        ],
        "confusion_matrix": cm,
    }


@app.function(image=image, gpu="L4", timeout=1800)
def run_stage3_linear_probe(model_key: str) -> dict:
    import numpy as np
    import pandas as pd
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from transformers import AutoModel, AutoTokenizer, DataCollatorWithPadding

    spec = MODEL_SPECS[model_key]
    train_df = pd.read_parquet("/data/train.parquet")
    val_df = pd.read_parquet("/data/validation.parquet")

    tokenizer = AutoTokenizer.from_pretrained(spec["repo"], revision=spec["revision"])
    backbone = AutoModel.from_pretrained(spec["repo"], revision=spec["revision"]).to("cuda")
    backbone.eval()
    for param in backbone.parameters():
        param.requires_grad_(False)

    def extract_embeddings(texts: list[str], batch_size: int = 128) -> np.ndarray:
        collator = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8)
        all_vecs = []
        for start in range(0, len(texts), batch_size):
            batch_texts = texts[start : start + batch_size]
            enc = tokenizer(batch_texts, truncation=True, max_length=MAX_LENGTH, padding=False)
            features = [
                {k: enc[k][i] for k in enc}
                for i in range(len(batch_texts))
            ]
            batch = collator(features)
            input_ids = batch["input_ids"].to("cuda", non_blocking=True)
            attention_mask = batch["attention_mask"].to("cuda", non_blocking=True)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                outputs = backbone(input_ids=input_ids, attention_mask=attention_mask)
                mask = attention_mask.unsqueeze(-1).to(outputs.last_hidden_state.dtype)
                pooled = (outputs.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                all_vecs.append(pooled.float().cpu().numpy())
        return np.vstack(all_vecs)

    t0 = perf_counter()
    x_train = extract_embeddings(train_df["text"].tolist())
    x_val = extract_embeddings(val_df["text"].tolist())
    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, C=1.0, random_state=SEED),
    )
    clf.fit(x_train, train_df["label"].to_numpy())
    val_pred = clf.predict(x_val).tolist()
    elapsed = perf_counter() - t0

    metrics = _compute_all_metrics(val_df["label"].tolist(), val_pred)
    return {
        "model_key": model_key,
        "model": spec["name"],
        "repo": spec["repo"],
        "revision": spec["revision"],
        "method": "frozen_backbone_mean_pool + logistic_regression_probe",
        "elapsed_seconds": round(elapsed, 2),
        "gpu": torch.cuda.get_device_name(0),
        "metrics": metrics,
    }


@app.function(image=image, gpu="L4", timeout=5400)
def run_stage4_cv_and_refit(model_key: str) -> dict:
    import math
    import pandas as pd
    import torch
    from sklearn.metrics import f1_score
    from sklearn.model_selection import StratifiedKFold
    from torch.utils.data import DataLoader
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        get_linear_schedule_with_warmup,
        set_seed,
    )
    from transformers.trainer_pt_utils import LengthGroupedSampler

    spec = MODEL_SPECS[model_key]
    train_df = pd.read_parquet("/data/train.parquet")
    val_df = pd.read_parquet("/data/validation.parquet")
    test_df = pd.read_parquet("/data/test.parquet")
    test_texts = [_normalize_text(t) for t in test_df["text"].tolist()]

    tokenizer = AutoTokenizer.from_pretrained(spec["repo"], revision=spec["revision"])
    collator = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8)

    def encode_df(texts: list[str], labels: list[int]) -> list[dict]:
        enc = tokenizer(texts, truncation=True, max_length=MAX_LENGTH)
        return [
            {**{k: enc[k][i] for k in enc}, "labels": int(labels[i])}
            for i in range(len(texts))
        ]

    train_examples = encode_df(train_df["text"].tolist(), train_df["label"].tolist())
    val_examples = encode_df(val_df["text"].tolist(), val_df["label"].tolist())
    test_examples = encode_df(test_texts, test_df["label"].tolist())

    def make_loader(examples: list[dict], batch_size: int, *, training: bool) -> DataLoader:
        gen = torch.Generator().manual_seed(SEED)
        sampler = (
            LengthGroupedSampler(batch_size, lengths=[len(x["input_ids"]) for x in examples], generator=gen)
            if training
            else None
        )
        return DataLoader(
            examples,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=0,
            collate_fn=collator,
            pin_memory=True,
        )

    def train_and_eval(tr_ex: list[dict], ev_ex: list[dict], ev_labels: list[int], cfg: dict):
        set_seed(SEED)
        model = AutoModelForSequenceClassification.from_pretrained(
            spec["repo"], revision=spec["revision"], num_labels=3
        ).to("cuda")
        tr_loader = make_loader(tr_ex, cfg["batch_size"], training=True)
        ev_loader = make_loader(ev_ex, 64, training=False)

        total_steps = len(tr_loader) * cfg["epochs"]
        warmup_steps = math.ceil(total_steps * cfg["warmup_ratio"])
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"]
        )
        scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

        best_f1 = -1.0
        best_preds = None
        for _epoch in range(cfg["epochs"]):
            model.train()
            for batch in tr_loader:
                optimizer.zero_grad(set_to_none=True)
                inputs = {k: v.to("cuda", non_blocking=True) for k, v in batch.items()}
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = model(**inputs).loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()

            model.eval()
            preds = []
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                for batch in ev_loader:
                    inputs = {k: v.to("cuda", non_blocking=True) for k, v in batch.items() if k != "labels"}
                    preds.extend(model(**inputs).logits.argmax(dim=-1).cpu().tolist())
            macro_f1 = float(f1_score(ev_labels, preds, average="macro", zero_division=0))
            if macro_f1 > best_f1:
                best_f1 = macro_f1
                best_preds = preds
        return best_f1, best_preds, model

    # 1. 3-Fold Stratified CV on train
    skf = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    y_train_arr = train_df["label"].to_numpy()
    fold_splits = list(skf.split(train_df, y_train_arr))

    trials = []
    best_cfg = None
    best_cv_score = -1.0
    t_cv_start = perf_counter()

    for idx, cfg in enumerate(SEARCH_CONFIGS):
        fold_scores = []
        t_cfg = perf_counter()
        for fold_i, (tr_idx, va_idx) in enumerate(fold_splits, start=1):
            tr_ex = [train_examples[i] for i in tr_idx]
            va_ex = [train_examples[i] for i in va_idx]
            va_labels = [int(y_train_arr[i]) for i in va_idx]
            f1_val, _, model = train_and_eval(tr_ex, va_ex, va_labels, cfg)
            fold_scores.append(f1_val)
            del model
            torch.cuda.empty_cache()

        mean_f1 = sum(fold_scores) / len(fold_scores)
        std_f1 = (sum((x - mean_f1) ** 2 for x in fold_scores) / len(fold_scores)) ** 0.5
        trials.append({
            "model_key": model_key,
            "config_id": f"cfg_{idx+1}",
            "parameters": json.dumps(cfg, sort_keys=True),
            "fold_1_macro_f1": fold_scores[0],
            "fold_2_macro_f1": fold_scores[1],
            "fold_3_macro_f1": fold_scores[2],
            "cv_macro_f1": mean_f1,
            "cv_macro_f1_std": std_f1,
            "elapsed_seconds": round(perf_counter() - t_cfg, 2),
        })
        print(f"[{model_key}] cfg_{idx+1} {cfg} -> CV Macro F1 = {mean_f1:.4f} (+/- {std_f1:.4f})", flush=True)
        if mean_f1 > best_cv_score:
            best_cv_score = mean_f1
            best_cfg = cfg

    cv_seconds = perf_counter() - t_cv_start

    # 2. Refit on full train with best_cfg, evaluate on validation & official test
    t_refit = perf_counter()
    val_labels = val_df["label"].tolist()
    _, val_preds, final_model = train_and_eval(train_examples, val_examples, val_labels, best_cfg)
    refit_seconds = perf_counter() - t_refit

    test_loader = make_loader(test_examples, 64, training=False)
    final_model.eval()
    test_preds = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for batch in test_loader:
            inputs = {k: v.to("cuda", non_blocking=True) for k, v in batch.items() if k != "labels"}
            test_preds.extend(final_model(**inputs).logits.argmax(dim=-1).cpu().tolist())

    val_metrics = _compute_all_metrics(val_labels, val_preds)
    test_metrics = _compute_all_metrics(test_df["label"].tolist(), test_preds)

    return {
        "model_key": model_key,
        "model": spec["name"],
        "repo": spec["repo"],
        "revision": spec["revision"],
        "gpu": torch.cuda.get_device_name(0),
        "cv_seconds": round(cv_seconds, 2),
        "refit_seconds": round(refit_seconds, 2),
        "best_config": best_cfg,
        "best_cv_macro_f1": best_cv_score,
        "trials": trials,
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
        "test_labels": test_df["label"].tolist(),
        "test_predictions": test_preds,
    }


def _write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    import csv

    if not rows:
        return
    fields = fieldnames or list(rows[0].keys())
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


@app.local_entrypoint()
def main():
    root = Path(__file__).resolve().parents[1]
    keys = list(MODEL_SPECS.keys())

    print("=== Running Stage 3 (Frozen Backbone + Linear Probing) on Modal L4 ===")
    s3_results = list(run_stage3_linear_probe.map(keys))

    s3_dir = root / RESULTS_STAGE3
    s3_dir.mkdir(parents=True, exist_ok=True)
    s3_rows = []
    s3_by_class = []
    s3_cm_rows = []
    for res in s3_results:
        m = res["metrics"]
        s3_rows.append({
            "model_key": res["model_key"],
            "model": res["model"],
            "method": res["method"],
            "accuracy": round(m["accuracy"], 6),
            "macro_precision": round(m["macro_precision"], 6),
            "macro_recall": round(m["macro_recall"], 6),
            "macro_f1": round(m["macro_f1"], 6),
            "weighted_precision": round(m["weighted_precision"], 6),
            "weighted_recall": round(m["weighted_recall"], 6),
            "weighted_f1": round(m["weighted_f1"], 6),
            "elapsed_seconds": res["elapsed_seconds"],
            "gpu": res["gpu"],
        })
        for c in m["per_class"]:
            s3_by_class.append({
                "model_key": res["model_key"],
                "model": res["model"],
                "label": c["label"],
                "precision": round(c["precision"], 6),
                "recall": round(c["recall"], 6),
                "f1": round(c["f1"], 6),
                "support": c["support"],
            })
        for i, row_vals in enumerate(m["confusion_matrix"]):
            s3_cm_rows.append({
                "model_key": res["model_key"],
                "true_label": LABELS[i],
                "pred_negative": row_vals[0],
                "pred_neutral": row_vals[1],
                "pred_positive": row_vals[2],
            })
    s3_rows.sort(key=lambda r: r["macro_f1"], reverse=True)
    _write_csv(s3_dir / "validation_metrics.csv", s3_rows)
    _write_csv(s3_dir / "validation_by_class.csv", s3_by_class)
    _write_csv(s3_dir / "validation_confusion.csv", s3_cm_rows)
    print("Stage 3 (Frozen Linear Probe) Validation Summary:")
    for r in s3_rows:
        print(f"  {r['model']:26s} | Acc={r['accuracy']:.4f} | MacroF1={r['macro_f1']:.4f} | MacroRec={r['macro_recall']:.4f} | {r['elapsed_seconds']}s")

    print("\n=== Running Stage 4 (3-Fold CV + Refit + Test Eval) on Modal L4 ===")
    s4_results = list(run_stage4_cv_and_refit.map(keys))

    s4_dir = root / RESULTS_STAGE4
    (s4_dir / "predictions").mkdir(parents=True, exist_ok=True)
    all_trials = []
    cmp_rows = []
    test_rows = []
    test_by_class = []
    test_cm_rows = []
    s3_map = {r["model_key"]: r for r in s3_results}

    for res in s4_results:
        k = res["model_key"]
        for t in res["trials"]:
            all_trials.append({
                **t,
                "fold_1_macro_f1": round(t["fold_1_macro_f1"], 6),
                "fold_2_macro_f1": round(t["fold_2_macro_f1"], 6),
                "fold_3_macro_f1": round(t["fold_3_macro_f1"], 6),
                "cv_macro_f1": round(t["cv_macro_f1"], 6),
                "cv_macro_f1_std": round(t["cv_macro_f1_std"], 6),
            })
        s3_f1 = s3_map[k]["metrics"]["macro_f1"]
        val_m = res["validation_metrics"]
        test_m = res["test_metrics"]

        cmp_rows.append({
            "model_key": k,
            "model": res["model"],
            "stage3_frozen_val_macro_f1": round(s3_f1, 6),
            "stage4_cv_macro_f1": round(res["best_cv_macro_f1"], 6),
            "stage4_refit_val_macro_f1": round(val_m["macro_f1"], 6),
            "gain_vs_frozen_pct_pts": round((val_m["macro_f1"] - s3_f1) * 100.0, 4),
            "best_config": json.dumps(res["best_config"], sort_keys=True),
            "cv_seconds": res["cv_seconds"],
            "refit_seconds": res["refit_seconds"],
        })
        test_rows.append({
            "model_key": k,
            "model": res["model"],
            "accuracy": round(test_m["accuracy"], 6),
            "macro_precision": round(test_m["macro_precision"], 6),
            "macro_recall": round(test_m["macro_recall"], 6),
            "macro_f1": round(test_m["macro_f1"], 6),
            "weighted_precision": round(test_m["weighted_precision"], 6),
            "weighted_recall": round(test_m["weighted_recall"], 6),
            "weighted_f1": round(test_m["weighted_f1"], 6),
        })
        for c in test_m["per_class"]:
            test_by_class.append({
                "model_key": k,
                "model": res["model"],
                "label": c["label"],
                "precision": round(c["precision"], 6),
                "recall": round(c["recall"], 6),
                "f1": round(c["f1"], 6),
                "support": c["support"],
            })
        for i, row_vals in enumerate(test_m["confusion_matrix"]):
            test_cm_rows.append({
                "model_key": k,
                "true_label": LABELS[i],
                "pred_negative": row_vals[0],
                "pred_neutral": row_vals[1],
                "pred_positive": row_vals[2],
            })
        pred_rows = [
            {"row_id": i, "true_label": yt, "predicted_label": yp}
            for i, (yt, yp) in enumerate(zip(res["test_labels"], res["test_predictions"]))
        ]
        _write_csv(s4_dir / "predictions" / f"{k}.csv", pred_rows)

    cmp_rows.sort(key=lambda r: r["stage4_refit_val_macro_f1"], reverse=True)
    test_rows.sort(key=lambda r: r["macro_f1"], reverse=True)
    _write_csv(s4_dir / "search_trials.csv", all_trials)
    _write_csv(s4_dir / "validation_comparison.csv", cmp_rows)
    _write_csv(s4_dir / "test_metrics.csv", test_rows)
    _write_csv(s4_dir / "test_by_class.csv", test_by_class)
    _write_csv(s4_dir / "test_confusion.csv", test_cm_rows)

    best_model = cmp_rows[0]
    (s4_dir / "selection_summary.json").write_text(
        json.dumps({"selected_model": best_model, "folds": FOLDS, "seed": SEED}, indent=2) + "\n",
        encoding="utf-8",
    )
    print("\nStage 4 Comparison (Stage 3 Frozen -> Stage 4 3-Fold CV Refit):")
    for r in cmp_rows:
        print(f"  {r['model']:26s} | Frozen={r['stage3_frozen_val_macro_f1']:.4f} | CV={r['stage4_cv_macro_f1']:.4f} | RefitVal={r['stage4_refit_val_macro_f1']:.4f} | Gain=+{r['gain_vs_frozen_pct_pts']:.2f} pts")
    print("\nStage 4 Official Test Metrics:")
    for r in test_rows:
        print(f"  {r['model']:26s} | Acc={r['accuracy']:.4f} | MacroF1={r['macro_f1']:.4f} | MacroRec={r['macro_recall']:.4f}")
