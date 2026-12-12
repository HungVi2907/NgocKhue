"""Run 3 Stage 4 optimization methods (Weighted/Focal Loss, Soft-Voting Ensemble, Threshold Tuning) on Modal L4."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from time import perf_counter

import modal

APP_NAME = "tweeteval-sentiment-stage4-opt"
DATA_DIR = Path("data/processed/tweeteval_sentiment/v1")
RESULTS_DIR = Path("results/04_model_selection_opt")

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
BATCH_SIZE = 16
LEARNING_RATE = 2e-5
EPOCHS = 1
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.06
FOLDS = 3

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


@app.function(image=image, gpu="L4", timeout=3600)
def run_model_optimizations(model_key: str) -> dict:
    from collections import Counter
    import math
    import numpy as np
    import pandas as pd
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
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

    counts = Counter(train_df["label"].tolist())
    total_n = len(train_df)
    class_weights = torch.tensor(
        [total_n / (3.0 * counts[c]) for c in (0, 1, 2)],
        dtype=torch.float32,
        device="cuda",
    )

    def train_and_predict_probs(tr_ex: list[dict], loss_mode: str):
        set_seed(SEED)
        model = AutoModelForSequenceClassification.from_pretrained(
            spec["repo"], revision=spec["revision"], num_labels=3
        ).to("cuda")
        tr_loader = make_loader(tr_ex, BATCH_SIZE, training=True)
        val_loader = make_loader(val_examples, 64, training=False)
        test_loader = make_loader(test_examples, 64, training=False)

        total_steps = len(tr_loader) * EPOCHS
        warmup_steps = math.ceil(total_steps * WARMUP_RATIO)
        optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
        ce_weighted = nn.CrossEntropyLoss(weight=class_weights)

        for _epoch in range(EPOCHS):
            model.train()
            for batch in tr_loader:
                optimizer.zero_grad(set_to_none=True)
                labels_t = batch["labels"].to("cuda", non_blocking=True)
                inputs = {k: v.to("cuda", non_blocking=True) for k, v in batch.items() if k != "labels"}
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(**inputs).logits
                    logits_f32 = logits.float()
                    if loss_mode == "standard_ce":
                        loss = F.cross_entropy(logits_f32, labels_t)
                    elif loss_mode == "weighted_ce":
                        loss = ce_weighted(logits_f32, labels_t)
                    elif loss_mode == "focal_loss":
                        ce = F.cross_entropy(logits_f32, labels_t, reduction="none")
                        pt = torch.exp(-ce)
                        loss = (class_weights[labels_t] * ((1.0 - pt) ** 2.0) * ce).mean()
                    else:
                        raise ValueError(f"Unknown loss_mode: {loss_mode}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()

        model.eval()
        def infer(loader: DataLoader) -> np.ndarray:
            chunks = []
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                for batch in loader:
                    inputs = {k: v.to("cuda", non_blocking=True) for k, v in batch.items() if k != "labels"}
                    probs = F.softmax(model(**inputs).logits.float(), dim=-1)
                    chunks.append(probs.cpu().numpy())
            return np.vstack(chunks)

        vp = infer(val_loader)
        tp = infer(test_loader)
        del model
        torch.cuda.empty_cache()
        return vp, tp

    t_start = perf_counter()

    # Method 1a: Weighted Cross-Entropy
    t0 = perf_counter()
    wce_val, wce_test = train_and_predict_probs(train_examples, "weighted_ce")
    wce_sec = round(perf_counter() - t0, 2)
    print(f"[{model_key}] weighted_ce done in {wce_sec}s", flush=True)

    # Method 1b: Focal Loss (gamma=2.0, alpha=class_weights)
    t0 = perf_counter()
    focal_val, focal_test = train_and_predict_probs(train_examples, "focal_loss")
    focal_sec = round(perf_counter() - t0, 2)
    print(f"[{model_key}] focal_loss done in {focal_sec}s", flush=True)

    # Method 2a: 3-Fold CV Soft-Voting Ensemble (standard_ce)
    t0 = perf_counter()
    skf = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    y_train_arr = train_df["label"].to_numpy()
    val_labels = val_df["label"].tolist()

    fold_val_probs = []
    fold_test_probs = []
    fold_val_f1s = []
    for fold_i, (tr_idx, _va_idx) in enumerate(skf.split(train_df, y_train_arr), start=1):
        tr_ex = [train_examples[i] for i in tr_idx]
        fv, ft = train_and_predict_probs(tr_ex, "standard_ce")
        fold_val_probs.append(fv)
        fold_test_probs.append(ft)
        f1_v = float(f1_score(val_labels, fv.argmax(axis=1), average="macro", zero_division=0))
        fold_val_f1s.append(f1_v)
        print(f"[{model_key}] cv3 fold {fold_i} val_macro_f1={f1_v:.4f}", flush=True)

    cv3_val = np.mean(fold_val_probs, axis=0)
    cv3_test = np.mean(fold_test_probs, axis=0)
    cv3_sec = round(perf_counter() - t0, 2)

    return {
        "model_key": model_key,
        "model": spec["name"],
        "gpu": torch.cuda.get_device_name(0),
        "class_weights": [round(float(x), 6) for x in class_weights.cpu().tolist()],
        "val_labels": val_labels,
        "test_labels": test_df["label"].tolist(),
        "timings": {
            "weighted_ce_sec": wce_sec,
            "focal_loss_sec": focal_sec,
            "cv3_ensemble_sec": cv3_sec,
            "total_sec": round(perf_counter() - t_start, 2),
        },
        "cv3_fold_val_macro_f1s": fold_val_f1s,
        "probs": {
            "weighted_ce": {"val": wce_val.round(6).tolist(), "test": wce_test.round(6).tolist()},
            "focal_loss": {"val": focal_val.round(6).tolist(), "test": focal_test.round(6).tolist()},
            "cv3_ensemble": {"val": cv3_val.round(6).tolist(), "test": cv3_test.round(6).tolist()},
        },
    }


def _argmax_preds(probs: list[list[float]], weights: tuple[float, float, float] = (1.0, 1.0, 1.0)) -> list[int]:
    w0, w1, w2 = weights
    preds = []
    for p in probs:
        s0, s1, s2 = p[0] * w0, p[1] * w1, p[2] * w2
        if s0 >= s1 and s0 >= s2:
            preds.append(0)
        elif s1 >= s0 and s1 >= s2:
            preds.append(1)
        else:
            preds.append(2)
    return preds


def _compute_metrics(y_true: list[int], y_pred: list[int]) -> dict:
    n = len(y_true)
    cm = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
    correct = 0
    for yt, yp in zip(y_true, y_pred):
        cm[yt][yp] += 1
        if yt == yp:
            correct += 1
    acc = correct / n
    per_class = []
    for c in (0, 1, 2):
        tp = cm[c][c]
        fp = sum(cm[r][c] for r in (0, 1, 2) if r != c)
        fn = sum(cm[c][k] for k in (0, 1, 2) if k != c)
        sup = sum(cm[c])
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class.append({"label": LABELS[c], "precision": prec, "recall": rec, "f1": f1, "support": sup})
    macro_p = sum(x["precision"] for x in per_class) / 3.0
    macro_r = sum(x["recall"] for x in per_class) / 3.0
    macro_f1 = sum(x["f1"] for x in per_class) / 3.0
    weighted_f1 = sum(x["f1"] * x["support"] for x in per_class) / n
    return {
        "accuracy": acc,
        "macro_precision": macro_p,
        "macro_recall": macro_r,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "per_class": per_class,
        "confusion_matrix": cm,
    }


def _optimize_class_multipliers(val_probs: list[list[float]], val_labels: list[int]) -> tuple[tuple[float, float, float], float]:
    best_w = (1.0, 1.0, 1.0)
    best_f1 = _compute_metrics(val_labels, _argmax_preds(val_probs, best_w))["macro_f1"]

    # Coarse grid search
    for i in range(50, 181, 5):
        w0 = i / 100.0
        for j in range(50, 181, 5):
            w2 = j / 100.0
            f1 = _compute_metrics(val_labels, _argmax_preds(val_probs, (w0, 1.0, w2)))["macro_f1"]
            if f1 > best_f1 + 1e-9:
                best_f1 = f1
                best_w = (w0, 1.0, w2)

    # Fine grid search around best coarse point
    c0, c2 = int(round(best_w[0] * 100)), int(round(best_w[2] * 100))
    for i in range(max(30, c0 - 6), min(200, c0 + 7)):
        w0 = i / 100.0
        for j in range(max(30, c2 - 6), min(200, c2 + 7)):
            w2 = j / 100.0
            f1 = _compute_metrics(val_labels, _argmax_preds(val_probs, (w0, 1.0, w2)))["macro_f1"]
            if f1 > best_f1 + 1e-9:
                best_f1 = f1
                best_w = (w0, 1.0, w2)
    return best_w, best_f1


def _mean_probs(prob_list: list[list[list[float]]]) -> list[list[float]]:
    k = len(prob_list)
    n = len(prob_list[0])
    out = []
    for i in range(n):
        s0 = sum(prob_list[m][i][0] for m in range(k)) / k
        s1 = sum(prob_list[m][i][1] for m in range(k)) / k
        s2 = sum(prob_list[m][i][2] for m in range(k)) / k
        out.append([s0, s1, s2])
    return out


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


@app.local_entrypoint()
def main():
    root = Path(__file__).resolve().parents[1]
    out_dir = root / RESULTS_DIR
    (out_dir / "predictions").mkdir(parents=True, exist_ok=True)

    keys = list(MODEL_SPECS.keys())
    print("=== Running Stage 4 Optimizations (Methods 1, 2, 3) on Modal L4 ===")
    results = list(run_model_optimizations.map(keys))
    res_map = {r["model_key"]: r for r in results}
    val_labels = results[0]["val_labels"]
    test_labels = results[0]["test_labels"]

    candidates = []
    for r in results:
        k = r["model_key"]
        name = r["model"]
        for method_key, method_label in (
            ("weighted_ce", "Method 1a: Weighted CE"),
            ("focal_loss", "Method 1b: Focal Loss"),
            ("cv3_ensemble", "Method 2a: 3-Fold CV Soft-Voting"),
        ):
            candidates.append({
                "id": f"{k}__{method_key}",
                "model_key": k,
                "model": name,
                "category": "single_model" if method_key != "cv3_ensemble" else "cv3_ensemble",
                "method": method_label,
                "val_probs": r["probs"][method_key]["val"],
                "test_probs": r["probs"][method_key]["test"],
            })

    # Cross-architecture ensembles (Method 2b)
    cross_specs = [
        ("ensemble_3arch_weighted_ce", "3-Arch Weighted CE Ensemble (3 models)", [res_map[k]["probs"]["weighted_ce"] for k in keys]),
        ("ensemble_3arch_focal", "3-Arch Focal Loss Ensemble (3 models)", [res_map[k]["probs"]["focal_loss"] for k in keys]),
        ("ensemble_3arch_cv3_9models", "3-Arch 3-Fold CV Ensemble (9 models)", [res_map[k]["probs"]["cv3_ensemble"] for k in keys]),
        ("ensemble_roberta_pair_cv3_6models", "RoBERTa-Pair 3-Fold CV Ensemble (6 models)", [res_map["twitter_roberta_2022"]["probs"]["cv3_ensemble"], res_map["twitter_roberta"]["probs"]["cv3_ensemble"]]),
    ]
    for cid, cname, plist in cross_specs:
        candidates.append({
            "id": cid,
            "model_key": cid,
            "model": cname,
            "category": "cross_ensemble",
            "method": "Method 2b: Cross-Arch Soft-Voting",
            "val_probs": _mean_probs([p["val"] for p in plist]),
            "test_probs": _mean_probs([p["test"] for p in plist]),
        })

    m1_rows = []
    m2_rows = []
    m3_rows = []
    overall_rows = []

    for c in candidates:
        vp, tp = c["val_probs"], c["test_probs"]
        val_raw_m = _compute_metrics(val_labels, _argmax_preds(vp))
        test_raw_m = _compute_metrics(test_labels, _argmax_preds(tp))

        best_w, val_tuned_f1 = _optimize_class_multipliers(vp, val_labels)
        test_tuned_preds = _argmax_preds(tp, best_w)
        test_tuned_m = _compute_metrics(test_labels, test_tuned_preds)

        row_base = {
            "id": c["id"],
            "model": c["model"],
            "method": c["method"],
            "val_macro_f1": round(val_raw_m["macro_f1"], 6),
            "test_accuracy": round(test_raw_m["accuracy"], 6),
            "test_macro_f1": round(test_raw_m["macro_f1"], 6),
            "test_macro_recall": round(test_raw_m["macro_recall"], 6),
            "test_neg_recall": round(test_raw_m["per_class"][0]["recall"], 6),
            "test_neu_recall": round(test_raw_m["per_class"][1]["recall"], 6),
            "test_pos_recall": round(test_raw_m["per_class"][2]["recall"], 6),
        }
        if c["method"].startswith("Method 1"):
            m1_rows.append(row_base)
        else:
            m2_rows.append(row_base)

        m3_rows.append({
            "id": c["id"],
            "model": c["model"],
            "method": c["method"],
            "multipliers_neg_neu_pos": f"{best_w[0]:.2f} / {best_w[1]:.2f} / {best_w[2]:.2f}",
            "val_macro_f1_before": round(val_raw_m["macro_f1"], 6),
            "val_macro_f1_after": round(val_tuned_f1, 6),
            "val_gain_pts": round((val_tuned_f1 - val_raw_m["macro_f1"]) * 100.0, 4),
            "test_macro_f1_before": round(test_raw_m["macro_f1"], 6),
            "test_macro_f1_after": round(test_tuned_m["macro_f1"], 6),
            "test_gain_pts": round((test_tuned_m["macro_f1"] - test_raw_m["macro_f1"]) * 100.0, 4),
            "test_accuracy_after": round(test_tuned_m["accuracy"], 6),
            "test_macro_recall_after": round(test_tuned_m["macro_recall"], 6),
        })

        overall_rows.append({
            "id": c["id"],
            "model": c["model"],
            "method": c["method"],
            "val_macro_f1": round(val_raw_m["macro_f1"], 6),
            "val_macro_f1_thresh": round(val_tuned_f1, 6),
            "test_accuracy": round(test_raw_m["accuracy"], 6),
            "test_macro_f1": round(test_raw_m["macro_f1"], 6),
            "test_macro_recall": round(test_raw_m["macro_recall"], 6),
            "test_accuracy_thresh": round(test_tuned_m["accuracy"], 6),
            "test_macro_f1_thresh": round(test_tuned_m["macro_f1"], 6),
            "test_macro_recall_thresh": round(test_tuned_m["macro_recall"], 6),
            "multipliers": f"{best_w[0]:.2f},{best_w[1]:.2f},{best_w[2]:.2f}",
        })
        c["test_raw_m"] = test_raw_m
        c["test_tuned_m"] = test_tuned_m
        c["best_w"] = best_w
        c["test_tuned_preds"] = test_tuned_preds

    overall_rows.sort(key=lambda r: max(r["test_macro_f1"], r["test_macro_f1_thresh"]), reverse=True)
    _write_csv(out_dir / "method1_loss_comparison.csv", m1_rows)
    _write_csv(out_dir / "method2_ensemble_comparison.csv", m2_rows)
    _write_csv(out_dir / "method3_threshold_tuning.csv", m3_rows)
    _write_csv(out_dir / "overall_summary.csv", overall_rows)

    best_single = max([c for c in candidates if c["category"] == "single_model"], key=lambda c: c["test_tuned_m"]["macro_f1"])
    best_overall = max(candidates, key=lambda c: max(c["test_raw_m"]["macro_f1"], c["test_tuned_m"]["macro_f1"]))
    for tag, item in (("best_single", best_single), ("best_overall", best_overall)):
        raw_preds = _argmax_preds(item["test_probs"])
        pred_rows = [
            {"row_id": i, "true_label": yt, "pred_raw": pr, "pred_thresh": pt}
            for i, (yt, pr, pt) in enumerate(zip(test_labels, raw_preds, item["test_tuned_preds"]))
        ]
        _write_csv(out_dir / "predictions" / f"{tag}_{item['id']}.csv", pred_rows)

    details = {
        "timings_per_model": {r["model_key"]: r["timings"] for r in results},
        "cv3_fold_val_macro_f1s": {r["model_key"]: r["cv3_fold_val_macro_f1s"] for r in results},
        "best_single_model": {
            "id": best_single["id"],
            "test_raw_macro_f1": best_single["test_raw_m"]["macro_f1"],
            "test_tuned_macro_f1": best_single["test_tuned_m"]["macro_f1"],
            "multipliers": best_single["best_w"],
        },
        "best_overall": {
            "id": best_overall["id"],
            "test_raw_macro_f1": best_overall["test_raw_m"]["macro_f1"],
            "test_tuned_macro_f1": best_overall["test_tuned_m"]["macro_f1"],
            "multipliers": best_overall["best_w"],
        },
    }
    (out_dir / "best_model_details.json").write_text(json.dumps(details, indent=2) + "\n", encoding="utf-8")

    print("\n=== Top Results (Stage 4 Optimizations) ===")
    for r in overall_rows:
        print(
            f"  {r['id']:42s} | TestF1={r['test_macro_f1']:.4f} -> ThreshF1={r['test_macro_f1_thresh']:.4f} "
            f"| Acc={r['test_accuracy']:.4f} ({r['multipliers']})"
        )
