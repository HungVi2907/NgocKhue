"""Submit the 200 frozen SetFit/tweet_sentiment_extraction tweets through the Streamlit form."""

from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, recall_score
from streamlit.testing.v1 import AppTest

from stage1_eda import LABELS, update_report_index
from stage4_model_selection import EXTENDED_RESULTS_DIR, LOCK_NAME, save_csv, sha256
from stage5_practical_demo import plot_correctness, submit, summarize


RESULTS = Path("results/05_practical_demo/tse_200")
APP = Path("app/app.py")
SCRIPT = "notebooks/stage5_practical_demo_tse.py"


def load_samples(root: Path) -> tuple[list[dict], dict]:
    manifest = json.loads((root / RESULTS / "input_manifest.json").read_text(encoding="utf-8"))
    path = root / manifest["samples_path"]
    if sha256(path) != manifest["samples_sha256"]:
        raise ValueError("The TSE demo samples differ from the frozen input manifest")
    samples = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    counts = dict(Counter(row["reference_label"] for row in samples))
    if (len({sample["sample_id"] for sample in samples}) != manifest["size"]
            or len(samples) != manifest["size"]
            or counts != manifest["reference_labels"]):
        raise ValueError("TSE demo sample IDs or labels differ from the input manifest")
    return samples, manifest


def compute_metrics(predictions: pd.DataFrame) -> dict:
    label_names = list(LABELS.values())
    y_true = predictions["reference_label"]
    y_pred = predictions["predicted_label"]
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=label_names, zero_division=0
    )
    per_class = {
        label: {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }
        for i, label in enumerate(label_names)
    }
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "per_class": per_class,
    }


def run_demo(root: Path) -> None:
    samples, manifest = load_samples(root)
    lock_path = root / EXTENDED_RESULTS_DIR / LOCK_NAME
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    app = AppTest.from_file(root / APP, default_timeout=60).run()
    if app.exception or app.error:
        details = [element.value for element in (*app.exception, *app.error)]
        raise RuntimeError(f"The Streamlit app could not be started: {details}")
    run_id = app.session_state["model_run_id"]
    if run_id != lock["selected_run_id"]:
        raise ValueError("The app is serving a different model from the Stage 4 selection")
    submit(app, "I am looking forward to the weekend.")

    rows = []
    for sample in samples:
        prediction = submit(app, sample["text"])
        rows.append({
            "sample_id": sample["sample_id"],
            "source_id": sample["source_id"],
            "reference_label": sample["reference_label"],
            "predicted_label": prediction.label,
            "correct": prediction.label == sample["reference_label"],
            "inference_ms": prediction.inference_ms,
            **{f"score_{key}": value for key, value in prediction.scores.items()},
            "run_id": run_id,
        })

    predictions = pd.DataFrame(rows)
    summary = summarize(predictions)
    metrics = compute_metrics(predictions)
    output = root / RESULTS
    save_csv(predictions, output / "predictions.csv")
    save_csv(summary, output / "summary.csv")
    plot_correctness(output / "summary.csv", output / "figures/practical_correctness.png")
    run = {
        "executed_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run_id": run_id,
        "selection_lock_sha256": sha256(lock_path),
        "samples_sha256": manifest["samples_sha256"],
        "source": manifest["source"],
        "source_split": manifest["source_split"],
        "source_revision": manifest["source_revision"],
        "runner": "streamlit.testing.v1.AppTest via the Analyze sentiment form",
        "streamlit": version("streamlit"),
        "torch": version("torch"),
        "device": "CPU",
        "threads": lock["cpu_latency_protocol"]["threads"],
        "warmup_requests": 1,
        "model_load_ms": app.session_state["model_load_ms"],
        "inference_p50_ms": float(predictions["inference_ms"].quantile(0.5)),
        "inference_p95_ms": float(predictions["inference_ms"].quantile(0.95)),
        **metrics,
    }
    (output / "run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    update_report_index(
        root, stage=5, question=3, result_dir=RESULTS, notebook=SCRIPT,
        revision=manifest["source_revision"], run_id=run_id,
        entries=[
            ("Dự đoán trên 200 tweet SetFit/tweet_sentiment_extraction", "predictions.csv", ""),
            ("Số dự đoán đúng và sai theo nhãn (200 tweet TSE)", "summary.csv", "predictions.csv"),
            ("Biểu đồ dự đoán đúng và sai theo nhãn (200 tweet TSE)", "figures/practical_correctness.png", "summary.csv"),
            ("Cấu hình chạy thử và chỉ số chi tiết (200 tweet TSE)", "run.json", "predictions.csv"),
        ],
    )
    print(summary.to_string(index=False))
    print(f"Accuracy: {metrics['accuracy']:.4f} | Macro F1: {metrics['macro_f1']:.4f} | Macro Recall: {metrics['macro_recall']:.4f}")


if __name__ == "__main__":
    run_demo(Path(__file__).resolve().parents[1])
