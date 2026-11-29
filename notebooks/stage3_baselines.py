"""Train Stage 3 classical baselines and publish validation-only evidence."""

from __future__ import annotations

import hashlib
import json
import platform
import warnings
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import joblib
import pandas as pd
from matplotlib import rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from stage1_eda import LABELS, update_report_index
from stage2_preprocessing import PROCESSED_DIR


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = Path("results/03_baselines")
NOTEBOOK = "notebooks/03_baselines.ipynb"
SEED = 42
MODELS = {
    "mnb": "Multinomial Naive Bayes",
    "logreg": "Logistic Regression",
    "linear_svm": "Linear SVM",
    "bert": "BERT Base Uncased",
    "twitter_roberta": "Twitter-RoBERTa Base",
}
# Stage 4 uses MODELS to validate its previously frozen set of test contenders.
STAGE3_MODELS = {**MODELS, "twitter_roberta_2022": "Twitter-RoBERTa 2022-154M"}
SUMMARY_METRICS = {
    "accuracy": "Accuracy",
    "macro_precision": "Macro Precision",
    "macro_recall": "Macro Recall",
    "macro_f1": "Macro F1",
    "weighted_precision": "Weighted Precision",
    "weighted_recall": "Weighted Recall",
    "weighted_f1": "Weighted F1",
}
TFIDF = {
    "ngram_range": (1, 2), "max_features": 50000, "min_df": 2,
    "max_df": 0.95, "sublinear_tf": True, "lowercase": True,
}


def load_train_validation(root: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    manifest = json.loads((root / PROCESSED_DIR / "manifest.json").read_text(encoding="utf-8"))
    frames = []
    for split in ("train", "validation"):
        source = root / PROCESSED_DIR / f"{split}.parquet"
        entry = manifest["files"][split]
        if hashlib.sha256(source.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"Processed file SHA-256 mismatch: {source}")
        frame = pd.read_parquet(source)
        if len(frame) != entry["rows"] or not frame["label"].isin(LABELS).all():
            raise ValueError(f"Invalid Stage 2 split: {source}")
        frames.append(frame)
    return frames[0], frames[1], manifest


def model_run_id(key: str, manifest: dict, tag: str = "baseline-001") -> str:
    return f"{key}_tweeteval-{manifest['dataset_revision'][:7]}_preprocess-{manifest['preprocess_version']}_{tag}"


def baseline_config(
    key: str, manifest: dict, parameters: dict, family: str, packages: tuple[str, ...],
    *, tag: str = "baseline-001",
) -> dict:
    revision = manifest["dataset_revision"]
    preprocess = manifest["preprocess_version"]
    return {
        "model_key": key, "model": STAGE3_MODELS[key], "family": family,
        "run_id": model_run_id(key, manifest, tag),
        "dataset": manifest["dataset"], "dataset_revision": revision,
        "preprocess_version": preprocess, "seed": SEED,
        "train_sha256": manifest["files"]["train"]["sha256"],
        "validation_sha256": manifest["files"]["validation"]["sha256"],
        "python": platform.python_version(), "platform": platform.platform(),
        "packages": {name: version(name) for name in packages},
        "parameters": json.loads(json.dumps(parameters)),
    }


def existing_run(root: Path, config: dict) -> bool:
    artifact = root / "artifacts" / config["run_id"]
    if not artifact.exists():
        return False
    record = json.loads((artifact / "run.json").read_text(encoding="utf-8"))
    if record["config"] != config:
        raise ValueError(f"Baseline already exists with a different configuration: {artifact}")
    if not (artifact / record["model_entry"]).exists() or not (artifact / "validation_predictions.csv").is_file():
        raise ValueError(f"Incomplete baseline artifact: {artifact}")
    return True


@contextmanager
def run_directory(root: Path, run_id: str):
    """Commit a baseline artifact only after model and predictions are saved."""
    artifacts = root / "artifacts"
    artifacts.mkdir(exist_ok=True)
    pending = artifacts / f".{run_id}-{uuid4().hex}"
    pending.mkdir()
    try:
        yield pending
        pending.rename(artifacts / run_id)
    finally:
        if pending.exists():
            for path in pending.iterdir():
                path.unlink()
            pending.rmdir()


def save_run(
    directory: Path, config: dict, validation: pd.DataFrame, predicted,
    *, model_entry: str, hardware: dict, train_seconds: float, training: dict,
) -> None:
    predictions = pd.DataFrame({
        "validation_row_index": validation.index,
        "true_label": validation["label"],
        "predicted_label": predicted,
    })
    if predictions.isna().any().any() or not predictions["predicted_label"].isin(LABELS).all():
        raise ValueError("Validation predictions do not match the expected rows and labels")
    model_bytes = sum(path.stat().st_size for path in directory.iterdir() if path.is_file())
    predictions.to_csv(directory / "validation_predictions.csv", index=False)
    record = {
        "config": config, "model_entry": model_entry, "hardware": hardware,
        "train_seconds": train_seconds, "model_bytes": model_bytes, "training": training,
        "validation_rows": len(predictions),
    }
    (directory / "run.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def run_classical_baselines(
    root: Path, train: pd.DataFrame, validation: pd.DataFrame, manifest: dict,
) -> None:
    estimators = {
        "mnb": MultinomialNB(alpha=1.0, fit_prior=True),
        "logreg": LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000, random_state=SEED),
        "linear_svm": LinearSVC(C=1.0, loss="squared_hinge", max_iter=5000, random_state=SEED),
    }
    for key, classifier in estimators.items():
        config = baseline_config(
            key, manifest, {"tfidf": TFIDF, "classifier": classifier.get_params()},
            "classical_ml", ("scikit-learn", "pandas", "joblib", "threadpoolctl"),
        )
        if existing_run(root, config):
            print(f"Reusing {config['run_id']}", flush=True)
            continue
        pipeline = Pipeline([("tfidf", TfidfVectorizer(**TFIDF)), ("classifier", classifier)])
        started = perf_counter()
        with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=4):
            warnings.simplefilter("always")
            pipeline.fit(train["text"], train["label"])
        train_time = perf_counter() - started
        predicted = pipeline.predict(validation["text"])
        with run_directory(root, config["run_id"]) as directory:
            joblib.dump(pipeline, directory / "pipeline.joblib", compress=3)
            save_run(
                directory, config, validation, predicted, model_entry="pipeline.joblib",
                hardware={"device": "cpu", "cpu": platform.processor(), "thread_limit": 4},
                train_seconds=train_time, training={
                    "train_rows": len(train),
                    "warnings": [str(item.message) for item in caught],
                },
            )
        print(f"Finished {config['run_id']} ({train_time:.1f} s)", flush=True)


def classification_metrics(truth, predicted) -> tuple[dict, list[dict], list[dict]]:
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, predicted, labels=list(LABELS), zero_division=0,
    )
    summary = {
        "macro_f1": f1.mean(), "macro_recall": recall.mean(),
        "weighted_f1": (f1 * support).sum() / support.sum(),
        "accuracy": accuracy_score(truth, predicted), "macro_precision": precision.mean(),
        "weighted_precision": (precision * support).sum() / support.sum(),
        "weighted_recall": (recall * support).sum() / support.sum(),
    }
    by_class = [
        {"label": name, "precision": precision[label], "recall": recall[label],
         "f1": f1[label], "support": support[label]}
        for label, name in LABELS.items()
    ]
    matrix = confusion_matrix(truth, predicted, labels=list(LABELS))
    counts = [
        {"true_label": true_name, "predicted_label": predicted_name,
         "count": matrix[true_label, predicted_label]}
        for true_label, true_name in LABELS.items()
        for predicted_label, predicted_name in LABELS.items()
    ]
    return summary, by_class, counts


def publish_summary(root: Path, manifest: dict, validation: pd.DataFrame) -> pd.DataFrame:
    output = root / RESULTS_DIR
    (output / "figures").mkdir(parents=True, exist_ok=True)
    rows, per_class_rows, confusion_rows = [], [], []
    for key, name in STAGE3_MODELS.items():
        run_id = model_run_id(key, manifest)
        artifact = root / "artifacts" / run_id
        if not (artifact / "run.json").is_file():
            continue
        record = json.loads((artifact / "run.json").read_text(encoding="utf-8"))
        config = record["config"]
        if (config["train_sha256"] != manifest["files"]["train"]["sha256"]
                or config["validation_sha256"] != manifest["files"]["validation"]["sha256"]):
            raise ValueError(f"Baseline uses a different Stage 2 snapshot: {artifact}")
        predictions = pd.read_csv(artifact / "validation_predictions.csv")
        if (predictions["true_label"].tolist() != validation["label"].tolist()
                or predictions["validation_row_index"].tolist() != validation.index.tolist()):
            raise ValueError(f"Baseline was evaluated on different validation rows: {artifact}")
        truth, predicted = predictions["true_label"], predictions["predicted_label"]
        metrics, by_class, matrix = classification_metrics(truth, predicted)
        rows.append({
            "model": name, "family": config["family"], "run_id": run_id,
            "train_rows": record["training"]["train_rows"], "validation_rows": len(truth),
            **metrics,
            "train_seconds": record["train_seconds"], "model_size_mib": record["model_bytes"] / 1024**2,
            "artifact": artifact.relative_to(root).as_posix(),
        })
        per_class_rows.extend({"run_id": run_id, **row} for row in by_class)
        confusion_rows.extend({"run_id": run_id, **row} for row in matrix)

    scores = pd.DataFrame(rows)
    if scores.empty:
        raise ValueError("No completed Stage 3 baselines to report")
    class_scores = pd.DataFrame(per_class_rows)
    confusion = pd.DataFrame(confusion_rows)
    for name, frame in (
        ("validation_metrics", scores), ("validation_by_class", class_scores),
        ("validation_confusion", confusion),
    ):
        frame.to_csv(output / f"{name}.csv", index=False, float_format="%.8f", encoding="utf-8-sig")

    plot_scores = pd.read_csv(output / "validation_metrics.csv")
    with rc_context({
        "font.family": "DejaVu Sans", "font.size": 10, "text.color": "#182230",
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "axes.edgecolor": "#9CAABA", "grid.color": "#DCE3EB", "figure.facecolor": "white",
    }):
        chart_height = max(3.9, 1.4 + 0.5 * len(plot_scores))
        fig = Figure(figsize=(8.5, chart_height), layout="constrained")
        FigureCanvasAgg(fig)
        ax = fig.subplots()
        palette = {"classical_ml": "#0F4D92", "transformer": "#28765C"}
        colors = plot_scores["family"].map(palette)
        bars = ax.barh(plot_scores["model"], plot_scores["macro_f1"], color=colors, height=0.55)
        ax.bar_label(bars, fmt="%.3f", padding=5)
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_xlabel("Macro F1 trên validation")
        ax.set_title("Kết quả huấn luyện ban đầu", fontsize=14, fontweight="bold")
        ax.grid(axis="x", alpha=0.8)
        ax.tick_params(axis="y", length=0, pad=8)
        if plot_scores["family"].nunique() > 1:
            fig.legend(handles=[
                Patch(color=palette["classical_ml"], label="ML truyền thống"),
                Patch(color=palette["transformer"], label="Transformer"),
            ], loc="outside lower center", ncols=2, frameon=False)
        fig.savefig(output / "figures/macro_f1_validation.png", dpi=220)

        ordered = plot_scores.sort_values("macro_f1", ascending=False)
        values = ordered[list(SUMMARY_METRICS)].to_numpy()
        fig = Figure(figsize=(10.6, chart_height), layout="constrained")
        FigureCanvasAgg(fig)
        ax = fig.subplots()
        heatmap = ax.imshow(values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(len(SUMMARY_METRICS)),
                      [label.replace(" ", "\n", 1) for label in SUMMARY_METRICS.values()])
        ax.set_yticks(range(len(ordered)), ordered["model"])
        ax.set_title("Các chỉ số phân loại trên validation", fontsize=14, fontweight="bold")
        ax.tick_params(length=0, pad=6)
        ax.spines[["bottom", "left"]].set_visible(False)
        for row_index, row_values in enumerate(values):
            for column_index, value in enumerate(row_values):
                ax.text(column_index, row_index, f"{value:.3f}", ha="center", va="center",
                        color="white" if value >= 0.65 else "#182230")
        fig.colorbar(heatmap, ax=ax, ticks=[0, 0.25, 0.5, 0.75, 1], fraction=0.035, pad=0.02)
        fig.savefig(output / "figures/validation_metrics.png", dpi=220)

    write_findings(root, output, scores, class_scores, confusion)

    entries = [
        ("Điểm validation của các baseline", "validation_metrics.csv", ""),
        ("Precision, Recall và F1 theo nhãn", "validation_by_class.csv", ""),
        ("Ma trận nhầm lẫn trên validation", "validation_confusion.csv", ""),
        ("Biểu đồ Macro F1", "figures/macro_f1_validation.png", "validation_metrics.csv"),
        ("Biểu đồ tổng hợp các chỉ số validation", "figures/validation_metrics.png", "validation_metrics.csv"),
        ("Kết quả và nhận xét Stage 3", "findings.md", ""),
    ]
    if (output / "hardware_probe.csv").is_file():
        entries.append(("Đo thử tốc độ và VRAM của Transformer", "hardware_probe.csv", ""))
    update_report_index(
        root, stage=3, question="2,3", result_dir=RESULTS_DIR, notebook=NOTEBOOK,
        revision=manifest["dataset_revision"], entries=entries,
    )
    return scores


def write_findings(
    root: Path, output: Path, scores: pd.DataFrame, class_scores: pd.DataFrame,
    confusion: pd.DataFrame,
) -> None:
    ranked = scores.sort_values("macro_f1", ascending=False)
    best = ranked.iloc[0]
    negative = class_scores.loc[
        class_scores["run_id"].eq(best["run_id"]) & class_scores["label"].eq("negative")
    ].iloc[0]
    lines = [
        "# Stage 3 · Kết quả huấn luyện ban đầu", "",
        f"Đã hoàn thành **{len(scores)}/{len(STAGE3_MODELS)} mô hình**. "
        f"Mỗi mô hình được chấm trên cùng {best['validation_rows']:,} mẫu validation. "
        "Stage 4 dành tập test cho các cấu hình đã chốt.", "",
        "## Chỉ số phân loại tổng hợp", "",
        "| Mô hình | " + " | ".join(SUMMARY_METRICS.values()) + " |",
        "|---|" + "---:|" * len(SUMMARY_METRICS),
    ]
    for row in ranked.itertuples():
        values = " | ".join(f"{getattr(row, metric):.4f}" for metric in SUMMARY_METRICS)
        lines.append(f"| {row.model} | {values} |")
    lines.extend([
        "",
        "Macro lấy trung bình đều qua ba nhãn. Weighted lấy trung bình theo số mẫu thực tế của "
        "từng nhãn. Với bài toán mỗi tweet có một nhãn, Weighted Recall bằng Accuracy.", "",
        "![Các chỉ số phân loại trên validation](figures/validation_metrics.png)", "",
        f"**{best['model']}** có Macro F1 cao nhất trong các baseline đã chạy "
        f"({best['macro_f1']:.4f}). Recall của nhãn negative ở mô hình này là "
        f"{negative['recall']:.4f}.",
        "",
    ])
    reference = scores.loc[scores["model"].eq(MODELS["twitter_roberta"])]
    candidate = scores.loc[scores["model"].eq(STAGE3_MODELS["twitter_roberta_2022"])]
    if not reference.empty and not candidate.empty:
        old, new = reference.iloc[0], candidate.iloc[0]
        neutral = class_scores.loc[class_scores["label"].eq("neutral")].set_index("run_id")["recall"]
        lines.extend([
            "## Thí nghiệm bổ sung với Twitter-RoBERTa 2022-154M", "",
            "Thí nghiệm này được bổ sung vào Stage 3 sau khi hoàn thành Stage 4 ban đầu. Hai lượt dùng "
            "cùng cấu hình huấn luyện baseline và cùng dữ liệu. Mỗi mô hình dùng tokenizer của checkpoint gốc.",
            "",
            "| Chỉ số validation | Twitter-RoBERTa Base | Twitter-RoBERTa 2022-154M | Chênh lệch (điểm %) |",
            "|---|---:|---:|---:|",
        ])
        for metric in ("accuracy", "macro_f1", "macro_recall"):
            lines.append(f"| {SUMMARY_METRICS[metric]} | {old[metric]:.4f} | {new[metric]:.4f} | "
                         f"{100 * (new[metric] - old[metric]):+.2f} |")
        old_neutral, new_neutral = neutral.loc[old["run_id"]], neutral.loc[new["run_id"]]
        lines.extend([
            f"| Recall của neutral | {old_neutral:.4f} | {new_neutral:.4f} | "
            f"{100 * (new_neutral - old_neutral):+.2f} |", "",
            "Bảng trên dùng validation. [Khóa Stage 4](../04_model_selection/selection_lock.json) "
            "ghi năm cấu hình và mô hình ứng dụng của vòng đánh giá ban đầu.", "",
        ])
    lines.extend([
        "## Precision, Recall và F1 theo nhãn", "",
        "| Mô hình | Nhãn | Precision | Recall | F1 | Số mẫu |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for run in ranked.itertuples():
        for row in class_scores.loc[class_scores["run_id"].eq(run.run_id)].itertuples():
            lines.append(
                f"| {run.model} | {row.label} | {row.precision:.4f} | {row.recall:.4f} | "
                f"{row.f1:.4f} | {row.support:,} |"
            )
    lines.extend([
        "", "## Ma trận nhầm lẫn", "",
        "Mỗi ô là số tweet. Hàng là nhãn thực tế và cột là nhãn dự đoán.",
    ])
    labels = list(LABELS.values())
    for run in ranked.itertuples():
        matrix = confusion.loc[confusion["run_id"].eq(run.run_id)].pivot(
            index="true_label", columns="predicted_label", values="count",
        ).reindex(index=labels, columns=labels)
        lines.extend([
            "", f"### {run.model}", "",
            "| Nhãn thực tế | Negative | Neutral | Positive |", "|---|---:|---:|---:|",
        ])
        for label, values in matrix.iterrows():
            lines.append(f"| {label} | " + " | ".join(f"{value:,}" for value in values) + " |")
    lines.extend([
        "", "## Thời gian huấn luyện và kích thước mô hình", "",
        "| Mô hình | Thời gian huấn luyện ghi nhận (giây) | Kích thước (MiB) |",
        "|---|---:|---:|",
    ])
    for row in ranked.itertuples():
        lines.append(f"| {row.model} | {row.train_seconds:.2f} | {row.model_size_mib:.2f} |")
    lines.extend([
        "", "TF-IDF được fit trong pipeline trên train. Stage 4 lưu độ trễ của các cấu hình "
        "trong vòng đánh giá ban đầu.", "",
    ])
    if (output / "hardware_probe.csv").is_file():
        lines.extend([
            "Bảng đo thử ghi tốc độ và VRAM theo batch trước khi chạy Transformer "
            "trên toàn bộ train.", "",
        ])
    for row in scores[scores["family"].eq("transformer")].itertuples():
        record = json.loads((root / row.artifact / "run.json").read_text(encoding="utf-8"))
        params, train = record["config"]["parameters"], record["training"]
        lines.append(
            f"- **{row.model}** dùng {train['epochs_completed']} epoch, "
            f"batch hiệu dụng {params['batch_size'] * params['grad_accumulation']}, "
            f"checkpoint ở epoch {train['best_epoch']} và train trên {row.train_rows:,} mẫu "
            f"bằng {record['hardware']['gpu']}."
        )
    (output / "findings.md").write_text("\n".join([*lines, ""]), encoding="utf-8")


if __name__ == "__main__":
    train, validation, manifest = load_train_validation(ROOT)
    run_classical_baselines(ROOT, train, validation, manifest)
    publish_summary(ROOT, manifest, validation)
