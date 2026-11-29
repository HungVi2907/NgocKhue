"""Submit the frozen external tweets through the actual Streamlit form."""

from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
import pandas as pd
from streamlit.testing.v1 import AppTest

from stage1_eda import LABELS, update_report_index
from stage4_model_selection import EXTENDED_RESULTS_DIR, LOCK_NAME, save_csv, sha256


RESULTS = Path("results/05_practical_demo")
APP = Path("app/app.py")
SCRIPT = "notebooks/stage5_practical_demo.py"


def load_samples(root: Path) -> tuple[list[dict], dict]:
    manifest = json.loads((root / RESULTS / "input_manifest.json").read_text(encoding="utf-8"))
    path = root / manifest["samples_path"]
    if sha256(path) != manifest["samples_sha256"]:
        raise ValueError("The demo samples differ from the frozen input manifest")
    samples = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    counts = Counter(row["reference_label"] for row in samples)
    if (len({sample["sample_id"] for sample in samples}) != manifest["size"]
            or len(samples) != manifest["size"]
            or counts != manifest["reference_labels"]):
        raise ValueError("Demo sample IDs or labels differ from the input manifest")
    return samples, manifest


def submit(app: AppTest, text: str):
    app.text_area(key="tweet").set_value(text)
    app.button[0].click().run()
    if app.exception or app.error or app.warning:
        details = [element.value for element in (*app.exception, *app.error, *app.warning)]
        raise RuntimeError(f"The Streamlit form could not classify a sample: {details}")
    return app.session_state["last_prediction"]


def summarize(predictions: pd.DataFrame) -> pd.DataFrame:
    groups = predictions.groupby("reference_label")["correct"].agg(["size", "sum"])
    groups = groups.reindex(LABELS.values())
    groups.columns = ["samples", "correct"]
    groups.loc["overall"] = groups.sum()
    groups["incorrect"] = groups["samples"] - groups["correct"]
    groups["accuracy"] = groups["correct"] / groups["samples"]
    return groups.rename_axis("reference_label").reset_index()


def plot_correctness(summary_csv: Path, path: Path) -> None:
    summary = pd.read_csv(summary_csv).set_index("reference_label").drop(index="overall")
    positions = list(range(len(summary)))
    figure = Figure(figsize=(7.6, 3.8), layout="constrained", facecolor="white")
    axis = figure.subplots()
    title = "Dự đoán đúng và sai theo nhãn tham chiếu"
    axis.set_title(title, loc="left", fontsize=13, fontweight="bold", pad=28)
    correct = axis.barh(positions, summary["correct"], color="#285f91", height=0.62, label="Đúng")
    incorrect = axis.barh(
        positions, summary["incorrect"], left=summary["correct"], height=0.62,
        label="Sai", color="#e4eaf1", edgecolor="#899db2", hatch="///", linewidth=0.7,
    )
    for bars, color in ((correct, "white"), (incorrect, "#182e45")):
        labels = [str(int(bar.get_width())) if bar.get_width() else "" for bar in bars]
        axis.bar_label(bars, labels=labels, label_type="center", color=color, fontsize=10)
    axis.set_yticks(positions, [name.capitalize() for name in summary.index])
    axis.invert_yaxis()
    axis.set_xlabel("Số tweet", color="#33495f")
    axis.set_xlim(0, summary["samples"].max())
    axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    axis.set_axisbelow(True)
    axis.grid(axis="x", linewidth=0.6, color="#e4eaf1")
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color("#899db2")
    axis.tick_params(axis="both", length=0)
    axis.legend(loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=0, ncol=2, frameon=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=240)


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
            "sample_id": sample["sample_id"], "source_id": sample["source_id"],
            "reference_label": sample["reference_label"], "predicted_label": prediction.label,
            "correct": prediction.label == sample["reference_label"],
            "inference_ms": prediction.inference_ms,
            **{f"score_{key}": value for key, value in prediction.scores.items()},
            "run_id": run_id,
        })

    predictions = pd.DataFrame(rows)
    summary = summarize(predictions)
    output = root / RESULTS
    save_csv(predictions, output / "predictions.csv")
    save_csv(summary, output / "summary.csv")
    plot_correctness(output / "summary.csv", output / "figures/practical_correctness.png")
    run = {
        "executed_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run_id": run_id, "selection_lock_sha256": sha256(lock_path),
        "samples_sha256": manifest["samples_sha256"], "source_revision": manifest["source_revision"],
        "runner": "streamlit.testing.v1.AppTest via the Analyze sentiment form",
        "streamlit": version("streamlit"), "torch": version("torch"),
        "device": "CPU", "threads": lock["cpu_latency_protocol"]["threads"],
        "warmup_requests": 1, "model_load_ms": app.session_state["model_load_ms"],
        "inference_p50_ms": float(predictions["inference_ms"].quantile(0.5)),
        "inference_p95_ms": float(predictions["inference_ms"].quantile(0.95)),
    }
    (output / "run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    update_report_index(
        root, stage=5, question=3, result_dir=RESULTS, notebook=SCRIPT,
        revision=manifest["source_revision"], run_id=run_id,
        entries=[
            ("Dự đoán trên từng tweet ngoài TweetEval", "predictions.csv", ""),
            ("Số dự đoán đúng và sai theo nhãn", "summary.csv", "predictions.csv"),
            ("Biểu đồ dự đoán đúng và sai theo nhãn", "figures/practical_correctness.png", "summary.csv"),
            ("Cấu hình chạy thử và độ trễ suy luận trên CPU", "run.json", "predictions.csv"),
        ],
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    run_demo(Path(__file__).resolve().parents[1])
