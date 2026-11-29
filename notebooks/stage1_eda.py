"""Build the reproducible TweetEval Sentiment inputs and figures for Câu 1."""

from __future__ import annotations

import csv
import hashlib
import json
import platform
import tempfile
from datetime import datetime, timezone
from importlib.metadata import version
from itertools import combinations
from pathlib import Path
from uuid import uuid4

import matplotlib.pyplot as plt
import pandas as pd
import regex
from datasets import load_dataset
from matplotlib.ticker import PercentFormatter


DATASET = "cardiffnlp/tweet_eval"
CONFIG = "sentiment"
REVISION = "b3a375baf0f409c77e6bc7aa35102b7b3534f8be"
EXPECTED_ROWS = {"train": 45_615, "validation": 2_000, "test": 12_284}
LABELS = {0: "negative", 1: "neutral", 2: "positive"}
RAW_DIR = Path("data/raw/tweeteval_sentiment")
RESULTS_DIR = Path("results/01_eda")
NOTEBOOK = "notebooks/01_data_exploration.ipynb"

TEXT_PATTERNS = {
    "url_or_http_placeholder": regex.compile(
        r"(?<!\w)(?:https?://\S+|www\.\S+|https?\b)", regex.IGNORECASE
    ),
    "mention": regex.compile(r"(?<![\w@])@\w+"),
    "hashtag": regex.compile(r"(?<![\w#])#\w+"),
    "emoji_indicator": regex.compile(
        r"[\p{Extended_Pictographic}\p{Regional_Indicator}\u20E3]"
    ),
    "punctuation": regex.compile(r"\p{P}"),
    "common_abbreviation": regex.compile(
        r"\b(?:asap|btw|fyi|idk|ikr|imho|imo|lmao|lol|omg|tbh)\b", regex.IGNORECASE
    ),
}


def load_raw_snapshot(root: Path) -> tuple[dict[str, pd.DataFrame], dict]:
    """Download once, then verify and reopen the local Parquet snapshot."""
    raw = root / RAW_DIR
    if not raw.exists():
        dataset = load_dataset(DATASET, CONFIG, revision=REVISION)
        if set(dataset) != set(EXPECTED_ROWS):
            raise ValueError(f"Unexpected dataset splits: {list(dataset)}")

        raw.parent.mkdir(parents=True, exist_ok=True)
        snapshot = raw.with_name(f".{raw.name}-{uuid4().hex}")
        snapshot.mkdir()
        try:
            manifest = {
                "dataset": DATASET,
                "config": CONFIG,
                "revision": REVISION,
                "source": f"https://huggingface.co/datasets/{DATASET}/tree/{REVISION}/{CONFIG}",
                "retrieved_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "labels": LABELS,
                "python": platform.python_version(),
                "packages": {
                    name: version(name)
                    for name in ("datasets", "matplotlib", "pandas", "pyarrow", "regex")
                },
                "files": {},
            }
            for split, expected_rows in EXPECTED_ROWS.items():
                shard = dataset[split]
                if set(shard.column_names) != {"text", "label"}:
                    raise ValueError(f"Unexpected columns in {split}: {shard.column_names}")
                if list(shard.features["label"].names) != list(LABELS.values()):
                    raise ValueError(f"Unexpected class mapping in {split}")
                if len(shard) != expected_rows:
                    raise ValueError(f"{split}: expected {expected_rows}, received {len(shard)}")

                path = snapshot / f"{split}.parquet"
                shard.to_parquet(path)
                manifest["files"][split] = {
                    "path": (RAW_DIR / path.name).as_posix(),
                    "rows": len(shard),
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }

            (snapshot / "manifest.json").write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            snapshot.rename(raw)
        finally:
            if snapshot.exists():
                for path in snapshot.iterdir():
                    path.unlink()
                snapshot.rmdir()

    manifest = json.loads((raw / "manifest.json").read_text(encoding="utf-8"))
    if (
        manifest["dataset"] != DATASET
        or manifest["config"] != CONFIG
        or manifest["revision"] != REVISION
        or manifest["labels"] != {str(key): name for key, name in LABELS.items()}
    ):
        raise ValueError(f"Local snapshot has unexpected provenance: {raw}")

    frames = {}
    for split, expected_rows in EXPECTED_ROWS.items():
        path = raw / f"{split}.parquet"
        file_info = manifest["files"][split]
        if hashlib.sha256(path.read_bytes()).hexdigest() != file_info["sha256"]:
            raise ValueError(f"Local snapshot checksum failed: {path}")
        frame = pd.read_parquet(path)
        if len(frame) != expected_rows or len(frame) != file_info["rows"]:
            raise ValueError(f"Unexpected row count in {path}")
        if set(frame.columns) != {"text", "label"} or not pd.api.types.is_string_dtype(frame["text"]):
            raise ValueError(f"Unexpected schema in {path}")
        frames[split] = frame

    return frames, manifest


def normalized_text_keys(text: pd.Series) -> pd.Series:
    return text.str.strip().str.replace(r"\s+", " ", regex=True).str.casefold()


def describe_splits(frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Compute descriptive tables while leaving the raw rows intact."""
    tables = {
        name: []
        for name in (
            "label_distribution",
            "data_quality",
            "cross_split_overlap",
            "length_summary",
            "length_histogram",
            "text_patterns",
        )
    }
    normalized = {}
    lengths = {}

    for split, frame in frames.items():
        text = frame["text"]
        label = frame["label"]
        stripped = text.str.strip()
        blank = stripped.eq("").fillna(False)
        nonblank = text[text.notna() & ~blank]
        keys = normalized_text_keys(nonblank)
        normalized[split] = keys
        key_counts = keys.value_counts()
        conflicting = frame.loc[keys.index, "label"].groupby(keys).nunique().gt(1).sum()

        tables["data_quality"].append({
            "split": split,
            "samples": len(frame),
            "missing_text": int(text.isna().sum()),
            "blank_text": int(blank.sum()),
            "missing_label": int(label.isna().sum()),
            "invalid_label": int((label.notna() & ~label.isin(LABELS)).sum()),
            "exact_duplicate_rows_after_first": int(nonblank.duplicated().sum()),
            "normalized_duplicate_rows_after_first": int(keys.duplicated().sum()),
            "normalized_duplicate_groups": int(key_counts.gt(1).sum()),
            "normalized_groups_with_conflicting_labels": int(conflicting),
        })

        label_counts = label.value_counts()
        for label_id, name in LABELS.items():
            count = int(label_counts.get(label_id, 0))
            tables["label_distribution"].append({
                "split": split, "label_id": label_id, "label": name, "count": count,
                "percent_of_split": 100 * count / len(frame),
            })

        for name, pattern in TEXT_PATTERNS.items():
            count = sum(pattern.search(tweet) is not None for tweet in nonblank)
            tables["text_patterns"].append({
                "split": split, "pattern": name, "count": count,
                "nonblank_samples": len(nonblank),
                "percent_of_nonblank": 100 * count / len(nonblank),
            })

        for unit, values in (
            ("characters", nonblank.str.len()),
            ("whitespace_words", nonblank.str.split().str.len()),
        ):
            lengths[split, unit] = values
            tables["length_summary"].append({
                "split": split, "unit": unit, "samples": len(values),
                "min": int(values.min()), "max": int(values.max()),
                "mean": float(values.mean()), "median": float(values.median()),
                "p95": float(values.quantile(0.95)),
            })

    for left, right in combinations(frames, 2):
        shared = set(normalized[left]) & set(normalized[right])
        tables["cross_split_overlap"].append({
            "left_split": left, "right_split": right, "shared_normalized_texts": len(shared),
            "matching_left_rows": int(normalized[left].isin(shared).sum()),
            "matching_right_rows": int(normalized[right].isin(shared).sum()),
        })

    for unit, width in (("characters", 10), ("whitespace_words", 2)):
        upper = max(int(lengths[split, unit].max()) for split in frames)
        edges = list(range(0, upper + width + 1, width))
        for split in frames:
            values = lengths[split, unit]
            counts = pd.cut(values, edges, right=False).value_counts(sort=False)
            for interval, count in counts.items():
                tables["length_histogram"].append({
                    "split": split, "unit": unit, "bin_start": int(interval.left),
                    "bin_end_exclusive": int(interval.right), "count": int(count),
                    "percent_of_nonblank": 100 * count / len(values),
                })

    return {name: pd.DataFrame(rows) for name, rows in tables.items()}


def save_figures(output: Path, labels: pd.DataFrame, histogram: pd.DataFrame) -> None:
    """Render each PNG directly from its saved source table."""
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    text_color = "#182230"

    with plt.rc_context({
        "font.family": "DejaVu Sans", "font.size": 10, "text.color": text_color,
        "axes.labelcolor": text_color, "axes.spines.top": False, "axes.spines.right": False,
        "axes.axisbelow": True, "grid.color": "#DCE3EB", "axes.edgecolor": "#9CAABA",
        "figure.facecolor": "white", "axes.facecolor": "white",
    }):
        fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.9), sharey=True, layout="constrained")
        for ax, (split, group) in zip(axes, labels.groupby("split", sort=False), strict=True):
            values = group["percent_of_split"]
            bars = ax.bar(group["label"], values, color=["#B64342", "#64778A", "#28765C"], width=0.64)
            ax.bar_label(bars, labels=[f"{value:.1f}%" for value in values], padding=4, fontsize=9)
            ax.set_title(f"{split.capitalize()}  (n = {group['count'].sum():,})", fontsize=10)
            ax.grid(axis="y", alpha=0.75)
            ax.tick_params(axis="x", length=0)
        axes[0].set_ylim(0, max(60, labels["percent_of_split"].max() + 7))
        axes[0].set_ylabel("Tỷ lệ mẫu trong split")
        axes[0].yaxis.set_major_formatter(PercentFormatter())
        fig.suptitle("Phân bố nhãn cảm xúc theo split", fontsize=15, fontweight="bold")
        fig.savefig(figures / "label_distribution.png", dpi=220)
        plt.close(fig)

        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), layout="constrained")
        split_colors = {"train": "#0F4D92", "validation": "#28765C", "test": "#B64342"}
        units = {"characters": "Số ký tự Unicode", "whitespace_words": "Số từ tách theo khoảng trắng"}
        for ax, (unit, unit_label) in zip(axes, units.items(), strict=True):
            for split, group in histogram[histogram["unit"].eq(unit)].groupby("split", sort=False):
                edges = [*group["bin_start"], group["bin_end_exclusive"].iloc[-1]]
                ax.stairs(group["percent_of_nonblank"], edges, label=split.capitalize(),
                          color=split_colors[split], linewidth=1.8)
            ax.set_xlabel(unit_label)
            ax.set_ylim(bottom=0)
            ax.yaxis.set_major_formatter(PercentFormatter())
            ax.grid(axis="y", alpha=0.75)
        axes[0].set_ylabel("Tỷ lệ tweet có văn bản trong split")
        axes[1].legend(frameon=False, loc="upper right")
        fig.suptitle("Phân bố độ dài tweet theo split", fontsize=15, fontweight="bold")
        fig.savefig(figures / "tweet_length_distribution.png", dpi=220)
        plt.close(fig)


def write_findings(output: Path, tables: dict[str, pd.DataFrame], manifest: dict) -> None:
    """Summarize the measured results for the report and Stage 2."""
    quality = tables["data_quality"]
    labels = tables["label_distribution"]
    lengths = tables["length_summary"]
    lines = [
        "# Stage 1 · Khám phá TweetEval – Sentiment", "",
        f"Dữ liệu gồm **{quality['samples'].sum():,} mẫu** từ [Cardiff NLP]({manifest['source']}).",
        f"Revision được dùng là {manifest['revision']}.", "",
        "## Phân bố nhãn", "",
        "| Split | Tổng mẫu | Negative | Neutral | Positive |",
        "|---|---:|---:|---:|---:|",
    ]
    for split, group in labels.groupby("split", sort=False):
        cells = [f"{row.count:,} ({row.percent_of_split:.2f}%)" for row in group.itertuples()]
        lines.append(f"| {split} | {EXPECTED_ROWS[split]:,} | " + " | ".join(cells) + " |")

    train = labels[labels["split"].eq("train")]
    test = labels[labels["split"].eq("test")]
    smallest = train.nsmallest(1, "count").iloc[0]
    largest = train.nlargest(1, "count").iloc[0]
    test_share = test.loc[test["label"].eq(smallest["label"]), "percent_of_split"].iloc[0]
    lines.extend([
        "",
        f"Trong train, **{smallest['label']}** ít mẫu nhất ({smallest['percent_of_split']:.2f}%). "
        f"Lớp **{largest['label']}** chiếm {largest['percent_of_split']:.2f}%. "
        f"Tỷ lệ **{smallest['label']}** trong test là {test_share:.2f}%. "
        "Theo dõi Recall và F1 theo lớp trong Stage 3 để quyết định có thử cân bằng lớp hay không.",
        "", "## Độ dài và chất lượng dữ liệu", "",
    ])
    for row in quality.itertuples():
        chars = lengths[lengths["split"].eq(row.split) & lengths["unit"].eq("characters")].iloc[0]
        lines.append(
            f"- **{row.split}** có độ dài trung vị {chars['median']:g} ký tự, "
            f"phân vị 95 là {chars['p95']:g}. Có {row.missing_text} mẫu thiếu văn bản, "
            f"{row.blank_text} mẫu trắng, {row.missing_label} mẫu thiếu nhãn, "
            f"{row.invalid_label} mẫu có nhãn ngoài miền và "
            f"{row.normalized_duplicate_rows_after_first} dòng trùng nội dung sau chuẩn hóa."
        )

    lines.extend([
        "", "## Mẫu trùng giữa các split", "",
        "| Hai split | Văn bản trùng phân biệt | Số dòng trùng ở split trái | Số dòng trùng ở split phải |",
        "|---|---:|---:|---:|",
    ])
    for row in tables["cross_split_overlap"].itertuples():
        lines.append(
            f"| {row.left_split} và {row.right_split} | {row.shared_normalized_texts} | "
            f"{row.matching_left_rows} | {row.matching_right_rows} |"
        )

    lines.extend([
        "",
        "Khóa so khớp bỏ khoảng trắng ở hai đầu, gộp khoảng trắng và chuẩn hóa chữ hoa/thường. "
        "Dòng trùng trong một split được đếm từ lần xuất hiện thứ hai trên văn bản có nội dung. "
        "Bảng chất lượng cũng ghi số nhóm văn bản trùng có nhiều nhãn để Stage 2 xử lý.",
        "",
        "Độ dài tính trên văn bản có nội dung. Số từ dùng cách tách theo khoảng trắng. "
        "Các cờ URL, mention, hashtag, emoji, dấu câu và từ viết tắt là thống kê theo mẫu nhận diện trong notebook.",
        "",
    ])
    (output / "findings.md").write_text("\n".join(lines), encoding="utf-8")


def write_outputs(root: Path, tables: dict[str, pd.DataFrame], manifest: dict) -> None:
    output = root / RESULTS_DIR
    output.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False, float_format="%.8f", encoding="utf-8-sig")

    save_figures(output, pd.read_csv(output / "label_distribution.csv"),
                 pd.read_csv(output / "length_histogram.csv"))
    write_findings(output, tables, manifest)

    entries = [
        ("Phân bố nhãn", "label_distribution.csv", ""),
        ("Chất lượng dữ liệu", "data_quality.csv", ""),
        ("Trùng lặp giữa các split", "cross_split_overlap.csv", ""),
        ("Thống kê độ dài tweet", "length_summary.csv", ""),
        ("Chỉ dấu trong văn bản", "text_patterns.csv", ""),
        ("Biểu đồ phân bố nhãn", "figures/label_distribution.png", "label_distribution.csv"),
        ("Biểu đồ độ dài tweet", "figures/tweet_length_distribution.png", "length_histogram.csv"),
        ("Nhận xét mô tả", "findings.md", ""),
    ]
    update_report_index(
        root, stage=1, question=1, result_dir=RESULTS_DIR, notebook=NOTEBOOK,
        revision=manifest["revision"], entries=entries,
    )


def update_report_index(
    root: Path, *, stage: int, question: int | str, result_dir: Path, notebook: str,
    revision: str, entries: list[tuple[str, str, str]], run_id: str = "",
) -> None:
    """Update one notebook's evidence, including when a stage has multiple rounds."""
    index = root / "results/report_inputs.csv"
    fields = [
        "stage", "question", "title", "artifact_path", "source_csv",
        "notebook_path", "dataset_revision", "run_id",
    ]
    rows = []
    if index.exists():
        with index.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames != fields:
                raise ValueError(f"Unexpected columns in {index}")
            rows = [row for row in reader if (row["stage"], row["notebook_path"]) != (str(stage), notebook)]
    for title, artifact, source in entries:
        rows.append({
            "stage": str(stage), "question": str(question), "title": title,
            "artifact_path": (result_dir / artifact).as_posix(),
            "source_csv": (result_dir / source).as_posix() if source else "",
            "notebook_path": notebook, "dataset_revision": revision, "run_id": run_id,
        })

    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8-sig", newline="", dir=index.parent, delete=False
    ) as handle:
        pending_index = Path(handle.name)
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda row: (int(row["stage"]), row["notebook_path"])))
    try:
        pending_index.replace(index)
    finally:
        pending_index.unlink(missing_ok=True)
