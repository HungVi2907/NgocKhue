"""Prepare the Stage 2 splits and the report evidence for Câu 2."""

from __future__ import annotations

import hashlib
import json
from itertools import combinations
from pathlib import Path
from shutil import copyfile
from uuid import uuid4

import matplotlib.pyplot as plt
import pandas as pd
import regex
from matplotlib.ticker import MaxNLocator

from stage1_eda import LABELS, RAW_DIR, normalized_text_keys, update_report_index


PREPROCESS_VERSION = "v1"
PROCESSED_DIR = Path("data/processed/tweeteval_sentiment") / PREPROCESS_VERSION
RESULTS_DIR = Path("results/02_preprocessing")
NOTEBOOK = "notebooks/02_data_preprocessing.ipynb"

URL = regex.compile(
    r"(?i)(?<![\w@])(?:https?://|www\.)[^\s<>\p{Extended_Pictographic}\p{Regional_Indicator}\u20e3]+"
)
MENTION = regex.compile(r"(?<![\w@])@[A-Za-z0-9_]+")
URL_TRAILING_PUNCTUATION = ".,!?;:)]}'\"…"


def normalize_text(text: str) -> str:
    """Normalize a tweet consistently for training, evaluation and later inference."""
    def replace_url(match: regex.Match) -> str:
        token = match.group()
        trailing = token[len(token.rstrip(URL_TRAILING_PUNCTUATION)):]
        return "http" + trailing

    text = " ".join(text.split())
    return MENTION.sub("@user", URL.sub(replace_url, text))


def prepare_splits(
    raw: dict[str, pd.DataFrame],
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    keys = {split: normalized_text_keys(frame["text"]) for split, frame in raw.items()}
    reasons = {
        split: pd.Series(pd.NA, index=frame.index, dtype="string")
        for split, frame in raw.items()
    }
    train = raw["train"]
    train_reasons = reasons["train"]
    for reason, mask in (
        ("missing_text", train["text"].isna()),
        ("blank_text", keys["train"].eq("").fillna(False)),
        ("missing_label", train["label"].isna()),
        ("invalid_label", ~train["label"].isin(LABELS)),
        ("overlap_with_validation_or_test", keys["train"].isin(
            set(keys["validation"].dropna()) | set(keys["test"].dropna())
        )),
    ):
        train_reasons.loc[train_reasons.isna() & mask] = reason

    candidates = train_reasons.index[train_reasons.isna()]
    candidate_keys = keys["train"].loc[candidates]
    label_counts = train.loc[candidates, "label"].groupby(candidate_keys).transform("nunique")
    conflicts = label_counts.gt(1)
    train_reasons.loc[conflicts.index[conflicts]] = "conflicting_duplicate_labels"

    same_label_keys = candidate_keys.loc[~conflicts]
    later_occurrence = same_label_keys.duplicated(keep="first")
    train_reasons.loc[later_occurrence.index[later_occurrence]] = "repeated_text_same_label"

    for split in ("validation", "test"):
        frame = raw[split]
        invalid = keys[split].isna() | keys[split].eq("") | ~frame["label"].isin(LABELS)
        if invalid.any():
            raise ValueError(f"{split} contains invalid benchmark rows; inspect Stage 1 evidence")

    validation_overlap = keys["validation"].isin(keys["test"])
    reasons["validation"].loc[validation_overlap] = "overlap_with_test"

    prepared = {}
    split_rows, removals, label_rows = [], [], []
    model_keys = {}
    for split, frame in raw.items():
        dropped = reasons[split].dropna()
        for index, reason in dropped.items():
            removals.append({
                "split": split, "raw_row_index": index,
                "label": frame.at[index, "label"], "reason": reason,
            })

        retained = frame.loc[reasons[split].isna(), ["text", "label"]].copy()
        normalized = retained["text"].map(normalize_text)
        changed = int(retained["text"].ne(normalized).sum())
        if split != "test":
            retained["text"] = normalized
        prepared[split] = retained.reset_index(drop=True)
        model_keys[split] = set(normalized_text_keys(normalized))
        split_rows.append({
            "split": split, "rows_before": len(frame), "rows_after": len(retained),
            "rows_removed": len(dropped),
            "rows_with_text_changed_on_disk": 0 if split == "test" else changed,
            "rows_with_text_changed_at_evaluation": changed if split == "test" else 0,
        })

        for phase, labels in (("before", frame["label"]), ("after", retained["label"])):
            counts = labels.value_counts()
            for label, name in LABELS.items():
                count = int(counts.get(label, 0))
                label_rows.append({
                    "split": split, "phase": phase, "label_id": label, "label": name,
                    "count": count, "percent_of_split": 100 * count / len(labels),
                })

    overlap_rows = []
    for left, right in combinations(raw, 2):
        before = set(keys[left].dropna()) & set(keys[right].dropna())
        after = model_keys[left] & model_keys[right]
        overlap_rows.append({
            "left_split": left, "right_split": right,
            "shared_canonical_texts_before": len(before),
            "shared_model_texts_after": len(after),
        })
        if after:
            raise ValueError(f"{left} and {right} share {len(after)} model-ready text keys")

    tables = {
        "split_summary": pd.DataFrame(split_rows),
        "removal_log": pd.DataFrame(removals, columns=["split", "raw_row_index", "label", "reason"]),
        "label_distribution": pd.DataFrame(label_rows),
        "split_isolation": pd.DataFrame(overlap_rows),
    }
    return prepared, tables


def save_prepared_snapshot(
    root: Path, prepared: dict[str, pd.DataFrame], raw_manifest: dict,
) -> dict:
    target = root / PROCESSED_DIR
    metadata = {
        "dataset": raw_manifest["dataset"],
        "dataset_revision": raw_manifest["revision"],
        "preprocess_version": PREPROCESS_VERSION,
        "labels": raw_manifest["labels"],
        "source_sha256": {
            split: info["sha256"] for split, info in raw_manifest["files"].items()
        },
        "text_normalization": {"train": "on_disk", "validation": "on_disk", "test": "at_evaluation"},
        "normalizer": "notebooks/stage2_preprocessing.py:normalize_text",
        "resampling": "none",
    }
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        pending = target.with_name(f".{target.name}-{uuid4().hex}")
        pending.mkdir()
        try:
            files = {}
            for split, frame in prepared.items():
                path = pending / f"{split}.parquet"
                if split == "test":
                    copyfile(root / RAW_DIR / path.name, path)
                else:
                    frame.to_parquet(path, index=False)
                files[split] = {
                    "path": (PROCESSED_DIR / path.name).as_posix(),
                    "rows": len(frame),
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
            (pending / "manifest.json").write_text(
                json.dumps({**metadata, "files": files}, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            pending.rename(target)
        finally:
            if pending.exists():
                for path in pending.iterdir():
                    path.unlink()
                pending.rmdir()

    manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
    if any(manifest[key] != value for key, value in metadata.items()):
        raise ValueError(f"Existing processed snapshot has different provenance: {target}")
    for split, frame in prepared.items():
        path = target / f"{split}.parquet"
        info = manifest["files"][split]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if (digest != info["sha256"] or info["rows"] != len(frame)
                or not pd.read_parquet(path).equals(frame)):
            raise ValueError(f"Existing processed split differs from this run: {path}")
    if manifest["files"]["test"]["sha256"] != metadata["source_sha256"]["test"]:
        raise ValueError("Processed test snapshot must exactly match the official test file")
    return manifest


def save_figure(output: Path) -> None:
    summary = pd.read_csv(output / "split_summary.csv")
    figure_dir = output / "figures"
    figure_dir.mkdir(exist_ok=True)

    with plt.rc_context({
        "font.family": "DejaVu Sans", "font.size": 10, "text.color": "#182230",
        "axes.labelcolor": "#182230", "axes.spines.top": False,
        "axes.spines.right": False, "axes.axisbelow": True,
        "axes.edgecolor": "#9CAABA", "grid.color": "#DCE3EB", "figure.facecolor": "white",
    }):
        fig, ax = plt.subplots(figsize=(7.4, 3.3), layout="constrained")
        captions = [
            f"{row.split.capitalize()}  •  {row.rows_before:,} → {row.rows_after:,}".replace(",", ".")
            for row in summary.itertuples()
        ]
        bars = ax.barh(captions, summary["rows_removed"], height=0.52, color="#0F4D92")
        ax.bar_label(bars, labels=[str(count) for count in summary["rows_removed"]], padding=6)
        ax.invert_yaxis()
        ax.set_xlim(0, max(1, summary["rows_removed"].max() * 1.18))
        ax.set_xlabel("Số mẫu bị loại")
        ax.set_title("Số mẫu trước và sau khi chuẩn bị dữ liệu", fontsize=14, fontweight="bold")
        ax.tick_params(axis="y", length=0, pad=8)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(axis="x", alpha=0.8)
        fig.savefig(figure_dir / "sample_changes.png", dpi=220)
        plt.close(fig)


def write_outputs(root: Path, tables: dict[str, pd.DataFrame], manifest: dict) -> None:
    output = root / RESULTS_DIR
    output.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(output / f"{name}.csv", index=False, float_format="%.8f", encoding="utf-8-sig")

    save_figure(output)
    lines = [
        "# Stage 2 · Làm sạch và chuẩn bị dữ liệu", "",
        f"Phiên bản tiền xử lý **{manifest['preprocess_version']}** dùng revision "
        f"{manifest['dataset_revision']}.", "",
        "| Split | Trước | Sau | Số mẫu loại | Dòng đổi văn bản khi lưu |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in tables["split_summary"].itertuples():
        lines.append(
            f"| {row.split} | {row.rows_before:,} | {row.rows_after:,} | "
            f"{row.rows_removed:,} | {row.rows_with_text_changed_on_disk:,} |"
        )

    reasons = tables["removal_log"]["reason"].value_counts()
    conflicting = reasons.get("conflicting_duplicate_labels", 0)
    repeated = reasons.get("repeated_text_same_label", 0)
    train_after = tables["label_distribution"].query("split == 'train' and phase == 'after'")
    minority = train_after.nsmallest(1, "count").iloc[0]
    lines.extend([
        "",
        f"Đã loại **{repeated} dòng lặp cùng nhãn** và **{conflicting} dòng thuộc nhóm có nhãn "
        "mâu thuẫn**. Nhật ký lưu chỉ số dòng gốc bắt đầu từ 0 và lý do của từng dòng bị loại.",
        "",
        "Văn bản train và validation đã được gộp khoảng trắng, thay URL thành **http** và mention "
        "thành **@user**. Hashtag, emoji, dấu câu và từ phủ định được giữ trong văn bản. "
        "Tập test lưu bản sao khớp SHA-256 với tập chính thức. Khi đánh giá, áp dụng hàm "
        "**normalize_text** cho đầu vào test và dữ liệu demo.",
        "",
        "Bảng kiểm tra cách ly dữ liệu ghi số khóa văn bản chung giữa các split trước và sau "
        "chuẩn bị. Khóa sau chuẩn bị được tính trên văn bản sẽ đưa vào mô hình, kể cả test.",
        "",
        f"Lớp ít mẫu nhất sau xử lý là **{minority['label']}** "
        f"({minority['count']:,} mẫu, {minority['percent_of_split']:.2f}%). "
        "Giữ phân bố lớp này khi chạy baseline. Nếu Recall hoặc F1 của lớp ít mẫu thấp trên "
        "validation, thử class_weight='balanced' cho Logistic Regression và Linear SVM ở bước "
        "tinh chỉnh rồi đối chiếu lại Macro F1 và điểm theo lớp.",
        "",
    ])
    (output / "findings.md").write_text("\n".join(lines), encoding="utf-8")

    update_report_index(
        root, stage=2, question=2, result_dir=RESULTS_DIR, notebook=NOTEBOOK,
        revision=manifest["dataset_revision"], entries=[
            ("Số mẫu trước và sau xử lý", "split_summary.csv", ""),
            ("Nhật ký dòng bị loại", "removal_log.csv", ""),
            ("Phân bố nhãn trước và sau xử lý", "label_distribution.csv", ""),
            ("Kiểm tra trùng giữa các split", "split_isolation.csv", ""),
            ("Biểu đồ số mẫu thay đổi", "figures/sample_changes.png", "split_summary.csv"),
            ("Nhận xét và quy tắc cân bằng lớp", "findings.md", ""),
        ],
    )
