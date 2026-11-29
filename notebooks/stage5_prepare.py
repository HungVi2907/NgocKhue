"""Freeze a small external TweetEval-style demo sample before inference."""

import csv
import hashlib
import io
import json
import random
from collections import Counter
from pathlib import Path
from urllib.request import urlopen

import regex

from stage1_eda import LABELS, REVISION, TEXT_PATTERNS, load_raw_snapshot, update_report_index
from stage2_preprocessing import normalize_text


ROOT = Path(__file__).resolve().parents[1]
SOURCE_REPO = "datahiveai/Twitter-Conversations-Sentiment-Dataset"
SOURCE_REVISION = "c8dfc674276348437481c2513882fc1d78ef062e"
SOURCE_SHA256 = "c1a66f14e4bce8188122ff8ad2670e39ec1ed3977c9a3ca3d0286df22ea60bfd"
SOURCE_URL = f"https://huggingface.co/datasets/{SOURCE_REPO}/resolve/{SOURCE_REVISION}/train.csv"
CACHE = Path(".cache/stage5/datahive_train.csv")
SAMPLES = Path("data/processed/practical_demo/v1/samples.jsonl")
MANIFEST = Path("results/05_practical_demo/input_manifest.json")
SEED = 42
PER_LABEL = 8
NEGATION = regex.compile(r"\b(?:not|never|no)\b|n['’]t\b", regex.IGNORECASE)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def text_key(text: str) -> str:
    return normalize_text(text).casefold()


def read_source() -> list[dict[str, str]]:
    path = ROOT / CACHE
    if path.exists():
        data = path.read_bytes()
    else:
        with urlopen(SOURCE_URL, timeout=30) as response:
            data = response.read()
    if sha256(data) != SOURCE_SHA256:
        raise ValueError("DataHive source differs from the pinned revision")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))


def collect_candidates() -> tuple[dict[str, list[dict]], dict[str, int]]:
    frames, _ = load_raw_snapshot(ROOT)
    keys = set()
    split_sizes = {}
    for split, frame in frames.items():
        split_sizes[split] = len(frame)
        keys.update(frame["text"].map(text_key))

    labels = {name: [] for name in LABELS.values()}
    rows = read_source()
    random.Random(SEED).shuffle(rows)
    for row in rows:
        label = row["sentiment"]
        if row["id"] != row["root_id"] or label not in labels:
            continue
        text = row["text"].replace("<USER>", "@user").replace("<URL>", "http")
        key = text_key(text)
        content = key.replace("@user", "").replace("http", "")
        if key in keys or not regex.search(r"\p{L}", content):
            continue
        keys.add(key)
        flags = {
            "negation": bool(NEGATION.search(text)),
            "emoji": bool(TEXT_PATTERNS["emoji_indicator"].search(text)),
            "hashtag": bool(TEXT_PATTERNS["hashtag"].search(text)),
            "mention_or_url": bool("<USER>" in row["text"] or "<URL>" in row["text"]),
        }
        labels[label].append({
            "source_id": row["id"], "text": text, "reference_label": label,
            "features": [name for name, present in flags.items() if present],
        })
    return labels, split_sizes


def main() -> None:
    candidates, split_sizes = collect_candidates()
    selected = []
    for rows in candidates.values():
        chosen = {}
        for feature in ("negation", "emoji", "hashtag", "mention_or_url"):
            row = next((
                row for row in rows
                if feature in row["features"] and row["source_id"] not in chosen
            ), None)
            if row is not None:
                chosen[row["source_id"]] = row
        for row in rows:
            if len(chosen) == PER_LABEL:
                break
            chosen.setdefault(row["source_id"], row)
        if len(chosen) != PER_LABEL:
            raise ValueError("Not enough eligible external tweets per reference label")
        selected.extend(chosen.values())

    random.Random(SEED).shuffle(selected)
    records = [{"sample_id": f"demo-{i:02d}", **row} for i, row in enumerate(selected, start=1)]
    data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records).encode("utf-8")
    manifest = {
        "samples_path": SAMPLES.as_posix(), "samples_sha256": sha256(data),
        "size": len(records), "reference_labels": dict(Counter(row["reference_label"] for row in records)),
        "features": dict(Counter(feature for row in records for feature in row["features"])),
        "source": SOURCE_REPO, "source_revision": SOURCE_REVISION, "source_sha256": SOURCE_SHA256,
        "source_license": "CC BY-NC 4.0", "seed": SEED,
        "selection": "Thread roots with supplied labels, balanced by label and covering text features",
        "text_changes": {"<USER>": "@user", "<URL>": "http"},
        "tweeteval_sentiment_revision": REVISION,
        "overlap_check_split_sizes": split_sizes,
        "overlap_key": "Stage 2 text normalization followed by Unicode case folding",
        "selected_tweeteval_matches": 0,
    }
    outputs = {SAMPLES: data, MANIFEST: (json.dumps(manifest, indent=2) + "\n").encode("utf-8")}
    for target, content in outputs.items():
        path = ROOT / target
        if path.exists() and path.read_bytes() != content:
            raise ValueError(f"Prepared input differs from the existing frozen version: {target}")
    for target, content in outputs.items():
        path = ROOT / target
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_bytes(content)
    update_report_index(
        ROOT, stage=5, question=3, result_dir=MANIFEST.parent,
        notebook="notebooks/stage5_prepare.py", revision=SOURCE_REVISION,
        entries=[("Nguồn và quy mô bộ tweet chạy thử Stage 5", MANIFEST.name, "")],
    )
    print(f"Prepared {len(records)} tweets with a fixed reference label for each sample.")


if __name__ == "__main__":
    main()
