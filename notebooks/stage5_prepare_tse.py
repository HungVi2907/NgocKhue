"""Freeze a 200-tweet external sample from SetFit/tweet_sentiment_extraction (test split)."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import random
from urllib.request import urlopen

import regex

from stage1_eda import LABELS, REVISION, TEXT_PATTERNS, load_raw_snapshot, update_report_index
from stage2_preprocessing import normalize_text


ROOT = Path(__file__).resolve().parents[1]
SOURCE_REPO = "SetFit/tweet_sentiment_extraction"
SOURCE_SPLIT = "test"
SOURCE_REVISION = "0d5359cfbb2470332f2b82e62269cf755e0ac5c3"
SOURCE_SHA256 = "da4fd3fdf9f0cd04198588f748bb854af2bf2a2a59e7126e281ebdba6f81b175"
SOURCE_URL = f"https://huggingface.co/datasets/{SOURCE_REPO}/resolve/{SOURCE_REVISION}/test.jsonl"
CACHE = Path(".cache/stage5/tse_test.jsonl")
SAMPLES = Path("data/processed/practical_demo/v2_tse_200/samples.jsonl")
MANIFEST = Path("results/05_practical_demo/tse_200/input_manifest.json")
SEED = 42
TARGET_COUNTS = {"negative": 67, "neutral": 67, "positive": 66}
MAX_CHARACTERS = 1_000
NEGATION = regex.compile(r"\b(?:not|never|no)\b|n['’]t\b", regex.IGNORECASE)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def text_key(text: str) -> str:
    return normalize_text(text).casefold()


def read_source() -> list[dict]:
    path = ROOT / CACHE
    if path.exists():
        data = path.read_bytes()
    else:
        with urlopen(SOURCE_URL, timeout=60) as response:
            data = response.read()
    if sha256(data) != SOURCE_SHA256:
        raise ValueError("SetFit/tweet_sentiment_extraction test.jsonl differs from the pinned revision")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]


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
        label = str(row.get("label_text", "")).strip().lower()
        if label not in TARGET_COUNTS:
            continue
        text = str(row.get("text", "")).strip()
        if not text or len(text) > MAX_CHARACTERS:
            continue
        key = text_key(text)
        content = key.replace("@user", "").replace("http", "")
        if key in keys or not regex.search(r"\p{L}", content):
            continue
        keys.add(key)
        flags = {
            "negation": bool(NEGATION.search(text)),
            "emoji": bool(TEXT_PATTERNS["emoji_indicator"].search(text)),
            "hashtag": bool(TEXT_PATTERNS["hashtag"].search(text)),
            "mention_or_url": bool(
                TEXT_PATTERNS["url_or_http_placeholder"].search(text)
                or TEXT_PATTERNS["mention"].search(text)
            ),
        }
        labels[label].append({
            "source_id": str(row["textID"]),
            "text": text,
            "reference_label": label,
            "features": [name for name, present in flags.items() if present],
        })
    return labels, split_sizes


def main() -> None:
    candidates, split_sizes = collect_candidates()
    selected = []
    for label, rows in candidates.items():
        target = TARGET_COUNTS[label]
        chosen = {}
        for feature in ("negation", "emoji", "hashtag", "mention_or_url"):
            row = next((
                row for row in rows
                if feature in row["features"] and row["source_id"] not in chosen
            ), None)
            if row is not None:
                chosen[row["source_id"]] = row
        for row in rows:
            if len(chosen) == target:
                break
            chosen.setdefault(row["source_id"], row)
        if len(chosen) != target:
            raise ValueError(f"Not enough eligible external tweets for label '{label}': {len(chosen)} < {target}")
        selected.extend(chosen.values())

    random.Random(SEED).shuffle(selected)
    records = [{"sample_id": f"tse-{i:03d}", **row} for i, row in enumerate(selected, start=1)]
    data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records).encode("utf-8")
    manifest = {
        "samples_path": SAMPLES.as_posix(),
        "samples_sha256": sha256(data),
        "size": len(records),
        "reference_labels": dict(Counter(row["reference_label"] for row in records)),
        "features": dict(Counter(feature for row in records for feature in row["features"])),
        "source": SOURCE_REPO,
        "source_split": SOURCE_SPLIT,
        "source_revision": SOURCE_REVISION,
        "source_sha256": SOURCE_SHA256,
        "source_license": "unknown",
        "seed": SEED,
        "selection": "Test split tweets with 67/67/66 label quota, covering text features and 0 TweetEval overlap",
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
        notebook="notebooks/stage5_prepare_tse.py", revision=SOURCE_REVISION,
        entries=[("Nguồn và quy mô bộ 200 tweet chạy thử Stage 5 (TSE)", MANIFEST.name, "")],
    )
    print(f"Prepared {len(records)} tweets ({manifest['reference_labels']}) with 0 TweetEval overlap.")


if __name__ == "__main__":
    main()
