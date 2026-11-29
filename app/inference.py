"""Run the classifier selected in Stage 4 using its local artifact."""

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "notebooks"))

from stage1_eda import LABELS
from stage2_preprocessing import PREPROCESS_VERSION, normalize_text
from stage4_model_selection import EXTENDED_RESULTS_DIR, LOCK_NAME, load_model, sha256


@dataclass(frozen=True)
class Prediction:
    label: str
    scores: dict[str, float]
    inference_ms: float


class SentimentClassifier:
    def __init__(self) -> None:
        lock_path = ROOT / EXTENDED_RESULTS_DIR / LOCK_NAME
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        if lock["preprocess_version"] != PREPROCESS_VERSION:
            raise ValueError("Stage 4 was locked with a different preprocessing version")
        selected = next(
            row for row in lock["models"] if row["run_id"] == lock["selected_run_id"]
        )
        if selected["family"] != "transformer":
            raise ValueError("Expected the locked Transformer classifier")

        self.name = selected["model"]
        self.run_id = selected["run_id"]
        self.artifact = ROOT / selected["artifact"]
        self.max_length = selected["parameters"]["max_length"]
        for filename, expected_hash in selected["artifact_sha256"].items():
            if sha256(self.artifact / filename) != expected_hash:
                raise ValueError(f"Artifact differs from the Stage 4 lock: {filename}")

        torch.set_num_threads(lock["cpu_latency_protocol"]["threads"])
        started = perf_counter_ns()
        self.model, self.tokenizer = load_model(self.artifact, selected["family"], "cpu")
        self.load_ms = (perf_counter_ns() - started) / 1e6
        if self.model.config.id2label != LABELS:
            raise ValueError("Model label order differs from the TweetEval label mapping")

    @torch.inference_mode()
    def predict(self, text: str) -> Prediction:
        started = perf_counter_ns()
        normalized = normalize_text(text)
        if not normalized:
            raise ValueError("Enter a tweet containing text")
        inputs = self.tokenizer(
            normalized, return_tensors="pt", truncation=True, max_length=self.max_length,
        )
        logits = self.model(**inputs).logits[0]
        scores = logits.softmax(dim=-1).tolist()
        return Prediction(
            label=LABELS[logits.argmax().item()],
            scores={name: scores[label] for label, name in LABELS.items()},
            inference_ms=(perf_counter_ns() - started) / 1e6,
        )
