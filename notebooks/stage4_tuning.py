"""Tune the classical classifiers with three stratified folds of train."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from time import perf_counter

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from threadpoolctl import threadpool_limits

from stage3_baselines import (
    ROOT, SEED, baseline_config, existing_run, load_train_validation, model_run_id,
    run_directory, save_run,
)


GRIDS = {
    "mnb": [{
        "tfidf__ngram_range": [(1, 1), (1, 2)],
        "classifier__alpha": [0.1, 0.5, 1.0],
    }],
    "logreg": [
        {"classifier__C": [0.5, 2.0], "classifier__class_weight": [None, "balanced"]},
        {"tfidf__ngram_range": [(1, 1)], "classifier__class_weight": ["balanced"]},
    ],
    "linear_svm": [
        {"classifier__C": [0.5, 2.0], "classifier__class_weight": [None, "balanced"]},
        {"tfidf__ngram_range": [(1, 1)], "classifier__class_weight": ["balanced"]},
    ],
}
FOLDS = 3


def run_classical_tuning(
    root: Path, train: pd.DataFrame, validation: pd.DataFrame, manifest: dict,
) -> None:
    for key, grid in GRIDS.items():
        parent_id = model_run_id(key, manifest)
        parent = root / "artifacts" / parent_id
        record = json.loads((parent / "run.json").read_text(encoding="utf-8"))
        if (record["config"]["run_id"] != parent_id
                or record["config"]["train_sha256"] != manifest["files"]["train"]["sha256"]
                or record["config"]["validation_sha256"] != manifest["files"]["validation"]["sha256"]):
            raise ValueError(f"Unexpected Stage 3 artifact provenance: {parent}")
        config = baseline_config(
            key, manifest,
            {"baseline": parent_id, "grid": grid, "folds": FOLDS,
             "cv_strategy": "StratifiedKFold(shuffle=True)", "scoring": "f1_macro"},
            "classical_ml", ("scikit-learn", "pandas", "joblib", "threadpoolctl"),
            tag="tuned-001",
        )
        if existing_run(root, config):
            if not (root / "artifacts" / config["run_id"] / "search_trials.csv").is_file():
                raise ValueError(f"Missing search history: {config['run_id']}")
            print(f"Reusing {config['run_id']}", flush=True)
            continue

        pipeline = clone(joblib.load(parent / record["model_entry"]))
        search = GridSearchCV(
            pipeline, grid, scoring="f1_macro", cv=StratifiedKFold(FOLDS, shuffle=True, random_state=SEED),
            n_jobs=1, refit=True, error_score="raise",
        )
        started = perf_counter()
        print(f"Tuning {key} on {len(train):,} train rows", flush=True)
        with threadpool_limits(limits=3), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            search.fit(train["text"], train["label"])
        train_seconds = perf_counter() - started
        predicted = search.best_estimator_.predict(validation["text"])
        trials = pd.DataFrame(search.cv_results_)[[
            "params", "split0_test_score", "split1_test_score", "split2_test_score",
            "mean_test_score", "std_test_score", "rank_test_score", "mean_fit_time",
        ]].copy()
        trials["params"] = trials["params"].map(lambda params: json.dumps(params, sort_keys=True))
        trials = trials.rename(columns={
            "params": "parameters", "split0_test_score": "fold_1_macro_f1",
            "split1_test_score": "fold_2_macro_f1", "split2_test_score": "fold_3_macro_f1",
            "mean_test_score": "cv_macro_f1", "std_test_score": "cv_macro_f1_std",
            "rank_test_score": "cv_rank", "mean_fit_time": "mean_fit_seconds",
        })
        trials.insert(0, "model_key", key)

        with run_directory(root, config["run_id"]) as directory:
            joblib.dump(search.best_estimator_, directory / "pipeline.joblib", compress=3)
            save_run(
                directory, config, validation, predicted, model_entry="pipeline.joblib",
                hardware={"device": "cpu", "cpu_threads": 3}, train_seconds=train_seconds,
                training={
                    "train_rows": len(train), "best_cv_macro_f1": float(search.best_score_),
                    "best_parameters": search.best_params_,
                    "warnings": sorted({str(item.message) for item in caught}),
                },
            )
            trials.to_csv(directory / "search_trials.csv", index=False, float_format="%.8f")
        print(f"Finished {key}: {len(trials)} configurations, CV Macro F1={search.best_score_:.4f}, "
              f"{train_seconds:.1f} s", flush=True)


if __name__ == "__main__":
    train, validation, manifest = load_train_validation(ROOT)
    run_classical_tuning(ROOT, train, validation, manifest)
