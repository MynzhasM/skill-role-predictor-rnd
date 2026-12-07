"""Validate fixed role classifiers across seven employer-grouped folds and three seeds."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline

from run_experiment import (
    FILES, FOLDS, REVISION, ROLE_NAMES, SEED, fit_models, logistic_classifier,
    paired_interval, prepare_dataset, save_matrix, statistics,
)

SEEDS = (SEED, 123, 2026)
MODELS = ("majority", "raw", "normalized", "character")


def character_input(rows):
    return rows["raw"].map(" ".join)


def fit_comparators(train):
    models = fit_models(train)
    models["character"] = make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True),
        logistic_classifier(),
    ).fit(character_input(train), train["role"])
    return models


def predictions(models, test):
    return {
        "majority": models["majority"].predict(np.zeros((len(test), 1))),
        "raw": models["raw"].predict(test["raw"]),
        "normalized": models["normalized"].predict(test["normalized"]),
        "character": models["character"].predict(character_input(test)),
    }


def cross_validate(rows, seed):
    targets, employers = rows["role"], rows["employer"]
    classes = [name for name in ROLE_NAMES if name in set(targets)]
    splitter = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=seed)
    estimates = {model: np.empty(len(rows), dtype=object) for model in MODELS}
    membership = np.zeros(len(rows), dtype=np.int64)
    fold_records = []
    for fold, (train_index, test_index) in enumerate(splitter.split(rows, targets, employers), start=1):
        train, test = rows.iloc[train_index], rows.iloc[test_index]
        assert not set(train["employer"]) & set(test["employer"])
        assert set(test["role"]) == set(classes)
        assert (membership[test_index] == 0).all()
        membership[test_index] = fold
        for name, predicted in predictions(fit_comparators(train), test).items():
            estimates[name][test_index] = predicted
            fold_records.append({
                "seed": seed, "fold": fold, "model": name, "test_postings": len(test),
                "test_employers": int(test["employer"].nunique()), **statistics(test["role"], predicted, classes),
            })
    assert (membership > 0).all()
    return estimates, membership, fold_records


def run(data_dir, output):
    output.mkdir(parents=True, exist_ok=True)
    rows, sample = prepare_dataset(data_dir)
    roles = rows["role"].to_numpy()
    seeds = {}
    all_folds = []
    all_predictions = []
    for seed in SEEDS:
        estimates, folds, scores = cross_validate(rows, seed)
        all_folds.extend(scores)
        predictions_for_seed = pd.DataFrame({"job_id": rows["job_id"], "target": roles,
                                             "seed": seed, "fold": folds, **estimates})
        all_predictions.append(predictions_for_seed)
        seeds[str(seed)] = {
            name: {**statistics(roles, predicted), "correct": int(np.sum(roles == predicted))}
            for name, predicted in estimates.items()
        }
        print(f"Completed seed {seed} ({len(rows)} out-of-fold predictions per model)", flush=True)

    estimates = {name: all_predictions[0][name].to_numpy() for name in MODELS}
    tables = {}
    for name, predicted in estimates.items():
        p, r, f, n = precision_recall_fscore_support(roles, predicted, labels=ROLE_NAMES, zero_division=0)
        tables[name] = {label: {"support": int(n[i]), "precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i])}
                        for i, label in enumerate(ROLE_NAMES)}
    matrices = {name: confusion_matrix(roles, predicted, labels=ROLE_NAMES).tolist()
                for name, predicted in estimates.items()}
    save_matrix(np.array(matrices["raw"]), output)
    audit = {
        "dataset_revision": REVISION, "source_checksums": FILES, **sample,
        "employer_groups": int(rows["employer"].nunique()), "folds": FOLDS, "seeds": list(SEEDS),
        "primary_seed": SEED, "figure_model": "raw",
        "primary": seeds[str(SEED)], "per_seed": seeds, "per_role_primary": tables,
        "confusion_matrix_order": ROLE_NAMES, "primary_confusion_matrices": matrices,
        "paired_employer_bootstrap_normalized_minus_raw_95pct": paired_interval(
            roles, estimates["raw"], estimates["normalized"], rows["employer"]
        ),
        "paired_employer_bootstrap_character_minus_raw_95pct": paired_interval(
            roles, estimates["raw"], estimates["character"], rows["employer"]
        ),
    }
    (output / "validation_results.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(all_folds).to_csv(output / "fold_metrics.csv", index=False)
    pd.concat(all_predictions, ignore_index=True).to_csv(output / "out_of_fold_predictions.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("validation_results"))
    args = parser.parse_args()
    run(args.data, args.output)
