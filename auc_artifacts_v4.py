"""Train and evaluate Artifact Boost v4 and write Kaggle submission scores."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from threadpoolctl import threadpool_limits

from artifact_boost_v3 import build_unsupervised_freq_maps
from artifact_boost_v4 import ArtifactFeatureBuilderV4

ROOT = Path(__file__).resolve().parent
SEED = 42
REFERENCE = "v3_lgb_no_source"
MODEL_SPECS = {
    REFERENCE: dict(rounds=2400, depth=2, leaves=4, min_leaf=320, bins=1023, l2=35),
    "v4_shallow": dict(rounds=2400, depth=2, leaves=4, min_leaf=320, bins=1023, l2=35),
    "v4_interactions": dict(rounds=1600, depth=3, leaves=7, min_leaf=450, bins=511, l2=45),
}
RECIPES = {
    REFERENCE: {REFERENCE: 1.0},
    "v4_shallow": {"v4_shallow": 1.0},
    "v4_interactions": {"v4_interactions": 1.0},
    "v4_blend": {"v4_shallow": 0.5, "v4_interactions": 0.5},
    "v4_blend_with_v3": {REFERENCE: 0.3, "v4_shallow": 0.35, "v4_interactions": 0.35},
}


def load_data(data_dir):
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    columns = train.columns.drop(["id", "is_fraud"]).tolist()
    if not train["is_fraud"].isin([0, 1]).all():
        raise ValueError("train.csv must contain binary is_fraud labels")
    if not train["id"].is_unique or not test["id"].is_unique:
        raise ValueError("Train and test IDs must be unique within each file")

    for col in train[columns].select_dtypes(include="bool"):
        train[col] = train[col].astype(np.int8)
        test[col] = test[col].astype(np.int8)
    return train[columns], train["is_fraud"].to_numpy(dtype=np.int8), test[columns], test["id"]


def reference_columns(columns):
    # All v4-only columns contain the marker, including the induced TE features.
    return [col for col in columns if "v4_" not in col]


def fit_predict(X, y, X_eval, frequencies, names, threads):
    builder = ArtifactFeatureBuilderV4(unsupervised_freq_maps=frequencies, seed=20261213)
    with threadpool_limits(limits=threads):
        train = builder.fit_transform(X, y)
        evaluation = builder.transform(X_eval)
    del builder
    predictions = {}
    for name in names:
        spec = MODEL_SPECS[name]
        columns = reference_columns(train.columns) if name == REFERENCE else list(train.columns)
        dataset = lgb.Dataset(train[columns], label=y)
        model = lgb.train(
            {
                "objective": "binary",
                "metric": "auc",
                "learning_rate": 0.025,
                "max_depth": spec["depth"],
                "num_leaves": spec["leaves"],
                "min_data_in_leaf": spec["min_leaf"],
                "max_bin": spec["bins"],
                "lambda_l2": spec["l2"],
                "lambda_l1": 1.5,
                "feature_fraction": 0.5,
                "bagging_fraction": 0.85,
                "bagging_freq": 1,
                "force_col_wise": True,
                "deterministic": True,
                "num_threads": threads,
                "seed": 20261213,
                "bagging_seed": 20261213,
                "feature_fraction_seed": 20261213,
                "data_random_seed": 20261213,
                "verbosity": -1,
            },
            dataset,
            num_boost_round=spec["rounds"],
        )
        predictions[name] = model.predict(evaluation[columns], raw_score=True, num_threads=threads)
        print(f"  {name}: {model.current_iteration()} trees", flush=True)
        del model, dataset
    return predictions


def blend(scores, weights):
    return sum(weight * scores[name] for name, weight in weights.items())


def write_metrics(path, metrics):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def run(data_dir, out_dir, threads, cv_only):
    X, y, X_test, test_ids = load_data(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev, holdout = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=SEED)
    frequencies = build_unsupervised_freq_maps([X, X_test])
    oof = {name: np.empty(len(dev)) for name in MODEL_SPECS}
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    folds = []
    for fold, (train, val) in enumerate(cv.split(dev, y[dev]), 1):
        print(f"Fold {fold}: {len(train):,} train / {len(val):,} validation", flush=True)
        scores = fit_predict(X.iloc[dev[train]], y[dev[train]], X.iloc[dev[val]], frequencies, MODEL_SPECS, threads)
        for name, score in scores.items():
            oof[name][val] = score
        folds.append(val)

    selection = {}
    for name, weights in RECIPES.items():
        score = blend(oof, weights)
        selection[name] = {
            "oof_auc": roc_auc_score(y[dev], score),
            "fold_auc": [roc_auc_score(y[dev[val]], score[val]) for val in folds],
        }
    reference = selection[REFERENCE]
    for entry in selection.values():
        entry["gain_vs_reference"] = entry["oof_auc"] - reference["oof_auc"]
        entry["fold_wins_vs_reference"] = sum(
            score > base for score, base in zip(entry["fold_auc"], reference["fold_auc"])
        )
    ranking = sorted(selection, key=lambda name: selection[name]["oof_auc"], reverse=True)
    selected = next(
        (name for name in ranking if selection[name]["gain_vs_reference"] >= 0.00005
         and selection[name]["fold_wins_vs_reference"] >= 2),
        REFERENCE,
    )
    metrics = {
        "metric": "roc_auc",
        "split": {"seed": SEED, "development_rows": len(dev), "holdout_rows": len(holdout), "folds": len(folds)},
        "reference": REFERENCE,
        "selected": selected,
        "selection": selection,
        "weights": RECIPES[selected],
    }
    write_metrics(out_dir / "selection_before_holdout.json", metrics)
    print(pd.DataFrame.from_dict(selection, orient="index").to_string(), flush=True)
    print(f"Selected from development folds: {selected}", flush=True)
    if cv_only:
        return

    print("Evaluating frozen selection on holdout", flush=True)
    holdout_members = dict.fromkeys([REFERENCE, *RECIPES[selected]])
    holdout_scores = fit_predict(X.iloc[dev], y[dev], X.iloc[holdout], frequencies, holdout_members, threads)
    metrics["holdout_auc"] = {
        name: roc_auc_score(y[holdout], blend(holdout_scores, RECIPES[name]))
        for name in dict.fromkeys([REFERENCE, selected])
    }
    print(f"Holdout ROC AUC: {metrics['holdout_auc']}", flush=True)

    print(f"Training submission models on {len(y):,} labeled rows", flush=True)
    test_scores = fit_predict(X, y, X_test, frequencies, RECIPES[selected], threads)
    probabilities = expit(blend(test_scores, RECIPES[selected]))
    if not np.isfinite(probabilities).all():
        raise ValueError("Submission contains invalid predictions")
    submission = out_dir / "submission_artifacts_v4.csv"
    temporary = submission.with_suffix(".tmp")
    pd.DataFrame({"id": test_ids, "is_fraud": probabilities}).to_csv(temporary, index=False)
    temporary.replace(submission)
    metrics["submission"] = {"file": submission.name, "rows": len(test_ids)}
    write_metrics(out_dir / "metrics.json", metrics)
    print(f"Submission: {submission}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "auc_artifacts_v4")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--cv-only", action="store_true")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    run(args.data_dir, args.output_dir, args.threads, args.cv_only)


if __name__ == "__main__":
    main()
