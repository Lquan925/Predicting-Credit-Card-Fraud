"""Validate a logistic-prior residual ensemble and export a Kaggle submission."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from threadpoolctl import threadpool_limits

from artifact_boost_v5 import ResidualFeatures, fit_prior, fit_residual
from auc_artifacts_v4 import ROOT, SEED, blend, load_data, write_metrics

ROUNDS = (150, 350, 650, 1000)


def fit_and_score(builder, fit, score, labels, members, threads, device, seed):
    print(f"Preparing features on {len(fit):,} fit rows", flush=True)
    with threadpool_limits(limits=threads):
        features, evaluation = builder.for_split(fit, score, labels, seed)
        margins = fit_prior(features, labels[fit], evaluation)
    scores = {"glm": margins[1]}
    for family, rounds in members.items():
        print(f"Training {family} residual up to {max(rounds)} trees", flush=True)
        values = fit_residual(
            features, labels[fit], evaluation, margins, family=family, rounds=rounds,
            threads=threads, device=device, seed=seed,
        )
        scores.update({f"{family}_{n}": p for n, p in values.items()})
    return scores


def choose_recipe(oof, labels, folds):
    rows = []

    def record(name, weights):
        scores = blend(oof, weights)
        result = {
            "name": name,
            "weights": weights,
            "oof_auc": roc_auc_score(labels, scores),
            "fold_auc": [roc_auc_score(labels[val], scores[val]) for val in folds],
        }
        rows.append(result)
        return result

    for name in oof:
        record(name, {name: 1.0})
    best = {
        family: max((row for row in rows if row["name"].startswith(family + "_")), key=lambda row: row["oof_auc"])["name"]
        for family in ("lgb", "xgb")
    }
    record("residual_blend", {best["lgb"]: 0.5, best["xgb"]: 0.5})
    record("prior_residual_blend", {"glm": 0.2, best["lgb"]: 0.4, best["xgb"]: 0.4})
    return sorted(rows, key=lambda row: row["oof_auc"], reverse=True)


def needed_checkpoints(weights):
    result = {}
    for name in weights:
        if name != "glm":
            family, rounds = name.split("_")
            result.setdefault(family, []).append(int(rounds))
    return result


def save_submission(path, ids, raw_scores):
    probabilities = expit(raw_scores)
    if probabilities.shape != (len(ids),) or not np.isfinite(probabilities).all():
        raise ValueError("Invalid submission scores")
    pending = path.with_suffix(".tmp")
    pd.DataFrame({"id": ids, "is_fraud": probabilities}).to_csv(pending, index=False)
    pending.replace(path)


def run(data_dir, output_dir, source, threads, device, cv_only, full_seeds):
    X, y, X_test, test_ids = load_data(data_dir)
    train_ids = pd.read_csv(data_dir / "train.csv", usecols=["id"])["id"].to_numpy()
    rows = np.arange(len(y))
    dev, holdout = train_test_split(rows, test_size=0.2, stratify=y, random_state=SEED)
    with threadpool_limits(limits=threads):
        builder = ResidualFeatures(pd.concat([X, X_test], ignore_index=True), source, threads)
    del X, X_test
    output_dir.mkdir(parents=True, exist_ok=True)

    splitter = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    folds = []
    oof = {}
    fold_id = np.empty(len(dev), dtype=np.int8)
    for fold, (tr, va) in enumerate(splitter.split(dev, y[dev]), 1):
        print(f"Development fold {fold}/3", flush=True)
        values = fit_and_score(
            builder, dev[tr], dev[va], y, {"lgb": ROUNDS, "xgb": ROUNDS}, threads, device, SEED,
        )
        for name, p in values.items():
            oof.setdefault(name, np.empty(len(dev)))[va] = p
            print(f"  {name} ROC AUC {roc_auc_score(y[dev[va]], p):.8f}", flush=True)
        folds.append(va)
        fold_id[va] = fold

    ranking = choose_recipe(oof, y[dev], folds)
    chosen = ranking[0]
    weights = chosen["weights"]
    checkpoints = needed_checkpoints(weights)
    metrics = {
        "metric": "roc_auc", "seed": SEED, "development_rows": len(dev), "holdout_rows": len(holdout),
        "source": source.name if source else None, "device": device, "selected": chosen, "ranking": ranking,
    }
    write_metrics(output_dir / "selection_before_holdout.json", metrics)
    print(f"Selected {chosen['name']}: OOF ROC AUC {chosen['oof_auc']:.8f}", flush=True)
    saved_predictions = {
        "oof_ids": train_ids[dev], "oof_fold": fold_id,
        "oof_margin": blend(oof, weights).astype(np.float32),
    }
    if cv_only:
        np.savez_compressed(output_dir / "validation_predictions.npz", **saved_predictions)
        return

    print("Evaluating frozen recipe on holdout", flush=True)
    scores = fit_and_score(builder, dev, holdout, y, checkpoints, threads, device, SEED)
    margins = blend(scores, weights)
    metrics["holdout_auc"] = roc_auc_score(y[holdout], margins)
    metrics["prior_holdout_auc"] = roc_auc_score(y[holdout], scores["glm"])
    print(f"Holdout ROC AUC {metrics['holdout_auc']:.8f}", flush=True)
    saved_predictions.update(holdout_ids=train_ids[holdout], holdout_margin=margins.astype(np.float32))
    np.savez_compressed(output_dir / "validation_predictions.npz", **saved_predictions)
    write_metrics(output_dir / "metrics.json", metrics)

    test = np.arange(len(y), len(y) + len(test_ids))
    averaged = np.zeros(len(test), dtype=np.float64)
    for seed_index in range(full_seeds):
        print(f"Full-data refit {seed_index + 1}/{full_seeds}", flush=True)
        scores = fit_and_score(builder, rows, test, y, checkpoints, threads, device, SEED + seed_index * 101)
        averaged += blend(scores, weights) / full_seeds
    filename = "submission_artifacts_v5.csv"
    save_submission(output_dir / filename, test_ids, averaged)
    metrics["submission"] = {"file": filename, "rows": len(test), "full_seeds": full_seeds}
    write_metrics(output_dir / "metrics.json", metrics)
    print(f"Submission: {output_dir / filename}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "auc_artifacts_v5")
    parser.add_argument("--source", type=Path, help="Optional original fraud CSV or ZIP")
    parser.add_argument("--threads", type=int, default=5)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--cv-only", action="store_true")
    parser.add_argument("--full-seeds", type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1 or args.full_seeds < 1:
        parser.error("--threads and --full-seeds must be positive")
    run(args.data_dir, args.output_dir, args.source, args.threads, args.device, args.cv_only, args.full_seeds)


if __name__ == "__main__":
    main()
