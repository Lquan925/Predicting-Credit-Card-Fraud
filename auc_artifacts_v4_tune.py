"""Evaluate several Artifact Boost v4 rounds, freeze a blend, and export predictions."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from threadpoolctl import threadpool_limits

from artifact_boost_v4_tuning import TuningFeatures, source_evidence, train_shallow, train_xgb
from auc_artifacts_v4 import ROOT, SEED, blend, load_data, write_metrics

SPECS = {
    "lgb_stumps": ("lgb", 1, 1.0, (1800, 3000)),
    "lgb_weighted": ("lgb", 2, 2.5, (1000, 1500, 2100)),
    "xgb_shallow": ("xgb", 2, 1.0, (850, 1300, 2000)),
    "xgb_weighted": ("xgb", 2, 2.5, (800, 1300, 1900)),
    "xgb_source": ("source", 2, 1.0, (850, 1300, 2000)),
    "xgb_source_weighted": ("source", 2, 2.5, (900, 1600, 2300)),
    "xgb_source_interactions": ("source", 3, 1.0, (700, 1200, 1900)),
}


def fit_members(builder, extra, y, fit, score, specs, threads, device):
    with threadpool_limits(limits=threads):
        features, evaluation = builder.transform_fold(fit, score, y, extra=extra)
    core = [col for col in features if not col.startswith("source_")]
    outputs = {}
    for name, (family, depth, weight, rounds) in specs.items():
        print(f"  {name} ({max(rounds)} rounds)", flush=True)
        columns = list(features) if family == "source" else core
        args = dict(depth=depth, rounds=rounds, threads=threads, weight=weight)
        if family == "lgb":
            scores = train_shallow(features[columns], y[fit], evaluation[columns], **args)
        else:
            scores = train_xgb(features[columns], y[fit], evaluation[columns], **args, device=device)
        outputs.update({f"{name}_{n}": p for n, p in scores.items()})
    return outputs


def blend_logits(scores, weights, low_risk=None):
    combined = blend(scores, weights)
    if low_risk is not None and low_risk.any():
        combined[low_risk] -= np.ptp(combined) + 1
    return combined


def cutoff(merchant_risk, y, fit):
    return merchant_risk[fit[y[fit] == 1]].min()


def screen_recipes(oof, y, folds, low_risk):
    rows = []

    def evaluate(name, weights, apply_cutoff):
        logits = blend_logits(oof, weights, low_risk if apply_cutoff else None)
        result = {
            "name": name,
            "oof_auc": roc_auc_score(y, logits),
            "fold_auc": [roc_auc_score(y[fold], logits[fold]) for fold in folds],
            "weights": weights,
            "low_risk_cutoff": apply_cutoff,
        }
        rows.append(result)
        return result

    best_checkpoints = {}
    for name in SPECS:
        variants = [key for key in oof if key.rsplit("_", 1)[0] == name]
        if variants:
            best = max((evaluate(key, {key: 1.0}, False) for key in variants), key=lambda row: row["oof_auc"])
            best_checkpoints[name] = best["name"]

    groups = (
        ("core", ["lgb_stumps", "lgb_weighted", "xgb_shallow", "xgb_weighted"]),
        ("shallow", ["lgb_weighted", "xgb_shallow", "xgb_weighted", "xgb_source", "xgb_source_weighted"]),
        ("source", ["xgb_source", "xgb_source_weighted", "xgb_source_interactions"]),
        ("all", list(SPECS)),
    )
    for name, group in groups:
        members = [best_checkpoints[member] for member in group if member in best_checkpoints]
        if len(members) >= 2:
            weights = {key: 1 / len(members) for key in members}
            evaluate(name, weights, False)
            evaluate(f"{name}_cutoff", weights, True)

    return sorted(rows, key=lambda row: row["oof_auc"], reverse=True)


def selected_specs(weights):
    rounds_by_model = {}
    for key in weights:
        name, rounds = key.rsplit("_", 1)
        rounds_by_model.setdefault(name, []).append(int(rounds))
    return {name: (*SPECS[name][:3], tuple(rounds)) for name, rounds in rounds_by_model.items()}


def run_legacy_controls(data_dir, out_dir, source, threads):
    """Replay the standalone v2/v3 LightGBM specs on the same local holdout."""
    import auc_artifacts_v2 as v2
    import auc_artifacts_v3 as v3

    X, y, X_test, _ = load_data(data_dir)
    dev, holdout = train_test_split(np.arange(len(y)), test_size=0.2, random_state=SEED, stratify=y)
    frequencies = v3.build_unsupervised_freq_maps([X, X_test])
    del X_test
    spec_v2 = v2.get_specs()["lgb_v2_d2"] | {"source_path": str(source) if source else None}
    spec_v3 = v3.get_specs()["lgb_v3_d2"] | {"source_path": str(source) if source else None}
    scores = {}
    for name in ("lgb_v2_d2", "lgb_v3_d2"):
        print(f"Evaluating {name} on the fixed holdout", flush=True)
        if name == "lgb_v2_d2":
            model = v2.build_model(name, spec_v2, threads)
        else:
            model = v3.build_model(spec_v3, threads, frequencies)
        with threadpool_limits(limits=threads):
            model.fit(X.iloc[dev], y[dev])
            prediction = model.predict_proba(X.iloc[holdout])[:, 1]
        scores[name] = roc_auc_score(y[holdout], prediction)
        del model

    out_dir.mkdir(parents=True, exist_ok=True)
    write_metrics(out_dir / "legacy_holdout.json", {"seed": SEED, "rows": len(holdout), "holdout_auc": scores})
    print(f"Legacy standalone holdout ROC AUC: {scores}", flush=True)


def run(data_dir, out_dir, source, threads, device, cv_only):
    train, y, test, ids = load_data(data_dir)
    row_index = np.arange(len(y))
    dev, holdout = train_test_split(row_index, test_size=0.2, random_state=SEED, stratify=y)
    all_features = pd.concat([train, test], ignore_index=True)
    del train, test
    merchant_risk = all_features["merchant_risk_score"].to_numpy()
    builder = TuningFeatures(all_features)
    extra = source_evidence(all_features, source, threads) if source is not None else None
    del all_features
    specs = {name: spec for name, spec in SPECS.items() if spec[0] != "source" or extra is not None}
    splits = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    oof = {}
    folds = []
    low_risk = np.empty(len(dev), dtype=bool)
    out_dir.mkdir(parents=True, exist_ok=True)
    for fold, (tr, va) in enumerate(splits.split(dev, y[dev]), 1):
        print(f"Fold {fold}/3", flush=True)
        fit, score = dev[tr], dev[va]
        low_risk[va] = merchant_risk[score] < cutoff(merchant_risk, y, fit)
        predictions = fit_members(builder, extra, y, fit, score, specs, threads, device)
        for name, values in predictions.items():
            oof.setdefault(name, np.empty(len(dev)))[va] = values
            print(f"  {name}: {roc_auc_score(y[score], values):.8f}", flush=True)
        folds.append(va)

    ranking = screen_recipes(oof, y[dev], folds, low_risk)
    best = ranking[0]
    scores = {
        "metric": "roc_auc",
        "split": {"seed": SEED, "development_rows": len(dev), "holdout_rows": len(holdout), "folds": len(folds)},
        "source": source.name if source is not None else None,
        "device": device,
        "selected": best,
        "ranking": ranking,
    }
    write_metrics(out_dir / "selection_before_holdout.json", scores)
    print(f"Selected {best['name']}: OOF ROC AUC {best['oof_auc']:.8f}", flush=True)
    if cv_only:
        return

    print("Evaluating frozen blend on holdout", flush=True)
    chosen_specs = selected_specs(best["weights"])
    holdout_scores = fit_members(builder, extra, y, dev, holdout, chosen_specs, threads, device)
    low_risk_hold = merchant_risk[holdout] < cutoff(merchant_risk, y, dev) if best["low_risk_cutoff"] else None
    scored = blend_logits(holdout_scores, best["weights"], low_risk_hold)
    scores["holdout_auc"] = roc_auc_score(y[holdout], scored)
    write_metrics(out_dir / "metrics.json", scores)
    print(f"Holdout ROC AUC {scores['holdout_auc']:.8f}", flush=True)

    print("Fitting chosen members on all labeled rows", flush=True)
    test_idx = np.arange(len(y), len(y) + len(ids))
    test_scores = fit_members(builder, extra, y, row_index, test_idx, chosen_specs, threads, device)
    low_risk_test = merchant_risk[test_idx] < cutoff(merchant_risk, y, row_index) if best["low_risk_cutoff"] else None
    prediction = expit(blend_logits(test_scores, best["weights"], low_risk_test))
    if not np.isfinite(prediction).all():
        raise ValueError("Submission contains invalid probabilities")
    submission = out_dir / "submission_artifacts_v4_tuned.csv"
    temporary = submission.with_suffix(".tmp")
    pd.DataFrame({"id": ids, "is_fraud": prediction}).to_csv(temporary, index=False)
    temporary.replace(submission)
    scores["submission"] = {"file": submission.name, "rows": len(ids)}
    write_metrics(out_dir / "metrics.json", scores)
    print(f"Submission: {submission}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "auc_artifacts_v4_tuned")
    parser.add_argument("--source", type=Path, help="Optional path to the original public fraud CSV or ZIP")
    parser.add_argument("--threads", type=int, default=5)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--cv-only", action="store_true")
    parser.add_argument("--legacy-controls", action="store_true", help="Evaluate the standalone v2/v3 LightGBM recipes")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.legacy_controls:
        run_legacy_controls(args.data_dir, args.output_dir, args.source, args.threads)
    else:
        run(args.data_dir, args.output_dir, args.source, args.threads, args.device, args.cv_only)


if __name__ == "__main__":
    main()
