"""Resumable 3-fold CV, holdout evaluation, and multi-seed Kaggle submission for Artifact Boost v2.

Upgrades over auc_artifacts.py (v1):
- Compares against BOTH prior_highres (0.947488) AND v1 champion bag_w35 (0.947927).
- Trains multi-family v2 models (LightGBM d2, LightGBM d3, XGBoost hist d3, optional CatBoost CTR2)
  on the upgraded 219-feature leak-free synthetic artifact representation.
- Evaluates pre-declared fixed blends + Nested CV Direct ROC-AUC Simplex Ensemble.
- Uses 2-seed full-train bagging for final test predictions to reduce cross-fit TE variance.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from artifact_boost_v2 import (
    ArtifactCatBoostClassifierV2,
    ArtifactLGBMClassifierV2,
    ArtifactXGBClassifierV2,
)

ROOT = Path(__file__).resolve().parent
PRIOR_STRUCTURED = ROOT / "auc_structured" / "f43d71936320"
PRIOR_MAXIMIZE = ROOT / "auc_maximize" / "cb09d91d9aab"
PRIOR_ARTIFACTS_V1 = ROOT / "auc_artifacts" / "090419c68af9"
SOURCE = ROOT / "original_data" / "credit_card_fraud_2026.csv"
OUT_ROOT = ROOT / "auc_artifacts_v2"
MIN_GAIN = 0.00005


def to_logit(p: np.ndarray) -> np.ndarray:
    return logit(np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1.0 - 1e-7))


def write_json(path: Path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def check_probs(p: np.ndarray, n: int) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    if p.shape != (n,) or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid probability array")
    return p


def build_model(name: str, spec: dict, threads: int, seed_offset: int = 0):
    params = dict(spec)
    family = params.pop("family")
    params["n_jobs"] = threads
    params["seed"] = params.get("seed", 20261205) + seed_offset
    if family == "lgb":
        return ArtifactLGBMClassifierV2(**params)
    if family == "xgb":
        return ArtifactXGBClassifierV2(**params)
    if family == "cat":
        return ArtifactCatBoostClassifierV2(**params)
    raise ValueError(f"Unknown family: {family}")


def get_specs(include_cat: bool = False) -> dict:
    specs = {
        "lgb_v2_d2": {
            "family": "lgb",
            "rounds": 2400,
            "max_depth": 2,
            "num_leaves": 4,
            "min_data_in_leaf": 300,
            "lambda_l2": 30.0,
            "lambda_l1": 1.0,
            "max_bin": 1023,
            "learning_rate": 0.025,
            "feature_fraction": 0.55,
            "bagging_fraction": 0.85,
            "te_smoothing": 150.0,
            "te_folds": 5,
            "source_path": str(SOURCE),
            "seed": 20261205,
        },
        "lgb_v2_d3": {
            "family": "lgb",
            "rounds": 2200,
            "max_depth": 3,
            "num_leaves": 7,
            "min_data_in_leaf": 350,
            "lambda_l2": 40.0,
            "lambda_l1": 2.0,
            "max_bin": 1023,
            "learning_rate": 0.025,
            "feature_fraction": 0.55,
            "bagging_fraction": 0.85,
            "te_smoothing": 150.0,
            "te_folds": 5,
            "source_path": str(SOURCE),
            "seed": 20261206,
        },
        "xgb_v2_d3": {
            "family": "xgb",
            "rounds": 2000,
            "max_depth": 3,
            "min_child_weight": 8.0,
            "reg_lambda": 25.0,
            "reg_alpha": 1.0,
            "max_bin": 1024,
            "learning_rate": 0.025,
            "colsample_bytree": 0.55,
            "subsample": 0.85,
            "te_smoothing": 150.0,
            "te_folds": 5,
            "source_path": str(SOURCE),
            "seed": 20261207,
        },
    }
    if include_cat:
        specs["cat_v2_ctr2"] = {
            "family": "cat",
            "rounds": 1800,
            "depth": 5,
            "learning_rate": 0.04,
            "l2_leaf_reg": 20.0,
            "border_count": 254,
            "max_ctr_complexity": 2,
            "subsample": 0.85,
            "seed": 20261208,
        }
    return specs


def fit_simplex_auc_weights(M: np.ndarray, y: np.ndarray, init_w: np.ndarray) -> np.ndarray:
    w = init_w.astype(np.float64).copy()
    w /= w.sum()
    best_auc = roc_auc_score(y, M @ w)
    for step in (0.10, 0.05, 0.02, 0.01):
        improved = True
        while improved:
            improved = False
            for i in range(len(w)):
                for delta in (step, -step):
                    cand = w.copy()
                    cand[i] = max(0.0, cand[i] + delta)
                    if cand.sum() <= 0:
                        continue
                    cand /= cand.sum()
                    auc = roc_auc_score(y, M @ cand)
                    if auc > best_auc + 1e-8:
                        best_auc = auc
                        w = cand
                        improved = True
    return w


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--include-cat", action="store_true")
    parser.add_argument("--full-seeds", type=int, default=2)
    parser.add_argument("--cv-only", action="store_true")
    args = parser.parse_args()

    specs = get_specs(include_cat=args.include_cat)
    plan = {
        "pipeline": "artifact_boost_v2",
        "specs": specs,
        "threads": args.threads,
        "full_seeds": args.full_seeds,
        "code_sha256": sha256_file(ROOT / "artifact_boost_v2.py"),
    }
    run_id = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()[:12]
    out_dir = OUT_ROOT / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "plan.json", plan)
    print("OUTPUT DIR:", out_dir, flush=True)

    train = pd.read_csv(ROOT / "train.csv")
    features = [c for c in train.columns if c not in ("id", "is_fraud")]
    X = train[features].copy()
    for c in X.select_dtypes("bool"):
        X[c] = X[c].astype("int8")
    y = train["is_fraud"].to_numpy(dtype=np.int8)

    # Align exact 3 development folds from saved prior
    prior_df = pd.read_csv(
        PRIOR_STRUCTURED / "oof_predictions.csv",
        usecols=["id", "is_fraud", "fold", "highres_lgb_alone", "highres_lgb_ebm50"],
    )
    dev_idx = pd.Index(train["id"]).get_indexer(prior_df["id"])
    assert (dev_idx >= 0).all()
    np.testing.assert_array_equal(y[dev_idx], prior_df["is_fraud"].to_numpy())
    folds = prior_df["fold"].to_numpy()
    yd = y[dev_idx]

    # Load v1 artifact OOFs aligned to prior_df['id']
    z_v1 = np.load(PRIOR_ARTIFACTS_V1 / "oof_predictions.npz")
    idx_v1 = pd.Index(z_v1["ids"]).get_indexer(prior_df["id"])
    assert (idx_v1 >= 0).all()

    prior_highres = prior_df["highres_lgb_ebm50"].to_numpy()
    highres_lgb = prior_df["highres_lgb_alone"].to_numpy()
    old_ebm_logit = 2.0 * to_logit(prior_highres) - to_logit(highres_lgb)
    bag_v1 = z_v1["bag"][idx_v1]
    v1_champ = expit(0.65 * to_logit(prior_highres) + 0.35 * to_logit(bag_v1))

    print(f"Reference prior_highres OOF : {roc_auc_score(yd, prior_highres):.10f}", flush=True)
    print(f"Reference v1 bag_w35 OOF    : {roc_auc_score(yd, v1_champ):.10f}", flush=True)

    oof_preds = {
        "prior_highres": prior_highres,
        "bag_v1": bag_v1,
        "v1_champ": v1_champ,
    }
    timings = []

    for name, spec in specs.items():
        p_oof = np.empty(len(dev_idx), dtype=np.float64)
        for fold in (1, 2, 3):
            val_mask = folds == fold
            tr_rows = dev_idx[~val_mask]
            va_rows = dev_idx[val_mask]
            cache_npz = out_dir / f"{name}_fold{fold}.npz"
            cache_mdl = out_dir / f"{name}_fold{fold}.joblib"
            t0 = time.monotonic()
            if cache_npz.exists():
                z = np.load(cache_npz)
                np.testing.assert_array_equal(z["ids"], prior_df["id"].to_numpy()[val_mask])
                p = check_probs(z["p"], val_mask.sum())
                print(f"[CACHE] {name} fold {fold}", flush=True)
            else:
                print(f"[TRAIN] {name} fold {fold} ({len(tr_rows):,} rows)", flush=True)
                model = build_model(name, spec, args.threads)
                with threadpool_limits(args.threads):
                    model.fit(X.iloc[tr_rows], y[tr_rows])
                    p = check_probs(model.predict_proba(X.iloc[va_rows])[:, 1], val_mask.sum())
                joblib.dump(model, cache_mdl, compress=3)
                np.savez_compressed(cache_npz, ids=prior_df["id"].to_numpy()[val_mask], p=p)
                del model
                gc.collect()
            p_oof[val_mask] = p
            dt = time.monotonic() - t0
            f_auc = roc_auc_score(yd[val_mask], p)
            timings.append({"name": name, "fold": fold, "auc": f_auc, "seconds": round(dt, 1)})
            write_json(out_dir / "progress.json", timings)
            print(f"  -> {name} fold {fold} AUC={f_auc:.10f} ({dt:.1f}s)", flush=True)
        oof_preds[name] = p_oof
        print(f"==> {name} FULL OOF AUC={roc_auc_score(yd, p_oof):.10f}", flush=True)

    # Equal-weight bag of all v2 models
    v2_names = list(specs.keys())
    bag_v2_logit = np.mean([to_logit(oof_preds[n]) for n in v2_names], axis=0)
    oof_preds["bag_v2"] = expit(bag_v2_logit)
    print(f"==> bag_v2 ALONE OOF AUC={roc_auc_score(yd, oof_preds['bag_v2']):.10f}", flush=True)

    # Pre-declared fixed candidates (no weight fitting on OOF)
    candidates = {
        "prior_highres": prior_highres,
        "v1_champ": v1_champ,
        "bag_v2_alone": oof_preds["bag_v2"],
    }
    recipes = {
        "prior_highres": {"type": "fixed", "weights": {"prior_highres": 1.0}},
        "v1_champ": {"type": "fixed", "weights": {"prior_highres": 0.65, "bag_v1": 0.35}},
        "bag_v2_alone": {"type": "fixed", "weights": {n: 1.0 / len(v2_names) for n in v2_names}},
    }

    # Blend v2 models & bag_v2 with prior_highres and with v1_champ
    for w in (0.20, 0.35, 0.50, 0.65):
        key_p = f"bag_v2_prior_w{int(w*100)}"
        candidates[key_p] = expit((1.0 - w) * to_logit(prior_highres) + w * bag_v2_logit)
        recipes[key_p] = {
            "type": "fixed",
            "weights": {"prior_highres": 1.0 - w, **{n: w / len(v2_names) for n in v2_names}},
        }

        key_v = f"bag_v2_v1champ_w{int(w*100)}"
        candidates[key_v] = expit((1.0 - w) * to_logit(v1_champ) + w * bag_v2_logit)
        recipes[key_v] = {
            "type": "fixed",
            "weights": {
                "prior_highres": (1.0 - w) * 0.65,
                "bag_v1": (1.0 - w) * 0.35,
                **{n: w / len(v2_names) for n in v2_names},
            },
        }

    # Nested 3-fold CV Direct AUC Simplex Optimization over [prior_highres, bag_v1, *v2_names]
    opt_members = ["prior_highres", "bag_v1"] + v2_names
    M_opt = np.column_stack([to_logit(oof_preds[m]) for m in opt_members])
    nested_opt = np.empty(len(yd), dtype=np.float64)
    fold_weights = []
    init_w = np.array([0.45, 0.20] + [0.35 / len(v2_names)] * len(v2_names))
    for fold in (1, 2, 3):
        tr, va = folds != fold, folds == fold
        w_f = fit_simplex_auc_weights(M_opt[tr], yd[tr], init_w)
        fold_weights.append(w_f)
        nested_opt[va] = expit(M_opt[va] @ w_f)
    avg_opt_w = np.mean(fold_weights, axis=0)
    avg_opt_w /= avg_opt_w.sum()
    candidates["nested_auc_opt"] = nested_opt
    recipes["nested_auc_opt"] = {
        "type": "nested_auc_opt",
        "weights": {m: float(w) for m, w in zip(opt_members, avg_opt_w)},
    }

    # Rank all candidates vs v1_champ (0.947927)
    champ_auc = roc_auc_score(yd, v1_champ)
    champ_folds = [roc_auc_score(yd[folds == f], v1_champ[folds == f]) for f in (1, 2, 3)]
    rows = []
    for cname, p in candidates.items():
        auc = roc_auc_score(yd, p)
        fs = [roc_auc_score(yd[folds == f], p[folds == f]) for f in (1, 2, 3)]
        wins = sum(a > b for a, b in zip(fs, champ_folds))
        rows.append(
            {
                "name": cname,
                "oof_auc": auc,
                "gain_vs_v1_champ": auc - champ_auc,
                "gain_vs_prior": auc - roc_auc_score(yd, prior_highres),
                "wins_vs_v1": wins,
                "eligible": bool(cname not in ("prior_highres", "v1_champ") and (auc - champ_auc) >= MIN_GAIN and wins >= 2),
                "fold_1_auc": fs[0],
                "fold_2_auc": fs[1],
                "fold_3_auc": fs[2],
            }
        )

    ranking = pd.DataFrame(rows).sort_values("oof_auc", ascending=False, kind="stable")
    ranking.to_csv(out_dir / "selection.csv", index=False)
    print("\n=== OOF SELECTION RANKING (vs v1_champ 0.947927) ===", flush=True)
    print(ranking.head(12).to_string(index=False), flush=True)
    print("\nNested AUC-opt average weights:", recipes["nested_auc_opt"]["weights"], flush=True)

    elig = ranking[ranking["eligible"]]
    selected = elig.iloc[0]["name"] if len(elig) else "v1_champ"
    best_oof = ranking.iloc[0]["name"]
    new_only = ranking[~ranking["name"].isin(["prior_highres", "v1_champ"])]
    experimental = new_only.iloc[0]["name"]

    np.savez_compressed(out_dir / "oof_predictions.npz", ids=prior_df["id"].to_numpy(), y=yd, fold=folds, **oof_preds)
    frozen = {
        "selected": selected,
        "best_oof": best_oof,
        "experimental": experimental,
        "recipes": recipes,
        "selection": rows,
    }
    write_json(out_dir / "selection_before_holdout.json", frozen)
    write_json(OUT_ROOT / "latest_run.json", {"directory": str(out_dir.relative_to(ROOT)), "status": "cv_complete"})

    if args.cv_only:
        return

    # --- HOLDOUT EVALUATION (frozen selection, no leakage) ---
    hold_idx = np.setdiff1d(np.arange(len(train)), dev_idx)
    old_hold = np.load(PRIOR_MAXIMIZE / "holdout_predictions.npz")
    h_map = pd.Index(old_hold["id"]).get_indexer(train["id"].to_numpy()[hold_idx])
    assert (h_map >= 0).all()
    np.testing.assert_array_equal(old_hold["y"][h_map], y[hold_idx])
    hold_scores = {"prior_highres": old_hold["prior_highres"][h_map]}

    # Compute bag_v1 holdout from saved v1 development models (no refitting!)
    v1_members = ["digits_d3", "encoded_d2", "encoded_d3", "source_encoded_d3"]
    v1_hold_cache = out_dir / "bag_v1_holdout.npz"
    if v1_hold_cache.exists():
        hold_scores["bag_v1"] = np.load(v1_hold_cache)["p"]
    else:
        v1_logits = []
        X_hold = X.iloc[hold_idx]
        for m in v1_members:
            mdl = joblib.load(PRIOR_ARTIFACTS_V1 / f"{m}_development.joblib")
            with threadpool_limits(args.threads):
                v1_logits.append(to_logit(mdl.predict_proba(X_hold)[:, 1]))
            del mdl
            gc.collect()
        hold_scores["bag_v1"] = expit(np.mean(v1_logits, axis=0))
        np.savez_compressed(v1_hold_cache, p=hold_scores["bag_v1"])

    # Fit v2 models on full development set -> predict holdout
    for name in v2_names:
        h_cache = out_dir / f"{name}_holdout.npz"
        if h_cache.exists():
            hold_scores[name] = np.load(h_cache)["p"]
            print(f"[CACHE] {name} holdout", flush=True)
        else:
            print(f"[TRAIN] {name} development ({len(dev_idx):,} rows) -> holdout", flush=True)
            mdl = build_model(name, specs[name], args.threads)
            with threadpool_limits(args.threads):
                mdl.fit(X.iloc[dev_idx], y[dev_idx])
                p_h = check_probs(mdl.predict_proba(X.iloc[hold_idx])[:, 1], len(hold_idx))
            hold_scores[name] = p_h
            np.savez_compressed(h_cache, p=p_h)
            del mdl
            gc.collect()
        print(f"  -> {name} holdout AUC={roc_auc_score(y[hold_idx], hold_scores[name]):.10f}", flush=True)

    # --- FULL-TRAIN MULTI-SEED BAGGING -> TEST PREDICTIONS ---
    test = pd.read_csv(ROOT / "test.csv")
    sample = pd.read_csv(ROOT / "sample_submission.csv")
    np.testing.assert_array_equal(test["id"].to_numpy(), sample["id"].to_numpy())
    Xt = test[features].copy()
    for c in Xt.select_dtypes("bool"):
        Xt[c] = Xt[c].astype("int8")

    test_prior = pd.read_csv(PRIOR_MAXIMIZE / "submission_best_oof.csv")["is_fraud"].to_numpy()
    test_v1_champ = pd.read_csv(PRIOR_ARTIFACTS_V1 / "submission_best_oof.csv")["is_fraud"].to_numpy()
    test_bag_v1 = expit((to_logit(test_v1_champ) - 0.65 * to_logit(test_prior)) / 0.35)
    test_scores = {
        "prior_highres": test_prior,
        "bag_v1": test_bag_v1,
    }

    for name in v2_names:
        t_cache = out_dir / f"{name}_test_s{args.full_seeds}.npz"
        if t_cache.exists():
            test_scores[name] = np.load(t_cache)["p"]
            print(f"[CACHE] {name} full-train test", flush=True)
        else:
            seed_logits = []
            for s in range(args.full_seeds):
                print(f"[TRAIN] {name} FULL ({len(train):,} rows) seed {s+1}/{args.full_seeds}", flush=True)
                mdl = build_model(name, specs[name], args.threads, seed_offset=s * 101)
                with threadpool_limits(args.threads):
                    mdl.fit(X, y)
                    p_t = check_probs(mdl.predict_proba(Xt)[:, 1], len(Xt))
                seed_logits.append(to_logit(p_t))
                if s == 0:
                    joblib.dump(mdl, out_dir / f"{name}_full_s0.joblib", compress=3)
                del mdl
                gc.collect()
            test_scores[name] = expit(np.mean(seed_logits, axis=0))
            np.savez_compressed(t_cache, p=test_scores[name])

    def apply_recipe(recipe_key: str, scores_map: dict) -> np.ndarray:
        wmap = recipes[recipe_key]["weights"]
        z = np.zeros_like(next(iter(scores_map.values())), dtype=np.float64)
        for m, w in wmap.items():
            if w > 0:
                z += w * to_logit(scores_map[m])
        return expit(z)

    holdout_rows = []
    outputs = {}
    for role, key in [("v1_champ", "v1_champ"), ("selected", selected), ("best_oof", best_oof), ("experimental", experimental)]:
        p_h = apply_recipe(key, hold_scores)
        h_auc = roc_auc_score(y[hold_idx], p_h)
        holdout_rows.append({"role": role, "candidate": key, "historical_holdout_auc": h_auc})
        if role != "v1_champ":
            sub = sample.copy()
            sub["is_fraud"] = check_probs(apply_recipe(key, test_scores), len(test))
            out_csv = out_dir / f"submission_{role}.csv"
            sub.to_csv(out_csv, index=False)
            outputs[role] = {
                "path": str(out_csv.relative_to(ROOT)),
                "candidate": key,
                "rows": len(sub),
                "sha256": sha256_file(out_csv),
            }

    # Copy best_oof submission to root for convenience
    best_csv = out_dir / "submission_best_oof.csv"
    root_copy = ROOT / "submission_artifacts_v2.csv"
    root_copy.write_bytes(best_csv.read_bytes())

    pd.DataFrame(holdout_rows).to_csv(out_dir / "holdout_results.csv", index=False)
    write_json(
        out_dir / "metrics.json",
        {**frozen, "holdout": holdout_rows, "outputs": outputs, "root_copy": str(root_copy.name)},
    )
    write_json(OUT_ROOT / "latest_run.json", {"directory": str(out_dir.relative_to(ROOT)), "status": "completed"})

    print("\n=== HISTORICAL HOLDOUT RESULTS ===", flush=True)
    print(pd.DataFrame(holdout_rows).to_string(index=False), flush=True)
    print("\n=== EXPORTED SUBMISSIONS ===", flush=True)
    print(json.dumps(outputs, indent=2), flush=True)
    print(f"Convenience copy saved to: {root_copy}", flush=True)


if __name__ == "__main__":
    main()
