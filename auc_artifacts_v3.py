"""Resumable 3-fold CV, holdout evaluation, and multi-seed Kaggle submission for Artifact Boost v3.

Compares directly against v2 champion (`bag_v2_prior_w50`, OOF 0.948490, Holdout 0.950380)
on the exact same 3 development folds and historical holdout split, with zero margin leakage.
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
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from artifact_boost_v2 import ArtifactCatBoostClassifierV2
from artifact_boost_v3 import (
    ArtifactLGBMClassifierV3,
    ArtifactXGBClassifierV3,
    ResidualXGBClassifierV3,
    build_unsupervised_freq_maps,
    to_logit,
)
from auc_artifacts_v2 import fit_simplex_auc_weights

ROOT = Path(__file__).resolve().parent
PRIOR_STRUCTURED = ROOT / "auc_structured" / "f43d71936320"
PRIOR_MAXIMIZE = ROOT / "auc_maximize" / "cb09d91d9aab"
PRIOR_V2 = ROOT / "auc_artifacts_v2" / "6dcf561c452a"
SOURCE = ROOT / "original_data" / "credit_card_fraud_2026.csv"
OUT_ROOT = ROOT / "auc_artifacts_v3"
MIN_GAIN = 0.00005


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


def get_specs(include_cat: bool = False) -> dict:
    specs = {
        "res_xgb_v3_d3": {
            "family": "res_xgb",
            "uses_margin": True,
            "rounds": 1200,
            "max_depth": 3,
            "min_child_weight": 10.0,
            "reg_lambda": 35.0,
            "reg_alpha": 2.0,
            "max_bin": 1024,
            "learning_rate": 0.02,
            "colsample_bytree": 0.50,
            "subsample": 0.85,
            "source_path": str(SOURCE),
            "seed": 20261210,
        },
        "xgb_v3_d2": {
            "family": "xgb",
            "uses_margin": False,
            "rounds": 2400,
            "max_depth": 2,
            "min_child_weight": 8.0,
            "reg_lambda": 25.0,
            "reg_alpha": 1.0,
            "max_bin": 1024,
            "learning_rate": 0.025,
            "colsample_bytree": 0.50,
            "subsample": 0.85,
            "source_path": str(SOURCE),
            "seed": 20261211,
        },
        "xgb_v3_d3": {
            "family": "xgb",
            "uses_margin": False,
            "rounds": 2200,
            "max_depth": 3,
            "min_child_weight": 8.0,
            "reg_lambda": 25.0,
            "reg_alpha": 1.0,
            "max_bin": 1024,
            "learning_rate": 0.025,
            "colsample_bytree": 0.50,
            "subsample": 0.85,
            "source_path": str(SOURCE),
            "seed": 20261212,
        },
        "lgb_v3_d2": {
            "family": "lgb",
            "uses_margin": False,
            "rounds": 2400,
            "max_depth": 2,
            "num_leaves": 4,
            "min_data_in_leaf": 320,
            "lambda_l2": 35.0,
            "lambda_l1": 1.5,
            "max_bin": 1023,
            "learning_rate": 0.025,
            "feature_fraction": 0.50,
            "bagging_fraction": 0.85,
            "source_path": str(SOURCE),
            "seed": 20261213,
        },
    }
    if include_cat:
        specs["cat_v3_ctr2"] = {
            "family": "cat",
            "uses_margin": False,
            "rounds": 1800,
            "depth": 5,
            "learning_rate": 0.04,
            "l2_leaf_reg": 20.0,
            "border_count": 254,
            "max_ctr_complexity": 2,
            "subsample": 0.85,
            "seed": 20261214,
        }
    return specs


def build_model(spec: dict, threads: int, unsup_freq_maps: dict, seed_offset: int = 0):
    params = dict(spec)
    family = params.pop("family")
    params.pop("uses_margin", None)
    params["n_jobs"] = threads
    params["seed"] = params.get("seed", 20261210) + seed_offset
    if family == "res_xgb":
        return ResidualXGBClassifierV3(**params, unsupervised_freq_maps=unsup_freq_maps)
    if family == "xgb":
        return ArtifactXGBClassifierV3(**params, unsupervised_freq_maps=unsup_freq_maps)
    if family == "lgb":
        return ArtifactLGBMClassifierV3(**params, unsupervised_freq_maps=unsup_freq_maps)
    if family == "cat":
        return ArtifactCatBoostClassifierV2(**params)
    raise ValueError(f"Unknown family: {family}")


def run_pipeline(threads: int = 4, include_cat: bool = False, full_seeds: int = 2, cv_only: bool = False):
    specs = get_specs(include_cat=include_cat)
    plan = {
        "pipeline": "artifact_boost_v3",
        "specs": specs,
        "threads": threads,
        "full_seeds": full_seeds,
        "code_sha256": sha256_file(ROOT / "artifact_boost_v3.py"),
    }
    run_id = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()[:12]
    out_dir = OUT_ROOT / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "plan.json", plan)
    print("OUTPUT DIR:", out_dir, flush=True)

    train = pd.read_csv(ROOT / "train.csv")
    test = pd.read_csv(ROOT / "test.csv")
    sample = pd.read_csv(ROOT / "sample_submission.csv")
    np.testing.assert_array_equal(test["id"].to_numpy(), sample["id"].to_numpy())

    features = [c for c in train.columns if c not in ("id", "is_fraud")]
    X = train[features].copy()
    Xt = test[features].copy()
    for c in X.select_dtypes("bool"):
        X[c] = X[c].astype("int8")
        Xt[c] = Xt[c].astype("int8")
    y = train["is_fraud"].to_numpy(dtype=np.int8)

    # Purely unlabeled exact-value frequency across train + test (~1M rows, zero labels)
    print("Computing unsupervised train+test frequency maps...", flush=True)
    unsup_freq = build_unsupervised_freq_maps([X, Xt])

    # Load aligned 3-fold OOF prior_highres & v2_champ
    prior_df = pd.read_csv(
        PRIOR_STRUCTURED / "oof_predictions.csv",
        usecols=["id", "is_fraud", "fold", "highres_lgb_ebm50"],
    )
    dev_idx = pd.Index(train["id"]).get_indexer(prior_df["id"])
    assert (dev_idx >= 0).all()
    np.testing.assert_array_equal(y[dev_idx], prior_df["is_fraud"].to_numpy())
    folds = prior_df["fold"].to_numpy()
    yd = y[dev_idx]

    prior_highres_dev = prior_df["highres_lgb_ebm50"].to_numpy()
    prior_margin_dev = to_logit(prior_highres_dev)

    # Load v2 champion OOF (`bag_v2_prior_w50`)
    z_v2 = np.load(PRIOR_V2 / "oof_predictions.npz")
    idx_v2 = pd.Index(z_v2["ids"]).get_indexer(prior_df["id"])
    assert (idx_v2 >= 0).all()
    bag_v2_dev = z_v2["bag_v2"][idx_v2]
    v2_champ_dev = expit(0.5 * prior_margin_dev + 0.5 * to_logit(bag_v2_dev))

    print(f"Reference prior_highres OOF : {roc_auc_score(yd, prior_highres_dev):.10f}", flush=True)
    print(f"Reference v2_champ OOF      : {roc_auc_score(yd, v2_champ_dev):.10f}", flush=True)

    # Historical holdout prior_highres (also used as out-of-sample margin for holdout rows in full-train!)
    hold_idx = np.setdiff1d(np.arange(len(train)), dev_idx)
    old_hold = np.load(PRIOR_MAXIMIZE / "holdout_predictions.npz")
    h_map = pd.Index(old_hold["id"]).get_indexer(train["id"].to_numpy()[hold_idx])
    assert (h_map >= 0).all()
    np.testing.assert_array_equal(old_hold["y"][h_map], y[hold_idx])
    prior_highres_hold = old_hold["prior_highres"][h_map]
    prior_margin_hold = to_logit(prior_highres_hold)

    # Out-of-sample prior margin for ALL 699,960 train rows (OOF on dev + Holdout on hold)
    prior_margin_full = np.empty(len(train), dtype=np.float64)
    prior_margin_full[dev_idx] = prior_margin_dev
    prior_margin_full[hold_idx] = prior_margin_hold

    oof_preds = {
        "prior_highres": prior_highres_dev,
        "v2_champ": v2_champ_dev,
    }
    timings = []

    for name, spec in specs.items():
        uses_margin = bool(spec.get("uses_margin", False))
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
                model = build_model(spec, threads, unsup_freq)
                with threadpool_limits(threads):
                    if uses_margin:
                        model.fit(X.iloc[tr_rows], y[tr_rows], base_margin=prior_margin_dev[~val_mask])
                        p = check_probs(
                            model.predict_proba(X.iloc[va_rows], base_margin=prior_margin_dev[val_mask])[:, 1],
                            val_mask.sum(),
                        )
                    else:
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

    v3_names = list(specs.keys())
    standalone_v3 = [n for n in v3_names if not specs[n].get("uses_margin", False)]
    bag_v3_standalone = expit(np.mean([to_logit(oof_preds[n]) for n in standalone_v3], axis=0))
    oof_preds["bag_v3_standalone"] = bag_v3_standalone

    # Pre-declared candidates
    candidates = {
        "prior_highres": prior_highres_dev,
        "v2_champ": v2_champ_dev,
        "res_xgb_v3_alone": oof_preds["res_xgb_v3_d3"],
        "bag_v3_standalone_alone": bag_v3_standalone,
    }
    recipes = {
        "prior_highres": {"weights": {"prior_highres": 1.0}},
        "v2_champ": {"weights": {"v2_champ": 1.0}},
        "res_xgb_v3_alone": {"weights": {"res_xgb_v3_d3": 1.0}},
        "bag_v3_standalone_alone": {"weights": {n: 1.0 / len(standalone_v3) for n in standalone_v3}},
    }

    # 1. Fixed blends of standalone v3 bag with prior_highres
    for w in (0.40, 0.50, 0.60):
        k = f"bag_v3_prior_w{int(w*100)}"
        candidates[k] = expit((1.0 - w) * prior_margin_dev + w * to_logit(bag_v3_standalone))
        recipes[k] = {"weights": {"prior_highres": 1.0 - w, **{n: w / len(standalone_v3) for n in standalone_v3}}}

    # 2. Fixed blends combining res_xgb_v3_d3 + bag_v3_standalone + prior_highres
    for w_res, w_v3, w_p in [(0.35, 0.35, 0.30), (0.50, 0.25, 0.25), (0.25, 0.45, 0.30)]:
        k = f"v3_combo_r{int(w_res*100)}_s{int(w_v3*100)}_p{int(w_p*100)}"
        candidates[k] = expit(
            w_res * to_logit(oof_preds["res_xgb_v3_d3"])
            + w_v3 * to_logit(bag_v3_standalone)
            + w_p * prior_margin_dev
        )
        recipes[k] = {
            "weights": {
                "res_xgb_v3_d3": w_res,
                "prior_highres": w_p,
                **{n: w_v3 / len(standalone_v3) for n in standalone_v3},
            }
        }

    # 3. Fixed blends of v3 ensemble with v2_champ
    v3_core_logit = 0.5 * to_logit(oof_preds["res_xgb_v3_d3"]) + 0.5 * to_logit(bag_v3_standalone)
    for w in (0.35, 0.50, 0.65):
        k = f"v3_plus_v2champ_w{int(w*100)}"
        candidates[k] = expit((1.0 - w) * to_logit(v2_champ_dev) + w * v3_core_logit)
        recipes[k] = {
            "weights": {
                "v2_champ": 1.0 - w,
                "res_xgb_v3_d3": w * 0.5,
                **{n: (w * 0.5) / len(standalone_v3) for n in standalone_v3},
            }
        }

    # 4. Nested 3-fold CV Direct ROC-AUC Simplex Optimization
    opt_members = ["prior_highres", "v2_champ"] + v3_names
    M_opt = np.column_stack([to_logit(oof_preds[m]) for m in opt_members])
    nested_opt = np.empty(len(yd), dtype=np.float64)
    fold_w = []
    init_w = np.array([0.25, 0.25] + [0.50 / len(v3_names)] * len(v3_names))
    for fold in (1, 2, 3):
        tr, va = folds != fold, folds == fold
        wf = fit_simplex_auc_weights(M_opt[tr], yd[tr], init_w)
        fold_w.append(wf)
        nested_opt[va] = expit(M_opt[va] @ wf)
    avg_w = np.mean(fold_w, axis=0)
    avg_w /= avg_w.sum()
    candidates["nested_auc_opt"] = nested_opt
    recipes["nested_auc_opt"] = {"weights": {m: float(w) for m, w in zip(opt_members, avg_w)}}

    # Rank vs v2_champ (0.948490)
    v2_auc = roc_auc_score(yd, v2_champ_dev)
    v2_folds = [roc_auc_score(yd[folds == f], v2_champ_dev[folds == f]) for f in (1, 2, 3)]
    rows = []
    for cname, p in candidates.items():
        auc = roc_auc_score(yd, p)
        fs = [roc_auc_score(yd[folds == f], p[folds == f]) for f in (1, 2, 3)]
        wins = sum(a > b for a, b in zip(fs, v2_folds))
        rows.append(
            {
                "name": cname,
                "oof_auc": auc,
                "gain_vs_v2_champ": auc - v2_auc,
                "wins_vs_v2": wins,
                "eligible": bool(cname not in ("prior_highres", "v2_champ") and (auc - v2_auc) >= MIN_GAIN and wins >= 2),
                "fold_1_auc": fs[0],
                "fold_2_auc": fs[1],
                "fold_3_auc": fs[2],
            }
        )

    ranking = pd.DataFrame(rows).sort_values("oof_auc", ascending=False, kind="stable")
    ranking.to_csv(out_dir / "selection.csv", index=False)
    print("\n=== OOF SELECTION RANKING (vs v2_champ 0.948490) ===", flush=True)
    print(ranking.head(12).to_string(index=False), flush=True)
    print("\nNested AUC-opt average weights:", recipes["nested_auc_opt"]["weights"], flush=True)

    elig = ranking[ranking["eligible"]]
    selected = elig.iloc[0]["name"] if len(elig) else "v2_champ"
    best_oof = ranking.iloc[0]["name"]
    experimental = ranking[~ranking["name"].isin(["prior_highres", "v2_champ"])].iloc[0]["name"]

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

    if cv_only:
        return out_dir, ranking, None

    # --- HOLDOUT EVALUATION ---
    # Reconstruct v2_champ holdout from saved v2 holdout caches (no refits!)
    v2_h_logits = [
        to_logit(np.load(PRIOR_V2 / f"{m}_holdout.npz")["p"]) for m in ("lgb_v2_d2", "lgb_v2_d3", "xgb_v2_d3")
    ]
    v2_champ_hold = expit(0.5 * prior_margin_hold + 0.5 * np.mean(v2_h_logits, axis=0))

    hold_scores = {
        "prior_highres": prior_highres_hold,
        "v2_champ": v2_champ_hold,
    }
    for name in v3_names:
        uses_margin = bool(specs[name].get("uses_margin", False))
        h_cache = out_dir / f"{name}_holdout.npz"
        if h_cache.exists():
            hold_scores[name] = np.load(h_cache)["p"]
            print(f"[CACHE] {name} holdout", flush=True)
        else:
            print(f"[TRAIN] {name} development ({len(dev_idx):,} rows) -> holdout", flush=True)
            mdl = build_model(specs[name], threads, unsup_freq)
            with threadpool_limits(threads):
                if uses_margin:
                    mdl.fit(X.iloc[dev_idx], y[dev_idx], base_margin=prior_margin_dev)
                    p_h = check_probs(
                        mdl.predict_proba(X.iloc[hold_idx], base_margin=prior_margin_hold)[:, 1], len(hold_idx)
                    )
                else:
                    mdl.fit(X.iloc[dev_idx], y[dev_idx])
                    p_h = check_probs(mdl.predict_proba(X.iloc[hold_idx])[:, 1], len(hold_idx))
            hold_scores[name] = p_h
            np.savez_compressed(h_cache, p=p_h)
            del mdl
            gc.collect()
        print(f"  -> {name} holdout AUC={roc_auc_score(y[hold_idx], hold_scores[name]):.10f}", flush=True)

    # --- FULL-TRAIN MULTI-SEED BAGGING -> TEST PREDICTIONS ---
    test_prior = pd.read_csv(PRIOR_MAXIMIZE / "submission_best_oof.csv")["is_fraud"].to_numpy()
    test_prior_margin = to_logit(test_prior)
    test_v2_champ = pd.read_csv(PRIOR_V2 / "submission_best_oof.csv")["is_fraud"].to_numpy()

    test_scores = {
        "prior_highres": test_prior,
        "v2_champ": test_v2_champ,
    }
    for name in v3_names:
        uses_margin = bool(specs[name].get("uses_margin", False))
        t_cache = out_dir / f"{name}_test_s{full_seeds}.npz"
        if t_cache.exists():
            test_scores[name] = np.load(t_cache)["p"]
            print(f"[CACHE] {name} full-train test", flush=True)
        else:
            seed_logits = []
            for s in range(full_seeds):
                print(f"[TRAIN] {name} FULL ({len(train):,} rows) seed {s+1}/{full_seeds}", flush=True)
                mdl = build_model(specs[name], threads, unsup_freq, seed_offset=s * 101)
                with threadpool_limits(threads):
                    if uses_margin:
                        mdl.fit(X, y, base_margin=prior_margin_full)
                        p_t = check_probs(mdl.predict_proba(Xt, base_margin=test_prior_margin)[:, 1], len(Xt))
                    else:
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
    for role, key in [("v2_champ", "v2_champ"), ("selected", selected), ("best_oof", best_oof), ("experimental", experimental)]:
        p_h = apply_recipe(key, hold_scores)
        h_auc = roc_auc_score(y[hold_idx], p_h)
        holdout_rows.append({"role": role, "candidate": key, "historical_holdout_auc": h_auc})
        if role != "v2_champ":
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

    best_csv = out_dir / "submission_best_oof.csv"
    root_copy = ROOT / "submission_artifacts_v3.csv"
    root_copy.write_bytes(best_csv.read_bytes())

    holdout_df = pd.DataFrame(holdout_rows)
    holdout_df.to_csv(out_dir / "holdout_results.csv", index=False)
    write_json(
        out_dir / "metrics.json",
        {**frozen, "holdout": holdout_rows, "outputs": outputs, "root_copy": str(root_copy.name)},
    )
    write_json(OUT_ROOT / "latest_run.json", {"directory": str(out_dir.relative_to(ROOT)), "status": "completed"})

    print("\n=== HISTORICAL HOLDOUT RESULTS ===", flush=True)
    print(holdout_df.to_string(index=False), flush=True)
    print(f"\nConvenience copy saved to: {root_copy}", flush=True)
    return out_dir, ranking, holdout_df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--include-cat", action="store_true")
    parser.add_argument("--full-seeds", type=int, default=2)
    parser.add_argument("--cv-only", action="store_true")
    args = parser.parse_args()
    run_pipeline(
        threads=args.threads,
        include_cat=args.include_cat,
        full_seeds=args.full_seeds,
        cv_only=args.cv_only,
    )


if __name__ == "__main__":
    main()
