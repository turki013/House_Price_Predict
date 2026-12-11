"""The ONE training entry point: `python train.py`.

What it does, in order:
1. Loads data through ``data.split_frame`` (dedup before split, near-duplicate
   groups, GroupShuffleSplit held-out test).
2. Evaluates the candidate ladder (dummy, ridge, GBR, HGB, relative/anchored
   GBR) with grouped 5-fold CV on the TRAINING set only (out-of-fold preds).
3. Tunes HGB with RandomizedSearchCV on the same grouped folds. Note: the
   tuned model's OOF score reuses the folds that selected its hyper-parameters,
   so it is slightly optimistic; that is stated in the results, and the
   champion rule below does not rely on a hair-thin margin.
4. Selects the champion by CV mean |log error| among ALL candidates
   (including the relative model, which the previous version evaluated but
   could never select), and reports paired OOF comparisons vs the champion.
5. Calibrates a 90% split-conformal prediction interval on the champion's
   out-of-fold log residuals (training data only).
6. Touches the held-out test once: metrics + bootstrap CIs for every
   candidate, paired comparisons vs the champion, and the interval's
   empirical coverage on the test set.
7. Fits the champion on all training rows and saves
   ``house_price_model.joblib`` (local only, gitignored) plus
   ``reports/results.json`` and ``reports/data_audit.md``.

The held-out test was consulted in earlier rounds of this project when
hyper-parameters were first chosen, so it is not a pristine holdout; CV on
the training set is the primary selection evidence.
"""
from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.model_selection import RandomizedSearchCV

from aqar_benchmark_mapper import AqarBenchmarkMapper
from data import DATA_PATH, cv_splits, file_sha256, split_frame
from dstk.explog import log_experiment
from dstk.stats import bootstrap_ci, paired_comparison
from modeling import (
    HGB_SEARCH_SPACE,
    RANDOM_STATE,
    abs_log_error,
    candidates,
    conformal_quantile,
    interval_coverage,
    model_input_cols,
    price_metrics,
)

ROOT = Path(__file__).resolve().parent
REPORTS_DIR = ROOT / "reports"
EXPLOG_PATH = str(REPORTS_DIR / "experiments.jsonl")
RESULTS_PATH = REPORTS_DIR / "results.json"
CONFORMAL_LEVEL = 0.90


def cv_oof_predictions(model, X: pd.DataFrame, y_log: np.ndarray, cv) -> np.ndarray:
    """Out-of-fold log-price predictions over grouped folds."""
    oof = np.full(len(y_log), np.nan)
    for tr_idx, val_idx in cv:
        m = clone(model).fit(X.iloc[tr_idx], y_log[tr_idx])
        oof[val_idx] = m.predict(X.iloc[val_idx])
    assert np.isfinite(oof).all(), "every training row must get exactly one OOF prediction"
    return oof


def _audit_markdown(audit_df: pd.DataFrame) -> str:
    cols = list(audit_df.columns)
    lines = ["| " + " | ".join(cols) + " |",
             "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in audit_df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def run_experiments() -> dict:
    REPORTS_DIR.mkdir(exist_ok=True)
    print("=" * 60)
    print("1. Data + strict group split")
    print("=" * 60)
    split = split_frame()
    train_df, test_df = split.train, split.test
    mapper = AqarBenchmarkMapper()
    audit_df = split.audit.to_frame()
    (REPORTS_DIR / "data_audit.md").write_text(_audit_markdown(audit_df), encoding="utf-8")
    print(audit_df.to_string(index=False))
    print(f"train={len(train_df)} test={len(test_df)} "
          f"train_groups={train_df['group_id'].nunique()} test_groups={test_df['group_id'].nunique()} "
          f"group_overlap={len(set(train_df['group_id']) & set(test_df['group_id']))}")

    cv = cv_splits(train_df)
    cols = model_input_cols("v2")
    X_train, X_test = train_df[cols], test_df[cols]
    y_train = np.log(train_df["price"].to_numpy(float))
    price_train = train_df["price"].to_numpy(float)
    price_test = test_df["price"].to_numpy(float)

    print("\n" + "=" * 60)
    print("2. Candidate ladder, grouped 5-fold CV (train only)")
    print("=" * 60)
    if Path(EXPLOG_PATH).exists():
        Path(EXPLOG_PATH).unlink()

    cand = candidates("v2", mapper=mapper)
    cv_results, oof_log = {}, {}
    for name, model in cand.items():
        oof_log[name] = cv_oof_predictions(model, X_train, y_train, cv)
        m = price_metrics(price_train, np.exp(oof_log[name]))
        cv_results[name] = m
        print(f"{name:16s} MAPE={m['MAPE_pct']:.2f}% MdAPE={m['MdAPE_pct']:.2f}% "
              f"mean|log err|={m['mean_abs_log_error']:.4f} R2log={m['R2_log_price']:.4f}")

    print("\n" + "=" * 60)
    print("3. HGB hyperparameter search (same grouped folds)")
    print("=" * 60)
    search = RandomizedSearchCV(
        cand["hgb"], param_distributions=HGB_SEARCH_SPACE, n_iter=25, cv=cv,
        scoring="neg_mean_absolute_error", random_state=RANDOM_STATE, n_jobs=-1)
    search.fit(X_train, y_train)
    cand["hgb_tuned"] = search.best_estimator_
    print("best HGB params:", search.best_params_)
    oof_log["hgb_tuned"] = cv_oof_predictions(cand["hgb_tuned"], X_train, y_train, cv)
    cv_results["hgb_tuned"] = price_metrics(price_train, np.exp(oof_log["hgb_tuned"]))
    m = cv_results["hgb_tuned"]
    print(f"{'hgb_tuned':16s} MAPE={m['MAPE_pct']:.2f}% MdAPE={m['MdAPE_pct']:.2f}% "
          f"mean|log err|={m['mean_abs_log_error']:.4f} (OOF reuses search folds: optimistic)")

    # Experiment log with honest bootstrap CIs on OOF absolute percentage error.
    dummy_loss = abs_log_error(price_train, np.exp(oof_log["dummy_median"]))
    for name, m in cv_results.items():
        apes = np.abs(np.exp(oof_log[name]) - price_train) / price_train * 100
        _, lo, hi = bootstrap_ci(apes, np.mean, n_boot=2000)
        loss = abs_log_error(price_train, np.exp(oof_log[name]))
        verdict = ("baseline" if name == "dummy_median"
                   else paired_comparison(loss, dummy_loss)["verdict"])
        log_experiment(
            EXPLOG_PATH, id=f"CV_{name}",
            hypothesis=f"Candidate ladder evaluation for {name}",
            change=f"Model architecture: {name}",
            rows=f"train CV n={len(train_df)} across 5 grouped folds",
            metric="MAPE_pct", value=m["MAPE_pct"], ci_lo=lo, ci_hi=hi,
            baseline_value=cv_results["dummy_median"]["MAPE_pct"],
            paired_verdict=verdict, decision="candidate")

    print("\n" + "=" * 60)
    print("4. Champion selection (CV mean |log error|, all candidates)")
    print("=" * 60)
    ranked = sorted(cv_results, key=lambda n: cv_results[n]["mean_abs_log_error"])
    champion_name = ranked[0]
    champ_loss_oof = abs_log_error(price_train, np.exp(oof_log[champion_name]))
    paired_cv = {}
    for name in ranked[1:]:
        pw = paired_comparison(champ_loss_oof,
                               abs_log_error(price_train, np.exp(oof_log[name])))
        paired_cv[f"{champion_name}_vs_{name}"] = pw
        print(f"{champion_name} vs {name:16s} verdict={pw['verdict']} "
              f"median_diff={pw['median_diff']:.5f} CI=({pw['ci'][0]:.5f},{pw['ci'][1]:.5f}) "
              f"wilcoxon_p={pw['wilcoxon_p']:.4g}")
    print(f"Champion: {champion_name} "
          f"(CV mean|log err|={cv_results[champion_name]['mean_abs_log_error']:.4f}, "
          f"runner-up {ranked[1]}={cv_results[ranked[1]]['mean_abs_log_error']:.4f})")

    # Conformal interval from champion OOF residuals (training data only).
    q_log = conformal_quantile(np.abs(y_train - oof_log[champion_name]), CONFORMAL_LEVEL)
    conformal = {
        "level": CONFORMAL_LEVEL,
        "q_log": q_log,
        "n_calibration": int(len(train_df)),
        "method": "split-conformal on grouped-CV out-of-fold |log residuals| (train only)",
        "oof_coverage": interval_coverage(price_train, np.exp(oof_log[champion_name]), q_log),
    }
    print(f"Conformal {CONFORMAL_LEVEL:.0%} interval: q_log={q_log:.4f} "
          f"(pred x{np.exp(-q_log):.3f} .. x{np.exp(q_log):.3f}), "
          f"OOF coverage={conformal['oof_coverage']['coverage']:.3f}")

    print("\n" + "=" * 60)
    print("5. Held-out test (touched once, all candidates)")
    print("=" * 60)
    test_results, test_preds = {}, {}
    for name, model in cand.items():
        fitted = clone(model).fit(X_train, y_train)
        pred = np.exp(fitted.predict(X_test))
        test_preds[name] = pred
        metrics = price_metrics(price_test, pred)
        apes = np.abs(pred - price_test) / price_test * 100
        _, mape_lo, mape_hi = bootstrap_ci(apes, np.mean, n_boot=2000)
        _, mdape_lo, mdape_hi = bootstrap_ci(apes, np.median, n_boot=2000)
        metrics["MAPE_ci"] = [round(mape_lo, 2), round(mape_hi, 2)]
        metrics["MdAPE_ci"] = [round(mdape_lo, 2), round(mdape_hi, 2)]
        test_results[name] = metrics
        print(f"{name:16s} MAPE={metrics['MAPE_pct']:.2f}% [{mape_lo:.2f},{mape_hi:.2f}] "
              f"MdAPE={metrics['MdAPE_pct']:.2f}% R2log={metrics['R2_log_price']:.4f} "
              f"MAE={metrics['MAE_SAR']:,.0f}")

    champ_loss_test = abs_log_error(price_test, test_preds[champion_name])
    paired_test = {}
    for name, pred in test_preds.items():
        if name == champion_name:
            continue
        pw = paired_comparison(champ_loss_test, abs_log_error(price_test, pred))
        paired_test[f"{champion_name}_vs_{name}"] = pw
        print(f"test paired {champion_name} vs {name}: {pw['verdict']} "
              f"(p={pw['wilcoxon_p']:.4g}, median_diff={pw['median_diff']:.5f})")

    conformal["test_coverage"] = interval_coverage(
        price_test, test_preds[champion_name], q_log)
    print(f"Interval coverage on held-out test: "
          f"{conformal['test_coverage']['coverage']:.3f} "
          f"(target {CONFORMAL_LEVEL:.2f}, n={len(price_test)})")

    # Champion subgroup check: districts with a direct Aqar anchor vs imputed.
    bm_test = mapper.benchmarks_frame(test_df["neighborhood"], test_df["size"])
    subgroups = {}
    for label, mask in (("direct_anchor", ~bm_test["is_imputed"].to_numpy(bool)),
                        ("imputed_anchor", bm_test["is_imputed"].to_numpy(bool))):
        if mask.sum():
            subgroups[label] = price_metrics(price_test[mask], test_preds[champion_name][mask])
            print(f"champion test {label}: n={int(mask.sum())} "
                  f"MAPE={subgroups[label]['MAPE_pct']:.2f}%")

    print("\n" + "=" * 60)
    print("6. Fit champion on all training rows + save artifact")
    print("=" * 60)
    champion_pipeline = clone(cand[champion_name]).fit(X_train, y_train)
    artifact = {
        "pipeline": champion_pipeline,
        "feature_set": "v2",
        "feature_cols": cols,
        "target": "log(price)",
        "champion_name": champion_name,
        "n_train": len(train_df),
        "n_test": len(test_df),
        "test_metrics": test_results[champion_name],
        "conformal": conformal,
        "data_sha256": file_sha256(DATA_PATH),
        "environment": {"python": platform.python_version(),
                        "scikit_learn": sklearn.__version__,
                        "pandas": pd.__version__, "numpy": np.__version__},
    }
    joblib.dump(artifact, ROOT / "house_price_model.joblib")

    payload = {
        "champion_name": champion_name,
        "selection_rule": "lowest grouped-CV mean |log error| among all candidates (train only)",
        "n_train": len(train_df), "n_test": len(test_df),
        "feature_set": "v2", "feature_count": len(cols),
        "cv_results": cv_results,
        "paired_cv_vs_champion": paired_cv,
        "test_results": test_results,
        "paired_test_vs_champion": paired_test,
        "champion_test_subgroups": subgroups,
        "conformal": conformal,
        "hgb_best_params": {k: (float(v) if isinstance(v, float) else v)
                            for k, v in search.best_params_.items()},
        "notes": [
            "hgb_tuned OOF score reuses the folds that selected its hyper-parameters (optimistic).",
            "Held-out test was consulted in earlier project rounds; not a pristine holdout.",
            "Conformal interval calibrated on training OOF residuals only; test coverage is a check, not calibration.",
        ],
    }
    RESULTS_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {RESULTS_PATH} and house_price_model.joblib (local only)")
    return payload


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    run_experiments()
