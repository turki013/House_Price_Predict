"""Shared inference path used by the API, the CLI example and the notebook.

One function, ``predict_property``, so serving can never drift from the
feature extraction used in training (``features.extract_features``).

Prices: the model estimates the 2015-16 asking-price level it was trained on.
The 2026 figure multiplies that by the Aqar index growth ratio for the
(district, size bucket). That scaling is an assumption, not something the
model learned: on 45 live listings it over-estimated by ~+14-17% (median),
so treat the 2026 number as an upper-leaning estimate. The prediction
interval is conformal-calibrated on held-out 2015-16 data; it does NOT
include uncertainty in the 2026 growth ratio.
"""
from __future__ import annotations

import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from aqar_benchmark_mapper import AqarBenchmarkMapper
from features import extract_features

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "house_price_model.joblib"


class ModelNotTrainedError(RuntimeError):
    """Raised when the model artifact has not been built yet (run train.py)."""


def load_artifact(path: Path = MODEL_PATH) -> dict:
    if not Path(path).exists():
        raise ModelNotTrainedError(
            f"Model artifact not found at {path}. Run `python train.py` first."
        )
    return joblib.load(path)


def predict_property(artifact: dict, mapper: AqarBenchmarkMapper, *,
                     size: float, district: str, bedrooms=None, bathrooms=None,
                     title: str = "", details: str = "") -> dict:
    feature_cols = artifact["feature_cols"]
    row = extract_features(details=details or "", title=title or "", size=size,
                           bedrooms=bedrooms, bathrooms=bathrooms, district=district)
    X = pd.DataFrame([row])[feature_cols]
    pred_hist = float(np.exp(artifact["pipeline"].predict(X)[0]))

    bm = mapper.get_benchmark(district, size)
    growth = float(bm["growth_ratio"])
    pred_2026 = pred_hist * growth

    warnings = []
    if bm["is_imputed"]:
        warnings.append(
            "district not in the Aqar index: city-median benchmark for the size "
            "bucket was used for the 2026 scaling")
    if size > 900 or size < 150:
        warnings.append(
            "size is outside the Aqar benchmark buckets (150-900 m2): the nearest "
            "bucket was used for the 2026 scaling")
    if bedrooms is None or bathrooms is None:
        warnings.append("bedrooms/bathrooms not provided: imputed with training medians")

    result = {
        "district": bm["district"],
        "size_m2": float(size),
        "size_bucket": bm["size_bucket"],
        "champion_name": artifact.get("champion_name"),
        "predicted_price_2016_sar": pred_hist,
        "predicted_price_2026_sar": pred_2026,
        "aqar_benchmark_2026_sar": float(bm["avg_price_2026"]),
        "growth_ratio_applied": growth,
        "is_district_benchmark_imputed": bool(bm["is_imputed"]),
        "warnings": warnings,
        # JSON-safe feature echo (NaN -> None, e.g. unmentioned street width)
        "features_used": {
            k: (None if isinstance(row[k], float) and math.isnan(row[k]) else row[k])
            for k in feature_cols if k != "neighborhood"
        },
    }

    conformal = artifact.get("conformal") or {}
    q = conformal.get("q_log")
    if q:
        result["prediction_interval"] = {
            "level": conformal.get("level", 0.90),
            "lower_2016_sar": pred_hist * float(np.exp(-q)),
            "upper_2016_sar": pred_hist * float(np.exp(q)),
            "lower_2026_sar": pred_2026 * float(np.exp(-q)),
            "upper_2026_sar": pred_2026 * float(np.exp(q)),
            "note": ("Conformal interval calibrated on out-of-fold 2015-16 "
                     "residuals; excludes uncertainty in the 2026 growth ratio, "
                     "which live listings suggest leans high."),
        }
    return result
