"""Model loading, validation, and prediction contract for HousePrice AI.

Preserves the exact preprocessing, native XGBoost UBJSON loading, Ridge
loading, and log-target inverse-transform weighted-sum formula.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor


ROOT_DIR = Path(__file__).resolve().parent


def load_artifacts(root: Path = ROOT_DIR) -> tuple[dict[str, Any], Any, Pipeline]:
    """Load metadata, Ridge pipeline, and native UBJSON XGBoost pipeline."""
    metadata = json.loads((root / "models" / "metadata.json").read_text(encoding="utf-8"))
    prep = joblib.load(root / "models" / "xgb_preprocessing.joblib")
    reg = XGBRegressor(n_jobs=2)
    reg.load_model(str(root / "models" / "xgboost.ubj"))
    xgb_pipeline = Pipeline(prep.steps + [("model", reg)])
    ridge_pipeline = joblib.load(root / "models" / "ridge.joblib")
    return metadata, ridge_pipeline, xgb_pipeline


def prepare_features(frame: pd.DataFrame, metadata: dict[str, Any]) -> pd.DataFrame:
    """Validate required 79 features and apply exact type/NA semantics."""
    if frame is None or frame.empty:
        raise ValueError("Data input kosong. Masukkan minimal satu baris data.")

    features: list[str] = metadata["features"]
    numeric_cols: list[str] = metadata["numeric"]
    numeric_set = set(numeric_cols)

    missing = set(features) - set(frame.columns)
    if missing:
        raise ValueError("Kolom wajib belum tersedia: " + ", ".join(sorted(missing)))

    X = frame[features].copy()

    for col in numeric_cols:
        try:
            X[col] = pd.to_numeric(X[col], errors="raise")
        except (ValueError, TypeError) as exc:
            raise ValueError(
                f"Kolom numerik '{col}' mengandung nilai non-numerik yang tidak valid."
            ) from exc
        if np.isinf(X[col]).any():
            raise ValueError(f"Nilai tak hingga (inf/-inf) ditemukan pada kolom '{col}'.")

    for col in set(features) - numeric_set:
        X[col] = X[col].map(lambda v: str(v) if pd.notna(v) else np.nan)

    return X


def predict_with_components(
    frame: pd.DataFrame,
    metadata: dict[str, Any],
    ridge_model: Any,
    xgb_model: Pipeline,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute hybrid, Ridge, and XGBoost predictions in USD.

    Target is log-transformed: applies np.expm1 to each component once,
    then computes weighted sum in USD.
    """
    X = prepare_features(frame, metadata)

    ridge_usd = np.expm1(ridge_model.predict(X))
    xgb_usd = np.expm1(xgb_model.predict(X))
    hybrid_usd = metadata["ridge_weight"] * ridge_usd + metadata["xgb_weight"] * xgb_usd

    if not (
        np.isfinite(ridge_usd).all()
        and np.isfinite(xgb_usd).all()
        and np.isfinite(hybrid_usd).all()
    ):
        raise ValueError("Prediksi menghasilkan nilai tidak valid (NaN/Inf); periksa input.")

    return hybrid_usd, ridge_usd, xgb_usd


def predict_hybrid(
    frame: pd.DataFrame,
    metadata: dict[str, Any],
    ridge_model: Any,
    xgb_model: Pipeline,
) -> np.ndarray:
    """Return only the hybrid USD prediction array."""
    hybrid_usd, _, _ = predict_with_components(frame, metadata, ridge_model, xgb_model)
    return hybrid_usd


NONNEGATIVE_COLS = [
    "LotFrontage",
    "LotArea",
    "MasVnrArea",
    "BsmtFinSF1",
    "BsmtFinSF2",
    "BsmtUnfSF",
    "TotalBsmtSF",
    "1stFlrSF",
    "2ndFlrSF",
    "LowQualFinSF",
    "GrLivArea",
    "BsmtFullBath",
    "BsmtHalfBath",
    "FullBath",
    "HalfBath",
    "BedroomAbvGr",
    "KitchenAbvGr",
    "TotRmsAbvGrd",
    "Fireplaces",
    "GarageYrBlt",
    "GarageCars",
    "GarageArea",
    "WoodDeckSF",
    "OpenPorchSF",
    "EnclosedPorch",
    "3SsnPorch",
    "ScreenPorch",
    "PoolArea",
    "MiscVal",
]


def check_logical_consistency(row_df: pd.DataFrame) -> list[str]:
    """Return non-blocking advisory warnings for logical consistency of a single row."""
    if row_df is None or row_df.empty:
        return []

    warnings: list[str] = []
    row = row_df.iloc[0]

    def _num(col: str) -> float | None:
        val = row.get(col)
        if pd.isna(val) or str(val).strip() == "":
            return None
        try:
            return float(val)
        except (ValueError, TypeError):
            return None

    # 1. Nonnegative counts/areas
    neg_cols = []
    for col in NONNEGATIVE_COLS:
        val = _num(col)
        if val is not None and val < 0:
            neg_cols.append(col)
    if neg_cols:
        warnings.append(
            "Nilai negatif terdeteksi pada kolom luas/jumlah: " + ", ".join(neg_cols) + "."
        )

    # 2. Year consistency
    yr_built = _num("YearBuilt")
    yr_remod = _num("YearRemodAdd")
    yr_sold = _num("YrSold")
    garage_yr = _num("GarageYrBlt")

    if yr_built is not None and yr_remod is not None and yr_remod < yr_built:
        warnings.append(
            f"YearRemodAdd ({int(yr_remod)}) lebih kecil dari YearBuilt ({int(yr_built)})."
        )
    if yr_built is not None and yr_sold is not None and yr_sold < yr_built:
        warnings.append(
            f"YrSold ({int(yr_sold)}) lebih kecil dari YearBuilt ({int(yr_built)})."
        )
    if yr_remod is not None and yr_sold is not None and yr_sold < yr_remod:
        warnings.append(
            f"YrSold ({int(yr_sold)}) lebih kecil dari YearRemodAdd ({int(yr_remod)})."
        )
    if garage_yr is not None and garage_yr > 0:
        if yr_sold is not None and garage_yr > yr_sold:
            warnings.append(
                f"GarageYrBlt ({int(garage_yr)}) lebih besar dari YrSold ({int(yr_sold)})."
            )
        if garage_yr < 1850:
            warnings.append(
                f"GarageYrBlt ({int(garage_yr)}) tampak terlalu lampau (< 1850)."
            )

    # 3. Garage & basement indicators
    g_cars = _num("GarageCars")
    g_area = _num("GarageArea")
    if g_cars is not None and g_area is not None:
        if g_cars == 0 and g_area > 0:
            warnings.append(
                "GarageCars bernilai 0 tetapi GarageArea > 0; periksa konsistensi garasi."
            )
        elif g_cars > 0 and g_area == 0:
            warnings.append(
                "GarageCars > 0 tetapi GarageArea bernilai 0; periksa konsistensi garasi."
            )

    bsmt_sf = _num("TotalBsmtSF")
    bsmt_qual = row.get("BsmtQual")
    if bsmt_sf is not None and bsmt_sf == 0 and pd.notna(bsmt_qual) and str(bsmt_qual).strip() != "":
        warnings.append(
            "TotalBsmtSF bernilai 0 namun BsmtQual terisi; periksa konsistensi basement."
        )

    # 4. GrLivArea vs floor areas
    gr_liv = _num("GrLivArea")
    f1 = _num("1stFlrSF")
    f2 = _num("2ndFlrSF")
    low_q = _num("LowQualFinSF")
    if all(v is not None for v in (gr_liv, f1, f2, low_q)):
        expected = f1 + f2 + low_q
        if abs(gr_liv - expected) > 1e-6:
            warnings.append(
                f"GrLivArea ({gr_liv:g} ft²) berbeda dari 1stFlrSF + 2ndFlrSF + LowQualFinSF ({expected:g} ft²)."
            )

    return warnings


def compute_frame_fingerprint(frame: pd.DataFrame) -> str:
    """Compute a deterministic SHA256 fingerprint for a DataFrame."""
    csv_bytes = frame.to_csv(index=False).encode("utf-8")
    return hashlib.sha256(csv_bytes).hexdigest()
