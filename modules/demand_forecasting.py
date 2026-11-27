"""
Moxy Hotel Kathmandu - Demand Forecasting Module
Uses XGBoost and LightGBM to forecast daily occupancy and RevPAR.
Includes feature engineering, model comparison, and 90-day forward forecast.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import LabelEncoder
import os
import warnings
warnings.filterwarnings("ignore")

try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False

try:
    import lightgbm as lgb
    LGB_AVAILABLE = True
except ImportError:
    LGB_AVAILABLE = False

FIG_DIR = "reports/forecasting"


def _ensure_dir():
    os.makedirs(FIG_DIR, exist_ok=True)


def _save(fig, name: str) -> str:
    _ensure_dir()
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# ── 1. Feature Engineering ────────────────────────────────────────────────────

def build_features(occ: pd.DataFrame) -> pd.DataFrame:
    df = occ.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Calendar features
    df["day_of_week_num"] = df["date"].dt.dayofweek
    df["day_of_month"]    = df["date"].dt.day
    df["week_of_year"]    = df["date"].dt.isocalendar().week.astype(int)
    df["month_num"]       = df["date"].dt.month
    df["quarter_num"]     = df["date"].dt.quarter
    df["year_num"]        = df["date"].dt.year
    df["is_weekend"]      = df["day_of_week_num"].isin([4, 5, 6]).astype(int)

    # Kathmandu seasonal flags
    df["is_peak_season"]  = df["month_num"].isin([3, 4, 10, 11]).astype(int)
    df["is_monsoon"]      = df["month_num"].isin([6, 7, 8]).astype(int)
    df["is_festival"]     = (
        ((df["month_num"] == 10) & df["day_of_month"].between(10, 20)) |
        ((df["month_num"] == 11) & df["day_of_month"].between(1, 10))  |
        ((df["month_num"] == 3)  & df["day_of_month"].between(25, 30))
    ).astype(int)

    # Lag features (past occupancy)
    for lag in [1, 2, 3, 7, 14, 30]:
        df[f"occ_lag_{lag}"]    = df["occupancy_pct"].shift(lag)
        df[f"revpar_lag_{lag}"] = df["revpar"].shift(lag)

    # Rolling statistics
    for window in [7, 14, 30]:
        df[f"occ_roll_mean_{window}"] = df["occupancy_pct"].shift(1).rolling(window).mean()
        df[f"occ_roll_std_{window}"]  = df["occupancy_pct"].shift(1).rolling(window).std()

    # Fourier features for yearly seasonality
    day_of_year = df["date"].dt.dayofyear
    for k in [1, 2, 3]:
        df[f"sin_{k}"] = np.sin(2 * np.pi * k * day_of_year / 365)
        df[f"cos_{k}"] = np.cos(2 * np.pi * k * day_of_year / 365)

    df.dropna(inplace=True)
    return df.reset_index(drop=True)


def get_feature_cols(df: pd.DataFrame) -> list:
    # Explicitly whitelist only the engineered features we build in build_features()
    # and in forecast_90_days(). Any column not in this set is excluded.
    engineered = {
        # calendar
        "day_of_week_num", "day_of_month", "week_of_year",
        "month_num", "quarter_num", "year_num", "is_weekend",
        # Kathmandu flags
        "is_peak_season", "is_monsoon", "is_festival",
        # lags
        "occ_lag_1", "occ_lag_2", "occ_lag_3", "occ_lag_7", "occ_lag_14", "occ_lag_30",
        "revpar_lag_1", "revpar_lag_2", "revpar_lag_3",
        "revpar_lag_7", "revpar_lag_14", "revpar_lag_30",
        # rolling stats
        "occ_roll_mean_7", "occ_roll_mean_14", "occ_roll_mean_30",
        "occ_roll_std_7",  "occ_roll_std_14",  "occ_roll_std_30",
        # Fourier
        "sin_1", "cos_1", "sin_2", "cos_2", "sin_3", "cos_3",
    }
    return [c for c in df.columns
            if c in engineered and df[c].dtype in [np.float64, np.int64, np.int32]]


# ── 2. Model Training ─────────────────────────────────────────────────────────

def train_models(df: pd.DataFrame, target: str = "occupancy_pct") -> dict:
    feature_cols = get_feature_cols(df)
    X = df[feature_cols]
    y = df[target]

    tscv    = TimeSeriesSplit(n_splits=5)
    results = {}

    # ── XGBoost ──
    if XGB_AVAILABLE:
        xgb_params = {
            "n_estimators":     500,
            "learning_rate":    0.05,
            "max_depth":        5,
            "subsample":        0.8,
            "colsample_bytree": 0.8,
            "reg_alpha":        0.1,
            "reg_lambda":       1.0,
            "random_state":     42,
            "verbosity":        0,
        }
        model_xgb = xgb.XGBRegressor(**xgb_params)

        maes, rmses = [], []
        for train_idx, val_idx in tscv.split(X):
            model_xgb.fit(X.iloc[train_idx], y.iloc[train_idx],
                          eval_set=[(X.iloc[val_idx], y.iloc[val_idx])],
                          verbose=False)
            preds = model_xgb.predict(X.iloc[val_idx])
            maes.append(mean_absolute_error(y.iloc[val_idx], preds))
            rmses.append(np.sqrt(mean_squared_error(y.iloc[val_idx], preds)))

        # Final fit on all data
        model_xgb.fit(X, y, verbose=False)
        results["xgboost"] = {
            "model":    model_xgb,
            "cv_mae":   round(np.mean(maes), 3),
            "cv_rmse":  round(np.mean(rmses), 3),
            "features": feature_cols,
        }

    # ── LightGBM ──
    if LGB_AVAILABLE:
        lgb_params = {
            "n_estimators":     500,
            "learning_rate":    0.05,
            "max_depth":        6,
            "num_leaves":       31,
            "subsample":        0.8,
            "colsample_bytree": 0.8,
            "reg_alpha":        0.1,
            "reg_lambda":       1.0,
            "random_state":     42,
            "verbosity":        -1,
        }
        model_lgb = lgb.LGBMRegressor(**lgb_params)

        maes, rmses = [], []
        for train_idx, val_idx in tscv.split(X):
            model_lgb.fit(X.iloc[train_idx], y.iloc[train_idx],
                          eval_set=[(X.iloc[val_idx], y.iloc[val_idx])])
            preds = model_lgb.predict(X.iloc[val_idx])
            maes.append(mean_absolute_error(y.iloc[val_idx], preds))
            rmses.append(np.sqrt(mean_squared_error(y.iloc[val_idx], preds)))

        model_lgb.fit(X, y)
        results["lightgbm"] = {
            "model":    model_lgb,
            "cv_mae":   round(np.mean(maes), 3),
            "cv_rmse":  round(np.mean(rmses), 3),
            "features": feature_cols,
        }

    # ── Fallback: sklearn GradientBoosting if neither available ──
    if not results:
        from sklearn.ensemble import GradientBoostingRegressor
        model_gb = GradientBoostingRegressor(
            n_estimators=200, learning_rate=0.08, max_depth=4, random_state=42
        )
        maes, rmses = [], []
        for train_idx, val_idx in tscv.split(X):
            model_gb.fit(X.iloc[train_idx], y.iloc[train_idx])
            preds = model_gb.predict(X.iloc[val_idx])
            maes.append(mean_absolute_error(y.iloc[val_idx], preds))
            rmses.append(np.sqrt(mean_squared_error(y.iloc[val_idx], preds)))
        model_gb.fit(X, y)
        results["gradient_boost"] = {
            "model":    model_gb,
            "cv_mae":   round(np.mean(maes), 3),
            "cv_rmse":  round(np.mean(rmses), 3),
            "features": feature_cols,
        }

    return results


# ── 3. Best Model Selection ───────────────────────────────────────────────────

def best_model(results: dict) -> tuple:
    best = min(results.items(), key=lambda x: x[1]["cv_mae"])
    return best[0], best[1]


# ── 4. 90-Day Forward Forecast ────────────────────────────────────────────────

def forecast_90_days(df: pd.DataFrame, model_info: dict) -> pd.DataFrame:
    """
    Walk-forward: each new day's lag features are filled from previous predictions.
    """
    last_date    = df["date"].max()
    feature_cols = model_info["features"]
    model        = model_info["model"]

    history = df.copy()
    forecast_rows = []

    for i in range(1, 91):
        next_date = last_date + pd.Timedelta(days=i)
        row = {"date": next_date}

        row["day_of_week_num"] = next_date.dayofweek
        row["day_of_month"]    = next_date.day
        row["week_of_year"]    = next_date.isocalendar()[1]
        row["month_num"]       = next_date.month
        row["quarter_num"]     = (next_date.month - 1) // 3 + 1
        row["year_num"]        = next_date.year
        row["is_weekend"]      = int(next_date.dayofweek >= 4)
        row["is_peak_season"]  = int(next_date.month in [3, 4, 10, 11])
        row["is_monsoon"]      = int(next_date.month in [6, 7, 8])
        row["is_festival"]     = int(
            (next_date.month == 10 and 10 <= next_date.day <= 20) or
            (next_date.month == 11 and 1  <= next_date.day <= 10) or
            (next_date.month == 3  and 25 <= next_date.day <= 30)
        )

        doy = next_date.timetuple().tm_yday
        for k in [1, 2, 3]:
            row[f"sin_{k}"] = np.sin(2 * np.pi * k * doy / 365)
            row[f"cos_{k}"] = np.cos(2 * np.pi * k * doy / 365)

        # Lags from history
        occ_hist    = history["occupancy_pct"].values
        revpar_hist = history["revpar"].values
        for lag in [1, 2, 3, 7, 14, 30]:
            row[f"occ_lag_{lag}"]    = occ_hist[-lag] if len(occ_hist) >= lag else occ_hist[0]
            row[f"revpar_lag_{lag}"] = revpar_hist[-lag] if len(revpar_hist) >= lag else revpar_hist[0]

        for window in [7, 14, 30]:
            w_data = occ_hist[-window:] if len(occ_hist) >= window else occ_hist
            row[f"occ_roll_mean_{window}"] = np.mean(w_data)
            row[f"occ_roll_std_{window}"]  = np.std(w_data) if len(w_data) > 1 else 0

        X_new    = pd.DataFrame([row])[feature_cols]
        pred_occ = float(np.clip(model.predict(X_new)[0], 20, 99))

        forecast_rows.append({
            "date":          next_date,
            "forecast_occ":  round(pred_occ, 2),
            "forecast_rooms": int(150 * pred_occ / 100),
        })

        # Append prediction to history for next iteration
        new_row = pd.DataFrame([{**row, "occupancy_pct": pred_occ,
                                  "revpar": pred_occ * 80}])
        history = pd.concat([history, new_row], ignore_index=True)

    return pd.DataFrame(forecast_rows)


# ── 5. Feature Importance ────────────────────────────────────────────────────

def plot_feature_importance(model_name: str, model_info: dict) -> str:
    model    = model_info["model"]
    features = model_info["features"]

    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    else:
        return ""

    fi = pd.Series(importances, index=features).sort_values(ascending=False).head(20)

    fig, ax = plt.subplots(figsize=(10, 7))
    fi.plot.barh(ax=ax, color="#3498db", alpha=0.85)
    ax.invert_yaxis()
    ax.set_title(f"Top 20 Feature Importances — {model_name.upper()}", fontweight="bold")
    ax.set_xlabel("Importance Score")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    return _save(fig, f"feature_importance_{model_name}.png")


# ── 6. Forecast Plot ──────────────────────────────────────────────────────────

def plot_forecast(df: pd.DataFrame, forecast: pd.DataFrame,
                  model_name: str, cv_mae: float) -> str:
    fig, ax = plt.subplots(figsize=(16, 6))
    fig.suptitle(
        f"Moxy Kathmandu — 90-Day Occupancy Forecast ({model_name.upper()}  |  CV MAE: {cv_mae:.2f}%)",
        fontsize=13, fontweight="bold"
    )

    # Historical (last 180 days)
    hist = df.tail(180)
    ax.plot(hist["date"], hist["occupancy_pct"],
            color="#1a6fbf", lw=1.5, label="Historical Occupancy")

    # Forecast
    ax.plot(forecast["date"], forecast["forecast_occ"],
            color="#e74c3c", lw=2, ls="--", label="Forecast")

    # Confidence band (±MAE proxy)
    ax.fill_between(
        forecast["date"],
        (forecast["forecast_occ"] - cv_mae * 1.5).clip(0, 100),
        (forecast["forecast_occ"] + cv_mae * 1.5).clip(0, 100),
        alpha=0.15, color="#e74c3c", label="Confidence Band (±1.5×MAE)"
    )

    ax.axvline(x=df["date"].max(), color="gray", ls=":", lw=1.2, label="Forecast Start")
    ax.set_ylabel("Occupancy %")
    ax.set_ylim(0, 110)
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    return _save(fig, "occupancy_forecast_90d.png")


# ── 7. Model Comparison ───────────────────────────────────────────────────────

def plot_model_comparison(results: dict) -> str:
    names  = list(results.keys())
    maes   = [results[n]["cv_mae"]  for n in names]
    rmses  = [results[n]["cv_rmse"] for n in names]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    fig.suptitle("Moxy Kathmandu — Model Comparison (CV)", fontsize=13, fontweight="bold")

    axes[0].bar(names, maes,  color=["#3498db", "#2ecc71", "#e67e22"][:len(names)], alpha=0.85)
    axes[0].set_title("CV Mean Absolute Error")
    axes[0].set_ylabel("MAE (%)")
    for i, v in enumerate(maes):
        axes[0].text(i, v + 0.05, f"{v:.2f}", ha="center", fontsize=10)

    axes[1].bar(names, rmses, color=["#3498db", "#2ecc71", "#e67e22"][:len(names)], alpha=0.85)
    axes[1].set_title("CV Root Mean Squared Error")
    axes[1].set_ylabel("RMSE (%)")
    for i, v in enumerate(rmses):
        axes[1].text(i, v + 0.05, f"{v:.2f}", ha="center", fontsize=10)

    plt.tight_layout()
    return _save(fig, "model_comparison.png")


# ── Master run ────────────────────────────────────────────────────────────────

def run(occupancy: pd.DataFrame, out_dir: str = "data/output",
        verbose: bool = True) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    global FIG_DIR
    FIG_DIR = "reports/forecasting"
    _ensure_dir()

    if verbose:
        print("\n── Demand Forecasting ────────────────────────────────")
        print(f"   XGBoost available:  {XGB_AVAILABLE}")
        print(f"   LightGBM available: {LGB_AVAILABLE}")

    df_feat = build_features(occupancy)

    results = train_models(df_feat, target="occupancy_pct")
    plot_model_comparison(results)

    best_name, best_info = best_model(results)
    if verbose:
        for name, info in results.items():
            marker = "✓" if name == best_name else " "
            print(f"   [{marker}] {name:20s}  MAE={info['cv_mae']:.2f}%  RMSE={info['cv_rmse']:.2f}%")

    plot_feature_importance(best_name, best_info)

    forecast = forecast_90_days(df_feat, best_info)
    forecast.to_csv(os.path.join(out_dir, "forecast_90d.csv"), index=False)
    plot_forecast(df_feat, forecast, best_name, best_info["cv_mae"])

    # Monthly summary of forecast
    forecast["month"] = pd.to_datetime(forecast["date"]).dt.strftime("%B %Y")
    monthly_fc = forecast.groupby("month")["forecast_occ"].mean().round(2)

    if verbose:
        print(f"\n   Best model: {best_name}  (MAE={best_info['cv_mae']:.2f}%)")
        print(f"   90-day forecast saved → {out_dir}/forecast_90d.csv")
        print(f"   Monthly forecast summary:\n{monthly_fc.to_string()}")
        print(f"\n  Charts saved → {FIG_DIR}/")

    # Persist model metrics
    metrics_df = pd.DataFrame([
        {"model": k, "cv_mae": v["cv_mae"], "cv_rmse": v["cv_rmse"]}
        for k, v in results.items()
    ])
    metrics_df.to_csv(os.path.join(out_dir, "forecast_model_metrics.csv"), index=False)

    return {
        "features":    df_feat,
        "models":      results,
        "best_model":  best_name,
        "forecast":    forecast,
        "monthly_fc":  monthly_fc,
    }
