"""Group the 30 series with k-means on scaled per-series features. Only the 54 development months are used, never the final holdout. k is chosen by silhouette over 2..6, the choice is checked for stability by re-clustering 20 subsamples and comparing labels with the adjusted Rand index, and every group gets a business-readable profile. python -m src.cluster_series"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from src.config import (DEV_MONTHS, K_RANGE, N_BOOTSTRAP_STABILITY, OUT_DIR, SEED)
from src.build_monthly import load_daily, build_monthly, wide_matrix


def seasonality_strength(values: np.ndarray) -> float:
    """Share of the detrended variance explained by the calendar month."""
    s = pd.Series(values)
    if s.notna().sum() < 24:
        return 0.0
    detrended = s - s.rolling(12, center=True, min_periods=6).mean()
    detrended = detrended.dropna()
    if len(detrended) < 12 or detrended.var() == 0:
        return 0.0
    seasonal = detrended.groupby(detrended.index % 12).transform("mean")
    resid = detrended - seasonal
    return float(max(0.0, 1.0 - resid.var() / detrended.var()))


def series_features(wide_dev: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for series, row in wide_dev.iterrows():
        values = row.to_numpy(dtype=float)
        observed = values[~np.isnan(values)]
        months = np.arange(len(values))
        mask = ~np.isnan(values)
        slope = (
            np.polyfit(months[mask], observed, 1)[0] if mask.sum() >= 6 else 0.0
        )
        rows.append(
            {
                "series": series,
                "store": series.split("-")[0],
                "item": series.split("-")[1],
                "mean_level": float(np.nanmean(observed)),
                "cv": float(np.nanstd(observed) / max(np.nanmean(observed), 1e-9)),
                "zero_share": float((observed == 0).mean()),
                "season_strength": seasonality_strength(observed),
                "trend_per_month": float(slope),
                "months_observed": int(mask.sum()),
            }
        )
    return pd.DataFrame(rows).set_index("series")


def choose_k(X: np.ndarray) -> tuple[int, pd.DataFrame]:
    rows = []
    for k in K_RANGE:
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(X)
        rows.append(
            {
                "k": k,
                "silhouette": float(silhouette_score(X, km.labels_)),
                "inertia": float(km.inertia_),
            }
        )
    table = pd.DataFrame(rows)
    best_k = int(table.loc[table["silhouette"].idxmax(), "k"])
    return best_k, table


def stability(X: np.ndarray, k: int) -> float:
    """Adjusted Rand index between the full-data labels and subsample labels."""
    base = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit_predict(X)
    rng = np.random.default_rng(SEED)
    scores = []
    for _ in range(N_BOOTSTRAP_STABILITY):
        idx = rng.choice(len(X), size=int(0.8 * len(X)), replace=False)
        labels = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit_predict(X[idx])
        scores.append(adjusted_rand_score(base[idx], labels))
    return float(np.mean(scores))


def profile(features: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    df = features.copy()
    df["group"] = [f"G{g}" for g in labels]
    prof = df.groupby("group").agg(
        n_series=("mean_level", "size"),
        mean_level=("mean_level", "mean"),
        mean_cv=("cv", "mean"),
        mean_zero_share=("zero_share", "mean"),
        mean_season_strength=("season_strength", "mean"),
        mean_trend_per_month=("trend_per_month", "mean"),
    )
    return prof


def describe_group(row: pd.Series) -> str:
    parts = []
    parts.append("high volume" if row["mean_level"] > 400 else
                 ("low volume" if row["mean_level"] < 120 else "medium volume"))
    parts.append("erratic" if row["mean_cv"] > 0.35 else "steady")
    if row["mean_zero_share"] > 0.05:
        parts.append("with zero-sales months")
    if row["mean_season_strength"] > 0.25:
        parts.append("strong seasonality")
    elif row["mean_season_strength"] < 0.10:
        parts.append("weak seasonality")
    if abs(row["mean_trend_per_month"]) > 1.0:
        parts.append("growing" if row["mean_trend_per_month"] > 0 else "declining")
    return ", ".join(parts)


def main() -> None:
    daily = load_daily()
    monthly = build_monthly(daily)
    wide = wide_matrix(monthly)
    dev_cols = wide.columns[:DEV_MONTHS]
    features = series_features(wide[dev_cols])

    feature_cols = ["mean_level", "cv", "zero_share", "season_strength", "trend_per_month"]
    X = StandardScaler().fit_transform(features[feature_cols].to_numpy())

    best_k, table = choose_k(X)
    ari = stability(X, best_k)
    labels = KMeans(n_clusters=best_k, n_init=10, random_state=SEED).fit_predict(X)
    prof = profile(features, labels)
    prof["profile"] = [describe_group(r) for _, r in prof.iterrows()]

    out = features.copy()
    out["group"] = [f"G{g}" for g in labels]
    out.to_csv(OUT_DIR / "series_groups.csv")
    table.to_csv(OUT_DIR / "cluster_selection.csv", index=False)
    prof.to_csv(OUT_DIR / "cluster_profiles.csv")
    pd.DataFrame([{"chosen_k": best_k, "stability_ari": ari,
                   "n_subsamples": N_BOOTSTRAP_STABILITY,
                   "max_silhouette": float(table["silhouette"].max())}]).to_csv(
        OUT_DIR / "cluster_stability.csv", index=False)

    print(f"chosen k={best_k} (silhouette {table['silhouette'].max():.3f}), "
          f"stability ARI {ari:.3f} over {N_BOOTSTRAP_STABILITY} subsamples")
    print(table.to_string(index=False))
    print(prof[["n_series", "mean_level", "mean_cv", "mean_zero_share", "profile"]].to_string())


if __name__ == "__main__":
    main()
