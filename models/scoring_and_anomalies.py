"""
Modül 1 - Mevki Bazlı Dinamik Puanlama ve Genç Yetenek (Wonderkid) Keşfi
========================================================================
Puan:  position_score = Σ w_i * percentile_i     (0-100, mevki içi yüzdelikler)
       Ağırlıklar config.POSITION_WEIGHTS'ten gelir; arayüzden özelleştirilebilir
       (otomatik olarak toplamı 1'e normalize edilir).

Wonderkid: Genç havuzda (yaş <= 23) Isolation Forest + Local Outlier Factor ile
       aykırı bulunan VE mevki puanı yüksek (pozitif yönde aykırı) oyuncular.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

import config


def normalize_weights(weights: dict[str, float]) -> dict[str, float]:
    clean = {k: float(v) for k, v in weights.items() if v is not None and float(v) > 0}
    total = sum(clean.values())
    if total <= 0:
        raise ValueError("Ağırlıkların toplamı 0'dan büyük olmalı.")
    return {k: v / total for k, v in clean.items()}


def get_weights(group: str, overrides: dict[str, dict[str, float]] | None = None) -> dict[str, float]:
    base = (overrides or {}).get(group) or config.POSITION_WEIGHTS[group]
    return normalize_weights(base)


def resolve_weights(df: pd.DataFrame, group: str,
                    overrides: dict[str, dict[str, float]] | None = None) -> dict[str, float]:
    """Veride gerçekten bulunan metriklere göre ağırlıklar. Kaynakta olmayan metriğin
    ağırlığı METRIC_FALLBACKS karşılığına aktarılır; karşılığı yoksa düşer."""
    pool = df[df["position_group"] == group]
    usable = lambda f: f in pool.columns and pool[f].notna().any()  # noqa: E731
    resolved: dict[str, float] = {}
    for f, w in get_weights(group, overrides).items():
        target = f if usable(f) else config.METRIC_FALLBACKS.get(f)
        if target and usable(target):
            resolved[target] = resolved.get(target, 0.0) + w
    return normalize_weights(resolved)


def _percentile_frame(pool: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Hazır *_pct sütunlarını kullan; yoksa havuz içinde hesapla."""
    cols = {}
    for f in features:
        cols[f] = pool[f"{f}_pct"] if f"{f}_pct" in pool.columns else pool[f].rank(pct=True) * 100
    return pd.DataFrame(cols, index=pool.index)


def position_scores(df: pd.DataFrame, weight_overrides: dict[str, dict[str, float]] | None = None) -> pd.DataFrame:
    """Her oyuncuya kendi mevki grubunun ağırlık vektörüyle 0-100 puan verir."""
    out = df.copy()
    out["position_score"] = np.nan
    out["position_rank"] = np.nan
    for group, idx in out.groupby("position_group").groups.items():
        weights = resolve_weights(out, group, weight_overrides)
        feats = list(weights)
        w = np.array([weights[f] for f in feats])
        w = w / w.sum()
        pct = _percentile_frame(out.loc[idx], feats)
        score = pct.to_numpy() @ w
        out.loc[idx, "position_score"] = np.round(score, 2)
        out.loc[idx, "position_rank"] = pd.Series(score, index=idx).rank(ascending=False, method="min")
    return out


def detect_wonderkids(df: pd.DataFrame, cfg: config.AnomalyConfig = config.ANOMALY,
                      weight_overrides: dict[str, dict[str, float]] | None = None,
                      max_age: int = config.WONDERKID_MAX_AGE) -> pd.DataFrame:
    """Isolation Forest + LOF ile genç havuzda pozitif aykırı yetenekleri etiketler.

    Eklenen sütunlar:
      if_anomaly, lof_anomaly (bool), anomaly_score (0-100, havuz içi),
      is_positive_outlier, wonderkid (bool), wonderkid_score (0-100, sıralama için)
    """
    if "position_score" not in df.columns:
        df = position_scores(df, weight_overrides)
    out = df.copy()
    for col, default in [("if_anomaly", False), ("lof_anomaly", False), ("anomaly_score", np.nan),
                         ("is_positive_outlier", False), ("wonderkid", False), ("wonderkid_score", np.nan)]:
        out[col] = default

    for group, gdf in out.groupby("position_group"):
        feats = list(resolve_weights(out, group, weight_overrides))
        X_all = StandardScaler().fit_transform(gdf[feats].to_numpy(dtype=float))
        young_mask = (gdf["age"] <= max_age).to_numpy()
        # Genç havuz yeterince büyükse yalnızca gençlere fit (yaş grubundaki aykırılık),
        # değilse tüm mevki havuzuna fit edip gençleri değerlendir.
        fit_mask = young_mask if young_mask.sum() >= cfg.min_pool_size else np.ones(len(gdf), bool)
        if fit_mask.sum() < 5:
            continue
        X = X_all[fit_mask]
        idx = gdf.index[fit_mask]

        iso = IsolationForest(contamination=cfg.contamination, n_estimators=300,
                              random_state=config.RANDOM_STATE).fit(X)
        if_flag = iso.predict(X) == -1
        if_raw = -iso.score_samples(X)

        lof = LocalOutlierFactor(n_neighbors=max(2, min(cfg.lof_neighbors, len(X) - 1)),
                                 contamination=cfg.contamination)
        lof_flag = lof.fit_predict(X) == -1
        lof_raw = -lof.negative_outlier_factor_

        anomaly = (pd.Series(if_raw).rank(pct=True) + pd.Series(lof_raw).rank(pct=True)).to_numpy() / 2 * 100
        outlier = (if_flag | lof_flag) if cfg.combine == "either" else (if_flag & lof_flag)

        pool_scores = gdf.loc[idx, "position_score"].to_numpy()
        mean_z = X.mean(axis=1)
        positive = (pool_scores >= np.quantile(pool_scores, cfg.positive_score_quantile)) & (mean_z > 0)
        young = young_mask[fit_mask]

        out.loc[idx, "if_anomaly"] = if_flag
        out.loc[idx, "lof_anomaly"] = lof_flag
        out.loc[idx, "anomaly_score"] = np.round(anomaly, 1)
        out.loc[idx, "is_positive_outlier"] = outlier & positive
        out.loc[idx, "wonderkid"] = outlier & positive & young
        # Sıralama skoru: pozitif yönlü aykırılık + mevki puanı (yalnızca gençler)
        wk_score = np.where(mean_z > 0, 0.5 * anomaly + 0.5 * pool_scores, 0.5 * pool_scores)
        out.loc[idx[young], "wonderkid_score"] = np.round(wk_score[young], 1)
    for col in ["if_anomaly", "lof_anomaly", "is_positive_outlier", "wonderkid"]:
        out[col] = out[col].astype(bool)
    return out


def top_by_position(df: pd.DataFrame, group: str, n: int = 20, age_tier: str | None = None) -> pd.DataFrame:
    sub = df[df["position_group"] == group]
    if age_tier:
        sub = sub[sub["age_tier"] == age_tier]
    cols = ["player_name", "age", "age_tier", "team", "league", "primary_position", "minutes_played",
            "position_score", "role_label", "wonderkid", "anomaly_score", "market_value_eur"]
    return sub.sort_values("position_score", ascending=False)[[c for c in cols if c in sub.columns]].head(n)
