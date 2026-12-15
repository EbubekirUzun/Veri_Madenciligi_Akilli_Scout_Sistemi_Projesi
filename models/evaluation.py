"""
Değerlendirme & Doğrulama (CRISP-DM 5: Değerlendirme)
=====================================================
* Küme kalitesi        : Silhouette (↑), Davies-Bouldin (↓), Calinski-Harabasz (↑)
* Küme kararlılığı     : Bootstrap alt-örneklem + Adjusted Rand Index (ARI)
* Dışsal doğrulama     : Sentetik veride gerçek rol etiketine karşı ARI / NMI
* Sıralama metrikleri  : Precision@K, NDCG@K
* Historical Backtesting: t sezonundaki model sıralaması -> t+1 sezonundaki gerçekleşen başarı
"""
from __future__ import annotations

from typing import Callable, Iterable

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)

import config


# ---------------------------------------------------------------------------
# Kümeleme metrikleri
# ---------------------------------------------------------------------------
def cluster_quality(X: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    n_labels = len(np.unique(labels))
    if n_labels < 2 or n_labels >= len(X):
        return {"silhouette": np.nan, "davies_bouldin": np.nan, "calinski_harabasz": np.nan}
    return {
        "silhouette": float(silhouette_score(X, labels)),
        "davies_bouldin": float(davies_bouldin_score(X, labels)),
        "calinski_harabasz": float(calinski_harabasz_score(X, labels)),
    }


def bootstrap_stability(X: np.ndarray, k: int, n_boot: int = config.CLUSTERING.stability_bootstraps,
                        sample_frac: float = 0.8, seed: int = config.RANDOM_STATE,
                        fit: Callable[[np.ndarray, int], np.ndarray] | None = None) -> dict[str, float]:
    """Alt örneklemlerde yeniden kümeleyip referans etiketlerle ARI ölçer.
    ARI ~1 -> kümeler kararlı, ~0 -> rastgele."""
    rng = np.random.default_rng(seed)
    fit = fit or (lambda data, kk: KMeans(n_clusters=kk, n_init=10, random_state=seed).fit_predict(data))
    ref = fit(X, k)
    scores = []
    for _ in range(n_boot):
        idx = rng.choice(len(X), size=max(k + 1, int(len(X) * sample_frac)), replace=False)
        lab = fit(X[idx], k)
        scores.append(adjusted_rand_score(ref[idx], lab))
    return {"ari_mean": float(np.mean(scores)), "ari_std": float(np.std(scores))}


def external_validation(true_labels: Iterable, pred_labels: Iterable) -> dict[str, float]:
    """Gerçek etiket biliniyorsa (sentetik veri / uzman etiketi) ARI ve NMI."""
    t, p = list(true_labels), list(pred_labels)
    return {"ari": float(adjusted_rand_score(t, p)), "nmi": float(normalized_mutual_info_score(t, p))}


# ---------------------------------------------------------------------------
# Sıralama metrikleri
# ---------------------------------------------------------------------------
def precision_at_k(recommended: list, relevant: set, k: int = 10) -> float:
    if k <= 0:
        return 0.0
    top = recommended[:k]
    return sum(1 for r in top if r in relevant) / float(k)


def dcg_at_k(relevances: list[float], k: int) -> float:
    rel = np.asarray(relevances[:k], dtype=float)
    if rel.size == 0:
        return 0.0
    discounts = np.log2(np.arange(2, rel.size + 2))
    return float(np.sum((2 ** rel - 1) / discounts))


def ndcg_at_k(recommended: list, relevance: dict, k: int = 10) -> float:
    """relevance: {öğe: dereceli alaka (0, 1, 2, 3 ...)}"""
    gains = [relevance.get(r, 0.0) for r in recommended]
    ideal = sorted(relevance.values(), reverse=True)
    idcg = dcg_at_k(ideal, k)
    return dcg_at_k(gains, k) / idcg if idcg > 0 else 0.0


# ---------------------------------------------------------------------------
# Historical Backtesting
# ---------------------------------------------------------------------------
def historical_backtest(df_t: pd.DataFrame, df_t1: pd.DataFrame, ranking_col: str,
                        outcome_col: str = "position_score", k: int = 10,
                        top_quantile: float = 0.80, pool_filter: Callable[[pd.DataFrame], pd.Series] | None = None,
                        baselines: list[str] | None = None) -> pd.DataFrame:
    """t sezonunda `ranking_col` ile sıralanan oyuncular, t+1 sezonunda `outcome_col`
    açısından mevki grubunun en iyi %20'sine girdi mi?

    Her mevki grubu için Precision@K ve NDCG@K döner. `baselines` ile aynı
    hesap başka sıralama sütunları için de yapılır (örn. sadece piyasa değeri).
    """
    pool_filter = pool_filter or (lambda d: d["age"] <= config.WONDERKID_MAX_AGE)
    outcome = df_t1[["player_id", "position_group", outcome_col]].copy()
    outcome["_thr"] = outcome.groupby("position_group")[outcome_col].transform(lambda s: s.quantile(top_quantile))
    # Dereceli alaka: t+1 mevki içi yüzdeliğe göre 0-3
    outcome["_rel"] = outcome.groupby("position_group")[outcome_col].rank(pct=True).map(
        lambda p: 3.0 if p >= 0.95 else 2.0 if p >= 0.90 else 1.0 if p >= top_quantile else 0.0)

    rows = []
    for col in [ranking_col] + list(baselines or []):
        for group, pool in df_t[pool_filter(df_t)].groupby("position_group"):
            ranked = pool.sort_values(col, ascending=False)["player_id"].tolist()
            out_g = outcome[outcome["position_group"] == group]
            relevant = set(out_g.loc[out_g["_rel"] > 0, "player_id"])
            relevance = dict(zip(out_g["player_id"], out_g["_rel"]))
            relevance = {pid: rel for pid, rel in relevance.items() if pid in set(pool["player_id"])}
            if not relevance or len(ranked) < k:
                continue
            rows.append({
                "ranking": col, "position_group": group, "pool_size": len(ranked),
                f"precision@{k}": precision_at_k(ranked, relevant, k),
                f"ndcg@{k}": ndcg_at_k(ranked, relevance, k),
            })
    return pd.DataFrame(rows)
