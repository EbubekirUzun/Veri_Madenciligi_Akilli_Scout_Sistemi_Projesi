"""
Uçtan uca CRISP-DM hattı (CLI ve Streamlit ortak kullanır)
==========================================================
  2 Veri Anlayışı  -> data.scraper.load_dataset
  3 Veri Hazırlama -> data.preprocessing.preprocess
  4 Modelleme      -> rol kümeleme, mevki puanı, wonderkid, benzerlik
  5 Değerlendirme  -> küme metrikleri, kararlılık, dışsal doğrulama, backtest
  6 Yayılım        -> Parquet / SQLite / CSV / Excel + Streamlit paneli
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import config
from data.preprocessing import preprocess
from data.sample_data import generate_next_season, generate_sample_dataset
from data.scraper import load_dataset
from data.storage import save_parquet, save_sql
from models.clustering import ClusteringResult, _fit_labels, cluster_all_positions
from models.evaluation import bootstrap_stability, external_validation, historical_backtest, ndcg_at_k, precision_at_k
from models.hidden_gems import add_expected_value, backtest_gems
from models.scoring_and_anomalies import detect_wonderkids, position_scores

log = logging.getLogger("scout.pipeline")


@dataclass
class PipelineOutput:
    data: pd.DataFrame
    clusters: dict[str, ClusteringResult]
    source: str
    fast_mode: bool
    min_minutes: int
    extras: dict = field(default_factory=dict)


def run_pipeline(source: str = "sample", fast_mode: bool = False, min_minutes: int | None = None,
                 weight_overrides: dict | None = None, k_overrides: dict | None = None,
                 cluster_method: str = "auto", persist: bool = True) -> PipelineOutput:
    min_minutes = min_minutes if min_minutes is not None else (
        config.MIN_MINUTES_FAST if fast_mode else config.MIN_MINUTES)
    raw = load_dataset(source=source, fast_mode=fast_mode)
    df = preprocess(raw, min_minutes=min_minutes)
    df, clusters = cluster_all_positions(df, k_overrides=k_overrides, method=cluster_method)
    df = position_scores(df, weight_overrides)
    df = detect_wonderkids(df, weight_overrides=weight_overrides)
    df = add_expected_value(df)
    if persist:
        tag = "real" if source == "real" else "fast" if fast_mode else "full"
        save_parquet(df, f"processed_{tag}")
        light = df[[c for c in df.columns if not c.endswith(("_z", "_pct")) and not c.startswith("_")]]
        save_sql(light, f"players_{tag}")
    real_source = str(df["data_source"].iloc[0]) if "data_source" in df.columns and len(df) else source
    return PipelineOutput(df, clusters, real_source, fast_mode, min_minutes)


def evaluate(out: PipelineOutput, with_backtest: bool = True) -> dict[str, pd.DataFrame]:
    """Doğrulama raporu: küme kalitesi + kararlılık + (sentetikse) dışsal doğrulama + backtest."""
    rows = []
    for group, res in out.clusters.items():
        row = {"position_group": group, "method": res.method, "k": res.k, **res.quality,
               **bootstrap_stability(res.embedding, res.k, n_boot=30, seed=config.RANDOM_STATE + 1000,
                                     fit=lambda data, k, m=res.method: _fit_labels(data, k, m))}
        if "_true_role" in out.data.columns:
            sub = out.data[out.data["position_group"] == group]
            ext = external_validation(sub["_true_role"], sub["role_cluster"])
            row.update({"ari_vs_true_role": ext["ari"], "nmi_vs_true_role": ext["nmi"]})
        rows.append(row)
    report = {"clustering": pd.DataFrame(rows).round(3)}

    if with_backtest and out.source == "sentetik":
        report["backtest"] = synthetic_backtest(out)
    elif with_backtest and "market_value_next_eur" in out.data.columns:
        report["backtest"] = real_backtest(out)
        report["gems"] = backtest_gems(out.data)
    return report


def real_backtest(out: PipelineOutput, k: int = 10, min_value: float = 1e6) -> pd.DataFrame:
    """2024-25 sıralaması -> Haziran 2026 gerçek piyasa değeri.
    Havuz: her mevkide 23 yaş ve altı, sezon sonu değeri >= 1M EUR. İsabet: değer artış
    oranı (log) havuzun ilk %20'sinde. `taban_oran` rastgele seçimin beklenen isabetidir."""
    d = out.data
    pool = d[(d["age"] <= config.WONDERKID_MAX_AGE) & (d["market_value_eur"] >= min_value)
             & d["market_value_next_eur"].notna()].copy()
    pool["_growth"] = np.log(pool["market_value_next_eur"].clip(lower=1e4) / pool["market_value_eur"])
    rows = []
    for group, g in pool.groupby("position_group"):
        if len(g) < 2 * k:
            continue
        rank = g["_growth"].rank(pct=True)
        rel = np.select([rank > 0.95, rank > 0.90, rank > 0.80], [3.0, 2.0, 1.0], 0.0)
        relevance = dict(zip(g["player_id"], rel))
        hits = {p for p, r in relevance.items() if r > 0}
        for col in ["wonderkid_score", "position_score", "market_value_eur"]:
            ranked = g.sort_values(col, ascending=False)["player_id"].tolist()
            rows.append({"ranking": col, "position_group": group, "havuz": len(g),
                         f"precision@{k}": precision_at_k(ranked, hits, k),
                         f"ndcg@{k}": ndcg_at_k(ranked, relevance, k),
                         "taban_oran": len(hits) / len(g),
                         "spearman": g[col].corr(g["_growth"], method="spearman")})
    res = pd.DataFrame(rows)
    return res.groupby("ranking").mean(numeric_only=True).round(3).reset_index() if len(res) else res


def synthetic_backtest(out: PipelineOutput, k: int = 10) -> pd.DataFrame:
    """Sentetik t / t+1 sezonlarıyla Historical Backtesting.
    t sezonunda genç oyuncular wonderkid_score ile sıralanır; t+1 sezonunda mevki
    puanı ilk %20'ye girenler 'isabet' sayılır. Kıyas: piyasa değeri ve yalnız mevki puanı."""
    leagues = config.FAST_MODE_LEAGUES if out.fast_mode else list(config.LEAGUES)
    _, latents = generate_sample_dataset(fast_mode=out.fast_mode, leagues=leagues, return_latents=True)
    t1 = preprocess(generate_next_season(latents), min_minutes=out.min_minutes)
    t1 = position_scores(t1)
    res = historical_backtest(out.data, t1, ranking_col="wonderkid_score", outcome_col="position_score",
                              k=k, baselines=["position_score", "market_value_eur"])
    return res.groupby("ranking")[[f"precision@{k}", f"ndcg@{k}"]].mean().round(3).reset_index()
