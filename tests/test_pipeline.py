"""Uçtan uca duman testleri - çalıştırma: python -m pytest -q"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from data.preprocessing import preprocess  # noqa: E402
from data.sample_data import generate_sample_dataset  # noqa: E402
from data.scraper import TransfermarktScraper, normalize_name  # noqa: E402
from models.clustering import cluster_all_positions, style_matrix  # noqa: E402
from models.evaluation import external_validation, ndcg_at_k, precision_at_k  # noqa: E402
from models.hidden_gems import add_expected_value, find_hidden_gems  # noqa: E402
from models.scoring_and_anomalies import detect_wonderkids, normalize_weights, position_scores, resolve_weights  # noqa: E402
from models.similarity_engine import SimilarityEngine  # noqa: E402
from data import real_data  # noqa: E402
from pipeline import run_pipeline  # noqa: E402


@pytest.fixture(scope="module")
def processed() -> pd.DataFrame:
    raw = generate_sample_dataset(fast_mode=True)
    df = preprocess(raw, min_minutes=config.MIN_MINUTES_FAST)
    df, _ = cluster_all_positions(df)
    return detect_wonderkids(position_scores(df))


def test_position_weights_sum_to_one():
    for group, weights in config.POSITION_WEIGHTS.items():
        assert abs(sum(weights.values()) - 1.0) < 1e-9, group


def test_preprocessing_formulas(processed):
    row = processed.iloc[0]
    expected_p90 = row["shots"] / row["minutes_played"] * 90
    assert row["shots_p90"] == pytest.approx(expected_p90)
    assert row["shots_p90_adj"] == pytest.approx(expected_p90 * row["league_coef"])
    assert row["finishing_efficiency"] == pytest.approx(row["goals"] - row["npxg"])
    assert row["aerial_dominance_idx"] == pytest.approx(row["aerials_won_p90_adj"] * row["aerial_win_pct"] / 100)
    assert row["threat_score"] == pytest.approx(row["npxg_p90_adj"] + row["xag_p90_adj"])
    assert processed["minutes_played"].min() >= config.MIN_MINUTES_FAST
    assert set(processed["age_tier"]) <= set(config.AGE_TIER_ORDER)


def test_zscores_are_within_position(processed):
    for _, g in processed.groupby("position_group"):
        assert abs(g["npxg_p90_adj_z"].mean()) < 1e-6
        assert g["npxg_p90_adj_pct"].between(0, 100).all()


def test_style_matrix_removes_level():
    X = np.array([[1.0, 2.0, 3.0], [11.0, 12.0, 13.0]])
    S = style_matrix(X, remove_level=True)
    assert np.allclose(S[0], S[1])
    assert np.allclose(S.mean(axis=1), 0)


def test_clustering_assigns_every_player(processed):
    assert processed["role_label"].notna().all()
    assert processed["role_confidence"].between(0, 100).all()


def test_scores_and_wonderkids(processed):
    assert processed["position_score"].between(0, 100).all()
    wk = processed[processed["wonderkid"]]
    assert (wk["age"] <= config.WONDERKID_MAX_AGE).all()
    assert normalize_weights({"a": 2, "b": 2}) == {"a": 0.5, "b": 0.5}


def test_similarity_returns_three_tiers(processed):
    engine = SimilarityEngine(processed)
    dna, tiers, all_res = engine.find_similar(config.DEFAULT_REFERENCE_PLAYER, top_n_per_tier=3)
    assert dna.player["player_name"] == config.DEFAULT_REFERENCE_PLAYER
    assert len(dna.strengths) >= config.SIMILARITY.min_strengths
    assert list(tiers) == config.AGE_TIER_ORDER
    assert dna.player["player_id"] not in set(all_res["player_id"])
    for tier, frame in tiers.items():
        assert (frame["age_tier"] == tier).all()
        assert frame["scout_score"].is_monotonic_decreasing
        for col in ["general_similarity", "strength_overlap", "scout_score"]:
            assert frame[col].between(0, 100).all()
        assert frame["scout_rationale"].str.len().gt(20).all()


def test_ranking_metrics():
    assert precision_at_k(["a", "b", "c", "d"], {"a", "c"}, k=4) == 0.5
    assert ndcg_at_k(["a", "b"], {"a": 3, "b": 1}, k=2) == pytest.approx(1.0)
    assert ndcg_at_k(["b", "a"], {"a": 3, "b": 1}, k=2) < 1.0
    assert external_validation([0, 0, 1, 1], [1, 1, 0, 0])["ari"] == pytest.approx(1.0)


def test_scraper_helpers():
    assert normalize_name("Benjamin Šeško") == "benjamin sesko"
    assert TransfermarktScraper.parse_market_value("€45.00m") == 45_000_000
    assert TransfermarktScraper.parse_market_value("€800k") == 800_000


# --- Gerçek veri (datasets/ klasörü varsa) ---
real_only = pytest.mark.skipif(not real_data.is_available(), reason="datasets/ klasörü yok")


@real_only
def test_real_transfers_are_aggregated():
    fb = real_data.load_fbref()
    assert not fb.duplicated(["player_name", "born", "nationality"]).any()
    raw = pd.read_csv(config.REAL_FBREF_CSV, low_memory=False)
    assert fb["shots"].sum() == raw["Sh"].sum()
    for col in ["pass_completion_pct", "aerial_win_pct", "duels_won_pct", "save_pct"]:
        assert fb[col].dropna().between(0, 100).all(), col


@real_only
def test_real_pipeline_end_to_end():
    out = run_pipeline(source="real", persist=False)
    df = out.data
    assert df["tm_matched"].mean() > 0.95
    assert df["player_id"].is_unique
    assert df["role_label"].notna().all()
    assert df["position_score"].between(0, 100).all()
    _, tiers, _ = SimilarityEngine(df).find_similar(config.REAL_REFERENCE_PLAYER)
    assert all(len(t) for t in tiers.values())


def test_missing_metric_weight_is_transferred():
    df = pd.DataFrame({"position_group": ["CB"] * 2, "aerial_win_pct": [50.0, 60.0],
                       "pass_completion_pct": [80.0, 90.0], "long_pass_completion_pct": [np.nan, np.nan]})
    w = resolve_weights(df, "CB", {"CB": {"aerial_win_pct": 0.5, "long_pass_completion_pct": 0.5}})
    assert w == {"aerial_win_pct": 0.5, "pass_completion_pct": 0.5}


def test_auto_k_recovers_true_role_count():
    df = preprocess(generate_sample_dataset())
    _, res = cluster_all_positions(df)
    for group in ["W", "CAM", "CM", "FB", "CB", "GK"]:
        assert res[group].k == df.loc[df["position_group"] == group, "_true_role"].nunique(), group


def test_role_mix_is_consistent_with_label(processed):
    top = processed["role_mix"].str.split(" · ").str[0].str.split(" ", n=1).str[1]
    # Yerel optimuma tam yakınsamayan tek tük sınır oyuncusu dışında ana rol = en yakın merkez
    assert (top == processed["role_label"]).mean() > 0.98
    assert processed["role_share"].between(0, 100).all()


def test_hidden_gems_respect_filters_and_do_not_see_the_future():
    df = add_expected_value(position_scores(preprocess(generate_sample_dataset())))
    gems = find_hidden_gems(df, max_value=10e6, max_age=21, min_score=65)
    assert len(gems)
    assert (gems["market_value_eur"] <= 10e6).all() and (gems["age"] <= 21).all()
    assert (gems["position_score"] >= 65).all() and (gems["value_ratio"] > 1).all()
    # Gelecek sezonun değeri beklenen değeri etkilememeli
    leaky = add_expected_value(df.assign(market_value_next_eur=1e9))
    assert np.allclose(df["expected_value_eur"], leaky["expected_value_eur"], equal_nan=True)
