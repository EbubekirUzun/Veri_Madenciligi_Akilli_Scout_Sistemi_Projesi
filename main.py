"""
Akıllı Scout Sistemi - Komut satırı arayüzü
==========================================
Örnekler:
  python main.py --fast                                # MVP: tek lig, saniyeler içinde
  python main.py --reference "Victor Osimhen" --top 5  # Tam örnek veri, 16 lig
  python main.py --source auto                         # Canlı veri dene, olmazsa örnek veri
  python main.py --fast --export                       # Sonuçları outputs/ klasörüne CSV + Excel
"""
from __future__ import annotations

import argparse
import logging
import sys
import time

import pandas as pd

import config
from data.storage import export_results
from models.clustering import summary_table
from models.hidden_gems import find_hidden_gems
from models.scoring_and_anomalies import top_by_position
from models.similarity_engine import SimilarityEngine, result_columns
from pipeline import evaluate, run_pipeline


def _print(title: str, df: pd.DataFrame | None = None) -> None:
    print(f"\n{'=' * 100}\n{title}\n{'=' * 100}")
    if df is not None:
        print(df.to_string(index=False))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Akıllı Scout Sistemi")
    ap.add_argument("--source", choices=["real", "sample", "live", "auto"], default="sample")
    ap.add_argument("--fast", action="store_true", help="Hızlı test / MVP modu (tek lig)")
    ap.add_argument("--min-minutes", type=int, default=None)
    ap.add_argument("--reference", default=None)
    ap.add_argument("--top", type=int, default=config.SIMILARITY.top_n_per_tier)
    ap.add_argument("--no-eval", action="store_true", help="Doğrulama raporunu atla")
    ap.add_argument("--export", action="store_true", help="CSV + Excel dışa aktar")
    args = ap.parse_args(argv)
    args.reference = args.reference or (
        config.REAL_REFERENCE_PLAYER if args.source == "real" else config.DEFAULT_REFERENCE_PLAYER)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for stream in (sys.stdout, sys.stderr):  # Windows konsolunda Türkçe karakterler
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 70)

    t0 = time.time()
    out = run_pipeline(source=args.source, fast_mode=args.fast, min_minutes=args.min_minutes)
    df = out.data
    _print(f"VERİ: {len(df)} oyuncu | kaynak={out.source} | min dakika={out.min_minutes} | "
           f"{df['league'].nunique()} lig | {time.time() - t0:.1f} sn")

    _print("ROL KÜMELEME (PCA + K-Means / Hiyerarşik)", summary_table(out.clusters))

    for group in ["ST", "CB"]:
        _print(f"MODÜL 1 - En iyi 5: {config.POSITION_GROUP_LABELS[group]}",
               top_by_position(df, group, n=5).round(1))

    wk_cols = ["player_name", "age", "position_group", "team", "league", "position_score",
               "anomaly_score", "wonderkid_score", "role_label"]
    wk = df[df["wonderkid"]].sort_values("wonderkid_score", ascending=False)[wk_cols].head(15)
    _print(f"MODÜL 1 - WONDERKID ({int(df['wonderkid'].sum())} oyuncu; Isolation Forest + LOF)", wk.round(1))

    gems = find_hidden_gems(df)[["player_name", "age", "team", "league", "primary_position", "position_score",
                                 "market_value_eur", "expected_value_eur", "value_ratio", "role_mix"]]
    _print(f"GİZLİ YETENEK ({len(gems)} oyuncu; yaş ≤ {config.HIDDEN_GEMS.max_age}, "
           f"değer ≤ €{config.HIDDEN_GEMS.max_value / 1e6:.0f}M)", gems.head(15).round(1))

    engine = SimilarityEngine(df)
    dna, tiers, all_res = engine.find_similar(args.reference, top_n_per_tier=args.top)
    _print(f"MODÜL 2 - REFERANS DNA: {dna.player['player_name']} ({dna.player['team']}, "
           f"rol: {dna.player.get('role_label', '-')})", dna.describe())
    show = ["player_name", "age", "team", "league", "scout_score", "general_similarity",
            "strength_overlap", "same_role_cluster", "matched_metrics"]
    for tier in config.AGE_TIER_ORDER:
        _print(f"MODÜL 2 - {tier.upper()} ({config.AGE_TIER_DESCRIPTIONS[tier]})", tiers[tier][show])
        if len(tiers[tier]):
            print(f"\n  Gerekçe (#1): {tiers[tier].iloc[0]['scout_rationale']}")

    if not args.no_eval:
        report = evaluate(out)
        _print("DEĞERLENDİRME - Küme kalitesi, kararlılık (bootstrap ARI), dışsal doğrulama", report["clustering"])
        if len(report.get("gems", [])):
            _print("DEĞERLENDİRME - Gizli yetenek listesi (Haziran 2025 -> Haziran 2026 gerçek değer)", report["gems"])
        if "backtest" in report:
            _print("DEĞERLENDİRME - Historical Backtesting (genç oyuncular, t -> t+1)", report["backtest"])

    if args.export:
        frames = {tier: tiers[tier][result_columns()] for tier in config.AGE_TIER_ORDER}
        frames["wonderkids"] = wk
        frames["gizli_yetenek"] = gems
        frames["clusters"] = summary_table(out.clusters)
        paths = export_results(frames, basename=f"scout_{dna.player['player_name'].replace(' ', '_')}")
        _print("DIŞA AKTARIM")
        for k, v in paths.items():
            print(f"  {k}: {v}")
    print(f"\nToplam süre: {time.time() - t0:.1f} sn")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
