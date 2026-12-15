"""
Ön İşleme ve Özellik Mühendisliği (CRISP-DM 3: Veri Hazırlama)
==============================================================
1) Temizlik       : tekrar eden kayıtlar, tip dönüşümü, eksik değer doldurma
2) Dakika filtresi: minutes_played >= MIN_MINUTES (varsayılan 600)
3) Per-90         : (stat / minutes_played) * 90
4) Lig düzeltmesi : per90_val * league_coef   (0.65 - 1.00)
5) Bileşik metrik : finishing_efficiency, aerial_dominance_idx, pressing_intensity, threat_score ...
6) Mevki içi Z-Score ( z = (x - μ) / σ ) ve Percentile (0-100)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config

DEMOGRAPHIC_COLUMNS = [
    "player_id", "player_name", "age", "age_tier", "birth_date", "nationality", "team", "league",
    "league_coef", "primary_position", "secondary_positions", "position_group", "minutes_played",
    "market_value_eur", "contract_end_year",
]

# Bileşik sayaçlar (aynı birim -> toplanabilir), per-90'dan önce oluşturulur
_RAW_COMPOSITES = {
    "tkl_int": ["tackles", "interceptions"],
    "tkl_int_clr": ["tackles", "interceptions", "clearances"],
}


def analysis_features() -> list[str]:
    """Z-Score / percentile hesaplanacak tüm analiz özellikleri."""
    feats: set[str] = {"threat_score", "finishing_efficiency"}
    for weights in config.POSITION_WEIGHTS.values():
        feats.update(weights)
    for cols in config.ROLE_FEATURES.values():
        feats.update(cols)
    return sorted(feats)


def _age_from_birth(birth: pd.Series, ref_date=None) -> pd.Series:
    b = pd.to_datetime(birth, errors="coerce")
    ref = pd.Timestamp(ref_date or config.AGE_REFERENCE_DATE)
    years = ref.year - b.dt.year
    before_bday = (b.dt.month > ref.month) | ((b.dt.month == ref.month) & (b.dt.day > ref.day))
    return (years - before_bday.astype("Int64")).astype("Float64")


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    df.columns = [str(c).strip() for c in df.columns]

    numeric = config.COUNT_METRICS + config.GK_COUNT_METRICS + config.RATE_METRICS + config.GK_RATE_METRICS
    for col in numeric + ["minutes_played", "age", "market_value_eur", "contract_end_year", "blocks"]:
        if col not in df.columns:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce")

    for col in ["player_name", "team", "league", "primary_position", "nationality", "secondary_positions"]:
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].fillna("").astype(str).str.strip()

    # Yaş: doğum tarihinden hesapla, yoksa mevcut sütunu kullan
    if "birth_date" in df.columns:
        ref_date = df["age_reference_date"].iloc[0] if "age_reference_date" in df.columns else None
        df["age"] = _age_from_birth(df["birth_date"], ref_date).astype(float).combine_first(df["age"])
    df = df[df["age"].notna() & df["minutes_played"].notna() & (df["player_name"] != "")]

    # Aynı oyuncu - takım - sezon tekrarları: en çok dakika oynanan kayıt kalır
    keys = [c for c in ["player_name", "birth_date", "team", "season"] if c in df.columns]
    df = df.sort_values("minutes_played", ascending=False).drop_duplicates(keys)

    df["primary_position"] = df["primary_position"].str.upper().replace("", "CM")
    df["position_group"] = df["primary_position"].map(config.position_to_group)

    # Sayaçlarda eksik = 0 (kaleci metrikleri yalnızca kaleciler için)
    outfield_counts = config.COUNT_METRICS + ["blocks"]
    df[outfield_counts] = df[outfield_counts].fillna(0)
    is_gk = df["position_group"] == "GK"
    df.loc[is_gk, config.GK_COUNT_METRICS] = df.loc[is_gk, config.GK_COUNT_METRICS].fillna(0)

    # Oran metriklerinde eksik değer -> mevki grubu medyanı
    for col in config.RATE_METRICS + config.GK_RATE_METRICS:
        df[col] = df[col].fillna(df.groupby("position_group")[col].transform("median"))
    # xG/şut kaynakta yoksa türet
    derived_xgps = df["npxg"] / df["shots"].replace(0, np.nan)
    df["xg_per_shot"] = df["xg_per_shot"].fillna(derived_xgps).fillna(0.0)
    df["xag"] = df["xag"].where(df["xag"] > 0, df["xa"])
    if "defensive_actions" in df.columns:
        fallback = df["tackles"] + df["interceptions"] + df["blocks"]
        df["defensive_actions"] = df["defensive_actions"].where(df["defensive_actions"] > 0, fallback)
    return df.reset_index(drop=True)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "league_coef" not in df.columns:
        df["league_coef"] = df["league"].map(config.league_coef).astype(float)
    df["age_tier"] = df["age"].map(config.age_to_tier)

    for name, parts in _RAW_COMPOSITES.items():
        df[name] = df[parts].sum(axis=1)

    minutes = df["minutes_played"].clip(lower=1)
    count_cols = config.COUNT_METRICS + list(_RAW_COMPOSITES) + config.GK_COUNT_METRICS
    new_cols = {}
    for col in count_cols:
        p90 = df[col] / minutes * 90.0
        new_cols[f"{col}_p90"] = p90
        new_cols[f"{col}_p90_adj"] = p90 if col in config.SIGNED_METRICS else p90 * df["league_coef"]
    df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)

    # --- Dokümandaki türetilmiş bileşik metrikler (lig düzeltmeli per-90 üzerinden) ---
    df["finishing_efficiency"] = df["goals"] - df["npxg"]
    df["finishing_efficiency_p90"] = df["finishing_efficiency"] / minutes * 90.0
    df["aerial_dominance_idx"] = df["aerials_won_p90_adj"] * (df["aerial_win_pct"] / 100.0)
    df["pressing_intensity"] = df["att_3rd_ball_recoveries_p90_adj"] + df["defensive_actions_p90_adj"]
    df["threat_score"] = df["npxg_p90_adj"] + df["xag_p90_adj"]
    df["error_free_rate"] = (1.0 - df["errors_p90"]).clip(0, 1) * 100.0
    return df


def add_position_zscores(df: pd.DataFrame, features: list[str] | None = None) -> pd.DataFrame:
    """Her mevki grubunda kendi havuzuna göre z-score ve percentile (0-100)."""
    df = df.copy()
    features = [f for f in (features or analysis_features()) if f in df.columns]
    grouped = df.groupby("position_group")[features]
    mean = grouped.transform("mean")
    std = grouped.transform("std").replace(0, np.nan)
    z = ((df[features] - mean) / std).fillna(0.0)
    pct = grouped.rank(pct=True, method="average") * 100.0
    z.columns = [f"{c}_z" for c in features]
    pct.columns = [f"{c}_pct" for c in features]
    return pd.concat([df, z, pct.fillna(50.0)], axis=1)


def preprocess(raw: pd.DataFrame, min_minutes: int = config.MIN_MINUTES) -> pd.DataFrame:
    """Uçtan uca ön işleme hattı."""
    df = clean(raw)
    df = df[df["minutes_played"] >= min_minutes]
    df = add_features(df)
    df = add_position_zscores(df)
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Veri sözlüğü: 6 veri sınıfı (doküman tablosu)
# ---------------------------------------------------------------------------
_DICTIONARY = [
    # (sınıf, sütun, tip, kaynak, görev)
    ("1. Demografik & Bağlamsal", "player_id", "str", "Sistem", "Benzersiz oyuncu anahtarı"),
    ("1. Demografik & Bağlamsal", "player_name", "str", "FBref / TM", "Oyuncu adı (kaynak birleştirme anahtarı)"),
    ("1. Demografik & Bağlamsal", "age", "int", "FBref", "Yaş (referans tarihe göre doğum tarihinden)"),
    ("1. Demografik & Bağlamsal", "age_tier", "category", "Türetilmiş", "Genç (<=23) / Orta Yaşlı (24-28) / Yaşlı (>=29)"),
    ("1. Demografik & Bağlamsal", "birth_date", "date", "FBref / TM", "Doğum tarihi"),
    ("1. Demografik & Bağlamsal", "nationality", "str", "FBref", "Uyruk"),
    ("1. Demografik & Bağlamsal", "team", "str", "FBref / TM", "Güncel kulüp"),
    ("1. Demografik & Bağlamsal", "league", "str", "Config", "Lig anahtarı"),
    ("1. Demografik & Bağlamsal", "league_coef", "float [0.65-1.00]", "Config", "Lig zorluk katsayısı"),
    ("1. Demografik & Bağlamsal", "primary_position", "str", "TM / FBref", "Ana mevki"),
    ("1. Demografik & Bağlamsal", "secondary_positions", "str (virgüllü)", "TM", "Yan mevkiler"),
    ("1. Demografik & Bağlamsal", "minutes_played", "int", "FBref", "Oynanan dakika (filtre & per-90 paydası)"),
    ("1. Demografik & Bağlamsal", "market_value_eur", "int", "Transfermarkt", "Tahmini piyasa değeri (€)"),
    ("1. Demografik & Bağlamsal", "contract_end_year", "int", "Transfermarkt", "Sözleşme bitiş yılı"),
    ("2. Hücum & Bitiricilik", "goals", "int", "FBref", "Gol"),
    ("2. Hücum & Bitiricilik", "assists", "int", "FBref", "Asist"),
    ("2. Hücum & Bitiricilik", "shots", "int", "FBref", "Şut"),
    ("2. Hücum & Bitiricilik", "shots_on_target", "int", "FBref", "İsabetli şut"),
    ("2. Hücum & Bitiricilik", "xg", "float", "Understat", "Beklenen gol"),
    ("2. Hücum & Bitiricilik", "npxg", "float", "Understat", "Penaltısız beklenen gol"),
    ("2. Hücum & Bitiricilik", "xg_per_shot", "float", "Understat", "Şut kalitesi (npxG / şut)"),
    ("2. Hücum & Bitiricilik", "penalty_area_touches", "int", "FBref", "Ceza sahası içinde topla buluşma"),
    ("3. Pas & Oyun Kurulumu", "progressive_passes", "int", "FBref", "İlerleyici pas"),
    ("3. Pas & Oyun Kurulumu", "key_passes", "int", "FBref", "Kilit pas"),
    ("3. Pas & Oyun Kurulumu", "xa", "float", "Understat", "Beklenen asist"),
    ("3. Pas & Oyun Kurulumu", "xag", "float", "FBref", "Beklenen asistli gol"),
    ("3. Pas & Oyun Kurulumu", "passes_into_penalty_area", "int", "FBref", "Ceza sahasına pas"),
    ("3. Pas & Oyun Kurulumu", "pass_completion_pct", "float (%)", "FBref", "Pas isabeti"),
    ("3. Pas & Oyun Kurulumu", "progressive_pass_distance", "float", "FBref", "İlerleyici pas mesafesi (m)"),
    ("4. Top Taşıma & Dripling", "successful_take_ons", "int", "FBref", "Başarılı dripling"),
    ("4. Top Taşıma & Dripling", "take_on_success_pct", "float (%)", "FBref", "Dripling başarı oranı"),
    ("4. Top Taşıma & Dripling", "progressive_carries", "int", "FBref", "İlerleyici top taşıma"),
    ("4. Top Taşıma & Dripling", "carries_into_penalty_area", "int", "FBref", "Ceza sahasına top taşıma"),
    ("4. Top Taşıma & Dripling", "fouls_drawn", "int", "FBref", "Kazanılan faul"),
    ("5. Savunma, Pres & Fiziksel", "tackles", "int", "FBref", "Top kapma"),
    ("5. Savunma, Pres & Fiziksel", "interceptions", "int", "FBref", "Pas arası"),
    ("5. Savunma, Pres & Fiziksel", "clearances", "int", "FBref", "Uzaklaştırma"),
    ("5. Savunma, Pres & Fiziksel", "att_3rd_ball_recoveries", "int", "FBref", "3. bölgede top kazanma"),
    ("5. Savunma, Pres & Fiziksel", "defensive_actions", "int", "FBref", "Savunma aksiyonu (Tkl + Int + Blk)"),
    ("5. Savunma, Pres & Fiziksel", "aerials_won", "int", "FBref", "Kazanılan hava topu"),
    ("5. Savunma, Pres & Fiziksel", "aerial_win_pct", "float (%)", "FBref", "Hava topu kazanma oranı"),
    ("6. Ön İşleme & Türetilmiş", "minutes_played >= 600", "filtre", "Config", "Dakika eşiği (testte ayarlanabilir)"),
    ("6. Ön İşleme & Türetilmiş", "<stat>_p90", "float", "Türetilmiş", "(stat / minutes_played) * 90"),
    ("6. Ön İşleme & Türetilmiş", "<stat>_p90_adj", "float", "Türetilmiş", "per90_val * league_coef"),
    ("6. Ön İşleme & Türetilmiş", "<feature>_z / _pct", "float", "Türetilmiş", "Mevki içi z = (x - μ) / σ ve percentile (0-100)"),
    ("6. Ön İşleme & Türetilmiş", "finishing_efficiency", "float", "Türetilmiş", "goals - npxg (Bitiricilik verimliliği)"),
    ("6. Ön İşleme & Türetilmiş", "aerial_dominance_idx", "float", "Türetilmiş", "aerials_won_p90 * (aerial_win_pct / 100)"),
    ("6. Ön İşleme & Türetilmiş", "pressing_intensity", "float", "Türetilmiş", "att_3rd_ball_recoveries_p90 + defensive_actions_p90"),
    ("6. Ön İşleme & Türetilmiş", "threat_score", "float", "Türetilmiş", "npxg_p90_adj + xag_p90_adj"),
    ("6. Ön İşleme & Türetilmiş", "tkl_int / tkl_int_clr", "float", "Türetilmiş", "Top kapma + pas arası (+ uzaklaştırma)"),
    ("6. Ön İşleme & Türetilmiş", "error_free_rate", "float (0-100)", "Türetilmiş", "(1 - errors_p90) * 100 (Hata yapmama oranı)"),
]


def data_dictionary() -> pd.DataFrame:
    return pd.DataFrame(_DICTIONARY, columns=["Veri Sınıfı", "Sütun", "Veri Tipi", "Kaynak", "Görev"])
