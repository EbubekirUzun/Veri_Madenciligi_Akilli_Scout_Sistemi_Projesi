"""
Gerçek veri yükleyicisi: FBref 2024-25 (Kaggle CSV) + Transfermarkt (CSV.GZ)
============================================================================
* Sezon içinde takım değiştiren oyuncuların satırları birleştirilir: sayaçlar toplanır,
  yüzdeler toplamlardan yeniden hesaplanır (yüzdelerin ortalaması alınmaz).
* Transfermarkt eşleştirmesi: ad + doğum yılı; bulunamazsa aynı doğum yılı içinde
  ad benzerliği + kulüp kontrolü.
* market_value_eur        : sezon sonu (<= 2025-06-30) değeri
  market_value_next_eur   : bir yıl sonraki değer -> yalnızca backtest sonucu, modele girmez
* Kaynakta olmayan metrikler (baskı altında pas, uzun pas %) boş bırakılır;
  puanlamada config.METRIC_FALLBACKS devreye girer.
"""
from __future__ import annotations

import difflib
import logging
import re
import unicodedata

import numpy as np
import pandas as pd

import config

log = logging.getLogger("scout.real")

LEAGUE_MAP = {
    "Premier League": "ENG-Premier League", "La Liga": "ESP-La Liga", "Serie A": "ITA-Serie A",
    "Ligue 1": "FRA-Ligue 1", "Bundesliga": "GER-Bundesliga",
}

# hedef sütun -> FBref sütunu (tamamı toplanabilir sayaç)
COUNT_MAP = {
    "minutes_played": "Min", "goals": "Gls", "assists": "Ast", "shots": "Sh", "shots_on_target": "SoT",
    "xg": "xG", "npxg": "npxG", "xag": "xAG", "xa": "xA", "penalty_area_touches": "Att Pen",
    "progressive_passes": "PrgP", "progressive_carries": "PrgC", "progressive_passes_received": "PrgR",
    "key_passes": "KP", "passes_into_penalty_area": "PPA", "progressive_pass_distance": "PrgDist",
    "through_balls": "TB",
    "crosses_completed": "CrsPA",              # ceza sahasına isabetli orta
    "successful_take_ons": "Succ", "carries_into_penalty_area": "CPA", "fouls_drawn": "Fld_stats_misc",
    "tackles": "Tkl", "interceptions": "Int", "clearances": "Clr", "blocks": "Blocks_stats_defense",
    "errors": "Err", "ball_recoveries": "Recov", "aerials_won": "Won",
    "att_3rd_ball_recoveries": "Att 3rd",      # vekil: hücum bölgesinde top kapma
    "saves": "Saves", "psxg_minus_ga": "PSxG+/-", "sweeper_actions": "#OPA",
    # yalnızca oran hesaplamak için
    "_pass_cmp": "Cmp", "_pass_att": "Att", "_to_att": "Att_stats_possession", "_aer_lost": "Lost_stats_misc",
    "_chl_att": "Att_stats_defense", "_chl_lost": "Lost", "_sota": "SoTA", "_ga": "GA",
    "_launch_cmp": "Cmp_stats_keeper_adv", "_launch_att": "Att_stats_keeper_adv",
    "_crs_opp": "Opp", "_crs_stp": "Stp",
}


def is_available() -> bool:
    return config.REAL_FBREF_CSV.exists()


def name_key(name: str) -> str:
    s = str(name).translate(str.maketrans({"ø": "o", "Ø": "O", "ł": "l", "Ł": "L", "ı": "i", "đ": "d",
                                           "Đ": "D", "ß": "ss", "æ": "ae", "Æ": "AE", "-": " ", "ð": "d"}))
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii").lower()
    return " ".join(re.sub(r"[^a-z ]", "", s).split())


def load_fbref() -> pd.DataFrame:
    raw = pd.read_csv(config.REAL_FBREF_CSV, low_memory=False)
    missing = [c for c in COUNT_MAP.values() if c not in raw.columns]
    if missing:
        raise ValueError(f"FBref CSV'sinde beklenen sütunlar yok (light sürüm mü?): {missing}")
    df = pd.DataFrame({t: pd.to_numeric(raw[s], errors="coerce") for t, s in COUNT_MAP.items()})
    df["player_name"] = raw["Player"].str.strip()
    df["nationality"] = raw["Nation"].astype(str).str.split().str[-1]
    df["fbref_pos"] = raw["Pos"].fillna("")
    df["team"] = raw["Squad"]
    df["league"] = raw["Comp"].str.split(" ", n=1).str[1].map(LEAGUE_MAP)
    df["age"] = pd.to_numeric(raw["Age"], errors="coerce")
    df["born"] = pd.to_numeric(raw["Born"], errors="coerce")
    df = df[df["minutes_played"] > 0]

    # En çok oynadığı takım kimliği belirler; sayaçlar toplanır
    df = df.sort_values("minutes_played", ascending=False)
    keys = ["player_name", "born", "nationality"]
    counts = list(COUNT_MAP)
    g = df.groupby(keys, dropna=False, sort=False)
    out = g[["team", "league", "fbref_pos", "age"]].first().join(g[counts].sum(min_count=1))
    # Lig katsayısı, oynanan dakikayla ağırlıklı (iki ligde oynayanlar için)
    coef = df.assign(_c=df["league"].map(config.league_coef) * df["minutes_played"])
    cg = coef.groupby(keys, dropna=False, sort=False)
    out["league_coef"] = cg["_c"].sum() / cg["minutes_played"].sum()
    out = out.reset_index()

    def ratio(num, den):
        return 100 * num / den.where(den > 0)

    out["pass_completion_pct"] = ratio(out["_pass_cmp"], out["_pass_att"])
    out["take_on_success_pct"] = ratio(out["successful_take_ons"], out["_to_att"])
    aer = out["aerials_won"] + out["_aer_lost"]
    out["aerial_win_pct"] = ratio(out["aerials_won"], aer)
    # İkili mücadele = hava topu + dripling yapana karşı mücadele
    out["duels_won_pct"] = ratio(out["aerials_won"] + out["_chl_att"] - out["_chl_lost"], aer + out["_chl_att"])
    out["xg_per_shot"] = out["npxg"] / out["shots"].where(out["shots"] > 0)
    out["save_pct"] = ratio(out["saves"], out["_sota"])
    out["launch_completion_pct"] = ratio(out["_launch_cmp"], out["_launch_att"])
    out["crosses_stopped_pct"] = ratio(out["_crs_stp"], out["_crs_opp"])
    out["defensive_actions"] = out[["tackles", "interceptions", "blocks"]].sum(axis=1)
    return out.drop(columns=[c for c in out.columns if c.startswith("_")])


def _value_at(vals: pd.DataFrame, cutoff: str, not_before: str) -> pd.DataFrame:
    v = vals[(vals["date"] <= cutoff) & (vals["date"] >= not_before)]
    return v.sort_values("date").groupby("player_id").last()


def load_transfermarkt() -> pd.DataFrame:
    d = config.REAL_TM_DIR
    pl = pd.read_csv(d / "players.csv.gz", low_memory=False, usecols=[
        "player_id", "name", "last_season", "date_of_birth", "sub_position", "contract_expiration_date"])
    pl = pl[pl["last_season"] >= 2024]
    vals = pd.read_csv(d / "player_valuations.csv.gz", low_memory=False,
                       usecols=["player_id", "date", "market_value_in_eur", "current_club_name"])
    vals = vals[vals["player_id"].isin(pl["player_id"])]
    now = _value_at(vals, config.REAL_SEASON_END, "2024-01-01")
    nxt = _value_at(vals, "2026-06-30", "2026-01-01")
    pl["market_value_eur"] = pl["player_id"].map(now["market_value_in_eur"])
    pl["tm_club"] = pl["player_id"].map(now["current_club_name"]).fillna("")
    pl["market_value_next_eur"] = pl["player_id"].map(nxt["market_value_in_eur"])
    pl["birth_date"] = pl["date_of_birth"].astype(str).str[:10]
    pl["born"] = pd.to_numeric(pl["birth_date"].str[:4], errors="coerce")
    pl["contract_end_year"] = pd.to_numeric(pl["contract_expiration_date"].astype(str).str[:4], errors="coerce")
    pl["_key"] = pl["name"].map(name_key)
    return pl


_CLUB_ALIASES = {"Wolves": "Wolverhampton", "Gladbach": "Mönchengladbach", "Brest": "Brestois", "Rennes": "Rennais"}


def _club_match(a: str, b: str) -> bool:
    generic = {"fc", "cf", "club", "de", "calcio", "football", "real", "sc", "ac", "as", "city", "united", "the", "und"}
    a = _CLUB_ALIASES.get(a, a)
    ta, tb = set(name_key(a).split()) - generic, set(name_key(b).split()) - generic
    return bool(ta & tb)


def match_players(fb: pd.DataFrame, tm: pd.DataFrame) -> pd.Series:
    """FBref satırı -> Transfermarkt player_id (bulunamazsa NaN)."""
    by_year = {y: g for y, g in tm.groupby("born")}
    result = {}
    for i, name, born, team in zip(fb.index, fb["player_name"], fb["born"], fb["team"]):
        pool = by_year.get(born)
        if pool is None:
            continue
        key = name_key(name)
        exact = pool[pool["_key"] == key]
        if len(exact):
            # Adaş varsa: önce kulübü tutan, sonra değeri yüksek olan
            club = exact["tm_club"].map(lambda c: _club_match(team, c))
        # Tek kelimelik adlar (Emerson, Vitinha...) ayırt edici değil: kulüp de tutmalı
        if len(exact) and (club.any() or len(key.split()) > 1):
            result[i] = exact.assign(_c=club).sort_values(["_c", "market_value_eur"], ascending=False)["player_id"].iloc[0]
            continue
        same_club = pool[pool["tm_club"].map(lambda c: _club_match(team, c))]
        tokens = set(key.split())
        best, best_s = None, 0.0
        for pid, k in zip(same_club["player_id"], same_club["_key"]):
            tk = set(k.split())
            s = 0.95 if tokens <= tk or tk <= tokens else difflib.SequenceMatcher(None, key, k).ratio()
            if key.split()[-1:] == k.split()[-1:]:  # aynı kulüp + doğum yılı + soyad
                s = max(s, 0.85)
            if s > best_s:
                best, best_s = pid, s
        if best_s >= 0.75:
            result[i] = best
    return pd.Series(result, dtype="float64").reindex(fb.index)


def load_real_dataset() -> pd.DataFrame:
    from data.scraper import TM_POSITION_MAP, infer_detailed_position

    if not is_available():
        raise FileNotFoundError(f"Gerçek veri bulunamadı: {config.REAL_FBREF_CSV}")
    df = load_fbref()
    df["tm_id"] = np.nan
    inferred = df.apply(infer_detailed_position, axis=1)
    if (config.REAL_TM_DIR / "players.csv.gz").exists():
        tm = load_transfermarkt()
        df["tm_id"] = match_players(df, tm)
        # Aynı TM kaydı iki oyuncuya düşerse en çok oynayan tutar
        order = df.sort_values("minutes_played", ascending=False)
        df.loc[order.index[order["tm_id"].notna() & order.duplicated("tm_id")], "tm_id"] = np.nan
        cols = ["player_id", "sub_position", "birth_date", "market_value_eur", "market_value_next_eur", "contract_end_year"]
        df = df.merge(tm[cols].rename(columns={"player_id": "tm_id"}), on="tm_id", how="left")
        df["primary_position"] = df["sub_position"].map(TM_POSITION_MAP).combine_first(inferred)
        # Kaleci bilgisi maç verisinden kesindir
        gk = df["fbref_pos"].eq("GK")
        df.loc[gk, "primary_position"] = "GK"
        log.info("Transfermarkt eşleşmesi: %%%.1f", 100 * df["tm_id"].notna().mean())
    else:
        log.warning("Transfermarkt dosyaları yok -> mevki tahmini, piyasa değeri boş.")
        df["primary_position"] = inferred
    df["secondary_positions"] = ""
    df["season"] = config.REAL_SEASON
    df["age_reference_date"] = config.REAL_SEASON_END
    df["data_source"] = "gerçek"
    df["tm_matched"] = df["tm_id"].notna()
    df.insert(0, "player_id", [f"TM{int(t)}" if pd.notna(t) else f"FB{i:05d}" for i, t in enumerate(df["tm_id"])])
    return df.drop(columns=["sub_position", "tm_id", "fbref_pos", "born"], errors="ignore")
