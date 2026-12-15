"""
Veri Toplama Katmanı (CRISP-DM 2: Veri Anlayışı)
================================================
Kaynaklar:
  * FBref      -> soccerdata.FBref       (dakika, yaş, mevki, şut, pas, taşıma, savunma, hava topu)
  * Understat  -> soccerdata.Understat   (xG, npxG, xA)  [yalnızca 5 büyük lig]
  * Transfermarkt -> requests + BeautifulSoup4 (piyasa değeri, sözleşme, mevki)
  * Dinamik sayfalar -> Playwright (opsiyonel)

Güvenli & hızlı çekim:
  * RateLimiter: istekler arası minimum bekleme + rastgele jitter
  * Retry / exponential backoff: 429 ve 5xx hatalarında
  * DiskCache: cache/ klasöründe URL bazlı HTML önbelleği (TTL ile)
  * soccerdata kendi önbelleğini (~/soccerdata) kullanır

`load_dataset()` tek giriş noktasıdır:
  source="sample" -> sentetik veri (anında)
  source="live"   -> canlı çekim, hata olursa exception
  source="auto"   -> canlı dener, olmazsa sentetik veriye düşer
"""
from __future__ import annotations

import difflib
import hashlib
import logging
import random
import re
import time
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

import config
from data.sample_data import generate_sample_dataset

log = logging.getLogger("scout.scraper")

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)

# Transfermarkt lig kodları
TRANSFERMARKT_CODES = {
    "ENG-Premier League": ("premier-league", "GB1"),
    "ESP-La Liga": ("laliga", "ES1"),
    "GER-Bundesliga": ("bundesliga", "L1"),
    "ITA-Serie A": ("serie-a", "IT1"),
    "FRA-Ligue 1": ("ligue-1", "FR1"),
    "POR-Primeira Liga": ("liga-portugal", "PO1"),
    "NED-Eredivisie": ("eredivisie", "NL1"),
    "BEL-Pro League": ("jupiler-pro-league", "BE1"),
    "TUR-Süper Lig": ("super-lig", "TR1"),
    "BRA-Série A": ("campeonato-brasileiro-serie-a", "BRA1"),
    "ARG-Liga Profesional": ("torneo-apertura", "AR1N"),
    "DEN-Superliga": ("superligaen", "DK1"),
    "SWE-Allsvenskan": ("allsvenskan", "SE1"),
    "NOR-Eliteserien": ("eliteserien", "NO1"),
    "SUI-Super League": ("super-league", "C1"),
    "AUT-Bundesliga": ("bundesliga", "A1"),
}


# ---------------------------------------------------------------------------
# Altyapı: rate limit, önbellek, HTTP istemcisi
# ---------------------------------------------------------------------------
class RateLimiter:
    """İstekler arasında en az `min_interval` sn + [0, jitter] sn bekler."""

    def __init__(self, min_interval: float = 3.0, jitter: float = 1.5):
        self.min_interval = min_interval
        self.jitter = jitter
        self._last = 0.0

    def wait(self) -> None:
        elapsed = time.monotonic() - self._last
        target = self.min_interval + random.uniform(0, self.jitter)
        if elapsed < target:
            time.sleep(target - elapsed)
        self._last = time.monotonic()


class DiskCache:
    """URL -> HTML disk önbelleği (cache/http/<sha1>.html), TTL saat cinsinden."""

    def __init__(self, directory: Path = config.CACHE_DIR / "http", ttl_hours: float = 72):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.ttl = ttl_hours * 3600

    def _path(self, key: str) -> Path:
        return self.dir / f"{hashlib.sha1(key.encode('utf-8')).hexdigest()}.html"

    def get(self, key: str) -> str | None:
        p = self._path(key)
        if p.exists() and (time.time() - p.stat().st_mtime) < self.ttl:
            return p.read_text(encoding="utf-8")
        return None

    def set(self, key: str, value: str) -> None:
        self._path(key).write_text(value, encoding="utf-8")


class HttpClient:
    """requests tabanlı, önbellekli, rate-limitli ve retry/backoff'lu istemci."""

    def __init__(self, rate_limiter: RateLimiter | None = None, cache: DiskCache | None = None,
                 max_retries: int = 4, backoff: float = 2.0, timeout: float = 30.0):
        import requests  # geç import: sentetik modda gerekmez

        self.session = requests.Session()
        self.session.headers.update({"User-Agent": USER_AGENT, "Accept-Language": "en-US,en;q=0.9"})
        self.rate = rate_limiter or RateLimiter()
        self.cache = cache or DiskCache()
        self.max_retries = max_retries
        self.backoff = backoff
        self.timeout = timeout

    def get(self, url: str, use_cache: bool = True) -> str:
        if use_cache and (cached := self.cache.get(url)) is not None:
            return cached
        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            self.rate.wait()
            try:
                resp = self.session.get(url, timeout=self.timeout)
                if resp.status_code in (429, 500, 502, 503, 504):
                    raise RuntimeError(f"HTTP {resp.status_code}")
                resp.raise_for_status()
                self.cache.set(url, resp.text)
                return resp.text
            except Exception as err:  # noqa: BLE001 - ağ hataları çeşitli
                last_err = err
                wait = self.backoff ** attempt + random.uniform(0, 1)
                log.warning("GET %s başarısız (%s), %d. deneme, %.1fs bekleniyor", url, err, attempt + 1, wait)
                time.sleep(wait)
        raise RuntimeError(f"{url} alınamadı: {last_err}")


class PlaywrightFetcher:
    """JavaScript ile render edilen sayfalar için (opsiyonel bağımlılık).
    Kurulum: pip install playwright && python -m playwright install chromium
    """

    def __init__(self, cache: DiskCache | None = None, rate_limiter: RateLimiter | None = None):
        self.cache = cache or DiskCache()
        self.rate = rate_limiter or RateLimiter()

    def get(self, url: str, wait_selector: str | None = None, use_cache: bool = True) -> str:
        if use_cache and (cached := self.cache.get(url)) is not None:
            return cached
        from playwright.sync_api import sync_playwright

        self.rate.wait()
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True)
            page = browser.new_page(user_agent=USER_AGENT)
            page.goto(url, wait_until="domcontentloaded", timeout=60_000)
            if wait_selector:
                page.wait_for_selector(wait_selector, timeout=30_000)
            html = page.content()
            browser.close()
        self.cache.set(url, html)
        return html


# ---------------------------------------------------------------------------
# Yardımcılar
# ---------------------------------------------------------------------------
def normalize_name(name: str) -> str:
    """'Benjamin Šeško' -> 'benjamin sesko' (eşleştirme anahtarı)."""
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z ]", "", s.lower()).strip()


def _flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = [
            "_".join(str(c) for c in col if c and not str(c).startswith("Unnamed")).strip("_")
            for col in df.columns
        ]
    return df


def _pick(df: pd.DataFrame, candidates: list[str]) -> pd.Series:
    for c in candidates:
        if c in df.columns:
            return pd.to_numeric(df[c], errors="coerce")
    return pd.Series(np.nan, index=df.index)


# ---------------------------------------------------------------------------
# FBref (soccerdata)
# ---------------------------------------------------------------------------
# hedef sütun -> (stat_type, aday düzleştirilmiş sütun adları)
FBREF_MAP: dict[str, tuple[str, list[str]]] = {
    "minutes_played": ("standard", ["Playing Time_Min"]),
    "goals": ("standard", ["Performance_Gls"]),
    "assists": ("standard", ["Performance_Ast"]),
    "xg": ("standard", ["Expected_xG"]),
    "npxg": ("standard", ["Expected_npxG"]),
    "xag": ("standard", ["Expected_xAG"]),
    "progressive_carries": ("standard", ["Progression_PrgC"]),
    "progressive_passes": ("standard", ["Progression_PrgP"]),
    "progressive_passes_received": ("standard", ["Progression_PrgR"]),
    "shots": ("shooting", ["Standard_Sh"]),
    "shots_on_target": ("shooting", ["Standard_SoT"]),
    "xg_per_shot": ("shooting", ["Expected_npxG/Sh"]),
    "pass_completion_pct": ("passing", ["Total_Cmp%"]),
    "long_pass_completion_pct": ("passing", ["Long_Cmp%"]),
    "progressive_pass_distance": ("passing", ["Total_PrgDist"]),
    "key_passes": ("passing", ["KP"]),
    "passes_into_penalty_area": ("passing", ["PPA"]),
    "xa": ("passing", ["Expected_xA", "xA"]),
    "through_balls": ("passing_types", ["Pass Types_TB"]),
    "crosses_completed": ("passing", ["CrsPA"]),
    "tackles": ("defense", ["Tackles_Tkl"]),
    "interceptions": ("defense", ["Int"]),
    "clearances": ("defense", ["Clr"]),
    "errors": ("defense", ["Err"]),
    "att_3rd_ball_recoveries": ("defense", ["Tackles_Att 3rd"]),  # 3. bölge top kazanma vekili
    "blocks": ("defense", ["Blocks_Blocks"]),
    "duels_won_pct": ("defense", ["Challenges_Tkl%"]),
    "penalty_area_touches": ("possession", ["Touches_Att Pen"]),
    "successful_take_ons": ("possession", ["Take-Ons_Succ"]),
    "take_on_success_pct": ("possession", ["Take-Ons_Succ%"]),
    "carries_into_penalty_area": ("possession", ["Carries_CPA"]),
    "fouls_drawn": ("misc", ["Performance_Fld"]),
    "ball_recoveries": ("misc", ["Performance_Recov"]),
    "aerials_won": ("misc", ["Aerial Duels_Won"]),
    "aerial_win_pct": ("misc", ["Aerial Duels_Won%"]),
    "saves": ("keeper", ["Performance_Saves"]),
    "save_pct": ("keeper", ["Performance_Save%"]),
    "psxg_minus_ga": ("keeper_adv", ["Expected_PSxG+/-"]),
    "crosses_stopped_pct": ("keeper_adv", ["Crosses_Stp%"]),
    "sweeper_actions": ("keeper_adv", ["Sweeper_#OPA"]),
    "launch_completion_pct": ("keeper_adv", ["Launched_Cmp%"]),
}


class FBrefCollector:
    def __init__(self, leagues: list[str], season: str = config.SEASON):
        import soccerdata as sd  # geç import (requirements-live.txt)

        ids = [config.LEAGUES[l]["soccerdata_id"] for l in leagues if config.LEAGUES[l]["soccerdata_id"]]
        if not ids:
            raise ValueError("Seçili liglerin hiçbiri soccerdata/FBref'te tanımlı değil "
                             "(config.LEAGUES['...']['soccerdata_id']).")
        self.fbref = sd.FBref(leagues=ids, seasons=season)
        self.season = season

    def collect(self) -> pd.DataFrame:
        frames: dict[str, pd.DataFrame] = {}
        for stat_type in sorted({v[0] for v in FBREF_MAP.values()}):
            try:
                raw = self.fbref.read_player_season_stats(stat_type=stat_type)
                frames[stat_type] = _flatten_columns(raw.reset_index())
                log.info("FBref %s: %d satır", stat_type, len(frames[stat_type]))
            except Exception as err:  # noqa: BLE001
                log.warning("FBref %s okunamadı: %s", stat_type, err)
        if "standard" not in frames:
            raise RuntimeError("FBref standart istatistikleri alınamadı.")

        keys = ["league", "season", "team", "player"]
        base = frames["standard"]
        out = base[keys].copy()
        out["nationality"] = base.get("nation", pd.Series("", index=base.index)).astype(str).str.split().str[-1]
        out["fbref_pos"] = base.get("pos", pd.Series("", index=base.index)).astype(str)
        out["age"] = pd.to_numeric(base.get("age", pd.Series(np.nan, index=base.index)).astype(str).str.split("-").str[0], errors="coerce")
        born = pd.to_numeric(base.get("born", pd.Series(np.nan, index=base.index)), errors="coerce")
        out["birth_date"] = born.map(lambda y: f"{int(y)}-07-01" if pd.notna(y) else None)

        for target, (stat_type, cands) in FBREF_MAP.items():
            frame = frames.get(stat_type)
            if frame is None:
                out[target] = np.nan
                continue
            col = _pick(frame, cands)
            series = pd.concat([frame[keys], col.rename(target)], axis=1).drop_duplicates(keys)
            out = out.merge(series, on=keys, how="left")

        out["defensive_actions"] = out[["tackles", "interceptions", "blocks"]].fillna(0).sum(axis=1)
        out = out.rename(columns={"player": "player_name"})
        # soccerdata lig anahtarını config anahtarına çevir
        reverse = {v["soccerdata_id"]: k for k, v in config.LEAGUES.items() if v["soccerdata_id"]}
        out["league"] = out["league"].map(lambda x: reverse.get(x, x))
        out["primary_position"] = out.apply(infer_detailed_position, axis=1)
        return out


def infer_detailed_position(row: pd.Series) -> str:
    """FBref kaba mevkisini (FW/MF/DF/GK) istatistik profiline göre detaylandırır.
    Transfermarkt mevkisi varsa sonradan onunla ezilir."""
    pos = str(row.get("fbref_pos", "")).split(",")[0].strip().upper()
    mins = max(float(row.get("minutes_played") or 0), 1.0)
    p90 = lambda c: float(row.get(c) or 0) / mins * 90  # noqa: E731
    if pos == "GK":
        return "GK"
    if pos == "FW":
        return "LW" if (p90("successful_take_ons") > 1.6 or p90("crosses_completed") > 0.5) else "ST"
    if pos == "MF":
        if p90("key_passes") > 1.8 or p90("xa") > 0.18:
            return "CAM"
        return "CDM" if p90("tackles") + p90("interceptions") > 3.5 else "CM"
    if pos == "DF":
        return "LB" if (p90("crosses_completed") > 0.4 or p90("progressive_carries") > 2.0) else "CB"
    return "CM"


# ---------------------------------------------------------------------------
# Understat (soccerdata)
# ---------------------------------------------------------------------------
class UnderstatCollector:
    def __init__(self, leagues: list[str], season: str = config.SEASON):
        import soccerdata as sd

        ids = [config.LEAGUES[l]["soccerdata_id"] for l in leagues if config.LEAGUES[l].get("understat")]
        if not ids:
            raise ValueError("Understat yalnızca 5 büyük ligi kapsar.")
        self.understat = sd.Understat(leagues=ids, seasons=season)

    def collect(self) -> pd.DataFrame:
        raw = _flatten_columns(self.understat.read_player_season_stats().reset_index())
        out = pd.DataFrame({
            "player_name": raw.get("player"),
            "team": raw.get("team"),
            "us_xg": _pick(raw, ["xg"]),
            "us_npxg": _pick(raw, ["np_xg", "npxg"]),
            "us_xa": _pick(raw, ["xa"]),
            "us_shots": _pick(raw, ["shots"]),
        })
        out["us_xg_per_shot"] = out["us_npxg"] / out["us_shots"].replace(0, np.nan)
        return out


# ---------------------------------------------------------------------------
# Transfermarkt (requests + BeautifulSoup4)
# ---------------------------------------------------------------------------
class TransfermarktScraper:
    BASE = "https://www.transfermarkt.com"

    def __init__(self, client: HttpClient | None = None, season_year: int | None = None):
        self.client = client or HttpClient(RateLimiter(min_interval=4.0, jitter=2.0))
        self.season_year = season_year or 2000 + int(config.SEASON[:2])

    @staticmethod
    def parse_market_value(text: str) -> float:
        """'€45.00m' -> 45_000_000, '€800k' -> 800_000"""
        t = (text or "").replace("€", "").replace(",", ".").strip().lower()
        m = re.match(r"([\d.]+)\s*(bn|m|k|th\.)?", t)
        if not m:
            return np.nan
        val = float(m.group(1))
        mult = {"bn": 1e9, "m": 1e6, "k": 1e3, "th.": 1e3}.get(m.group(2) or "", 1.0)
        return val * mult

    def league_clubs(self, league: str) -> list[str]:
        from bs4 import BeautifulSoup

        slug, code = TRANSFERMARKT_CODES[league]
        url = f"{self.BASE}/{slug}/startseite/wettbewerb/{code}/saison_id/{self.season_year}"
        soup = BeautifulSoup(self.client.get(url), "lxml")
        links = {a["href"] for a in soup.select("table.items td.hauptlink a[href*='/startseite/verein/']")}
        return [self.BASE + h.replace("/startseite/", "/kader/") + "/plus/1" for h in sorted(links)]

    def club_squad(self, squad_url: str, league: str) -> pd.DataFrame:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(self.client.get(squad_url), "lxml")
        club = soup.select_one("h1")
        rows = []
        for tr in soup.select("table.items > tbody > tr"):
            name_a = tr.select_one("td.hauptlink a")
            if not name_a:
                continue
            tds = tr.find_all("td", recursive=False)
            inline = tr.select("table.inline-table tr")
            position = inline[1].get_text(strip=True) if len(inline) > 1 else ""
            texts = [td.get_text(" ", strip=True) for td in tds]
            contract = next((t for t in texts if re.search(r"\b20\d{2}\b", t) and "," in t), "")
            mv_td = tr.select_one("td.rechts.hauptlink")
            rows.append({
                "player_name": name_a.get_text(strip=True),
                "tm_team": club.get_text(strip=True) if club else "",
                "tm_position": position,
                "market_value_eur": self.parse_market_value(mv_td.get_text(strip=True) if mv_td else ""),
                "contract_end_year": int(m.group(0)) if (m := re.search(r"20\d{2}", contract)) else np.nan,
                "league": league,
            })
        return pd.DataFrame(rows)

    def collect(self, leagues: list[str], max_clubs: int | None = None) -> pd.DataFrame:
        frames = []
        for league in leagues:
            if league not in TRANSFERMARKT_CODES:
                continue
            try:
                for url in self.league_clubs(league)[:max_clubs]:
                    frames.append(self.club_squad(url, league))
            except Exception as err:  # noqa: BLE001
                log.warning("Transfermarkt %s alınamadı: %s", league, err)
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


TM_POSITION_MAP = {
    "Goalkeeper": "GK", "Centre-Back": "CB", "Left-Back": "LB", "Right-Back": "RB",
    "Defensive Midfield": "CDM", "Central Midfield": "CM", "Attacking Midfield": "CAM",
    "Left Midfield": "LM", "Right Midfield": "RM", "Left Winger": "LW", "Right Winger": "RW",
    "Second Striker": "CF", "Centre-Forward": "ST",
}


# ---------------------------------------------------------------------------
# Kaynak birleştirme
# ---------------------------------------------------------------------------
def _fuzzy_key_map(left: pd.Series, right: pd.Series, cutoff: float = 0.88) -> dict[str, str]:
    right_keys = list(set(right))
    mapping = {}
    for key in set(left):
        if key in right_keys:
            mapping[key] = key
        else:
            match = difflib.get_close_matches(key, right_keys, n=1, cutoff=cutoff)
            if match:
                mapping[key] = match[0]
    return mapping


def merge_sources(fbref: pd.DataFrame, understat: pd.DataFrame | None, tm: pd.DataFrame | None) -> pd.DataFrame:
    df = fbref.copy()
    df["_key"] = df["player_name"].map(normalize_name)

    if understat is not None and not understat.empty:
        us = understat.copy()
        us["_key"] = us["player_name"].map(normalize_name)
        us = us.drop_duplicates("_key")
        df["_us_key"] = df["_key"].map(_fuzzy_key_map(df["_key"], us["_key"]))
        df = df.merge(us.drop(columns=["player_name", "team"]).rename(columns={"_key": "_us_key"}),
                      on="_us_key", how="left")
        # Understat varsa xG / npxG / xA buradan; yoksa FBref değeri kalır
        for tgt, src in [("xg", "us_xg"), ("npxg", "us_npxg"), ("xa", "us_xa"), ("xg_per_shot", "us_xg_per_shot")]:
            df[tgt] = df[src].combine_first(df[tgt])
        df = df.drop(columns=[c for c in df.columns if c.startswith("us_")] + ["_us_key"])

    if tm is not None and not tm.empty:
        t = tm.copy()
        t["_key"] = t["player_name"].map(normalize_name)
        t = t.drop_duplicates("_key")
        df["_tm_key"] = df["_key"].map(_fuzzy_key_map(df["_key"], t["_key"]))
        df = df.merge(t[["_key", "tm_position", "market_value_eur", "contract_end_year"]]
                      .rename(columns={"_key": "_tm_key"}), on="_tm_key", how="left")
        tm_pos = df["tm_position"].map(TM_POSITION_MAP)
        df["primary_position"] = tm_pos.combine_first(df["primary_position"])
        df = df.drop(columns=["_tm_key", "tm_position"])

    for col in ["market_value_eur", "contract_end_year"]:
        if col not in df.columns:
            df[col] = np.nan
    df["secondary_positions"] = ""
    df["data_source"] = "canlı"
    df = df.drop(columns=["_key", "fbref_pos"], errors="ignore")
    df.insert(0, "player_id", [f"L{i:05d}" for i in range(1, len(df) + 1)])
    return df


# ---------------------------------------------------------------------------
# Tek giriş noktası
# ---------------------------------------------------------------------------
def collect_live(leagues: list[str], with_transfermarkt: bool = True, max_clubs: int | None = None) -> pd.DataFrame:
    fbref = FBrefCollector(leagues).collect()
    understat = None
    try:
        understat = UnderstatCollector(leagues).collect()
    except Exception as err:  # noqa: BLE001
        log.info("Understat atlandı: %s", err)
    tm = None
    if with_transfermarkt:
        try:
            tm = TransfermarktScraper().collect(leagues, max_clubs=max_clubs)
        except Exception as err:  # noqa: BLE001
            log.info("Transfermarkt atlandı: %s", err)
    return merge_sources(fbref, understat, tm)


def load_dataset(source: str = "sample", fast_mode: bool = False, leagues: list[str] | None = None,
                 use_storage_cache: bool = True) -> pd.DataFrame:
    """Ham (sezon toplamı) veri setini döndürür.

    source: "real" (datasets/ klasörü) | "sample" | "live" | "auto"
    """
    from data.storage import load_parquet, save_parquet

    if source == "real":
        from data.real_data import load_real_dataset

        return load_real_dataset()
    leagues = leagues or (config.FAST_MODE_LEAGUES if fast_mode else list(config.LEAGUES))
    if source in ("live", "auto"):
        cache_name = f"raw_live_{config.SEASON}_{hashlib.md5('|'.join(sorted(leagues)).encode()).hexdigest()[:8]}"
        if use_storage_cache and (cached := load_parquet(cache_name)) is not None:
            return cached
        try:
            df = collect_live(leagues)
            save_parquet(df, cache_name)
            return df
        except Exception as err:  # noqa: BLE001
            if source == "live":
                raise
            log.warning("Canlı veri alınamadı (%s) -> sentetik örnek veriye geçiliyor.", err)
    return generate_sample_dataset(fast_mode=fast_mode, leagues=leagues)
