"""
Akıllı Scout Sistemi - Merkezi Konfigürasyon
=============================================
CRISP-DM 1. Aşama (İş Anlayışı) burada parametrelere dönüşür:
ligler + lig zorluk katsayıları, yaş katmanları, dakika eşiği, mevki ağırlık
vektörleri, rol (küme) arketipleri, benzerlik motoru ayarları ve hızlı test / MVP modu.

Tüm modüller ayarlarını yalnızca bu dosyadan okur. Arayüzden (Streamlit) gelen
ağırlık değişiklikleri bu varsayılanların üzerine yazılır, dosya değişmez.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

# ---------------------------------------------------------------------------
# Yollar
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent
CACHE_DIR = ROOT_DIR / "cache"            # HTTP / scraping önbelleği
STORAGE_DIR = ROOT_DIR / "storage"        # Parquet + SQLite
OUTPUT_DIR = ROOT_DIR / "outputs"         # CSV / Excel dışa aktarım
SQLITE_PATH = STORAGE_DIR / "scout.db"
# PostgreSQL için örn: "postgresql+psycopg2://user:pass@localhost:5432/scout"
DATABASE_URL = f"sqlite:///{SQLITE_PATH.as_posix()}"

for _d in (CACHE_DIR, STORAGE_DIR, OUTPUT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Genel çalışma ayarları
# ---------------------------------------------------------------------------
SEASON = "2526"                       # soccerdata sezon kodu (2025/26)
AGE_REFERENCE_DATE = date(2026, 7, 1)  # Yaş hesaplaması için referans tarih (sezon sonu)
RANDOM_STATE = 42

MIN_MINUTES = 600                     # Doküman varsayılanı
MIN_MINUTES_FAST = 300                # Hızlı test modunda daha düşük eşik

# Hızlı test / MVP modu: tek lig + küçük örneklem -> saniyeler içinde çalışır
FAST_MODE_LEAGUES = ["TUR-Süper Lig"]
SAMPLE_PLAYERS_PER_LEAGUE_FULL = 110   # ~15 lig x 110 = ~1.650 oyuncu (sentetik)
SAMPLE_PLAYERS_PER_LEAGUE_FAST = 180   # MVP: tek ligde daha kalabalık havuz

# ---------------------------------------------------------------------------
# Ligler ve lig zorluk katsayıları (0.65 - 1.00, UEFA katsayısı / Opta lig gücü bazlı)
# soccerdata_id: soccerdata'nın lig anahtarı (FBref için). None -> özel konfig gerekir.
# ---------------------------------------------------------------------------
LEAGUES: dict[str, dict] = {
    "ENG-Premier League": {"coef": 1.00, "country": "İngiltere", "soccerdata_id": "ENG-Premier League", "understat": True},
    "ESP-La Liga":        {"coef": 0.96, "country": "İspanya",   "soccerdata_id": "ESP-La Liga",        "understat": True},
    "GER-Bundesliga":     {"coef": 0.94, "country": "Almanya",   "soccerdata_id": "GER-Bundesliga",     "understat": True},
    "ITA-Serie A":        {"coef": 0.94, "country": "İtalya",    "soccerdata_id": "ITA-Serie A",        "understat": True},
    "FRA-Ligue 1":        {"coef": 0.89, "country": "Fransa",    "soccerdata_id": "FRA-Ligue 1",        "understat": True},
    "POR-Primeira Liga":  {"coef": 0.82, "country": "Portekiz",  "soccerdata_id": None, "understat": False},
    "NED-Eredivisie":     {"coef": 0.80, "country": "Hollanda",  "soccerdata_id": None, "understat": False},
    "BEL-Pro League":     {"coef": 0.77, "country": "Belçika",   "soccerdata_id": None, "understat": False},
    "TUR-Süper Lig":      {"coef": 0.75, "country": "Türkiye",   "soccerdata_id": None, "understat": False},
    "BRA-Série A":        {"coef": 0.78, "country": "Brezilya",  "soccerdata_id": None, "understat": False},
    "ARG-Liga Profesional": {"coef": 0.74, "country": "Arjantin", "soccerdata_id": None, "understat": False},
    "DEN-Superliga":      {"coef": 0.70, "country": "Danimarka", "soccerdata_id": None, "understat": False},
    "SWE-Allsvenskan":    {"coef": 0.67, "country": "İsveç",     "soccerdata_id": None, "understat": False},
    "NOR-Eliteserien":    {"coef": 0.67, "country": "Norveç",    "soccerdata_id": None, "understat": False},
    "SUI-Super League":   {"coef": 0.70, "country": "İsviçre",   "soccerdata_id": None, "understat": False},
    "AUT-Bundesliga":     {"coef": 0.71, "country": "Avusturya", "soccerdata_id": None, "understat": False},
}
DEFAULT_LEAGUE_COEF = 0.70  # Bilinmeyen lig gelirse


def league_coef(league: str) -> float:
    return float(LEAGUES.get(league, {}).get("coef", DEFAULT_LEAGUE_COEF))


# ---------------------------------------------------------------------------
# Yaş katmanları (Modül 2'nin zorunlu 3 katmanı)
# ---------------------------------------------------------------------------
AGE_TIERS: dict[str, tuple[int, int]] = {
    "Genç": (0, 23),          # <= 23 : gelecek yatırımı
    "Orta Yaşlı": (24, 28),   # 24-28 : prime dönem, anında ilk 11 katkısı
    "Yaşlı": (29, 99),        # >= 29 : kısa vadeli / tecrübe / rotasyon
}
AGE_TIER_ORDER = ["Genç", "Orta Yaşlı", "Yaşlı"]
AGE_TIER_DESCRIPTIONS = {
    "Genç": "Potansiyelli genç alternatif - gelecek yatırımı ve yeniden satış değeri.",
    "Orta Yaşlı": "Prime dönem - takıma girdiği an ilk 11 kalitesinde katkı.",
    "Yaşlı": "Tecrübeli çözüm - kısa vadeli yer doldurma, rotasyon, liderlik.",
}
WONDERKID_MAX_AGE = 23


def age_to_tier(age: float) -> str:
    for tier, (lo, hi) in AGE_TIERS.items():
        if lo <= age <= hi:
            return tier
    return "Yaşlı"


# ---------------------------------------------------------------------------
# Mevki grupları
# ---------------------------------------------------------------------------
POSITION_GROUPS: dict[str, list[str]] = {
    "ST": ["ST", "CF"],
    "W": ["LW", "RW", "LM", "RM"],
    "CAM": ["CAM", "AM"],
    "CM": ["CM", "CDM", "DM"],
    "FB": ["LB", "RB", "LWB", "RWB"],
    "CB": ["CB"],
    "GK": ["GK"],
}
POSITION_GROUP_LABELS = {
    "ST": "Santrafor (ST / CF)",
    "W": "Kanat (LW / RW)",
    "CAM": "Ofansif Orta Saha (CAM)",
    "CM": "Merkez / Defansif Orta Saha (CM / CDM)",
    "FB": "Bek (LB / RB)",
    "CB": "Stoper (CB)",
    "GK": "Kaleci (GK)",
}


def position_to_group(position: str) -> str:
    position = (position or "").upper().strip()
    for group, members in POSITION_GROUPS.items():
        if position in members:
            return group
    return "CM"


# ---------------------------------------------------------------------------
# Metrik sınıfları (ham sezon toplamları). Sayısal sayaçlar per-90'a çevrilir,
# yüzde/oran metrikleri olduğu gibi kalır.
# ---------------------------------------------------------------------------
COUNT_METRICS = [
    # Hücum & bitiricilik
    "goals", "assists", "shots", "shots_on_target", "xg", "npxg", "penalty_area_touches",
    # Pas & oyun kurulumu
    "progressive_passes", "key_passes", "xa", "xag", "passes_into_penalty_area",
    "progressive_pass_distance", "through_balls", "crosses_completed",
    "progressive_passes_received",
    # Top taşıma & dripling
    "successful_take_ons", "progressive_carries", "carries_into_penalty_area", "fouls_drawn",
    # Savunma, pres & fiziksel
    "tackles", "interceptions", "clearances", "att_3rd_ball_recoveries", "ball_recoveries",
    "defensive_actions", "aerials_won", "errors",
]
GK_COUNT_METRICS = ["saves", "psxg_minus_ga", "sweeper_actions"]
RATE_METRICS = [
    "xg_per_shot", "pass_completion_pct", "long_pass_completion_pct",
    "pass_under_pressure_pct", "take_on_success_pct", "aerial_win_pct", "duels_won_pct",
]
GK_RATE_METRICS = ["save_pct", "crosses_stopped_pct", "launch_completion_pct"]
# İşaretli (negatif olabilen) metrikler lig katsayısıyla çarpılmaz
# (negatif değeri 0.7 ile çarpmak zayıf ligi ödüllendirirdi).
SIGNED_METRICS = ["psxg_minus_ga"]

# ---------------------------------------------------------------------------
# Modül 1 - Mevki ağırlık vektörleri (dokümandaki yüzdeler).
# Karma kalemler ("Top Kapma + Pas Arası" gibi aynı birimli toplamlar) türetilmiş
# sütunla; farklı birimli kalemler ("Başarılı Orta & xA") ağırlık bölünerek verilir.
# ---------------------------------------------------------------------------
POSITION_WEIGHTS: dict[str, dict[str, float]] = {
    "ST": {
        "npxg_p90_adj": 0.25,                    # npxG/90
        "penalty_area_touches_p90_adj": 0.20,    # Ceza sahası topla buluşma
        "shots_on_target_p90_adj": 0.15,         # İsabetli şut
        "aerial_dominance_idx": 0.15,            # Hava topu hakimiyeti
        "att_3rd_ball_recoveries_p90_adj": 0.15, # 3. bölge pres / top kazanma
        "xa_p90_adj": 0.10,                      # xA
    },
    "W": {
        "successful_take_ons_p90_adj": 0.25,
        "progressive_carries_p90_adj": 0.20,
        "xa_p90_adj": 0.20,
        "npxg_p90_adj": 0.15,
        "key_passes_p90_adj": 0.10,
        "carries_into_penalty_area_p90_adj": 0.10,  # Rakip ceza sahasına giriş
    },
    "CAM": {
        "key_passes_p90_adj": 0.25,
        "xa_p90_adj": 0.25,
        "progressive_passes_p90_adj": 0.20,
        "through_balls_p90_adj": 0.075,             # Ara pas
        "passes_into_penalty_area_p90_adj": 0.075,  # Ceza sahasına pas
        "successful_take_ons_p90_adj": 0.15,
    },
    "CM": {
        "progressive_passes_p90_adj": 0.25,
        "tkl_int_p90_adj": 0.25,                 # Top kapma + pas arası
        "pass_under_pressure_pct": 0.20,         # Baskı altında pas isabeti
        "progressive_carries_p90_adj": 0.15,
        "ball_recoveries_p90_adj": 0.15,         # Sahipsiz top kazanma
    },
    "FB": {
        "progressive_carries_p90_adj": 0.20,
        "tkl_int_p90_adj": 0.25,
        "crosses_completed_p90_adj": 0.10,       # Başarılı orta
        "xa_p90_adj": 0.10,                      # & xA
        "progressive_passes_p90_adj": 0.20,
        "duels_won_pct": 0.15,                   # İkili mücadele kazanma %
    },
    "CB": {
        "aerial_win_pct": 0.25,
        "tkl_int_clr_p90_adj": 0.25,             # Top kapma + pas arası + uzaklaştırma
        "progressive_passes_p90_adj": 0.20,
        "long_pass_completion_pct": 0.15,
        "error_free_rate": 0.15,                 # Hata yapmama oranı
    },
    "GK": {
        "psxg_minus_ga_p90_adj": 0.25,           # Kurtarış kalitesi (PSxG - GA)
        "save_pct": 0.20,                        # Kurtarış %
        "crosses_stopped_pct": 0.15,             # Orta / hava hakimiyeti
        "sweeper_actions_p90_adj": 0.10,         # Ceza sahası dışı savunma (süpürücü)
        "launch_completion_pct": 0.15,           # Uzun dağıtım isabeti
        "pass_completion_pct": 0.15,             # Kısa dağıtım / oyun kurulumu
    },
}

# ---------------------------------------------------------------------------
# Rol kümeleme & benzerlik için mevki bazlı stil özellik setleri
# (puanlama ağırlıklarından daha geniş: oyuncunun "DNA"sını tarif eder)
# ---------------------------------------------------------------------------
ROLE_FEATURES: dict[str, list[str]] = {
    "ST": [
        "npxg_p90_adj", "shots_p90_adj", "shots_on_target_p90_adj", "xg_per_shot",
        "penalty_area_touches_p90_adj", "aerial_dominance_idx", "pressing_intensity",
        "att_3rd_ball_recoveries_p90_adj", "xa_p90_adj", "key_passes_p90_adj",
        "progressive_passes_received_p90_adj", "progressive_carries_p90_adj",
        "successful_take_ons_p90_adj",
    ],
    "W": [
        "successful_take_ons_p90_adj", "take_on_success_pct", "progressive_carries_p90_adj",
        "carries_into_penalty_area_p90_adj", "xa_p90_adj", "key_passes_p90_adj",
        "crosses_completed_p90_adj", "npxg_p90_adj", "shots_p90_adj",
        "pressing_intensity", "progressive_passes_received_p90_adj", "fouls_drawn_p90_adj",
    ],
    "CAM": [
        "key_passes_p90_adj", "xa_p90_adj", "progressive_passes_p90_adj", "through_balls_p90_adj",
        "passes_into_penalty_area_p90_adj", "successful_take_ons_p90_adj",
        "progressive_carries_p90_adj", "npxg_p90_adj", "shots_p90_adj",
        "penalty_area_touches_p90_adj", "pressing_intensity",
    ],
    "CM": [
        "progressive_passes_p90_adj", "progressive_pass_distance_p90_adj", "pass_completion_pct",
        "pass_under_pressure_pct", "long_pass_completion_pct", "tkl_int_p90_adj",
        "ball_recoveries_p90_adj", "progressive_carries_p90_adj", "key_passes_p90_adj",
        "xa_p90_adj", "npxg_p90_adj", "aerial_dominance_idx",
    ],
    "FB": [
        "progressive_carries_p90_adj", "progressive_passes_p90_adj", "crosses_completed_p90_adj",
        "xa_p90_adj", "key_passes_p90_adj", "tkl_int_p90_adj", "clearances_p90_adj",
        "duels_won_pct", "aerial_dominance_idx", "successful_take_ons_p90_adj",
        "pass_completion_pct",
    ],
    "CB": [
        "aerial_win_pct", "aerial_dominance_idx", "tkl_int_clr_p90_adj", "tkl_int_p90_adj",
        "clearances_p90_adj", "progressive_passes_p90_adj", "progressive_pass_distance_p90_adj",
        "long_pass_completion_pct", "pass_completion_pct", "progressive_carries_p90_adj",
        "ball_recoveries_p90_adj", "error_free_rate",
    ],
    "GK": [
        "psxg_minus_ga_p90_adj", "save_pct", "saves_p90_adj", "crosses_stopped_pct",
        "sweeper_actions_p90_adj", "launch_completion_pct", "pass_completion_pct",
    ],
}

# Rol arketipleri: küme merkezleri bu imza metrikleriyle eşleştirilip isimlendirilir.
ROLE_ARCHETYPES: dict[str, dict[str, list[str]]] = {
    "ST": {
        "Hedef Santrafor": ["aerial_dominance_idx", "penalty_area_touches_p90_adj"],
        "Bitirici (Poacher)": ["npxg_p90_adj", "xg_per_shot", "shots_on_target_p90_adj"],
        "Presçi Forvet": ["pressing_intensity", "att_3rd_ball_recoveries_p90_adj"],
        "Kurucu / Sahte 9": ["xa_p90_adj", "key_passes_p90_adj", "progressive_carries_p90_adj"],
        "Derin Koşucu": ["progressive_passes_received_p90_adj", "successful_take_ons_p90_adj"],
    },
    "W": {
        "Driplingci Kanat": ["successful_take_ons_p90_adj", "take_on_success_pct", "fouls_drawn_p90_adj"],
        "İçe Kat Eden Golcü Kanat": ["npxg_p90_adj", "shots_p90_adj", "carries_into_penalty_area_p90_adj"],
        "Yaratıcı / Ortacı Kanat": ["xa_p90_adj", "key_passes_p90_adj", "crosses_completed_p90_adj"],
        "Çalışkan Presçi Kanat": ["pressing_intensity", "progressive_passes_received_p90_adj"],
    },
    "CAM": {
        "Klasik 10 Numara": ["key_passes_p90_adj", "xa_p90_adj", "through_balls_p90_adj"],
        "Gölge Forvet": ["npxg_p90_adj", "penalty_area_touches_p90_adj", "shots_p90_adj"],
        "Top Taşıyan 10": ["successful_take_ons_p90_adj", "progressive_carries_p90_adj"],
    },
    "CM": {
        "Derin Oyun Kurucu (Regista)": ["progressive_passes_p90_adj", "progressive_pass_distance_p90_adj", "long_pass_completion_pct"],
        "Top Kazanıcı (Ball-Winner)": ["tkl_int_p90_adj", "ball_recoveries_p90_adj", "aerial_dominance_idx"],
        "Box-to-Box": ["progressive_carries_p90_adj", "npxg_p90_adj", "ball_recoveries_p90_adj"],
        "İleri Oyun Kurucu (Mezzala)": ["key_passes_p90_adj", "xa_p90_adj"],
    },
    "FB": {
        "Hücum Beki / Kanat Bek": ["crosses_completed_p90_adj", "xa_p90_adj", "progressive_carries_p90_adj"],
        "Savunmacı Bek": ["tkl_int_p90_adj", "duels_won_pct", "clearances_p90_adj"],
        "Kurucu (Ters) Bek": ["progressive_passes_p90_adj", "pass_completion_pct"],
    },
    "CB": {
        "Top Oynayan Stoper": ["progressive_passes_p90_adj", "long_pass_completion_pct", "progressive_pass_distance_p90_adj"],
        "Hava Hakimi Stoper": ["aerial_dominance_idx", "aerial_win_pct", "clearances_p90_adj"],
        "Agresif / Önde Savunan Stoper": ["tkl_int_p90_adj", "ball_recoveries_p90_adj", "progressive_carries_p90_adj"],
    },
    "GK": {
        "Çizgi Kalecisi (Shot-Stopper)": ["psxg_minus_ga_p90_adj", "save_pct", "saves_p90_adj"],
        "Süpürücü Kaleci": ["sweeper_actions_p90_adj", "crosses_stopped_pct"],
        "Oyun Kuran Kaleci": ["pass_completion_pct", "launch_completion_pct"],
    },
}

# Okunabilir metrik etiketleri (arayüz, radar, scout gerekçeleri)
METRIC_LABELS: dict[str, str] = {
    "npxg_p90_adj": "npxG/90",
    "xg_per_shot": "xG/Şut",
    "shots_p90_adj": "Şut/90",
    "shots_on_target_p90_adj": "İsabetli Şut/90",
    "penalty_area_touches_p90_adj": "Ceza Sahası Topla Buluşma/90",
    "aerial_dominance_idx": "Hava Topu Hakimiyeti",
    "aerial_win_pct": "Hava Topu Kazanma %",
    "pressing_intensity": "Pres Yoğunluğu",
    "att_3rd_ball_recoveries_p90_adj": "3. Bölge Top Kazanma/90",
    "xa_p90_adj": "xA/90",
    "xag_p90_adj": "xAG/90",
    "key_passes_p90_adj": "Kilit Pas/90",
    "progressive_passes_received_p90_adj": "Derin Koşu (İlerleyici Pas Alma)/90",
    "progressive_carries_p90_adj": "İlerleyici Top Taşıma/90",
    "successful_take_ons_p90_adj": "Başarılı Dripling/90",
    "take_on_success_pct": "Dripling Başarı %",
    "carries_into_penalty_area_p90_adj": "Ceza Sahasına Top Taşıma/90",
    "crosses_completed_p90_adj": "Başarılı Orta/90",
    "fouls_drawn_p90_adj": "Kazanılan Faul/90",
    "progressive_passes_p90_adj": "İlerleyici Pas/90",
    "progressive_pass_distance_p90_adj": "İlerleyici Pas Mesafesi/90",
    "through_balls_p90_adj": "Ara Pas/90",
    "passes_into_penalty_area_p90_adj": "Ceza Sahasına Pas/90",
    "pass_completion_pct": "Pas İsabeti %",
    "pass_under_pressure_pct": "Baskı Altında Pas İsabeti %",
    "long_pass_completion_pct": "Uzun Pas İsabeti %",
    "tkl_int_p90_adj": "Top Kapma + Pas Arası/90",
    "tkl_int_clr_p90_adj": "Top Kapma + Pas Arası + Uzaklaştırma/90",
    "clearances_p90_adj": "Uzaklaştırma/90",
    "ball_recoveries_p90_adj": "Sahipsiz Top Kazanma/90",
    "duels_won_pct": "İkili Mücadele Kazanma %",
    "error_free_rate": "Hata Yapmama Oranı",
    "psxg_minus_ga_p90_adj": "PSxG - Yenilen Gol/90",
    "save_pct": "Kurtarış %",
    "saves_p90_adj": "Kurtarış/90",
    "crosses_stopped_pct": "Orta Kesme %",
    "sweeper_actions_p90_adj": "Süpürücü Aksiyon/90",
    "launch_completion_pct": "Uzun Dağıtım İsabeti %",
    "threat_score": "Tehdit Üretim Skoru",
    "finishing_efficiency": "Bitiricilik Verimliliği (G - npxG)",
}


def metric_label(col: str) -> str:
    return METRIC_LABELS.get(col, col)


# ---------------------------------------------------------------------------
# Modelleme ayarları
# ---------------------------------------------------------------------------
@dataclass
class ClusteringConfig:
    k_range: tuple[int, int] = (2, 7)          # Otomatik k seçiminde denenecek aralık
    pca_variance: float = 0.85                  # PCA: açıklanan varyans hedefi
    pca_min_components: int = 2
    linkage: str = "ward"                       # Hiyerarşik kümeleme bağlantısı
    n_init: int = 20
    select_bootstraps: int = 30                 # k seçiminde kararlılık ölçümü için alt örneklem sayısı
    min_stability: float = 0.75                 # Bu kararlılığı (bootstrap ARI) geçen EN BÜYÜK k seçilir
    membership_fuzziness: float = 2.0           # Karma rol üyeliği (fuzzy c-means m katsayısı)
    stability_bootstraps: int = 20              # Bootstrap ARI kararlılık testi
    min_players: int = 12                       # Bir mevki havuzunda kümeleme için en az oyuncu
    # Seviye (genel kalite / hacim) etkisini arındır: z-profil satır bazında merkezlenir.
    # Böylece kümeler "ne kadar iyi" yerine "nasıl oynuyor" (rol / stil) ekseninde oluşur.
    remove_level_effect: bool = True
    # Otomatik k üst sınırı: mevkinin rol arketipi sayısı + bu pay (k_range ile de sınırlı)
    k_margin_over_archetypes: int = 0
    min_cluster_share: float = 0.05             # Bundan küçük küme üreten k seçilmez (aykırı birkaç oyuncu rol değildir)


@dataclass
class AnomalyConfig:
    contamination: float = 0.08                 # Beklenen aykırı oranı
    lof_neighbors: int = 20
    combine: str = "either"                     # "either" | "both" -> IF ve LOF birleşimi
    min_pool_size: int = 15                     # Yaş havuzu küçükse tüm mevki havuzuna fit edilir
    positive_score_quantile: float = 0.70       # "Pozitif" aykırı: mevki puanı bu yüzdelik üstünde


@dataclass
class SimilarityConfig:
    strength_percentile: float = 80.0           # Referansın >= P80 metrikleri "güçlü yön"
    min_strengths: int = 3                      # En az bu kadar güçlü yön seçilir
    strength_boost: float = 2.0                 # w_i = 1 + boost (güçlü metrikler)
    overlap_tolerance: float = 15.0             # Aday yüzdeliği >= ref - tolerans -> eşleşti
    same_cluster_bonus: float = 3.0             # Aynı rol kümesi bonusu (puan)
    blend_cosine: float = 0.6                   # Genel benzerlikte kosinüs / mesafe karışımı
    score_weights: dict = field(default_factory=lambda: {
        "strength_weighted": 0.45, "overlap": 0.30, "general": 0.25,
    })
    top_n_per_tier: int = 5


@dataclass
class HiddenGemConfig:
    max_value: float = 20e6                     # Bütçe sınırı (EUR)
    max_age: int = WONDERKID_MAX_AGE
    min_score: float = 60.0                     # Mevki puanı tabanı: ucuz ama zayıf oyuncular elenir
    cv_repeats: int = 5
    min_training_players: int = 100             # Beklenen değer modeli için en az oyuncu


CLUSTERING = ClusteringConfig()
HIDDEN_GEMS = HiddenGemConfig()
ANOMALY = AnomalyConfig()
SIMILARITY = SimilarityConfig()

DEFAULT_REFERENCE_PLAYER = "Victor Osimhen"
REAL_REFERENCE_PLAYER = "Serhou Guirassy"   # Osimhen 2024-25'te Süper Lig'de: gerçek sette yok

# ---------------------------------------------------------------------------
# Gerçek veri (datasets/): FBref 2024-25 + Transfermarkt
# ---------------------------------------------------------------------------
REAL_FBREF_CSV = ROOT_DIR / "datasets" / "archive" / "players_data-2024_2025.csv"
REAL_TM_DIR = ROOT_DIR / "datasets" / "transfermarkt-datasets"
REAL_SEASON = "2425"
REAL_SEASON_END = "2025-06-30"

# Kaynakta hiç bulunmayan metriğin puan ağırlığı bu metriğe aktarılır
METRIC_FALLBACKS = {
    "pass_under_pressure_pct": "pass_completion_pct",
    "long_pass_completion_pct": "pass_completion_pct",
}
