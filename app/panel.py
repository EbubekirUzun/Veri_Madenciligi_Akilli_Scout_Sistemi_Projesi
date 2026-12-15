"""Panel sayfalarının ortak parçaları: önbellekli hesaplar, grafik ve tablo ayarları."""
from __future__ import annotations

import io
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

import config  # noqa: E402
from models.clustering import cluster_position  # noqa: E402
from pipeline import evaluate, run_pipeline  # noqa: E402

# Doğrulanmış kategorik palet, sabit sıra
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SYMBOLS = ["circle", "square", "diamond", "triangle-up", "x", "star", "hexagon", "cross"]
MUTED = "#b4b4b4"
DIVERGING = [[0.0, "#1757ac"], [0.25, "#6aabf1"], [0.5, "#efefef"], [0.75, "#f08a8b"], [1.0, "#c22f30"]]
GRID = "rgba(128,128,128,0.18)"
SIMILAR_PAGE = "app_pages/benzer_oyuncu.py"
FIND_LABEL = ":material/person_search: Benzer"


@dataclass(frozen=True)
class Context:
    """Kenar çubuğundaki seçimler; sayfalar bunu `context()` ile okur."""
    source: str
    fast: bool
    min_minutes: int
    leagues: tuple[str, ...]

    @property
    def key(self) -> tuple[str, bool, int]:
        return self.source, self.fast, self.min_minutes

    @property
    def out(self):
        return get_pipeline(*self.key)

    @property
    def base(self) -> pd.DataFrame:
        return self.out.data

    @property
    def filtered(self) -> pd.DataFrame:
        return self.base[self.base["league"].isin(self.leagues)] if self.leagues else self.base


def context() -> Context:
    return st.session_state["ctx"]


# ---------------------------------------------------------------------------
# Önbellekli hesaplamalar
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Veri hazırlanıyor ve modeller eğitiliyor (ilk açılışta yaklaşık 20 saniye)...")
def get_pipeline(source: str, fast: bool, min_minutes: int):
    return run_pipeline(source=source, fast_mode=fast, min_minutes=min_minutes, persist=False)


@st.cache_resource(show_spinner="Kümeleme yeniden hesaplanıyor...")
def get_cluster(source: str, fast: bool, min_minutes: int, group: str, k: int | None, method: str):
    return cluster_position(get_pipeline(source, fast, min_minutes).data, group, k=k, method=method)


@st.cache_resource(show_spinner="Doğrulama raporu hazırlanıyor...")
def get_evaluation(source: str, fast: bool, min_minutes: int):
    return evaluate(get_pipeline(source, fast, min_minutes))


# ---------------------------------------------------------------------------
# Biçimlendirme
# ---------------------------------------------------------------------------
def eur(v: float) -> str:
    return "-" if pd.isna(v) else f"€{v / 1e6:.1f}M"


def group_label(g: str) -> str:
    return config.POSITION_GROUP_LABELS[g]


def short_role(role) -> str:
    return str(role).split(" (")[0]


def layout(fig: go.Figure, height: int = 460, **kw) -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0), **kw)
    fig.update_xaxes(gridcolor=GRID, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def with_millions(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(value_m=df["market_value_eur"].astype("float64") / 1e6,
                     expected_m=df["expected_value_eur"].astype("float64") / 1e6)


def columns(**extra) -> dict:
    """Tablolarda ortak Türkçe sütun başlıkları ve biçimler."""
    c = st.column_config

    def pct(label):
        return c.ProgressColumn(label, min_value=0, max_value=100, format="%.0f")

    return {
        "player_name": c.TextColumn("Oyuncu", pinned=True), "age": c.NumberColumn("Yaş", format="%d"),
        "age_tier": "Yaş katmanı", "team": "Takım", "league": "Lig", "primary_position": "Mevki",
        "role_label": "Rol", "role_mix": c.TextColumn("Rol karışımı", width="medium"),
        "role_share": pct("Ana rol payı %"), "minutes_played": "Dakika",
        "position_score": pct("Mevki puanı"),
        "value_m": c.NumberColumn("Piyasa değeri", format="€%.1fM"),
        "expected_m": c.NumberColumn("Beklenen değer", format="€%.1fM"),
        "value_ratio": c.NumberColumn("Beklenen / piyasa", format="%.1fx"),
        "contract_end_year": c.NumberColumn("Sözleşme bitişi", format="%d"),
        "wonderkid": c.CheckboxColumn("Wonderkid"),
        "wonderkid_score": c.NumberColumn("Wonderkid skoru", format="%.1f"),
        "anomaly_score": c.NumberColumn("Aykırılık", format="%.0f"),
        "scout_score": pct("Scout skoru"), "general_similarity": pct("Genel benzerlik %"),
        "strength_overlap": pct("Güçlü yön örtüşmesi %"),
        "same_role_cluster": c.CheckboxColumn("Aynı rol"),
        "matched_metrics": c.TextColumn("Eşleşen güçlü metrikler", width="large"),
        "scout_rationale": c.TextColumn("Scout gerekçesi", width="large"),
        **extra,
    }


# ---------------------------------------------------------------------------
# Listeden "Benzer oyuncu" sayfasına geçiş
# ---------------------------------------------------------------------------
def open_similar(player_id) -> None:
    st.session_state["ref_player"] = player_id
    st.switch_page(SIMILAR_PAGE)


def player_table(df: pd.DataFrame, cols: list[str], key: str, alt: str, **kw) -> None:
    """Her satırında "Benzerleri" düğmesi olan oyuncu tablosu."""
    df = df.reset_index(drop=True)
    shown = df[cols].assign(find=FIND_LABEL)
    order = [c for c in ["player_name", "find"] + cols if c in shown.columns]
    st.dataframe(
        shown[list(dict.fromkeys(order))], hide_index=True, alt=alt,
        column_config=columns(find=st.column_config.ButtonColumn(
            "Benzer ara", key=f"{key}_find", type="tertiary",
            help="Bu oyuncuya benzeyenleri Benzer oyuncu sayfasında açar")), **kw)
    click = st.session_state.get(f"{key}_find")
    if click is not None and click.row < len(df):
        open_similar(df.loc[click.row, "player_id"])


def to_excel_bytes(frames: dict[str, pd.DataFrame]) -> bytes | None:
    try:
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as writer:
            for name, frame in frames.items():
                frame.to_excel(writer, sheet_name=name[:31], index=False)
        return buf.getvalue()
    except ImportError:
        return None
