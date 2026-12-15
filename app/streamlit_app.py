"""
Akıllı Scout Sistemi - Streamlit Etkileşimli Scout Paneli (CRISP-DM 6: Yayılım)
==============================================================================
Çalıştırma (proje kökünden):  streamlit run app/streamlit_app.py

Bu dosya menüyü ve kenar çubuğunu kurar; sayfalar `app_pages/`, ortak parçalar `panel.py` içindedir.
"""
from __future__ import annotations

import sys
from pathlib import Path

APP = Path(__file__).resolve().parent
for p in (str(APP.parent), str(APP)):
    if p not in sys.path:
        sys.path.insert(0, p)

import streamlit as st  # noqa: E402

import config  # noqa: E402
from data.real_data import is_available as real_available  # noqa: E402
from panel import Context, get_pipeline  # noqa: E402

st.set_page_config(page_icon="⚽", layout="wide")
st.logo(str(APP / "assets" / "logo.svg"), size="large")


def _page(file: str, title: str, icon: str, help: str, **kw) -> st.Page:
    return st.Page(f"app_pages/{file}.py", title=title, icon=f":material/{icon}:", help=help, **kw)


page = st.navigation({
    "": [_page("genel_bakis", "Genel bakış", "stadium", "En iyi 11, öne çıkan gençler ve oyuncu arama.", default=True)],
    "Oyuncu bul": [
        _page("benzer_oyuncu", "Benzer oyuncu", "person_search", "Bir oyuncuya benzeyenleri üç yaş grubunda bulur."),
        _page("gizli_yetenek", "Gizli yetenek", "diamond", "Piyasa değeri performansının altında kalan gençler."),
        _page("mevki_puani", "Mevki puanı", "leaderboard", "Mevki sıralaması ve wonderkid'ler; ağırlıklar değiştirilebilir."),
    ],
    "Model": [
        _page("roller", "Oyuncu rolleri", "hub", "Her mevkide kümelemenin bulduğu roller."),
        _page("dogrulama", "Doğrulama", "fact_check", "Küme kalitesi ve listelerin geçmiş başarısı."),
        _page("veri_sozlugu", "Veri sözlüğü", "menu_book", "Sütunlar, lig katsayıları ve mevki ağırlıkları."),
    ],
})

with st.sidebar:
    league_slot = st.container()
    with st.expander("Veri ayarları", icon=":material/tune:"):
        src_label = st.radio("Veri kaynağı",
                             (["Gerçek veri (2024-25)"] if real_available() else []) + ["Örnek veri (sentetik)"],
                             help="Gerçek veri: datasets/ klasöründeki FBref + Transfermarkt dosyaları")
        source = "real" if src_label.startswith("Gerçek") else "sample"
        fast = st.toggle("Hızlı mod (tek lig)", value=False, disabled=source == "real",
                         help=f"Yalnızca örnek veride: {', '.join(config.FAST_MODE_LEAGUES)}.") and source != "real"
        min_minutes = st.slider("En az dakika", 0, 2000, config.MIN_MINUTES_FAST if fast else config.MIN_MINUTES, step=50)
    info_slot = st.container()

out = get_pipeline(source, fast, min_minutes)
base = out.data
leagues = league_slot.multiselect("Ligler", sorted(base["league"].unique()), placeholder="Tüm ligler",
                                  key=f"leagues_{source}_{fast}")
st.session_state["ctx"] = Context(source, fast, min_minutes, tuple(leagues))
season = str(base["season"].iloc[0])
info_slot.caption(f"{len(base):,} oyuncu · {base['league'].nunique()} lig · {season[:2]}/{season[2:]} sezonu".replace(",", "."))

if source == "sample":
    st.warning("**Örnek (sentetik) veri kullanılıyor.** Gerçek isimler dahil tüm istatistikler demo amacıyla üretilmiştir.",
               icon=":material/science:")

page.run()
