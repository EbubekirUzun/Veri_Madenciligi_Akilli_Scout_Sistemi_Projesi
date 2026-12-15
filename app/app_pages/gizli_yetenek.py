import numpy as np
import plotly.graph_objects as go
import streamlit as st

import config
from models.hidden_gems import find_hidden_gems
from panel import MUTED, SERIES, context, group_label, layout, player_table, with_millions

ctx = context()
G = config.HIDDEN_GEMS
keep = dict(persist_state="session")

st.title("Gizli yetenek", anchor=False)
st.markdown("Piyasa değeri, performansının gerektirdiğinden düşük görünen genç oyuncular. Oran **2x** ise benzer profildeki "
            "oyuncular ortalama iki kat pahalı demektir.")
with st.container(border=True):
    g1, g2, g3, g4 = st.columns(4, gap="medium")
    groups = g1.multiselect("Mevkiler", list(config.POSITION_GROUPS), placeholder="Tümü", format_func=group_label,
                            key="gem_pos", **keep)
    budget = g2.slider("En yüksek piyasa değeri (M€)", 1, 50, int(G.max_value / 1e6), key="gem_budget", **keep)
    age = g3.slider("En yüksek yaş", 18, 28, G.max_age, key="gem_age", **keep)
    score = g4.slider("En düşük mevki puanı", 40, 90, int(G.min_score), key="gem_score", **keep)

gems = find_hidden_gems(ctx.base, budget * 1e6, age, score, groups or None, list(ctx.leagues) or None)
if gems.empty:
    st.info("Bu filtrelere uyan oyuncu yok. Bütçeyi artırmayı veya puan sınırını düşürmeyi deneyin.")
else:
    gv = with_millions(gems).reset_index(drop=True)
    cols = ["player_name", "age", "team", "league", "primary_position", "position_score", "value_m", "expected_m",
            "value_ratio", "role_mix", "minutes_played", "contract_end_year"]
    with st.container(horizontal=True, vertical_alignment="center", horizontal_alignment="distribute"):
        st.subheader(f"{len(gv)} oyuncu", anchor=False)
        st.download_button("Listeyi indir (CSV)", gv[cols].to_csv(index=False).encode("utf-8-sig"),
                           file_name="gizli_yetenekler.csv", mime="text/csv", icon=":material/download:")
    player_table(gv, cols, "gems", "Performansına göre piyasa değeri düşük genç oyuncular")

    st.subheader("Piyasa değeri ve beklenen değer", anchor=False)
    st.caption("Noktalı çizgiden ne kadar yukarıdaysa oyuncu o kadar ucuz görünüyor. "
               "En yüksek oranlı altı oyuncunun adı yazılıdır.")
    lim = [max(0.3, float(min(gv["value_m"].min(), gv["expected_m"].min())) * 0.8),
           float(max(gv["value_m"].max(), gv["expected_m"].max())) * 1.25]
    fig = go.Figure(go.Scatter(x=lim, y=lim, mode="lines", name="Beklenen = piyasa", line=dict(color=MUTED, dash="dot"),
                               hoverinfo="skip"))
    fig.add_trace(go.Scatter(
        x=gv["value_m"], y=gv["expected_m"], mode="markers+text", name="Aday",
        text=[n if i < 6 else "" for i, n in enumerate(gv["player_name"])], textposition="top center",
        marker=dict(size=10, color=SERIES[0], line=dict(width=1, color="white")),
        customdata=np.stack([gv["player_name"], gv["team"], gv["value_ratio"]], axis=-1),
        hovertemplate="<b>%{customdata[0]}</b> · %{customdata[1]}<br>Piyasa €%{x:.1f}M · Beklenen €%{y:.1f}M"
                      "<br>Oran %{customdata[2]:.1f}x<extra></extra>"))
    layout(fig, height=460, xaxis_title="Piyasa değeri (M€, log)", yaxis_title="Beklenen değer (M€, log)")
    ticks = [0.5, 1, 2, 5, 10, 20, 50, 100]
    fig.update_xaxes(type="log", tickvals=ticks, ticktext=[str(t) for t in ticks])
    fig.update_yaxes(type="log", tickvals=ticks, ticktext=[str(t) for t in ticks])
    st.plotly_chart(fig, key="gem_chart", alt="Listedeki adayların beklenen değeri piyasa değerinin üzerinde")

st.caption("Bu bir fiyat iddiası değil, izleme listesidir: sakatlık, sözleşme durumu veya kulüp prestiji gibi modelin "
           "görmediği nedenler de oyuncuyu ucuz gösterebilir. Geçmiş başarısı Doğrulama sayfasındadır.")
