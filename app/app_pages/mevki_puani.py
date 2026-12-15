import numpy as np
import plotly.graph_objects as go
import streamlit as st

import config
from config import metric_label
from models.scoring_and_anomalies import detect_wonderkids, position_scores, resolve_weights
from panel import MUTED, SERIES, context, group_label, layout, player_table, with_millions

ctx = context()
base = ctx.base
keep = dict(persist_state="session")

st.title("Mevki puanı", anchor=False)
with st.container(horizontal=True, vertical_alignment="bottom"):
    g = st.selectbox("Mevki", list(config.POSITION_GROUPS), key="score_group", format_func=group_label, width=340, **keep)
    tier = st.segmented_control("Yaş grubu", ["Tümü"] + config.AGE_TIER_ORDER, default="Tümü", required=True,
                                key="score_tier", **keep)

defaults = resolve_weights(base, g)  # kaynakta olmayan metrikler aktarılmış hâliyle
with st.expander("Bu mevkide neyin önemli olduğunu değiştirin", icon=":material/tune:"):
    st.caption("Ağırlıklar toplamı otomatik olarak %100'e tamamlanır; sıralama anında yenilenir.")
    wcols = st.columns(3, gap="medium")
    custom = {f: wcols[i % 3].slider(metric_label(f), 0, 50, int(round(w * 100)), key=f"w_{ctx.source}_{g}_{f}", **keep)
              for i, (f, w) in enumerate(defaults.items())}
total = sum(custom.values())
if total == 0:
    st.error("En az bir ağırlık 0'dan büyük olmalı.")
    st.stop()
st.markdown("**Ağırlıklar** " + " ".join(f":gray-badge[{metric_label(f)} %{100 * v / total:.0f}]"
                                          for f, v in custom.items() if v))

scored = detect_wonderkids(position_scores(base, {g: custom}), weight_overrides={g: custom})
sub = with_millions(scored[scored["position_group"] == g])
if ctx.leagues:
    sub = sub[sub["league"].isin(ctx.leagues)]
view = (sub if tier == "Tümü" else sub[sub["age_tier"] == tier]).sort_values("position_score", ascending=False)
wk = sub[sub["wonderkid"]].sort_values("wonderkid_score", ascending=False)

tab_rank, tab_wk = st.tabs([":material/leaderboard: Sıralama (ilk 50)", f":material/star: Wonderkid'ler ({len(wk)})"])
with tab_rank:
    if view.empty:
        st.info("Bu seçimde oyuncu yok.")
    else:
        player_table(view.head(50), ["player_name", "age", "team", "league", "position_score", "role_label",
                                     "minutes_played", "value_m", "wonderkid"],
                     "rank", f"{group_label(g)} mevkisinde en yüksek puanlı oyuncular", height=560)
with tab_wk:
    st.caption(f"{config.WONDERKID_MAX_AGE} yaş ve altında olup hem istatistiksel olarak sıra dışı (Isolation Forest + LOF) "
               "hem de mevki puanı yüksek oyuncular. Yaş grubu seçimi bu listeyi etkilemez.")
    if wk.empty:
        st.info("Bu mevkide, seçili liglerde wonderkid bulunamadı.")
    else:
        player_table(wk, ["player_name", "age", "team", "league", "role_label", "position_score", "wonderkid_score",
                          "anomaly_score", "value_m"], "wk", f"{group_label(g)} mevkisindeki wonderkid'ler")
    fig = go.Figure()
    rest = sub[~sub["wonderkid"]]
    fig.add_trace(go.Scatter(x=rest["age"], y=rest["position_score"], mode="markers", name="Diğer oyuncular",
                             marker=dict(size=7, color=MUTED, opacity=0.6),
                             customdata=np.stack([rest["player_name"], rest["team"]], axis=-1),
                             hovertemplate="%{customdata[0]} (%{customdata[1]})<br>Yaş %{x:.0f} · Puan %{y:.1f}<extra></extra>"))
    if len(wk):
        fig.add_trace(go.Scatter(x=wk["age"], y=wk["position_score"], mode="markers+text", name="Wonderkid",
                                 text=[n if i < 8 else "" for i, n in enumerate(wk["player_name"])],
                                 textposition="top center",
                                 marker=dict(size=13, color=SERIES[1], symbol="star", line=dict(width=1, color="white")),
                                 customdata=np.stack([wk["player_name"], wk["anomaly_score"]], axis=-1),
                                 hovertemplate="<b>%{customdata[0]}</b><br>Yaş %{x:.0f} · Puan %{y:.1f} · "
                                               "Aykırılık %{customdata[1]:.0f}<extra></extra>"))
    fig.add_vline(x=config.WONDERKID_MAX_AGE + 0.5, line_dash="dot", line_color=MUTED)
    layout(fig, height=460, xaxis_title="Yaş", yaxis_title="Mevki puanı (0-100)")
    st.plotly_chart(fig, key="wk_chart", alt="Wonderkid'ler yaşıtlarının üzerinde mevki puanına sahip")
