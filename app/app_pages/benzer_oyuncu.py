import dataclasses

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config
from config import metric_label
from models.similarity_engine import SimilarityEngine, result_columns
from panel import GRID, SERIES, SYMBOLS, columns, context, eur, group_label, layout, short_role, to_excel_bytes

ctx = context()
base = ctx.base
names = dict(zip(base["player_id"], base["player_name"] + " — " + base["team"] + " (" + base["primary_position"] + ")"))
ids = sorted(names, key=names.get)
if st.session_state.get("ref_player") not in names:  # ilk açılış veya veri kaynağı değişti
    default = config.REAL_REFERENCE_PLAYER if ctx.source == "real" else config.DEFAULT_REFERENCE_PLAYER
    st.session_state["ref_player"] = next((i for i in ids if names[i].startswith(default)), ids[0])
keep = dict(persist_state="session")

st.title("Benzer oyuncu", anchor=False)
with st.container(horizontal=True, vertical_alignment="bottom"):
    ref_id = st.selectbox("Bana şunun gibi bir oyuncu lazım", ids, format_func=names.get, key="ref_player", width=440, **keep)
    max_mv = st.number_input("Bütçe (M€, 0 = sınırsız)", 0.0, 300.0, 0.0, step=5.0, key="sim_budget", width=200, **keep)
    with st.popover("Arama ayarları", icon=":material/tune:"):
        top_n = st.number_input("Yaş grubu başına aday", 1, 20, config.SIMILARITY.top_n_per_tier, key="sim_n", **keep)
        include_sec = st.toggle("Yan mevkileri dahil et", True, key="sim_sec", **keep)
        same_cluster = st.toggle("Yalnız aynı roldekiler", False, key="sim_role", **keep)
        strength_pct = st.slider("Güçlü yön eşiği (yüzdelik)", 50, 95, int(config.SIMILARITY.strength_percentile), step=5,
                                 key="sim_pct", help="Bu yüzdeliğin üzerindeki metrikler güçlü yön sayılır.", **keep)
        boost = st.slider("Güçlü yönlerin ek ağırlığı", 0.0, 5.0, config.SIMILARITY.strength_boost, step=0.5,
                          key="sim_boost", **keep)

engine = SimilarityEngine(base, dataclasses.replace(config.SIMILARITY, strength_percentile=float(strength_pct),
                                                    strength_boost=float(boost)))
dna, tiers, all_res = engine.find_similar(
    ref_id, top_n_per_tier=int(top_n), include_secondary=include_sec, leagues=list(ctx.leagues) or None,
    max_market_value=max_mv * 1e6 if max_mv > 0 else None, same_cluster_only=same_cluster)
ref = dna.player

# --- Referans oyuncu kartı --------------------------------------------------
with st.container(border=True):
    st.header(ref["player_name"], anchor=False)
    st.markdown(f"{ref['team']} · {group_label(dna.group).split(' (')[0]} · {short_role(ref.get('role_label', '-'))}")
    with st.container(horizontal=True, gap="large"):
        st.metric("Yaş", f"{int(ref['age'])}", width="content")
        st.metric("Mevki puanı", f"{ref['position_score']:.0f}", width="content")
        st.metric("Piyasa değeri", eur(ref.get("market_value_eur")), width="content")
        st.metric("Dakika", f"{int(ref['minutes_played']):,}".replace(",", "."), width="content")
    if dna.strengths:
        st.markdown("**Güçlü yönleri** " + " ".join(
            f":green-badge[{metric_label(f)} · {dna.percentiles[f]:.0f}]" for f in dna.strengths),
            help="Sayı, oyuncunun kendi mevkisindeki yüzdelik sırasıdır (100 en iyi). Aramada bu metrikler daha ağır basar.")

# --- Her yaş grubunun en iyi adayı ---------------------------------------------
st.subheader("Her yaş grubunun en yakın adayı", anchor=False)
for col, tier in zip(st.columns(3), config.AGE_TIER_ORDER):
    with col.container(border=True, height="stretch"):
        st.caption(config.AGE_TIER_DESCRIPTIONS[tier])
        if tiers[tier].empty:
            st.markdown("Bu yaş grubunda filtrelere uyan aday yok.")
            continue
        top = tiers[tier].iloc[0]
        st.subheader(top["player_name"], anchor=False)
        st.markdown(f"{top['team']} · {int(top['age'])} yaş · {eur(top['market_value_eur'])}")
        st.progress(min(100, int(round(top["scout_score"]))), text=f"Scout skoru **{top['scout_score']:.0f}** / 100")

tab_list, tab_radar, tab_map, tab_dna = st.tabs(
    [":material/list: Aday listesi", ":material/radar: Karşılaştır", ":material/scatter_plot: Benzerlik haritası",
     ":material/fingerprint: Oyun DNA'sı"])

with tab_list:
    tier = st.segmented_control("Yaş grubu", config.AGE_TIER_ORDER, default=config.AGE_TIER_ORDER[0], required=True,
                                format_func=lambda t: f"{t} ({len(tiers[t])})", label_visibility="collapsed",
                                key="sim_tier", **keep)
    if tiers[tier].empty:
        st.info("Bu yaş grubunda aday yok. Bütçeyi artırmayı veya lig filtresini kaldırmayı deneyin.")
    else:
        show = tiers[tier].assign(value_m=tiers[tier]["market_value_eur"] / 1e6)
        st.dataframe(show[["player_name", "age", "team", "league", "scout_score", "strength_overlap", "general_similarity",
                           "value_m", "role_mix", "same_role_cluster", "matched_metrics", "scout_rationale"]],
                     hide_index=True, column_config=columns(),
                     alt=f"{ref['player_name']} oyuncusuna en benzer {tier} adaylar")
    with st.container(horizontal=True):
        st.download_button("Tüm adaylar (CSV)", all_res[result_columns()].to_csv(index=False).encode("utf-8-sig"),
                           file_name=f"benzer_{ref['player_name']}.csv", mime="text/csv", icon=":material/download:")
        xlsx = to_excel_bytes({t: tiers[t][result_columns()] for t in config.AGE_TIER_ORDER})
        if xlsx:
            st.download_button("Yaş grupları (Excel)", xlsx, file_name=f"benzer_{ref['player_name']}.xlsx",
                               icon=":material/download:",
                               mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

with tab_radar:
    cand = pd.concat([tiers[t] for t in config.AGE_TIER_ORDER], ignore_index=True)
    if cand.empty:
        st.info("Karşılaştırılacak aday yok.")
    else:
        labels = dict(zip(cand["player_id"], cand["player_name"] + " (" + cand["age_tier"] + ")"))
        firsts = [tiers[t].iloc[0]["player_id"] for t in config.AGE_TIER_ORDER if len(tiers[t])]
        chosen = st.multiselect("Karşılaştırılacak adaylar (en fazla 3)", list(labels), default=firsts, max_selections=3,
                                format_func=labels.get)
        prof = engine.percentile_profile([ref_id] + chosen, dna.features)
        theta = [metric_label(f) for f in dna.features]
        labels[ref_id] = f"{ref['player_name']} (referans)"
        fig = go.Figure()
        for i, pid in enumerate(prof.index):
            vals = prof.loc[pid].tolist()
            fig.add_trace(go.Scatterpolar(
                r=vals + vals[:1], theta=theta + theta[:1], name=labels[pid], mode="lines+markers",
                line=dict(color=SERIES[i], width=2.5 if i == 0 else 2), marker=dict(size=8),
                fill="toself" if i == 0 else None, fillcolor="rgba(37,125,224,0.12)" if i == 0 else None,
                hovertemplate="%{theta}: %{r:.0f}. yüzdelik<extra>" + labels[pid] + "</extra>"))
        layout(fig, height=600)
        fig.update_layout(polar=dict(radialaxis=dict(range=[0, 100], tickvals=[25, 50, 75, 100], gridcolor=GRID),
                                     angularaxis=dict(gridcolor=GRID)),
                          margin=dict(l=60, r=60, t=90, b=50), legend=dict(y=1.1))
        st.plotly_chart(fig, key="radar", alt=f"{ref['player_name']} ile seçili adayların metrik yüzdelikleri")
        with st.expander("Sayılarla göster"):
            st.dataframe(prof.rename(index=labels, columns=metric_label).round(0), alt="Radardaki yüzdelik değerler")

with tab_map:
    st.caption("Sağ üst köşeye yakın oyuncular hem genel oyun tarzı hem de güçlü yönleriyle referansa benzer. "
               "İlk 150 aday gösterilir.")
    sc = all_res.head(150)
    fig = go.Figure()
    for i, t in enumerate(config.AGE_TIER_ORDER):
        part = sc[sc["age_tier"] == t]
        fig.add_trace(go.Scatter(
            x=part["general_similarity"], y=part["strength_overlap"], mode="markers", name=t,
            marker=dict(size=10, color=SERIES[i], symbol=SYMBOLS[i], line=dict(width=1, color="white")),
            customdata=np.stack([part["player_name"], part["team"], part["scout_score"]], axis=-1),
            hovertemplate="<b>%{customdata[0]}</b> (%{customdata[1]})<br>Genel: %{x:.1f}%<br>"
                          "Örtüşme: %{y:.1f}%<br>Scout skoru: %{customdata[2]:.1f}<extra></extra>"))
    layout(fig, height=500, xaxis_title="Genel benzerlik %", yaxis_title="Güçlü yön örtüşmesi %")
    st.plotly_chart(fig, key="simmap", alt="Adayların genel benzerliği ile güçlü yön örtüşmesi")

with tab_dna:
    st.dataframe(dna.describe(), hide_index=True, alt=f"{ref['player_name']} oyuncusunun tüm metrikleri")
