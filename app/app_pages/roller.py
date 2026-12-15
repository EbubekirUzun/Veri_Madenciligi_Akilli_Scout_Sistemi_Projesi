import numpy as np
import plotly.graph_objects as go
import streamlit as st

import config
from config import metric_label
from models.clustering import ROLE_COLUMNS, summary_table
from models.evaluation import external_validation
from panel import DIVERGING, MUTED, SERIES, SYMBOLS, columns, context, get_cluster, group_label, layout

ctx = context()
METHODS = {"Otomatik": "auto", "K-Means": "kmeans", "Hiyerarşik (Ward)": "hierarchical"}
keep = dict(persist_state="session")

st.title("Oyuncu rolleri", anchor=False)
with st.container(horizontal=True, vertical_alignment="bottom"):
    group = st.selectbox("Mevki", list(config.POSITION_GROUPS), format_func=group_label, key="role_group", width=340, **keep)
    with st.popover("Model ayarları", icon=":material/tune:"):
        method = METHODS[st.selectbox("Yöntem", list(METHODS), key="role_method", **keep)]
        k = st.selectbox("Rol sayısı (k)", ["Otomatik"] + list(range(2, 9)), key="role_k", **keep)

res = get_cluster(*ctx.key, group, None if k == "Otomatik" else int(k), method)
if res is None:
    st.warning("Bu mevkide kümeleme için yeterli oyuncu yok.")
    st.stop()
pool = (ctx.base[ctx.base["position_group"] == group].drop(columns=ROLE_COLUMNS, errors="ignore")
        .merge(res.assignments, on="player_id"))
roles = sorted(pool["role_label"].unique())

st.markdown(f"Model bu mevkideki **{len(pool)} oyuncuyu** oyun tarzına göre **{res.k} role** ayırdı.")
grid = st.grid(min(4, len(roles)), min_column_width=230)
for i, role in enumerate(roles):
    part = pool[pool["role_label"] == role]
    with grid.cell().container(border=True, height="stretch"):
        st.markdown(f"**{role}**")
        st.caption(f"{len(part)} oyuncu · ortalama {part['age'].mean():.0f} yaş")
        st.markdown("Öne çıkanlar: " + ", ".join(part.nlargest(3, "position_score")["player_name"]))

tab_map, tab_prof, tab_players, tab_model = st.tabs(
    [":material/scatter_plot: Rol haritası", ":material/grid_on: Rollerin profili", ":material/groups: Oyuncular",
     ":material/monitoring: Model kalitesi"])

with tab_map:
    st.caption("Yakın noktalar benzer oynayan oyunculardır (PCA'nın ilk iki bileşeni).")
    hl = st.selectbox("Haritada bir oyuncu bulun", sorted(pool["player_name"].unique()), index=None,
                      placeholder="İsim yazın", key=f"hl_{group}", width=340)
    fig = go.Figure()
    for i, role in enumerate(roles):
        part = pool[pool["role_label"] == role]
        fig.add_trace(go.Scatter(
            x=part["pca_1"], y=part["pca_2"], mode="markers", name=f"{role} ({len(part)})",
            marker=dict(size=10, color=SERIES[i % len(SERIES)], symbol=SYMBOLS[i % len(SYMBOLS)], opacity=0.85,
                        line=dict(width=1, color="white")),
            customdata=np.stack([part["player_name"], part["team"], part["age"], part["role_mix"],
                                 part["position_score"]], axis=-1),
            hovertemplate="<b>%{customdata[0]}</b> · %{customdata[1]}<br>Yaş %{customdata[2]:.0f} · "
                          "Puan %{customdata[4]:.1f}<br>%{customdata[3]}<extra></extra>"))
    if hl:
        h = pool[pool["player_name"] == hl]
        fig.add_trace(go.Scatter(x=h["pca_1"], y=h["pca_2"], mode="markers+text", name=hl, text=h["player_name"],
                                 textposition="top center", hoverinfo="skip",
                                 marker=dict(size=20, color="rgba(0,0,0,0)", line=dict(width=3, color="#14211C"))))
    ev = res.explained_variance
    layout(fig, height=560, xaxis_title=f"1. bileşen (%{100 * ev[0]:.0f})",
           yaxis_title=f"2. bileşen (%{100 * ev[1]:.0f})" if len(ev) > 1 else "2. bileşen")
    st.plotly_chart(fig, key="pca", alt=f"{group_label(group)} oyuncularının rollere göre dağılımı")

with tab_prof:
    st.caption("Kırmızı: roldeki oyuncular bu metrikte mevki ortalamasının üzerinde. Mavi: altında. "
               "Birim standart sapmadır (z).")
    prof = res.profiles.rename(columns=metric_label)
    lim = float(np.nanmax(np.abs(prof.to_numpy()))) or 1.0
    hm = go.Figure(go.Heatmap(z=prof.to_numpy(), x=list(prof.columns), y=list(prof.index), colorscale=DIVERGING,
                              zmin=-lim, zmax=lim, xgap=2, ygap=2, colorbar=dict(title="z"),
                              hovertemplate="%{y}<br>%{x}: z=%{z:.2f}<extra></extra>"))
    layout(hm, height=200 + 60 * len(prof), xaxis_tickangle=-35)
    st.plotly_chart(hm, key="heat", alt="Her rolün metriklerde mevki ortalamasından farkı")

with tab_players:
    mixed = int((pool["role_share"] < 60).sum())
    st.caption(f"Roller keskin sınırlı değildir: {len(pool)} oyuncunun {mixed} tanesinde ana rolün payı %60'ın altında. "
               "Yüzdeler olasılık değil, oyuncunun rol merkezlerine göreli yakınlığıdır.")
    plist = pool[pool["league"].isin(ctx.leagues)] if ctx.leagues else pool
    st.dataframe(plist.sort_values("position_score", ascending=False)[
                     ["player_name", "team", "age", "position_score", "role_share", "role_mix"]],
                 hide_index=True, height=560, alt="Oyuncuların ana ve ikincil rol payları",
                 column_config=columns(role_mix=st.column_config.TextColumn("Rol karışımı", width="large")))

with tab_model:
    with st.container(horizontal=True):
        st.metric("Yöntem", "K-Means" if res.method == "kmeans" else "Ward + K-Means", border=True)
        st.metric("Silhouette", f"{res.quality['silhouette']:.2f}", border=True, help="-1 ile 1 arası; yüksek daha iyi.")
        st.metric("Davies-Bouldin", f"{res.quality['davies_bouldin']:.2f}", border=True, help="Düşük daha iyi.")
        st.metric("Calinski-Harabasz", f"{res.quality['calinski_harabasz']:.0f}", border=True, help="Yüksek daha iyi.")
        st.metric("PCA varyansı", f"%{100 * res.explained_variance.sum():.0f}", border=True,
                  help="Bileşenlerin koruduğu bilgi payı.")
    if "_true_role" in pool.columns:
        ext = external_validation(pool["_true_role"], pool["role_cluster"])
        st.caption(f"Sentetik gerçek rollerle uyum: ARI = {ext['ari']:.2f} · NMI = {ext['nmi']:.2f}")
    charts = [("stability", "Kararlılık (bootstrap ARI)"), ("silhouette", "Silhouette")]
    for col, (metric, title) in zip(st.columns(2, gap="large"), charts):
        fig = go.Figure()
        for i, (m, label) in enumerate([("kmeans", "K-Means"), ("hierarchical", "Hiyerarşik")]):
            part = res.k_search[res.k_search["method"] == m]
            fig.add_trace(go.Scatter(x=part["k"], y=part[metric], mode="lines+markers", name=label,
                                     line=dict(color=SERIES[i], width=2), marker=dict(size=8, symbol=SYMBOLS[i]),
                                     hovertemplate=f"{label} k=%{{x}}: %{{y:.3f}}<extra></extra>"))
        fig.add_vline(x=res.k, line_dash="dot", line_color=MUTED)
        if metric == "stability":
            fig.add_hline(y=config.CLUSTERING.min_stability, line_dash="dash", line_color=MUTED,
                          annotation_text="eşik", annotation_position="bottom right")
        layout(fig, height=300, xaxis_title="Rol sayısı (k)")
        fig.update_xaxes(dtick=1)
        with col:
            st.markdown(f"**{title}**")
            st.plotly_chart(fig, key=f"k_{metric}", alt=f"Rol sayısına göre {title}; seçilen k noktalı çizgide")
    st.caption("Rol sayısı, oyuncuların alt örneklemlerinde kararlı kalan (ARI en az 0,75) en büyük k'dır; "
               "hiçbiri geçmezse en kararlısı seçilir.")
    with st.expander("Tüm mevkilerin özeti"):
        st.dataframe(summary_table(ctx.out.clusters), hide_index=True, alt="Her mevkinin rol sayısı ve küme kalitesi")
