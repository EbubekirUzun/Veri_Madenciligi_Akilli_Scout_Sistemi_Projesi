import numpy as np
import plotly.graph_objects as go
import streamlit as st

from models.hidden_gems import find_hidden_gems
from panel import context, eur, open_similar, player_table, with_millions

ctx = context()
df = ctx.filtered

# 4-2-3-1: (tercih edilen mevki kodları, mevki grubu, x, y); hücum yönü sağa
SLOTS = [((), "GK", 7, 50), (("LB", "LWB"), "FB", 29, 88), ((), "CB", 24, 63), ((), "CB", 24, 37),
         (("RB", "RWB"), "FB", 29, 12), ((), "CM", 48, 67), ((), "CM", 48, 33), (("LW", "LM"), "W", 72, 86),
         ((), "CAM", 69, 50), (("RW", "RM"), "W", 72, 14), ((), "ST", 91, 50)]
PITCH, LINE = "#0B6B4B", "rgba(255,255,255,0.38)"


def best_eleven(pool):
    """Her yuvaya o mevkinin en yüksek puanlı, henüz seçilmemiş oyuncusunu koyar."""
    used, rows = set(), []
    for codes, group, x, y in SLOTS:
        cand = pool[(pool["position_group"] == group) & ~pool["player_id"].isin(used)]
        side = cand[cand["primary_position"].isin(codes)]
        cand = side if len(side) else cand
        if len(cand):
            best = cand.loc[cand["position_score"].idxmax()]
            used.add(best["player_id"])
            rows.append((best, x, y))
    return rows


def pitch(rows) -> go.Figure:
    fig = go.Figure()
    line = dict(color=LINE, width=1.5)
    for x0, y0, x1, y1 in [(0, 0, 100, 100), (0, 21, 16, 79), (84, 21, 100, 79), (0, 37, 5.5, 63), (94.5, 37, 100, 63)]:
        fig.add_shape(type="rect", x0=x0, y0=y0, x1=x1, y1=y1, line=line, layer="below")
    fig.add_shape(type="line", x0=50, x1=50, y0=0, y1=100, line=line, layer="below")
    fig.add_shape(type="circle", x0=41, x1=59, y0=36.5, y1=63.5, line=line, layer="below")
    info = np.array([[r[0]["player_name"], r[0]["team"], int(r[0]["age"]), eur(r[0]["market_value_eur"])] for r in rows],
                    dtype=object)
    fig.add_trace(go.Scatter(
        x=[r[1] for r in rows], y=[r[2] for r in rows], mode="markers+text", showlegend=False,
        marker=dict(size=40, color="#FFFFFF"), text=[f"<b>{r[0]['position_score']:.0f}</b>" for r in rows],
        textfont=dict(color=PITCH, size=16), customdata=info,
        hovertemplate="<b>%{customdata[0]}</b> · %{customdata[1]}<br>Yaş %{customdata[2]} · %{customdata[3]}<extra></extra>"))
    for p, x, y in rows:
        fig.add_annotation(x=x, y=y, yshift=-33, showarrow=False, text=f"<b>{p['player_name']}</b>",
                           font=dict(color="#FFFFFF", size=13))
    fig.update_layout(height=500, margin=dict(l=12, r=12, t=12, b=12), plot_bgcolor=PITCH, paper_bgcolor=PITCH,
                      font=dict(family="Barlow, sans-serif"))
    fig.update_xaxes(visible=False, range=[-1, 101], fixedrange=True)
    fig.update_yaxes(visible=False, range=[-4, 101], fixedrange=True)
    return fig


st.title("Nasıl bir oyuncu arıyorsunuz?", anchor=False)
with st.container(horizontal=True, vertical_alignment="bottom"):
    names = dict(zip(ctx.base["player_id"], ctx.base["player_name"] + " — " + ctx.base["team"]))
    pick = st.selectbox("Beğendiğiniz bir oyuncu", sorted(names, key=names.get), index=None, format_func=names.get,
                        placeholder="İsim yazın, benzerlerini bulalım", width=520)
    if st.button("Benzerlerini bul", type="primary", icon=":material/person_search:", disabled=pick is None):
        open_similar(pick)

left, right = st.columns([3, 2], gap="large")
with left:
    with st.container(horizontal=True, vertical_alignment="center", horizontal_alignment="distribute"):
        st.subheader("En iyi 11", anchor=False)
        scope = st.segmented_control("Oyuncu havuzu", ["Tüm oyuncular", "23 yaş ve altı", "€20M altı"],
                                     default="Tüm oyuncular", required=True, label_visibility="collapsed",
                                     key="xi_scope", persist_state="session")
    pool = {"23 yaş ve altı": df[df["age"] <= 23], "€20M altı": df[df["market_value_eur"] <= 20e6]}.get(scope, df)
    rows = best_eleven(pool)
    if rows:
        st.plotly_chart(pitch(rows), key="pitch", theme=None, config={"displayModeBar": False},
                        alt=f"En iyi 11 ({scope}): " + ", ".join(r[0]["player_name"] for r in rows))
    st.caption("Dairedeki sayı mevki puanıdır (0-100): oyuncunun sezon performansının kendi mevkisindeki "
               "oyunculara göre değeri. Diziliş 4-2-3-1.")

with right:
    st.subheader("Öne çıkan wonderkid'ler", anchor=False)
    wk = with_millions(df[df["wonderkid"]].nlargest(5, "wonderkid_score"))
    if wk.empty:
        st.info("Seçili liglerde wonderkid bulunamadı.")
    else:
        player_table(wk, ["player_name", "age", "team", "position_score"], "home_wk",
                     "En yüksek wonderkid skorlu beş genç oyuncu")
    st.page_link("app_pages/mevki_puani.py", label="Tüm wonderkid'ler", icon=":material/arrow_forward:")

    st.subheader("Performansına göre ucuz gençler", anchor=False)
    gems = find_hidden_gems(ctx.base, leagues=list(ctx.leagues) or None)
    if gems.empty:
        st.info("Seçili liglerde uygun oyuncu bulunamadı.")
    else:
        player_table(with_millions(gems).head(5), ["player_name", "age", "team", "value_m"], "home_gem",
                     "Beklenen değeri piyasa değerine göre en yüksek beş genç oyuncu")
    st.page_link("app_pages/gizli_yetenek.py", label="Tüm gizli yetenekler", icon=":material/arrow_forward:")

if ctx.source == "real":
    st.caption("Kaynak: FBref 2024-25 (5 büyük lig) ve Transfermarkt. Yaş ve piyasa değeri 30 Haziran 2025 itibarıyladır; "
               "kulüpler o sezonun kulübüdür.")
