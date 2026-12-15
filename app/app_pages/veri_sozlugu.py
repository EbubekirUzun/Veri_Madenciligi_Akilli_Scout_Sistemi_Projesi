import pandas as pd
import streamlit as st

import config
from config import metric_label
from data.preprocessing import data_dictionary
from panel import group_label

st.title("Veri sözlüğü", anchor=False)
tab_cols, tab_leagues, tab_weights = st.tabs(["Sütunlar", "Lig katsayıları", "Mevki ağırlıkları"])
with tab_cols:
    st.dataframe(data_dictionary(), hide_index=True, height=620, alt="Veri sınıfları, sütunlar, tipler ve kaynaklar")
with tab_leagues:
    st.caption("Maç başına istatistikler, ligin zorluğuna göre bu katsayıyla çarpılır.")
    st.dataframe(pd.DataFrame([{"Lig": k, "Ülke": v["country"], "Katsayı": v["coef"]} for k, v in config.LEAGUES.items()])
                 .sort_values("Katsayı", ascending=False), hide_index=True, width=560, alt="Lig zorluk katsayıları")
with tab_weights:
    g = st.selectbox("Mevki", list(config.POSITION_GROUPS), format_func=group_label, width=340)
    st.dataframe(pd.DataFrame([{"Metrik": metric_label(f), "Ağırlık": 100 * w} for f, w in config.POSITION_WEIGHTS[g].items()])
                 .sort_values("Ağırlık", ascending=False), hide_index=True, width=560,
                 alt=f"{group_label(g)} mevki puanı ağırlıkları",
                 column_config={"Ağırlık": st.column_config.ProgressColumn(min_value=0, max_value=50, format="%.0f%%")})
