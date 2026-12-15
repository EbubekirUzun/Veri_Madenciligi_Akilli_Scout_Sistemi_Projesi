import streamlit as st

from panel import context, get_evaluation

ctx = context()
CLUSTER_COLS = {"position_group": "Mevki", "method": "Yöntem", "k": "Rol sayısı", "silhouette": "Silhouette",
                "davies_bouldin": "Davies-Bouldin", "calinski_harabasz": "Calinski-Harabasz",
                "ari_mean": "Kararlılık (ARI)", "ari_std": "ARI std. sapma"}
BACKTEST_COLS = {"ranking": "Sıralama ölçütü", "havuz": "Havuz", "precision@10": "İsabet (ilk 10)", "ndcg@10": "NDCG (ilk 10)",
                 "taban_oran": "Rastgele seçim", "spearman": "Spearman"}
RANKINGS = {"market_value_eur": "Piyasa değeri", "position_score": "Mevki puanı", "wonderkid_score": "Wonderkid skoru"}
st.title("Doğrulama", anchor=False)
st.markdown("Roller ne kadar güvenilir, listeler geçmişte ne kadar tuttu? Rapor birkaç saniye ile bir dakika arasında hazırlanır.")
if st.button("Raporu hazırla", type="primary", icon=":material/fact_check:"):
    st.session_state["eval_ready"] = True
if st.session_state.get("eval_ready"):
    rep = get_evaluation(*ctx.key)
    st.subheader("Roller ne kadar kararlı?", anchor=False)
    st.dataframe(rep["clustering"].rename(columns=CLUSTER_COLS).replace({"kmeans": "K-Means", "hierarchical": "Ward + K-Means"}), hide_index=True, alt="Mevkilere göre küme kalitesi ve kararlılık")
    st.caption("Silhouette ve Calinski-Harabasz yüksek, Davies-Bouldin düşük olmalı. Kararlılık: oyuncuların %80'iyle "
               "yeniden kümelendiğinde rollerin ne kadar aynı kaldığı (ARI, 1 = birebir aynı).")
    if "gems" in rep and len(rep["gems"]):
        st.subheader("Gizli yetenek listesi geçmişte tuttu mu?", anchor=False)
        st.dataframe(rep["gems"], hide_index=True, alt="Gizli yetenek listesinin diğer yöntemlerle karşılaştırması")
        st.caption("Haziran 2025 listesi, Haziran 2026 gerçek piyasa değeriyle karşılaştırılır. İsabet: değer artışında "
                   "aynı havuzun ilk %20'sine girmek. 20 oyunculuk listelerde birkaç puanlık fark şansla açıklanabilir.")
    if "backtest" in rep:
        st.subheader("Genç oyuncu sıralaması geçmişte tuttu mu?", anchor=False)
        st.dataframe(rep["backtest"].replace(RANKINGS).rename(columns=BACKTEST_COLS), hide_index=True, alt="Genç oyuncu sıralamalarının sonraki dönemdeki isabeti")
        st.caption("2024-25 sıralaması, Haziran 2026 gerçek piyasa değeriyle karşılaştırılır. 'Rastgele seçim' sütunu, rastgele "
                   "seçimin beklenen isabetidir." if ctx.source == "real" else
                   "Sentetik veride piyasa değeri gizli potansiyelden de üretildiği için güçlü bir kıyas çizgisidir.")
