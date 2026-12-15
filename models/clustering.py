"""
Rol Kümeleme Motoru (CRISP-DM 4: Modelleme)
===========================================
Her mevki grubu için ayrı ayrı:

  stil özellikleri (config.ROLE_FEATURES)
      -> StandardScaler (Z-Score)
      -> seviye etkisinin arındırılması (satır merkezleme: z - mean(z))
      -> PCA (açıklanan varyans >= %85)
      -> k aralığında K-Means ve Hiyerarşik (Ward) kümeleme
      -> bootstrap kararlılığı eşiği geçen en büyük k (Silhouette / Davies-Bouldin raporlanır)
      -> küme merkezlerinin z-profili -> rol arketipleriyle eşleştirme (Macar algoritması)
      -> oyuncu başına rol etiketi + rol uyum güveni (silhouette_samples) + 2B harita

Çıktı, Modül 2 (benzerlik motoru) tarafından "aynı rol kümesi" bilgisi olarak kullanılır.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_samples
from sklearn.preprocessing import StandardScaler

import config
from models.evaluation import bootstrap_stability, cluster_quality

log = logging.getLogger("scout.clustering")


ROLE_COLUMNS = ["role_cluster", "role_label", "role_confidence", "role_share", "role_mix", "pca_1", "pca_2"]


@dataclass
class ClusteringResult:
    group: str
    features: list[str]
    method: str
    k: int
    player_ids: list[str]
    labels: np.ndarray
    role_names: dict[int, str]
    scaler: StandardScaler
    pca: PCA
    X_scaled: np.ndarray
    embedding: np.ndarray
    k_search: pd.DataFrame
    profiles: pd.DataFrame          # küme x özellik (ortalama z)
    assignments: pd.DataFrame       # player_id, role_cluster, role_label, role_confidence, pca_1, pca_2
    quality: dict = field(default_factory=dict)

    @property
    def explained_variance(self) -> np.ndarray:
        return self.pca.explained_variance_ratio_


# ---------------------------------------------------------------------------
# Yapı taşları
# ---------------------------------------------------------------------------
def available_features(df: pd.DataFrame, group: str) -> list[str]:
    feats = [f for f in config.ROLE_FEATURES[group] if f in df.columns]
    # Varyansı sıfır olan özellikler kümelemeye katkı vermez
    return [f for f in feats if df[f].std(ddof=0) > 0]


def style_matrix(X: np.ndarray, remove_level: bool = config.CLUSTERING.remove_level_effect) -> np.ndarray:
    """Z-Score matrisinden stil matrisi.

    Neden? Kaliteli bir oyuncu neredeyse tüm hacim metriklerinde yüksektir; bu durumda
    PCA'nın 1. bileşeni "genel seviye" olur ve K-Means oyuncuları rol yerine kaliteye
    göre böler. Her oyuncunun z-profilinden kendi ortalamasını çıkarmak bu seviye
    eksenini kaldırır ve geriye profilin *şekli* (göreli güçlü / zayıf yönler) kalır.
    Kalite bilgisi kaybolmaz: Modül 1 mevki puanı bunu ayrıca ölçer.
    """
    return X - X.mean(axis=1, keepdims=True) if remove_level else X


def fit_pca(X: np.ndarray, variance: float = config.CLUSTERING.pca_variance,
            min_components: int = config.CLUSTERING.pca_min_components) -> tuple[PCA, np.ndarray]:
    full = PCA(random_state=config.RANDOM_STATE).fit(X)
    n = int(np.searchsorted(np.cumsum(full.explained_variance_ratio_), variance) + 1)
    n = int(np.clip(n, min_components, X.shape[1]))
    pca = PCA(n_components=n, random_state=config.RANDOM_STATE)
    return pca, pca.fit_transform(X)


def _fit_labels(Z: np.ndarray, k: int, method: str, n_init: int = config.CLUSTERING.n_init) -> np.ndarray:
    if method == "kmeans":
        return KMeans(n_clusters=k, n_init=n_init,
                      random_state=config.RANDOM_STATE).fit_predict(Z)
    if method == "hierarchical":
        # Ward ağacı + K-Means konsolidasyonu (HCPC): her oyuncu en yakın küme merkezine yerleşir,
        # böylece rol etiketi ile karma rol üyelikleri birbiriyle tutarlı olur.
        ward = AgglomerativeClustering(n_clusters=k, linkage=config.CLUSTERING.linkage).fit_predict(Z)
        centers = np.vstack([Z[ward == c].mean(axis=0) for c in range(k)])
        return KMeans(n_clusters=k, init=centers, n_init=1).fit_predict(Z)
    raise ValueError(f"Bilinmeyen yöntem: {method}")


def role_memberships(Z: np.ndarray, labels: np.ndarray, m: float = config.CLUSTERING.membership_fuzziness) -> np.ndarray:
    """Karma rol üyelikleri (satır toplamı 1). Fuzzy c-means formülü, sabit küme merkezleriyle:
    u_ic = 1 / Σ_j (d_ic / d_ij)^(2/(m-1)). Olasılık değil, merkezlere göreli yakınlıktır."""
    centers = np.vstack([Z[labels == c].mean(axis=0) for c in range(labels.max() + 1)])
    inv = np.maximum(cdist(Z, centers), 1e-9) ** (-2.0 / (m - 1))
    return inv / inv.sum(axis=1, keepdims=True)


def search_k(Z: np.ndarray, k_range: tuple[int, int] = config.CLUSTERING.k_range,
             methods: tuple[str, ...] = ("kmeans", "hierarchical")) -> pd.DataFrame:
    """Her k ve yöntem için küme kalite metrikleri (+ K-Means için inertia / dirsek)."""
    rows = []
    k_max = min(k_range[1], len(Z) - 1)
    for k in range(k_range[0], k_max + 1):
        for method in methods:
            if method == "kmeans":
                km = KMeans(n_clusters=k, n_init=config.CLUSTERING.n_init, random_state=config.RANDOM_STATE).fit(Z)
                labels, inertia = km.labels_, float(km.inertia_)
            else:
                labels, inertia = _fit_labels(Z, k, method), np.nan
            stab = bootstrap_stability(Z, k, n_boot=config.CLUSTERING.select_bootstraps,
                                       fit=lambda data, kk, mt=method: _fit_labels(data, kk, mt, n_init=5))
            rows.append({"k": k, "method": method, "inertia": inertia, "stability": stab["ari_mean"],
                         "min_share": np.bincount(labels).min() / len(labels), **cluster_quality(Z, labels)})
    res = pd.DataFrame(rows)
    return res


def select_best(k_search: pd.DataFrame, method: str | None = None) -> tuple[int, str]:
    """Güvenilir kalan en zengin rol seti: kararlılığı eşiği geçen en büyük k.
    ("prediction strength" yaklaşımı, Tibshirani & Walther 2005, ile aynı mantık.)"""
    pool = k_search if method in (None, "auto") else k_search[k_search["method"] == method]
    big_enough = pool[pool["min_share"] >= config.CLUSTERING.min_cluster_share]
    pool = big_enough if len(big_enough) else pool
    stable = pool[pool["stability"] >= config.CLUSTERING.min_stability]
    if len(stable):
        best = stable.sort_values(["k", "stability"], ascending=False).iloc[0]
    else:  # hiçbir k yeterince kararlı değil: en kararlısı
        best = pool.sort_values("stability", ascending=False).iloc[0]
    return int(best["k"]), str(best["method"])


def name_clusters(profiles: pd.DataFrame, group: str) -> dict[int, str]:
    """Küme merkezlerini (ortalama z) rol arketiplerinin imza metrikleriyle eşleştirir.
    Benzersiz atama için Macar algoritması (linear_sum_assignment) kullanılır."""
    archetypes = config.ROLE_ARCHETYPES.get(group, {})
    clusters = list(profiles.index)
    if not archetypes:
        return {c: f"Rol {c + 1}" for c in clusters}
    names = list(archetypes)
    score = np.zeros((len(clusters), len(names)))
    for j, name in enumerate(names):
        sig = [f for f in archetypes[name] if f in profiles.columns]
        if sig:
            score[:, j] = profiles[sig].mean(axis=1).to_numpy()
    rows, cols = linear_sum_assignment(-score)
    mapping = {clusters[r]: names[c] for r, c in zip(rows, cols)}
    # k > arketip sayısı: kalan kümeler en yakın arketipe "(II)" ekiyle
    for i, c in enumerate(clusters):
        if c not in mapping:
            mapping[c] = f"{names[int(np.argmax(score[i]))]} (II)"
    return mapping


# ---------------------------------------------------------------------------
# Ana fonksiyonlar
# ---------------------------------------------------------------------------
def cluster_position(df: pd.DataFrame, group: str, k: int | None = None, method: str = "auto",
                     k_range: tuple[int, int] = config.CLUSTERING.k_range) -> ClusteringResult | None:
    """Tek bir mevki grubunu kümeler. k=None -> otomatik seçim."""
    pool = df[df["position_group"] == group].reset_index(drop=True)
    if len(pool) < config.CLUSTERING.min_players:
        log.warning("%s: kümeleme için yetersiz oyuncu (%d)", group, len(pool))
        return None
    features = available_features(pool, group)
    scaler = StandardScaler()
    X = scaler.fit_transform(pool[features].to_numpy(dtype=float))
    pca, Z = fit_pca(style_matrix(X))

    methods = ("kmeans", "hierarchical")
    n_arch = len(config.ROLE_ARCHETYPES.get(group, {})) or k_range[1]
    k_range = (k_range[0], min(k_range[1], n_arch + config.CLUSTERING.k_margin_over_archetypes))
    k_search = search_k(Z, k_range, methods)
    if k is None:
        k, chosen = select_best(k_search, method)
    else:
        chosen = "kmeans" if method in (None, "auto") else method
    labels = _fit_labels(Z, k, chosen)

    profiles = pd.DataFrame(X, columns=features).groupby(labels).mean()
    role_names = name_clusters(profiles, group)
    conf = (silhouette_samples(Z, labels) + 1) / 2 * 100 if k > 1 else np.full(len(Z), 100.0)
    member = role_memberships(Z, labels)
    order = np.argsort(-member, axis=1)
    mixes = [" · ".join(f"%{100 * row[c]:.0f} {role_names[c]}" for c in o[:2]) for row, o in zip(member, order)]
    emb2 = Z[:, :2] if Z.shape[1] >= 2 else np.column_stack([Z[:, 0], np.zeros(len(Z))])

    assignments = pd.DataFrame({
        "player_id": pool["player_id"].to_numpy(),
        "role_cluster": labels,
        "role_label": [role_names[l] for l in labels],
        "role_confidence": np.round(conf, 1),
        "role_share": np.round(100 * member[np.arange(len(Z)), labels], 1),
        "role_mix": mixes,
        "pca_1": emb2[:, 0],
        "pca_2": emb2[:, 1],
    })
    profiles.index = [role_names[i] for i in profiles.index]
    return ClusteringResult(
        group=group, features=features, method=chosen, k=k, player_ids=pool["player_id"].tolist(),
        labels=labels, role_names=role_names, scaler=scaler, pca=pca, X_scaled=X, embedding=Z,
        k_search=k_search, profiles=profiles, assignments=assignments,
        quality=cluster_quality(Z, labels),
    )


def cluster_all_positions(df: pd.DataFrame, k_overrides: dict[str, int] | None = None,
                          method: str = "auto") -> tuple[pd.DataFrame, dict[str, ClusteringResult]]:
    """Tüm mevki gruplarını kümeler; rol sütunlarını ana veri setine ekler."""
    k_overrides = k_overrides or {}
    results: dict[str, ClusteringResult] = {}
    parts = []
    for group in config.POSITION_GROUPS:
        res = cluster_position(df, group, k=k_overrides.get(group), method=method)
        if res is not None:
            results[group] = res
            parts.append(res.assignments)
    out = df.drop(columns=ROLE_COLUMNS, errors="ignore")
    if parts:
        out = out.merge(pd.concat(parts, ignore_index=True), on="player_id", how="left")
    return out, results


def summary_table(results: dict[str, ClusteringResult]) -> pd.DataFrame:
    rows = []
    for group, r in results.items():
        sizes = pd.Series(r.labels).map(r.role_names).value_counts()
        rows.append({
            "Mevki": config.POSITION_GROUP_LABELS[group],
            "Oyuncu": len(r.labels),
            "Özellik": len(r.features),
            "PCA Bileşen": r.pca.n_components_,
            "Açıklanan Varyans %": round(100 * r.explained_variance.sum(), 1),
            "Yöntem": "K-Means" if r.method == "kmeans" else "Ward + K-Means",
            "k": r.k,
            "Silhouette": round(r.quality["silhouette"], 3),
            "Davies-Bouldin": round(r.quality["davies_bouldin"], 3),
            "Roller": ", ".join(f"{n} ({c})" for n, c in sizes.items()),
        })
    return pd.DataFrame(rows)


def dendrogram_linkage(result: ClusteringResult, max_points: int = 300) -> tuple[np.ndarray, np.ndarray]:
    """Hiyerarşik kümeleme dendrogramı için linkage matrisi (büyük havuzlarda örneklem)."""
    rng = np.random.default_rng(config.RANDOM_STATE)
    idx = np.arange(len(result.embedding))
    if len(idx) > max_points:
        idx = np.sort(rng.choice(idx, max_points, replace=False))
    return linkage(result.embedding[idx], method=config.CLUSTERING.linkage), idx


def embed_umap(result: ClusteringResult, n_neighbors: int = 15) -> np.ndarray | None:
    """Opsiyonel UMAP 2B gömme (umap-learn kuruluysa)."""
    try:
        import umap
    except ImportError:
        return None
    return umap.UMAP(n_neighbors=n_neighbors, random_state=config.RANDOM_STATE).fit_transform(result.X_scaled)
