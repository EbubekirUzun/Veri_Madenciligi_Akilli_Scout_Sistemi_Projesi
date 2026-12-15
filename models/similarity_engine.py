"""
Modül 2 - Referans Oyuncu Benzerlik Analizi ("Bana Osimhen gibi bir oyuncu lazım")
=================================================================================
1) Referans DNA     : referansın mevki havuzundaki yüzdelikleri; >= P80 metrikler "güçlü yön".
2) Genel Benzerlik  : z-uzayında kosinüs benzerliği (profil şekli) + Öklid mesafesi (seviye)
                      karışımı -> 0-100.
3) Güçlü Yön Ağırlıklı Benzerlik:
                      w_i = 1 + boost  (güçlü metrikler),  w_i = 1 (diğerleri)
                      ağırlıklı kosinüs (z * sqrt(w)) + scipy ağırlıklı Öklid mesafesi.
4) Güçlü Yön Örtüşmesi (%): mean_i min(aday_pct_i / ref_pct_i, 1) * 100  (yalnız güçlü metrikler)
5) Rol kümesi      : aynı K-Means rol kümesindeyse küçük bonus.
6) Scout skoru     : ağırlıklı birleşim -> Genç / Orta Yaşlı / Yaşlı katmanlarında ayrı ayrı sıralama
                      + kısa scout gerekçesi.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.spatial import distance
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler

import config
from config import metric_label
from data.scraper import normalize_name


@dataclass
class ReferenceDNA:
    player: pd.Series
    group: str
    features: list[str]
    percentiles: pd.Series          # özellik -> yüzdelik (havuz içi)
    strengths: list[str]            # güçlü yön metrikleri (yüksekten düşüğe)
    weights: np.ndarray             # w_i

    def describe(self) -> pd.DataFrame:
        return pd.DataFrame({
            "Metrik": [metric_label(f) for f in self.features],
            "Değer": [round(float(self.player[f]), 3) for f in self.features],
            "Yüzdelik": [round(float(self.percentiles[f]), 1) for f in self.features],
            "Güçlü Yön": ["✔" if f in self.strengths else "" for f in self.features],
            "Ağırlık (w_i)": np.round(self.weights, 2),
        }).sort_values("Yüzdelik", ascending=False).reset_index(drop=True)


class SimilarityEngine:
    def __init__(self, df: pd.DataFrame, cfg: config.SimilarityConfig = config.SIMILARITY):
        self.df = df.reset_index(drop=True)
        self.cfg = cfg
        self._pool: pd.DataFrame | None = None
        self._pool_pct: pd.DataFrame | None = None

    # ------------------------------------------------------------------
    def find_player(self, name_or_id: str) -> pd.Series:
        df = self.df
        hit = df[(df["player_id"] == name_or_id) | (df["player_name"] == name_or_id)]
        if hit.empty:
            key = normalize_name(name_or_id)
            keys = df["player_name"].map(normalize_name)
            hit = df[keys == key]
            if hit.empty:
                hit = df[keys.str.contains(key, regex=False)]
        if hit.empty:
            raise KeyError(f"Oyuncu bulunamadı: {name_or_id}")
        return hit.sort_values("minutes_played", ascending=False).iloc[0]

    def _build_pool(self, group: str, include_secondary: bool) -> pd.DataFrame:
        df = self.df
        mask = df["position_group"] == group
        if include_secondary and "secondary_positions" in df.columns:
            sec = df["secondary_positions"].fillna("").map(
                lambda s: any(config.position_to_group(p) == group for p in s.split(",") if p.strip()))
            mask = mask | (sec & (df["position_group"] != "GK"))
        return df[mask].reset_index(drop=True)

    def reference_dna(self, reference: str, include_secondary: bool = True) -> ReferenceDNA:
        ref = self.find_player(reference)
        group = ref["position_group"]
        pool = self._build_pool(group, include_secondary)
        if ref["player_id"] not in set(pool["player_id"]):
            pool = pd.concat([pool, ref.to_frame().T], ignore_index=True)
        features = [f for f in config.ROLE_FEATURES[group] if f in pool.columns and pool[f].std() > 0]
        pool[features] = pool[features].astype(float)
        pct = pool[features].rank(pct=True) * 100
        self._pool, self._pool_pct = pool, pct.set_index(pool["player_id"])

        ref_pct = self._pool_pct.loc[ref["player_id"], features]
        strengths = ref_pct[ref_pct >= self.cfg.strength_percentile].sort_values(ascending=False).index.tolist()
        if len(strengths) < self.cfg.min_strengths:
            strengths = ref_pct.sort_values(ascending=False).index[: self.cfg.min_strengths].tolist()
        weights = np.array([1.0 + self.cfg.strength_boost if f in strengths else 1.0 for f in features])
        return ReferenceDNA(player=ref, group=group, features=features, percentiles=ref_pct,
                            strengths=strengths, weights=weights)

    # ------------------------------------------------------------------
    def _similarities(self, dna: ReferenceDNA) -> pd.DataFrame:
        pool = self._pool
        feats = dna.features
        Z = StandardScaler().fit_transform(pool[feats].to_numpy(dtype=float))
        ref_i = int(np.flatnonzero(pool["player_id"].to_numpy() == dna.player["player_id"])[0])
        z_ref = Z[ref_i: ref_i + 1]
        n = len(feats)
        blend = self.cfg.blend_cosine

        # Genel benzerlik (ağırlıksız)
        cos = cosine_similarity(Z, z_ref).ravel()
        d = distance.cdist(Z, z_ref, metric="euclidean").ravel()
        general = blend * np.clip(cos, 0, 1) * 100 + (1 - blend) * 100 * np.exp(-d / np.sqrt(n))

        # Güçlü yön ağırlıklı benzerlik
        w = dna.weights
        sw = np.sqrt(w)
        cos_w = cosine_similarity(Z * sw, z_ref * sw).ravel()
        d_w = np.array([distance.euclidean(row, z_ref[0], w) for row in Z])
        strength_weighted = blend * np.clip(cos_w, 0, 1) * 100 + (1 - blend) * 100 * np.exp(-d_w / np.sqrt(w.sum()))

        # Güçlü yön örtüşmesi
        pct = self._pool_pct.loc[pool["player_id"], dna.strengths].to_numpy()
        ref_pct = dna.percentiles[dna.strengths].to_numpy()
        overlap = np.minimum(pct / np.maximum(ref_pct, 1e-9), 1.0).mean(axis=1) * 100
        matched = pct >= (ref_pct - self.cfg.overlap_tolerance)

        res = pool.copy()
        res["general_similarity"] = np.round(general, 1)
        res["strength_weighted_similarity"] = np.round(strength_weighted, 1)
        res["strength_overlap"] = np.round(overlap, 1)
        res["matched_metrics"] = [
            ", ".join(f"{metric_label(f)} (P{p:.0f})" for f, p, m in zip(dna.strengths, row_pct, row_m) if m)
            for row_pct, row_m in zip(pct, matched)
        ]
        res["matched_count"] = matched.sum(axis=1)

        same = np.zeros(len(res), dtype=bool)
        if "role_cluster" in res.columns and pd.notna(dna.player.get("role_cluster")):
            same = ((res["role_cluster"] == dna.player["role_cluster"]) &
                    (res["position_group"] == dna.group)).to_numpy()
        res["same_role_cluster"] = same

        sw_ = self.cfg.score_weights
        score = (sw_["strength_weighted"] * res["strength_weighted_similarity"] +
                 sw_["overlap"] * res["strength_overlap"] +
                 sw_["general"] * res["general_similarity"]) / sum(sw_.values())
        res["scout_score"] = np.round(np.clip(score + same * self.cfg.same_cluster_bonus, 0, 100), 1)
        return res[res["player_id"] != dna.player["player_id"]]

    # ------------------------------------------------------------------
    def find_similar(self, reference: str, top_n_per_tier: int | None = None, include_secondary: bool = True,
                     leagues: list[str] | None = None, max_market_value: float | None = None,
                     min_minutes: int | None = None, same_cluster_only: bool = False,
                     ) -> tuple[ReferenceDNA, dict[str, pd.DataFrame], pd.DataFrame]:
        """Döner: (referans DNA, {yaş katmanı: ilk N}, tüm sıralı adaylar)"""
        top_n = top_n_per_tier or self.cfg.top_n_per_tier
        dna = self.reference_dna(reference, include_secondary)
        res = self._similarities(dna)
        if leagues:
            res = res[res["league"].isin(leagues)]
        if max_market_value:
            res = res[res["market_value_eur"].fillna(0) <= max_market_value]
        if min_minutes:
            res = res[res["minutes_played"] >= min_minutes]
        if same_cluster_only:
            res = res[res["same_role_cluster"]]
        res = res.sort_values("scout_score", ascending=False)
        res["scout_rationale"] = [self._rationale(dna, row) for _, row in res.iterrows()]

        tiers = {tier: res[res["age_tier"] == tier].head(top_n).reset_index(drop=True)
                 for tier in config.AGE_TIER_ORDER}
        return dna, tiers, res.reset_index(drop=True)

    # ------------------------------------------------------------------
    def _rationale(self, dna: ReferenceDNA, row: pd.Series) -> str:
        ref_name = dna.player["player_name"]
        parts = [f"{int(row['age'])} yaş, {row['team']} ({row['league']})."]
        n_str = len(dna.strengths)
        if row["matched_count"] > 0:
            parts.append(f"Referansın ({ref_name}) {n_str} güçlü yönünden {int(row['matched_count'])} tanesinde eşleşiyor: "
                         f"{row['matched_metrics']}.")
        else:
            parts.append(f"Referansın ({ref_name}) güçlü yönlerinde belirgin eşleşme yok; genel profil benzerliği öne çıkıyor.")
        if row.get("same_role_cluster"):
            parts.append(f"Aynı rol kümesinde ({row.get('role_label', '-')}).")
        elif pd.notna(row.get("role_label")):
            parts.append(f"Rolü: {row['role_label']}.")
        # En büyük gelişim alanı (güçlü yönler içinde)
        cand_pct = self._pool_pct.loc[row["player_id"], dna.strengths]
        gap = (dna.percentiles[dna.strengths] - cand_pct).sort_values(ascending=False)
        if len(gap) and gap.iloc[0] > self.cfg.overlap_tolerance:
            f = gap.index[0]
            parts.append(f"Gelişim alanı: {metric_label(f)} (P{cand_pct[f]:.0f} vs referans P{dna.percentiles[f]:.0f}).")
        tier_msg = {
            "Genç": "Gelecek yatırımı; gelişim payı ve yeniden satış değeri yüksek.",
            "Orta Yaşlı": "Prime dönemde; ilk 11'e anında katkı verebilir.",
            "Yaşlı": "Tecrübeli, kısa vadeli çözüm; rotasyon ve liderlik katkısı.",
        }
        parts.append(tier_msg.get(row["age_tier"], ""))
        season_end = 2000 + int(config.SEASON[2:])
        # Gerçek veride sözleşme bilgisi Temmuz 2026 anlık görüntüsüdür; geçmiş yılları yazma
        is_real = row.get("data_source") == "gerçek"
        if pd.notna(row.get("contract_end_year")) and row["contract_end_year"] <= season_end + 1 \
                and not (is_real and row["contract_end_year"] <= season_end):
            parts.append(f"Sözleşmesi {int(row['contract_end_year'])}'de bitiyor → pazarlık avantajı.")
        if pd.notna(row.get("market_value_eur")) and row["market_value_eur"] > 0:
            parts.append(f"Piyasa değeri ~€{row['market_value_eur'] / 1e6:.1f}M.")
        return " ".join(p for p in parts if p)

    # ------------------------------------------------------------------
    def percentile_profile(self, player_ids: list[str], features: list[str]) -> pd.DataFrame:
        """Radar grafiği için: oyuncu x özellik yüzdelik tablosu (son referans havuzunda)."""
        if self._pool_pct is None:
            raise RuntimeError("Önce reference_dna / find_similar çağrılmalı.")
        ids = [p for p in player_ids if p in self._pool_pct.index]
        return self._pool_pct.loc[ids, features]


def result_columns() -> list[str]:
    return ["player_name", "age", "age_tier", "team", "league", "primary_position", "role_label",
            "minutes_played", "market_value_eur", "contract_end_year", "scout_score",
            "general_similarity", "strength_weighted_similarity", "strength_overlap",
            "same_role_cluster", "matched_metrics", "scout_rationale"]
