"""
Gizli Yetenek Motoru - "performansına göre ucuz" genç oyuncular
===============================================================
1) Beklenen değer: log(piyasa değeri) ~ yaş + dakika + lig + mevki + mevki puanı  (Ridge)
   Tahminler örneklem dışıdır (tekrarlı çapraz doğrulama): hiçbir oyuncunun beklenen değeri
   kendi gerçek değerini görmüş bir modelden gelmez.
2) value_ratio = beklenen değer / piyasa değeri   ( > 1 : performansına göre ucuz )
3) Liste: yaş ve bütçe sınırı içinde, mevki puanı taban değerin üstünde olanlar; value_ratio sıralı.

Yorum: oran bir "doğru fiyat" iddiası değildir. Modelin görmediği nedenler (sakatlık, sözleşme,
kulüp prestiji) de oyuncuyu ucuz gösterebilir; liste izlenecek adayları daraltmak içindir.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config


def _value_features(d: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame({
        "age": d["age"], "age_sq": (d["age"] - 25) ** 2,
        "minutes": d["minutes_played"], "league_coef": d["league_coef"],
        "strong_minutes": d["minutes_played"] * d["league_coef"],
        "score": d["position_score"], "score_sq": d["position_score"] ** 2,
    }, index=d.index).astype(float)
    return X.join(pd.get_dummies(d["position_group"], dtype=float)).join(pd.get_dummies(d["league"], dtype=float))


def add_expected_value(df: pd.DataFrame, cfg: config.HiddenGemConfig = config.HIDDEN_GEMS) -> pd.DataFrame:
    """expected_value_eur ve value_ratio sütunlarını ekler (piyasa değeri bilinenler için)."""
    out = df.drop(columns=["expected_value_eur", "value_ratio"], errors="ignore").copy()
    out["expected_value_eur"] = np.nan
    known = out[out["market_value_eur"] > 0]
    if len(known) >= cfg.min_training_players:
        X, y = _value_features(known), np.log(known["market_value_eur"].astype(float))
        model = make_pipeline(StandardScaler(), RidgeCV(np.logspace(-1, 3, 9)))
        preds = [cross_val_predict(model, X, y, cv=KFold(10, shuffle=True, random_state=config.RANDOM_STATE + s))
                 for s in range(cfg.cv_repeats)]
        out.loc[known.index, "expected_value_eur"] = np.exp(np.mean(preds, axis=0))
    out["value_ratio"] = out["expected_value_eur"] / out["market_value_eur"].where(out["market_value_eur"] > 0)
    return out


def find_hidden_gems(df: pd.DataFrame, max_value: float = config.HIDDEN_GEMS.max_value,
                     max_age: int = config.HIDDEN_GEMS.max_age, min_score: float = config.HIDDEN_GEMS.min_score,
                     groups: list[str] | None = None, leagues: list[str] | None = None) -> pd.DataFrame:
    if "value_ratio" not in df.columns:
        df = add_expected_value(df)
    mask = ((df["age"] <= max_age) & (df["market_value_eur"] <= max_value)
            & (df["position_score"] >= min_score) & (df["value_ratio"] > 1))
    if groups:
        mask &= df["position_group"].isin(groups)
    if leagues:
        mask &= df["league"].isin(leagues)
    return df[mask].sort_values("value_ratio", ascending=False).reset_index(drop=True)


def backtest_gems(df: pd.DataFrame, k: int = 20, cfg: config.HiddenGemConfig = config.HIDDEN_GEMS) -> pd.DataFrame:
    """Havuz: aynı yaş ve bütçe sınırındaki tüm gençler. İsabet: bir yıl sonraki değer artışı
    havuzun ilk %20'sinde. 'En ucuzlar' kıyası önemlidir: düşük değer tek başına da büyümeyi öngörür."""
    d = df[(df["age"] <= cfg.max_age) & (df["market_value_eur"] > 0) & (df["market_value_eur"] <= cfg.max_value)
           & df["market_value_next_eur"].notna() & df["value_ratio"].notna()].copy()
    if len(d) < 2 * k:
        return pd.DataFrame()
    d["_growth"] = d["market_value_next_eur"] / d["market_value_eur"]
    hit = d["_growth"] >= d["_growth"].quantile(0.8)
    gems = d[(d["position_score"] >= cfg.min_score) & (d["value_ratio"] > 1)]
    picks = {
        "Gizli yetenek listesi": gems.sort_values("value_ratio", ascending=False).index[:k],
        "Yalnız mevki puanı": d.sort_values("position_score", ascending=False).index[:k],
        "En ucuzlar": d.sort_values("market_value_eur").index[:k],
        "Havuzun tamamı (rastgele beklenti)": d.index,
    }
    return pd.DataFrame([{
        "Yöntem": name, "Oyuncu": len(ix), "İsabet oranı": round(float(hit[ix].mean()), 2),
        "Medyan değer katı": round(float(d.loc[ix, "_growth"].median()), 2),
        "Değeri düşenler": round(float((d.loc[ix, "_growth"] < 1).mean()), 2),
        "Medyan başlangıç değeri (M€)": round(float(d.loc[ix, "market_value_eur"].median() / 1e6), 1),
    } for name, ix in picks.items()])
