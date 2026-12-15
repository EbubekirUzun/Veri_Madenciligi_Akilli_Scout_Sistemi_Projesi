# ⚽ Akıllı Scout Sistemi — Veri Madenciliği ile Rol Kümeleme, Puanlama ve Benzerlik

Açık futbol istatistiklerini (FBref, Understat, Transfermarkt) çeken, temizleyen, **90 dakikaya** ve
**lig zorluğuna** göre normalize eden; oyuncuları **PCA + K-Means / Hiyerarşik kümeleme** ile rollere ayıran,
mevki bazlı puanlayan, **Isolation Forest + LOF** ile wonderkid tespit eden ve
**Güçlü Yön Ağırlıklı Benzerlik** ile "Bana Osimhen gibi bir oyuncu lazım" sorusunu
**Genç / Orta Yaşlı / Yaşlı** katmanlarında yanıtlayan sistem.

---

## 1. Hızlı Kurulum ve Çalıştırma (Windows PowerShell)

```powershell
git clone https://github.com/EbubekirUzun/Veri_Madenciligi_Akilli_Scout_Sistemi_Projesi.git
cd Veri_Madenciligi_Akilli_Scout_Sistemi_Projesi
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python main.py --source real           # GERÇEK VERİ: FBref 2024-25 + Transfermarkt (datasets/)
python main.py --fast                 # MVP: tek lig, ~5 sn
python main.py --export               # 16 lig örnek veri + doğrulama + CSV/Excel (outputs/)
streamlit run app/streamlit_app.py    # Etkileşimli scout paneli -> http://localhost:8501
python -m pytest -q                   # Testler
```

macOS / Linux: `source .venv/bin/activate` (diğer adımlar aynı).

**Canlı veri** (opsiyonel):
```powershell
pip install -r requirements-live.txt
python -m playwright install chromium
python main.py --source auto          # canlı dener, başarısız olursa örnek veriye düşer
```

| CLI parametresi | Açıklama |
|---|---|
| `--source real\|sample\|live\|auto` | Veri kaynağı (varsayılan `sample`) |
| `--fast` | Hızlı test / MVP modu (`config.FAST_MODE_LEAGUES`) |
| `--min-minutes N` | Dakika eşiği (varsayılan 600, hızlı modda 300) |
| `--reference "Ad"` | Referans oyuncu (varsayılan Victor Osimhen; gerçek veride Serhou Guirassy) |
| `--top N` | Yaş katmanı başına aday sayısı |
| `--export` | `outputs/` klasörüne CSV + Excel |
| `--no-eval` | Doğrulama raporunu atla |

---

## 2. Klasör Yapısı ve CRISP-DM Eşlemesi

```
Akıllı Scout Sistemi/
├── config.py                       # 1 İş Anlayışı: ligler, katsayılar, yaş katmanları, ağırlıklar, arketipler, MVP modu
├── pipeline.py                     # Uçtan uca hat (CLI + Streamlit ortak)
├── main.py                         # Komut satırı arayüzü
├── requirements.txt                # Çekirdek bağımlılıklar
├── requirements-live.txt           # + soccerdata, playwright, umap-learn, mplsoccer
├── data/
│   ├── scraper.py                  # 2 Veri Anlayışı: soccerdata (FBref/Understat), requests+BS4 (Transfermarkt),
│   │                               #   Playwright, rate-limit + jitter, retry/backoff, disk önbelleği
│   ├── real_data.py                # Gerçek veri: FBref 2024-25 CSV + Transfermarkt birleştirme
│   ├── sample_data.py              # Zengin sentetik veri (Osimhen + 3 yaş katmanında adaylar, t+1 sezonu)
│   ├── preprocessing.py            # 3 Veri Hazırlama: temizlik, per-90, lig katsayısı, z-score/percentile, bileşik metrikler
│   └── storage.py                  # Parquet + SQLite/PostgreSQL (SQLAlchemy), CSV/Excel dışa aktarım
├── models/
│   ├── clustering.py               # 4 Modelleme: StandardScaler → seviye arındırma → PCA → K-Means/Ward → rol adlandırma
│   ├── scoring_and_anomalies.py    # Modül 1: mevki puanı + Isolation Forest / LOF wonderkid
│   ├── hidden_gems.py              # Beklenen değer modeli: performansına göre ucuz gençler
│   ├── similarity_engine.py        # Modül 2: kosinüs + scipy mesafe + güçlü yön ağırlıklı benzerlik, 3 yaş katmanı
│   └── evaluation.py               # 5 Değerlendirme: Silhouette, Davies-Bouldin, bootstrap ARI, Precision@K, NDCG@K, backtest
├── app/                            # 6 Yayılım: Streamlit + Plotly scout paneli
│   ├── streamlit_app.py            #   Giriş: menü, kenar çubuğu (lig filtresi, veri ayarları)
│   ├── panel.py                    #   Sayfaların ortak parçaları (önbellek, tablo/grafik ayarları)
│   ├── app_pages/                  #   Genel bakış (en iyi 11), Benzer oyuncu, Gizli yetenek, Mevki puanı,
│   │                               #   Oyuncu rolleri, Doğrulama, Veri sözlüğü
│   └── assets/logo.svg
├── .streamlit/config.toml          # Panel teması (renkler, yazı tipleri)
├── tests/test_pipeline.py          # pytest duman testleri
├── cache/  storage/  outputs/      # Otomatik oluşur (HTTP önbelleği, parquet/sqlite, dışa aktarımlar)
```

---

## 3. Veri Sınıflandırma Tablosu (6 Sınıf)

| Sınıf | Sütunlar | Tip | Kaynak | Görev |
|---|---|---|---|---|
| **1. Demografik & Bağlamsal** | `player_id`, `player_name`, `age`, `age_tier` [Genç ≤23 · Orta Yaşlı 24–28 · Yaşlı ≥29], `birth_date`, `nationality`, `team`, `league`, `league_coef` [0.65–1.00], `primary_position`, `secondary_positions`, `minutes_played`, `market_value_eur`, `contract_end_year` | str / int / float / date | FBref, Transfermarkt, config | Kimlik, filtreleme, yaş katmanı, lig düzeltmesi, scout gerekçesi |
| **2. Hücum & Bitiricilik** | `goals`, `assists`, `shots`, `shots_on_target`, `xg`, `npxg`, `xg_per_shot`, `penalty_area_touches` | int / float | FBref, Understat | Ceza sahası tehdidi, bitiricilik |
| **3. Pas & Oyun Kurulumu** | `progressive_passes`, `key_passes`, `xa`, `xag`, `passes_into_penalty_area`, `pass_completion_pct`, `progressive_pass_distance` (+ `through_balls`, `crosses_completed`, `long_pass_completion_pct`, `pass_under_pressure_pct`, `progressive_passes_received`) | int / float / % | FBref, Understat | Yaratıcılık, oyun kurulumu, derin koşu vekili |
| **4. Top Taşıma & Dripling** | `successful_take_ons`, `take_on_success_pct`, `progressive_carries`, `carries_into_penalty_area`, `fouls_drawn` | int / % | FBref | Bireysel ilerletme, 1'e 1 |
| **5. Savunma, Pres & Fiziksel** | `tackles`, `interceptions`, `clearances`, `att_3rd_ball_recoveries`, `defensive_actions`, `aerials_won`, `aerial_win_pct` (+ `ball_recoveries`, `duels_won_pct`, `errors`; kaleci: `save_pct`, `psxg_minus_ga`, `crosses_stopped_pct`, `sweeper_actions`, `launch_completion_pct`) | int / % | FBref | Pres, savunma, hava hakimiyeti, kaleci |
| **6. Ön İşleme & Türetilmiş** | dakika filtresi (≥600) · `<stat>_p90 = stat / dk × 90` · `<stat>_p90_adj = p90 × league_coef` · mevki içi `_z = (x−μ)/σ` ve `_pct` (0–100) · `finishing_efficiency = goals − npxg` · `aerial_dominance_idx = aerials_won_p90 × aerial_win_pct/100` · `pressing_intensity = att_3rd_ball_recoveries_p90 + defensive_actions_p90` · `threat_score = npxg_p90_adj + xag_p90_adj` · `tkl_int`, `tkl_int_clr`, `error_free_rate` | float | Türetilmiş | Karşılaştırılabilirlik ve model girdileri |

Notlar: Bileşik metrikler lig düzeltmeli per-90 değerlerden hesaplanır. Negatif olabilen metrikler
(`psxg_minus_ga`) lig katsayısıyla çarpılmaz (aksi halde zayıf ligdeki kötü performans ödüllendirilirdi).

---

## 4. Yöntem

### 4.1 Rol kümeleme (`models/clustering.py`)
1. Mevkiye özgü stil özellikleri (`config.ROLE_FEATURES`) → **StandardScaler**
2. **Seviye etkisinin arındırılması**: her oyuncunun z-profilinden kendi ortalaması çıkarılır.
   Kaliteli oyuncular tüm hacim metriklerinde yüksek olduğundan, bu adım olmadan PCA'nın 1. bileşeni
   "genel kalite" olur ve K-Means oyuncuları rol yerine seviyeye göre böler. (Kalite bilgisi Modül 1 puanında korunur.)
3. **PCA**: açıklanan varyans ≥ %85
4. k ∈ [2, arketip sayısı] için **K-Means** ve **Ward + K-Means konsolidasyonu**. Alt örneklemlerde kararlı kalan
   (bootstrap ARI ≥ 0.75) **en büyük k** seçilir; hiçbiri geçmezse en kararlısı. En küçük küme ≥ %5 olmalıdır.
   Sentetik veride bu kural gerçek rol sayısını 7 mevkinin 7'sinde bulur.
5. Küme merkezlerinin z-profili, `config.ROLE_ARCHETYPES` imzalarıyla **Macar algoritması** ile eşleştirilip
   adlandırılır (ör. "Hedef Santrafor", "Derin Oyun Kurucu (Regista)")
6. Oyuncu başına `role_confidence` = (silhouette_samples + 1) / 2 × 100
7. **Karma roller** (`role_mix`): rol merkezlerine göreli yakınlık (fuzzy c-means formülü), ör. "%55 Yaratıcı · %45 Golcü".
   Olasılık değildir.

### 4.2 Modül 1 — Mevki puanı ve wonderkid
- `position_score = Σ wᵢ × percentileᵢ` (0–100), ağırlıklar dokümandaki vektörler; arayüzden değiştirilebilir.
- Genç havuzda (≤23) **Isolation Forest + LOF**; aykırı **ve** mevki puanı üst %30'da olanlar `wonderkid`.

### 4.3 Gizli yetenek (`models/hidden_gems.py`)
- Beklenen değer: yaş, dakika, lig, mevki ve mevki puanından Ridge regresyonu; tahminler örneklem dışı (10 katlı, 5 tekrar).
- Liste: yaş ≤ 23, piyasa değeri ≤ €20M, mevki puanı ≥ 60; `value_ratio = beklenen / piyasa` ile sıralı (panelden ayarlanır).

### 4.4 Modül 2 — Güçlü Yön Ağırlıklı Benzerlik
- Referansın ≥P80 metrikleri **güçlü yön**; `wᵢ = 1 + boost` (varsayılan 3), diğerleri 1.
- **Genel Benzerlik** = 0.6 × kosinüs + 0.4 × exp(−Öklid / √n)
- **Ağırlıklı Benzerlik** = aynı formül, `z·√w` üzerinde kosinüs + `scipy.spatial.distance.euclidean(u, v, w)`
- **Güçlü Yön Örtüşmesi** = ortalama `min(aday_pct / ref_pct, 1)` × 100
- **Scout Skoru** = 0.45 × ağırlıklı + 0.30 × örtüşme + 0.25 × genel (+3 aynı rol kümesi bonusu)
- Sonuçlar **Genç / Orta Yaşlı / Yaşlı** katmanlarında ayrı sıralanır; her aday için eşleşen metrikler ve scout gerekçesi.

---

## 5. Gerçek Veri Sonuçları (2024-25, 5 büyük lig, ≥600 dk, 1.828 oyuncu)

Kaynak: `datasets/archive/players_data-2024_2025.csv` (FBref/Kaggle) ve `datasets/transfermarkt-datasets/`
(`players.csv.gz`, `player_valuations.csv.gz`). ≥600 dk oynayanların %98.9'u Transfermarkt ile eşleşti.

| Mevki | Yöntem | k | Silhouette | Davies-Bouldin | Bootstrap ARI |
|---|---|---|---|---|---|
| ST | K-Means | 3 | 0.182 | 1.552 | 0.78 |
| W | K-Means | 2 | 0.157 | 2.082 | 0.62 |
| CAM | K-Means | 3 | 0.207 | 1.396 | 0.80 |
| CM | K-Means | 3 | 0.229 | 1.458 | 0.91 |
| FB | K-Means | 2 | 0.211 | 1.693 | 0.92 |
| CB | K-Means | 3 | 0.175 | 1.745 | 0.79 |
| GK | K-Means | 2 | 0.244 | 1.457 | 0.84 |

Silhouette 0.15–0.24: gerçek oyuncu rolleri keskin sınırlı değil, iç içe geçmiştir; bu yüzden karma roller de gösterilir.
Kanat (W) dışındaki mevkiler kararlıdır; kanatta hiçbir k eşiği geçmez, etiketleri temkinli yorumlanmalıdır.

**Gizli yetenek listesi** (Haziran 2025 → Haziran 2026, 252 oyunculuk havuz, isabet = değer artışında ilk %20):

| Yöntem (ilk 20) | İsabet | Medyan değer katı | Değeri düşenler |
|---|---|---|---|
| Gizli yetenek listesi | 0.30 | 1.75 | 0.30 |
| Yalnız mevki puanı | 0.35 | 1.81 | 0.30 |
| En ucuz 20 oyuncu | 0.40 | 1.55 | 0.10 |
| Havuzun tamamı | 0.20 | 1.18 | 0.34 |

Liste havuz ortalamasını geçer, ancak daha basit iki yöntemi geçtiği gösterilemedi (20 oyuncuda farklar şans düzeyinde).

**Backtest** (≤23 yaş, değeri ≥ €1M; isabet = Haziran 2026'ya kadar değer artışında mevkinin ilk %20'si):
wonderkid skoru P@10 = 0.25, rastgele seçim ≈ 0.22, piyasa değeri sıralaması 0.08. Wonderkid skoru mevcut
performansı iyi bulur, ancak gelecekteki değer artışını öngördüğüne dair kanıt **yoktur** (Spearman ≈ 0.03).

Veri notları:
- Sezon içinde takım değiştirenlerin satırları birleştirilir, yüzdeler toplamlardan yeniden hesaplanır.
- `pass_under_pressure_pct` ve `long_pass_completion_pct` bu sette yok; ağırlıkları `pass_completion_pct`'ye aktarılır.
- Vekiller: 3. bölge top kazanma = hücum bölgesinde top kapma; başarılı orta = ceza sahasına isabetli orta.
- Piyasa değeri 30 Haziran 2025 itibarıyladır; sözleşme yılı Temmuz 2026 anlık görüntüsüdür.
- Osimhen 2024-25'te Süper Lig'de olduğu için bu sette yoktur.

---

## 6. Örnek Veri Üzerinde Doğrulama Sonuçları (16 lig, 1.632 oyuncu, ≥600 dk)

| Mevki | Yöntem | k | Silhouette | Davies-Bouldin | Bootstrap ARI | ARI (gerçek rol) |
|---|---|---|---|---|---|---|
| ST | K-Means | 5 | 0.271 | 1.187 | 0.80 | 0.49 |
| W | Ward + K-Means | 4 | 0.280 | 1.264 | 0.96 | 0.93 |
| CAM | K-Means | 3 | 0.433 | 0.868 | 1.00 | 1.00 |
| CM | K-Means | 4 | 0.292 | 1.319 | 0.99 | 0.93 |
| FB | Ward + K-Means | 3 | 0.414 | 0.993 | 0.99 | 0.95 |
| CB | Ward + K-Means | 3 | 0.216 | 1.591 | 0.96 | 0.93 |
| GK | Ward + K-Means | 3 | 0.268 | 1.332 | 0.97 | 0.83 |

Seviye arındırma olmadan aynı veride gerçek role karşı ARI çoğu mevkide 0.0–0.3 aralığındaydı.
ST (5 örtüşen arketip) en zayıf mevkidir.

**Historical Backtesting** (genç oyuncular, t → t+1, mevki içi ilk %20 = isabet): wonderkid skoru
P@10 ≈ 0.73 / NDCG@10 ≈ 0.70; piyasa değeri kıyası P@10 ≈ 0.81. Sentetik veride piyasa değeri gizli potansiyel
değişkenden de üretildiği için güçlü bir kıyas çizgisidir — anlamlı karşılaştırma gerçek iki sezonluk veriyle yapılmalıdır.

---

## 7. Önemli Notlar
- FBref, Ocak 2026'da gelişmiş istatistikleri (xG, ilerleyici pas vb.) kaldırdı; `--source live` bu metrikleri artık alamaz.
- **Örnek veri sentetiktir.** İsimleri gerçek olan oyuncular (Osimhen, Šeško, Castro, Barry, Felipe Augusto,
  Samu Aghehowa, Gyökeres, Guirassy vb.) dahil tüm istatistikler demo amaçlı üretilmiştir (`data_source = "sentetik"`).
- Canlı çekim katmanı (FBref/Understat via soccerdata, Transfermarkt via BS4) yazıldı ancak bu ortamda canlı
  sitelere karşı test edilmedi; site HTML/kolon yapıları değişebilir. Sütun eşlemesi `data/scraper.py` içindeki
  `FBREF_MAP` ve `TransfermarktScraper` seçicilerindedir. Transfermarkt ve FBref kullanım koşullarına ve
  rate-limit'lere uyun.
- FBref'te "3. bölge top kazanma" doğrudan yoktur; vekil olarak `Tackles_Att 3rd` kullanılır.
  "Patlayıcı derin koşu" için vekil metrik `progressive_passes_received` (PrgR)'dir.
- Tüm eşikler, ağırlıklar ve katsayılar `config.py` üzerinden değiştirilir.
