# Akıllı Scout Sistemi: Geliştirme Raporu

15 Aralık 2026 · Veri: FBref 2024-25 (5 büyük lig, en az 600 dakika, 1.828 oyuncu) + Transfermarkt

> **Güncelleme (aynı gün):** 3, 4 ve 5 numaralı öneriler uygulandı.
> - **Gizli yetenek listesi** panelde. Geçmiş testte isabeti %30 (havuz ortalaması %20), ama "en ucuz 20 oyuncu" gibi
>   basit yöntemleri geçtiği gösterilemedi. Değer artışı modeli (2) hâlâ asıl adım.
> - **W ve CAM'i birlikte kümelemek** belirgin kazanç sağlamadı. Bunun yerine k seçimi kararlılığa bağlandı: CAM 0,51 → 0,80;
>   W 0,62 ile zayıf kaldı.
> - **Karma roller** eklendi.
>
> Aşağıdaki ölçümler güncelleme öncesine aittir.

## Özet

Sistem bugün **iyi oynayanı buluyor, ama henüz keşif yapmıyor**. Wonderkid olarak işaretlenen 30 oyuncunun
medyan piyasa değeri €45M ve %73'ü zaten €20M'nin üzerinde. Bir kulüp bu oyuncuları sistem olmadan da bilir.

En yüksek getirili adım bir **değer artışı modeli** eklemektir. Elimizdeki tek sezonla yapılan denemede 23 yaş
ve altında isabet %20'den %44'e çıktı. Bunu güvenilir hâle getirmek için en az iki sezon daha gerekir.

## Mevcut durum: ölçümler

| Soru | Bulgu | Sonuç |
|---|---|---|
| Kümeler kaliteyi değil rolü mü ölçüyor? | Rolün mevki puanını açıklama payı ST'de 0,48'den 0,09'a, CAM'de 0,60'tan 0,25'e indi (seviye arındırma öncesi → sonrası) | Yöntem işe yarıyor. W'de 0,37 ile kısmen sürüyor |
| Roller kararlı mı? | Bootstrap ARI: CB, CM, FB, GK 0,87–0,92; ST 0,78; W 0,63; CAM 0,51 | W ve CAM zayıf |
| Benzerlik sonucu ayarlara duyarlı mı? | Güçlü yön ağırlığı veya eşiği değişince ilk 15 adayın %94–98'i aynı kalıyor | Sağlam, ayar yapmaya gerek yok |
| Lig katsayısı sonucu etkiliyor mu? | Katsayı kaldırılınca mevki başına ilk 20'nin %13'ü değişiyor; Ligue 1 oyuncusu 28'den 41'e çıkıyor | Etkili, ama katsayıları elle belirledik |
| Az oynayanlar listeyi şişiriyor mu? | 900 dakikanın altındakiler tüm havuzun %14'ü, ilk 10'ların %11'i, wonderkid'lerin %20'si | Genel listede sorun yok, wonderkid'de hafif |
| Wonderkid skoru geleceği öngörüyor mu? | İlk 10 isabeti 0,25; rastgele 0,22 | Hayır |

### Değer artışı modeli denemesi

Hedef: Haziran 2025 → Haziran 2026 piyasa değeri artışı. İsabet: modelin ilk 50 önerisinden kaçı gerçekten en
çok değerlenen %20'de. Rastgele seçim %20 verir. Ridge regresyon, 5 katlı çapraz doğrulama.

| Modelin bildiği | 23 yaş ve altı (378 oyuncu) | Tüm yaşlar (1.449 oyuncu) |
|---|---|---|
| Yalnız yaş | %21 | %51 |
| + piyasa değeri, dakika, lig | %38 | %63 |
| + mevki puanımız | **%44** | **%72** |
| + tüm metrikler | %45 | %67 |

Mevki puanımız yaş ve piyasa değerinin üzerine bilgi katıyor. Yine de sonuç kesin değil:
- Açıklanan varyans düşük (R² 0,10 ve 0,23).
- Eğitim ve test aynı sezondan. Gerçek sınav, modeli geçmiş sezonla eğitip sonraki sezonda denemektir.
- 2026'da değeri kayıtlı olmayan oyuncular dışarıda kaldı.
- Tüm yaşlardaki yüksek isabetin büyük kısmı yaştan geliyor: gençler değerlenir, yaşlılar değer kaybeder.

## Öneriler

### 1. Öncelik: keşif gücü

1. **Geçmiş sezonları ekleyin (2022-23 ve 2023-24).** Aşağıdaki iki adımın da ön koşulu. Osimhen'in Napoli
   sezonlarını da getirir. *Emek: 1 gün, dosyalar aynı formattaysa.*
2. **Değer artışı modelini kurun.** Eski sezonlarla eğitin, 2024-25 ile sınayın.
   *Başarı ölçütü: 23 yaş ve altında isabetin ileriye dönük testte de %35'i geçmesi. Emek: 2–3 gün.*
3. **"Gizli yetenek" listesi ekleyin.** Wonderkid listesini piyasa değerine göre filtreleyin veya performansı
   değerine göre yüksek olanları öne çıkarın. Yeni veri gerektirmez. *Emek: yarım gün.*

### 2. Öncelik: model kalitesi

4. **W ve CAM'i birlikte kümeleyin.** Bu iki mevkinin oyuncuları sahada sık yer değiştirir; CAM havuzu da yalnızca
   110 kişi. *Başarı ölçütü: ARI'nin 0,75'i geçmesi.*
5. **Karma rol gösterin.** Silhouette 0,15–0,24, yani roller iç içe. Gaussian Mixture ile "%60 Regista,
   %40 Box-to-Box" gibi bir çıktı tek etiketten daha dürüst olur.
6. **Lig katsayılarını veriden öğrenin.** Birden çok sezon gelince, lig değiştiren oyuncuların performans
   değişiminden hesaplanabilir.
7. **Az oynayanları ortalamaya çekin.** Sabit 600 dakika sınırı yerine, dakika azaldıkça metriği mevki
   ortalamasına yaklaştıran bir düzeltme kullanın.

### 3. Öncelik: ürün

8. **Oyuncu profil sayfası:** radar, rol, benzerler, piyasa değeri geçmişi. Değer geçmişi elimizde hazır.
9. **Bütçe ve sözleşme filtreleri, kısa liste ve PDF rapor.** Sistemi bir gösterimden iş aracına çevirir.
10. **Ligleri genişletme.** Süper Lig için aynı metrikleri veren bir kaynak gerekir. FBref gelişmiş verileri
    Ocak 2026'da kaldırdığı için bu büyük olasılıkla ücretli bir sağlayıcı demektir. En sona bırakın.

## Yapılmamasını önerdiklerimiz

- **Benzerlik ağırlıklarını ince ayarlamak:** sonuçları neredeyse değiştirmiyor.
- **Daha karmaşık modeller:** aynı denemede Random Forest, basit Ridge'in gerisinde kaldı (%35'e karşı %44).
  Sorun modelde değil, veri miktarında.
- **Canlı veri çekme koduna yatırım:** kaynak artık gelişmiş metrikleri vermiyor.

## Önerilen sıra

| Hafta | İş | Elde edilen |
|---|---|---|
| 1 | Gizli yetenek listesi (3), geçmiş sezonlar (1) | Keşfe dönük ilk sonuçlar |
| 2 | Değer artışı modeli ve ileriye dönük test (2) | Projenin ana bulgusu |
| 3 | W + CAM ve karma roller (4, 5) | Daha güvenilir kümeleme |
| 4 | Profil sayfası ve filtreler (8, 9) | Sunuma hazır panel |

Emek süreleri tahminidir.

## Riskler

- **Veri izni:** FBref verileri Opta kaynaklı. Uygulamayı herkese açmadan veya veriyi paylaşmadan önce Kaggle
  sayfasındaki lisansı kontrol edin.
- **Piyasa değeri gerçek transfer ücreti değildir.** Transfermarkt tahminidir; model de bu tahmini öğrenir.
- **Eksik metrikler:** baskı altında pas ve uzun pas isabeti sette yok. CM ve CB puanları bu yüzden doküman
  taslağındaki tanımdan biraz farklı.
