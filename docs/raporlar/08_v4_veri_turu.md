# Rapor 08: Hedefli veri turu (D2-v4)

Tarih: 2026-12-06. Karar: K32 (ön kayıt). Bu rapordaki her şey eğitim ve doğrulama verisinden üretildi; test setleri açılmadı.

## 1. Neden

D1 ve D2'nin doğrulama sonuçları (rapor 07) üç zayıflık gösterdi:

| Zayıflık | Kanıt (doğrulama) |
| --- | --- |
| D2 bağlaç de/da'da D1'in gerisinde | `rule_1` tam doğru %70,5 (D1 %80,1). Cümle bazında 18'e 4 (p ≈ 0,004). Bitişik bağlacı bulunma ekine çeviriyor: `kavanozuda → kavanozda` |
| D2 doğru bulunma ekini ayırıyor | Dokunulmaz cümlelerde `Çanakkale'de → Çanakkale de`, `seferde → sefer de`, `gelişmelerde → gelişmeler de` |
| Klavye hatası zayıf | `edge_dev` klavye F0.5 73,9, R %70. `gpt_dev`'de harf ve ek düzeyindeki hataların %34'ü kaçıyor |

Bir de veri kalitesi bulgusu var: Zemberek `farketmek`, `haketmek` ve `varolmak` biçimlerini kelime sayıyor. Bu yüzden bu yanlışlar hem taşıyıcı süzgecinden hem de eğitim hedeflerinden geçti. Ayrıca GECTurk'ün etmek/olmak kuralları (`rule_17`, `rule_18`) v3'te bütünüyle kullanılmıştı (322 ve 396 cümle); D2 bu kurallarda zayıf (`rule_17` %66,7).

## 2. Ne yapıldı

v3 dosyalarının hiçbiri değişmedi. D1 ve D2 Kapı B'de dondukları gibi duruyor. v4 yalnızca ek dosyalar yazıyor (`prepare_data.py --step sample_v4`).

| Dosya | Örnek | İçerik |
| --- | --- | --- |
| `v4_haric` | 117 | D2'nin v3 dosyalarında hedefinde bilinen yanlış kalan örnekler; eğitimde atlanır |
| `gecturk_dada_v4` | 4.399 | GECTurk: 2.000 `rule_1`, 2.000 `rule_6`, 400 `rule_22` (biri doğrulamayla ortak dizi yüzünden düştü) |
| `edge_train_v4_ek` | 2.800 | 800 yardımcı fiil hatası, 1.000 klavye hatası, 400 yardımcı fiil dokunulmaz, 600 de/da dokunulmaz |
| `edge_dev_v4` | 180 | Yeni doğrulama seti: 60 yardımcı fiil, 60 klavye, 30 + 30 dokunulmaz |

D2-v4 toplamı: 63.901 + 4.399 + 2.800 − 117 = **70.983** örnek. Bu yaklaşık 4.440 adım ve T4'te 3,7 saat demek.

### 2.1 Hedef temizliği

`trgec.edgecases.target_errors` bağlama bakmadan kesin söylenebilen yanlışları arar:
- dil modeli artıkları (`Correct:`);
- bitiştirilmiş etmek/olmak birleşikleri (`farketti`, `varolan`, `terkedilmiş`);
- ayrılmış ya da ünsüzü tekleşmiş ses olaylı birleşikler (`kayıt oldum`, `afedersiniz`);
- bilinen bitişik yanlışlar (`üstüste`, `hoşgeldiniz`, `sıradışı`, `yada`).

`#etiket`, `@kullanıcı` ve adresler atlanır. Ünsüzü tekleşmiş biçim gerçek bir kelimeyse (`afet`) yanlış sayılmaz.

| Dosya | Atlanan |
| --- | --- |
| `gecturk_train_v3` | 39 |
| `gpt_train_v3` | 38 |
| `edge_train_v3` | 17 |
| `edge_train_v3_organik` | 14 |
| `organic_clean_v3` | 9 |

Oran küçük (%0,18). Bilinen listelerle bulunabilen kirlilik bu kadar. Rapor 07'de dokunulmaz cümlelerde görülen `haketmediği` ve `üstüste` türü yanlışlar bu listelere eklendi. Temizlik bu yüzden büyük bir skor kazancı beklenen bir adım değil. Amacı modele yanlışı doğru diye göstermemek. Dosyalar değişmez; atlanacak kimlikler listede durur (`mix.exclude: v4_haric`).

### 2.2 de/da ek seti

D1 ve D2 aynı 24.000 GECTurk cümlesini gördü. Ama bu cümlelerin karışımdaki payı D1'de %68, D2'de %38. Ek set D2-v4'te de/da kurallarının payını yaklaşık D1 düzeyine getiriyor.

Cümleler GECTurk havuzunun v3'te seçilmeyen kısmından alındı. Dışarıda bırakılanlar:
- uç durum taşıyıcısı olarak kullanılmış cümleler;
- doğrulama için ayrılmış kimlik dilimindeki (%15) cümleler.

Hedefler v3'teki gibi TDK'ye göre normalleştirildi.

### 2.3 Yeni kategori: yardımcı fiil

TDK kuralı: etmek ve olmak ile kurulan birleşik fiillerde ses düşmesi ya da türemesi yoksa sözcükler ayrı yazılır (`fark etmek`, `var olmak`); varsa bitişik yazılır (`kaybetmek`, `hissetmek`). Üretici (`find_yardimci_fiil`) iki yönde hata kurar:

| Tür | Örnek | Sayı |
| --- | --- | --- |
| Ayrı yazılanı bitiştirme | `fark etti → farketti`, `var olan → varolan` | 472 |
| Ses olaylıyı ayırma | `kaybetti → kayıp etti`, `kaydoldu → kayıt oldu` | 192 |
| Ünsüz türemesini yapmama | `hissetti → hisetti`, `zannediyorum → zanediyorum` | 136 |

- **Yardımcı fiilin tanınması:** Zemberek'in çözümlemesiyle yapılır; sözcüğün kökü `etmek` ya da `olmak` olmalı. Böylece `etki`, `etek` ve `emri` aday olmaz. Yardımcı fiilden türemiş adlar da birleşik fiil sayılmaz: `varoluş` bitişik yazılır.
- **Ad listesi:** Kısa ve elle seçilmiş tutuldu: gerçek metinde bitişik yazıldığı görülen 21 ad. Bitiştirilmiş yanlış biçim sözlük denetiminden geçemez, çünkü Zemberek onları kelime sayıyor.
- **`devam etmek`:** Metinde çok sık olduğu için seyreltildi (%70 atlanır). Seyreltilmeden önce bu kategorinin hatalarının %16'sını tek başına alıyordu.
- **Dokunulmaz örnekler:** Doğru yazılmış iki biçimi de içerir (`teşekkür ederim`, `kaybetmiş`). Model ne ayırmayı ne bitiştirmeyi aşırı genellemesin.

### 2.4 Ek klavye hataları ve de/da dokunulmaz örnekleri

- **Klavye:** Üretici v3'tekiyle aynı (komşu tuş, harf düşmesi, ikilenme, yer değiştirme). Yalnızca sayı arttı: v3'teki 700'e 1.000 ek.
- **de/da dokunulmaz:** Aynı cümlede hem ayrı yazılmış bağlaç de/da hem de bulunma ekli bir sözcük bulunan, değişmeden kalan cümleler (`İşe alımlarda bile web site adresinize de bakıyorlar`). `ya da` sayılmaz, çünkü ayrı bir kural (GECTurk `rule_4`).

### 2.5 Sızıntı ve ayrım

- **Kimlik ayrımı:** Taşıyıcıların eğitim ve doğrulama ayrımı v3'teki kimlik özetiyle aynı; bir cümle iki tarafa düşmez.
- **Yeni doğrulama setinin denetimi:** `edge_dev_v4` önce kuruldu. Hem eski `edge_dev` ile hem de D2-v4'ün v3'ten gelen eğitim dosyalarıyla 8 kelimelik ortak dizi paylaşmıyor.
- **Ek eğitim dosyalarının denetimi:** İki dosya da (`gecturk_dada_v4`, `edge_train_v4_ek`) iki doğrulama setine karşı hata eklendikten sonra bir kez daha süzüldü.
- **Bağımsız tarama:** `--step leakage_v4` üç dosyada da test setleri ve doğrulama setleriyle çakışma bulmadı.

## 3. Bilinçli dışarıda bırakılanlar

- **Harf uzatma (`istiyoruzzzz`, `çoook`):** Doğrulama verisi çelişiyor. `oscar_dev` altınları uzatmayı 19 sözcüğün 17'sinde koruyor, GPT GEC eğitim hedefleri 88 sözcüğün 58'inde kısaltıyor. Hangi davranışın doğru olduğu söylenemediği için veri eklenmedi. Bu girdilerde görülen tekrar döngüsü emniyet kemerine bırakıldı.
- **D1'e ekleme:** D1 ile D2'nin karşılaştırması (AS2) bozulmasın diye D1 değişmedi.

## 4. Seçim kuralı (K32'de önceden yazıldı)

D2-v4 iki koşulla ana model olur:
- `gecturk_dev_2k`, `gpt_dev` ve `oscar_dev` setlerinin hiçbirinde D2'den anlamlı biçimde kötü değil;
- bu üç setin ortalama F0.5'i D2'ninkinden yüksek.

Karşılaştırmada D2'nin tahminleri aynı üretim sınırıyla (512) yeniden üretilir. Sonuç ne olursa olsun D1, D2 ve D2-v4 test setlerinde birer kez ölçülür.

## 5. Koşu planı

Tek Kaggle oturumunda sırayla:
1. D2-v4 eğitimi ve doğrulama tahminleri (`configs/d2_v4.yaml`).
2. D2 ve D1'in hazır adaptörleriyle doğrulama tahminleri. Üretim sınırı 512, yeni set `edge_dev_v4` dahil, koşu adı eki `__n512`. Bu adım için adaptörler özel bir Kaggle veri setinden (`trgec-adaptorler`) okunur (`run_pilot.py --adapter-from`).

Tahmini süre yaklaşık 5 saat.
