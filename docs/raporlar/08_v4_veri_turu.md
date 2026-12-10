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

> **Güncel durum:** Bu bölümdeki sayılar ilk sürüme ait. Aynı gün, koşudan önce yedi kategori eklendi ve temizlik genişledi (K32 ek notu). Güncel sayılar bölüm 7.4'te: `v4_haric` 239, `edge_train_v4_ek` 5.802, `edge_dev_v4` 724, D2-v4 73.863.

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

Tahmini süre yaklaşık 5 saat (ek kategorilerle yaklaşık 5,3 saat).

## 6. Sonuçlar (2026-12-07)

Bütün sayılar doğrulama setlerinden. Test setleri açılmadı.

### 6.1 Koşu

Kaggle çekirdeğinin 11. sürümü, tek oturum, T4.

| | D2-v4 |
| --- | --- |
| Örnek (atılan, 512 tokenı aşan) | 73.863 (6) |
| Adım | 4.617 |
| Eğitim süresi | 254 dk (3,2 sn/adım) |
| loss ilk → son | 0,743 → 0,029 |
| En yüksek GPU belleği | 8,7 GB |

Ardından D2 ve D1, hazır adaptörleriyle 512 üretim sınırında yeniden tahmin üretti; her biri yaklaşık 22 dakika sürdü. Üç modelde de bozuk ya da boş çıktı yok.

- **Sınıra takılan çıktılar:** 512 sınırına yalnızca `oscar_dev`'deki tekrar döngüleri takıldı: D1'de 2, D2'de 1, D2-v4'te 1.
- **Kesilen cümle:** 256 sınırında kesilen iki cümlelik taşıyıcı (`edge_dev-00030`) artık tam üretiliyor.
- **Sınırın skora etkisi:** 512 sınırı skorları neredeyse hiç değiştirmedi. Değişen yalnızca şu üç skor: D2 `edge_dev` 89,0 → 89,2; D1 `oscar_dev` 65,9 → 65,8 ve `edge_dev` 86,6 → 86,8.

### 6.2 Skorlar

ERRANT-TR `cs`, F0.5, parantez içinde %95 güven aralığı. Üç model de 512 üretim sınırıyla ölçüldü.

| Set | D1 | D2 | D2-v4 |
| --- | --- | --- | --- |
| `gecturk_dev_2k` | 91,6 (90,1–92,9) | 91,3 (89,8–92,6) | 91,6 (90,2–92,9) |
| `gecturk_dev_2k_tdk` | 93,0 | 92,8 | 93,1 |
| `gpt_dev` | 83,8 (81,8–85,6) | **88,5** (87,0–90,1) | 87,8 (86,2–89,5) |
| `oscar_dev` | 65,8 (63,3–68,3) | 66,2 (63,5–68,8) | 66,2 (63,6–68,7) |
| `edge_dev` | 86,8 (83,5–89,7) | 89,2 (86,3–91,8) | 88,4 (85,5–91,1) |
| `edge_dev_v4` | 83,0 (80,2–85,6) | 85,1 (82,2–87,7) | **93,2** (91,2–94,8) |

Hatasız cümlede değişiklik oranı (düşük iyi):

| Set | D1 | D2 | D2-v4 |
| --- | --- | --- | --- |
| `gecturk_dev_2k` (1.000) | %4,4 | %4,1 | %4,3 |
| `gpt_dev_clean` (250) | %10,4 | %5,2 | %6,4 |
| `oscar_dev_clean` (250) | %62,4 | %59,2 | %60,8 |
| `edge_dev` dokunulmaz (180) | %7,2 | %5,0 | %6,7 |
| `edge_dev_v4` dokunulmaz (184) | %4,3 | %3,3 | %3,3 |

### 6.3 Eşleştirilmiş bootstrap

2.000 tekrar, aynı cümleler birlikte yeniden örneklendi. Fark F0.5 puanı olarak verildi.

| Set | D2-v4 − D2 | D2-v4 − D1 |
| --- | --- | --- |
| `gecturk_dev_2k` | +0,3 (−0,6 / +1,1) | −0,1 (−1,1 / +1,0) |
| `gpt_dev` | −0,7 (−1,5 / +0,2) | **+4,0** (+2,6 / +5,6) |
| `oscar_dev` | +0,0 (−0,8 / +0,9) | +0,4 (−1,1 / +1,9) |
| `edge_dev` | −0,8 (−2,8 / +1,2) | +1,6 (−0,4 / +3,7) |
| `edge_dev_v4` | **+8,1** (+5,9 / +10,4) | **+10,2** (+7,8 / +12,9) |

### 6.4 Seçim kuralının sonucu

Kural bölüm 4'te. Ortalama F0.5, `gecturk_dev_2k`, `gpt_dev` ve `oscar_dev` setlerinin ortalamasıdır.

- **Koşul 1, hiçbir sette D2'den anlamlı biçimde kötü olmamak: sağlandı.** Üç farkın güven aralığı da sıfırı içeriyor.
- **Koşul 2, ortalama F0.5'in D2'ninkinden yüksek olması: sağlanmadı.** D2-v4 81,87, D2 82,00; fark −0,13.

**K32'ye göre D2 ana model olarak kalıyor.** K32'ye göre sonuç ne olursa olsun D1, D2 ve D2-v4 test setlerinde birer kez ölçülecek.

### 6.5 Farkın içinde ne var?

Bu bölüm yalnızca yorumdur; seçim kuralını değiştirmez.

**`gpt_dev`.** D2-v4, D2'ye göre 2 TP az, 16 FP ve 2 FN fazla üretiyor. 79 cümlede iki modelin çıktısı farklı. Kayıplar okunduğunda iki tür görülüyor:
- **Altın hatası.** D2-v4'ün yeni öğrendiği doğru düzeltmeler altında yok:
  - `Letoyu bende beğenmedim → ben de`, `Bende boşalacağımı söyleyip → Ben de`. Altın bağlaç anlamındaki `bende` biçimini koruyor. Bu, D2'nin organik eğitim hedeflerinde bulunan kirliliğin aynısı (bölüm 7.5).
  - `Gazalinin → Gazali'nin`.
  - `dökuman → doküman`. Altın `döküman` diyor, TDK ise `doküman` yazıyor.
- **Gerçek hata.**
  - Türkçe karakter geri yüklemede küçük kaymalar: `paylaşip`, `Bebeginizle`, `capta`, `Soguktan`, `kırtıtları`.
  - Anlamı değiştiren iki seçim: `övmüyorum → övüyorum`, `Alışık olduğunuz → Alışıldığınız`.
  - Bir gereksiz birleştirme: `bu olay da → bu olayda`.

**Hatasız cümleler.** D2-v4'ün yüksek görünen bozma oranı büyük ölçüde altın ve taşıyıcı hatasından geliyor:
- **`gpt_dev_clean`:** Yalnızca D2-v4'ün değiştirdiği 5 cümle var.
  - 3'ü aslında doğru düzeltme: `Putin'de aynı fikirdeyse → Putin de`, `Bunun içinde … vermektedir → Bunun için de`, `Trabzondan Rizeden → Trabzon'dan Rize'den`.
  - 1'i hata: `Aracın → Araçın`.
  - 1'i yalnızca boşluk: `VELİLERİM ; → VELİLERİM;`.
- **`edge_dev` dokunulmaz:** Yalnızca D2-v4'ün değiştirdiği 4 cümlenin dördü de taşıyıcıdaki gerçek bir hatayı düzeltiyor: `PKK'nin da → de`, `KURUMU'nda → KURUMUNDA`, `Tabi → Tabii`, `5'ş den → 5'ten`.

**Duyarlılık.** Eğitim hedeflerini temizleyen denetim (`target_errors`) üç setin altınlarında 43 cümleyi işaretliyor: GECTurk 7, `gpt_dev` 6, `oscar_dev` 30. Bu cümleler çıkarılınca ortalama D2'de 82,70, D2-v4'te 82,74 oluyor (+0,03). Farkın yönü altın hatalarına bağlı. Yani iki model bu üç sette ayırt edilemiyor.

**GECTurk kuralları (kural başına tam doğru, %).** K32'nin ilk hedefi olan de/da zayıflığı giderildi. Toplam tam doğru sayısı: D1 1.820, D2 1.800, D2-v4 1.821.

| Kural | n | D1 | D2 | D2-v4 | Yalnız D2 / yalnız D2-v4 doğru |
| --- | --- | --- | --- | --- | --- |
| `rule_1` (bağlaç de/da) | 146 | 80,1 | 70,5 | **80,1** | 3 / 17 (p ≈ 0,003) |
| `rule_6` (bulunma eki ayrı) | 417 | 86,3 | 82,5 | 85,1 | 9 / 20 (p ≈ 0,06) |
| `rule_22` (birçok, hiçbir) | 51 | 94,1 | 80,4 | 88,2 | 1 / 5 |
| `rule_17` (etmek) | 27 | 81,5 | 66,7 | 77,8 | 1 / 4 |
| `rule_18` (olmak) | 25 | 88,0 | 88,0 | 96,0 | 0 / 2 |
| hatasız | 1.000 | 95,6 | 95,9 | 95,7 | 6 / 4 |

**`edge_dev_v4`.** Bu set eğitim verisiyle aynı üreticiden çıktığı için iyimser bir ölçüdür. Bu yüzden seçimde kullanılmadı.

| Kategori | F0.5 D1 | F0.5 D2 | F0.5 D2-v4 | Tam doğru D2 → D2-v4 (60 cümle) |
| --- | --- | --- | --- | --- |
| `tabii` | 67,6 | 75,0 | **99,7** | 23 → 59 |
| zamir + de/da | 87,2 | 86,7 | **95,8** | 34 → 56 |
| konuşma dili kalıpları | 80,0 | 86,0 | **94,7** | 36 → 52 |
| çok ekli kesme | 90,6 | 80,6 | **91,1** | 32 → 42 |
| sosyal medya kısaltması | 85,7 | 85,7 | **93,8** | 45 → 55 |
| klavye | 73,9 | 75,7 | 81,5 | 40 → 44 |
| bitiştirilen kalıp | 84,6 | 91,9 | 94,6 | 49 → 55 |
| yardımcı fiil | 88,8 | 93,2 | 96,7 | 48 → 56 |
| gelecek zaman (konuşma dili) | 87,2 | 92,5 | 96,7 | 56 → 57 |

Dokunulmaz cümlelerde bozma artmadı: iki modelde de 6/184. Bağlama bağlı eş biçim karşıtlarına (`bu oda`, `bende var`, `vergiye tabi`) iki model de dokunmadı. Ancak bu karşıtlar doğrulamada az: `tabi_es` 5, `zamir_dada_es` 6 cümle.

**`edge_dev` (v3 kategorileri).** Toplam fark anlamlı değil (−0,8). Her kategoride 30 cümle var.
- İyileşenler: klavye 73,9 → 78,8, eksik kesme 79,4 → 82,1.
- Gerileyenler: cümle sınırı 76,1 → 69,2 (tam doğru 17 → 16), özel ad eki 93,3 → 85,4 (26 → 24).
- Noktalama satırındaki F0.5 0 anlamsız. ERRANT-TR bu kategoride düzenleme saymıyor ve tek bir fazladan düzenleme F0.5'i 0'a indiriyor. Tam doğru sayısı iki modelde de 29/30.

**Elle deneme (yerel, CPU, 12 cümle).** Kullanıcının D2'de başarısız bulduğu cümleleri D2-v4 düzeltiyor:
- `Moğolistandadır → Moğolistan'dadır`;
- `Oda beni seviyorki … → O da beni seviyor ki …`;
- `oda bizimle geldi → o da bizimle geldi`.

Doğru kullanımlara dokunmuyor: `oda çok soğuktu`, `Bu kitap bende kalsın`, `Vergiye tabi olan`. Bu bir örnek denemedir, skor değildir.

## 7. Ek kategoriler (K32 ek notu, 2026-12-06)

D2-v4 koşmadan önce kullanıcı D2'yi yerelde elle denedi (`scripts/correct.py`). Kaçırılanlar:
- `Oda beni seviyor`, `oda bizimle geldi` (doğrusu `o da`);
- `Moğolistandadır` (doğrusu `Moğolistan'dadır`).

Kullanıcı ayrıca Türkçede sık yapılan hataların araştırılmasını, veride olmayanların eklenmesini istedi. Özellikle bağlama bağlı olanlar. Bu bölüm o analizi ve eklenenleri anlatır. Test setleri açılmadı.

### 7.1 Gerçek metinde hata türleri ve eğitimdeki karşılıkları

`scripts/error_profile.py` her kaynak-hedef çiftinin sözcük farklarını kurallarla türlere ayırır.
- **Gerçek metin:** OSCAR GEC eğitim havuzunun 14.000 hatalı cümlesi. Eğitimde yok; test setleriyle çakışması taranmış (rapor 04). Altınları kirli, ama kaynak cümleler gerçek web metni.
- **Eğitim:** D2-v4'ün yedi dosyası.

Pay: o kaynaktaki bütün düzenlemelerin yüzdesi.

| Tür | OSCAR havuzu % | `oscar_dev` % | `gpt_dev` % | Eğitimde düzenleme |
| --- | --- | --- | --- | --- |
| Türkçe karakter (`cok → çok`) | 81,0 | 80,7 | 69,2 | 48.892 |
| Harf hatası | 5,0 | 4,6 | 9,9 | 11.463 |
| Büyük harf | 4,3 | 4,6 | 5,5 | 5.996 |
| Bağlaç de/da bitişik | 3,7 | 3,4 | 1,5 | 5.042 |
| Soru eki bitişik | 1,7 | 2,3 | 0,3 | 1.398 |
| Konuşma dili (`geliyo`, `bi`) | 1,4 | 1,5 | 0,5 | 1.277 |
| Eksik kesme | 0,6 | 0,5 | 0,9 | 1.613 |

**Sonuç:** Gerçek metindeki hataların büyük kısmını oluşturan türler eğitimde zaten bol. Boşluklar sık türlerde değil, bu türlerin içindeki belirli kalıplarda.

En sık düzenlemeler tek tek okununca şu kalıplar öne çıktı:
- sosyal medya kısaltmaları (`slm → Selam` 23 kez, `cvp`, `msj`, `tlf`, `mrb`, `tşk`);
- gelecek zamanın konuşma dili yazımı (`olucak`, `yapıcam`, `gelicem`, `olcak`);
- konuşma dili sözcükleri (`deil`, `diyip`, `heralde`, `felan`, `meraba`).

Bunların her birinin eğitimde 0 ile 3 arasında örneği var.

### 7.2 Aday kategoriler

| Aday | OSCAR havuzunda hatalı biçimli cümle | Eğitimde düzeltme (önce → sonra) | Karar |
| --- | --- | --- | --- |
| Zamir + de/da (`oda`, `bende`) | 511* | 306 → 606 | Eklendi; bağlama bağlı, karşıtlı |
| Çok ekli kesme (`Moğolistandadır`) | 523* | 95 → 243** | Eklendi |
| Sosyal medya kısaltması (`slm`, `tşk`) | 140 | **8** → 511 | Eklendi |
| Gelecek zaman, konuşma dili (`yapıcam`) | 290 | 120 → 384** | Eklendi |
| Konuşma dili sözcükleri (`deil`, `diyip`) | 308 | 426 → 667 (önce çoğu `burda`, `orda`) | Eklendi, küçük kota |
| Bitiştirilen kalıplar (`şuan`, `nekadar`) | 135 | 44 → 539 | Eklendi |
| `tabii` / `tabi` | 89* | 82 → 339 (önce yalnızca `tabii ki`) | Eklendi; bağlama bağlı, karşıtlı |
| Ünsüz benzeşmesi (`sokakdan`) | 271 | 613 → 619 | Eklenmedi: zaten kapsanıyor |

\* Düzenli ifadeyle sayıldı; doğru kullanımlar da sayılmış olabilir (`bende kalsın`, `oda`, `vergiye tabi`).

\*\* Düzenli ifade yalnızca bazı ek biçimlerini sayıyor (`-daki`, `-dadır`; `-ıcam`, `-acam`). Üretilen örneklerin hepsi sayılmadı; kategori başına üretilen sayı bölüm 7.4'te.

"Önce" sütunu ek kategorilerden önceki D2-v4 (bölüm 2), "sonra" sütunu ek kategorilerle D2-v4. Bölüm 7.1'deki tür tablosu da "önce" verisiyle ölçüldü.

**Bilinçli dışarıda:**
- `Dünya`/`dünya`: TDK'ye göre gezegen anlamında büyük, genel anlamda küçük. Bağlama bağlı ve doğrulama setlerinde çok seyrek; eğitim hedefleri zaten çoğunlukla küçük yazıyor (GECTurk'te 377'ye 27).
- Düzeltme işareti (`hâlâ`): K31'deki gerekçe aynı; organik altınlar kullanmıyor.
- `Kül Tigin`/`Kültigin`: iki yazım da kullanılıyor, TDK'nin kesin bir hükmü bulunamadı.

### 7.3 Bağlama bağlı hatalar nasıl üretiliyor?

`oda`, `bende`, `bizde` ve `tabi` gerçek kelimeler. Hatalı biçim tek başına bakıldığında doğru olabilir. Bu yüzden iki önlem var.

**Hata yalnızca bağlam kesinse üretilir (Zemberek çözümlemesiyle, `trgec.quality.zemberek_verb_info`):**
- **ben, sen, biz, siz:** zamirden sonraki ilk yüklemin kişi eki zamirle uymalı. Örnek: `ben de geliyorum` bozulur, `ben de geldi` bozulmaz.
- **o, onlar:** yüklemin kökü canlı bir özne istemeli (gel-, sev-, söyle-…). `o da geldi → oda geldi` üretilir. `o da güzeldi` üretilmez, çünkü "oda güzeldi" başka anlamda doğru bir cümle.
- **Kök `kal-` ise hiç üretilmez:** "bizde kalıyoruz" iki okumada da doğru.
- **bu, şu:** bitişik biçim (`buda`, `şuda`) kelime değil, koşulsuz üretilir.

**Eş biçim dokunulmazları:** Bitişik biçimin doğru kullanıldığı cümleler değişmeden eğitime girer (`kitap bende kalsın`, `bu oda çok güzeldi`, `sınava tabi tutuldu`). Model "oda"yı her yerde ayırmayı değil, bağlama bakmayı öğrenmeli. Seçim kuralları ve okumada bulunan sorunlar bölüm 7.5'te.

**Zemberek bu yanlışların çoğunu kelime sayıyor:** `şuan`, `nekadar`, `hergün`, `burda`, `diyip`, `heralde`, `slm`, `tabi`. Yeni üreticiler bu yüzden sözlük denetimine değil, elle derlenen listelere dayanır. `deyip`/`deyince` biçimi Yazım Kılavuzu'nun ünlü daralması istisnasına göre seçildi.

### 7.4 Üretilen setler

`prepare_data.py --step sample_v4` aynı tohumla yeniden çalıştırıldı. `gecturk_dada_v4` değişmedi (4.399). Değişen dosyalar `edge_train_v4_ek`, `edge_dev_v4` ve `v4_haric`.

**Kotalar taşıyıcı sayısına göre ayarlandı.** Bağlama bağlı üç kategoride kesin bağlamlı taşıyıcı az:
- `zamir_dada`: 353;
- `kesme_cok_ek`: 311;
- `tabii`: 330.

İlk denemede kotalar 600'dü. Doldurulamayan kota, v3'teki düzenek gereği klavye kategorisine aktı (1.758) ve bu kategorilere dokunulmaz örnek kalmadı. Kotalar düşürüldü; klavye yeniden 1.000.

**Organik taşıyıcı havuzu** 15.000'den 45.000'e çıkarıldı; GPT GEC'in kullanılmayan bütün hedefleri (32.719) taşıyıcı oldu.

| Kategori | Hatalı | Dokunulmaz | `edge_dev_v4` hatalı / dokunulmaz |
| --- | --- | --- | --- |
| `yardimci_fiil` | 800 | 400 | 60 / 30 |
| `klavye` | 1.000 | – | 60 / – |
| `zamir_dada` | 300 | 40 + 28 eş biçim | 60 / 30 + 6 eş biçim |
| `kesme_cok_ek` | 280 | 30 | 60 / 30 |
| `sosyal_kisaltma` | 500 | – | 60 / – |
| `konusma_gelecek` | 500 | – | 60 / – |
| `konusma_kalip` | 400 | – | 60 / – |
| `bitisik_kalip` | 500 | 100 | 60 / 30 |
| `tabii` | 260 | 50 + 14 eş biçim | 60 / 23 + 5 eş biçim |
| de/da dokunulmaz (bölüm 2.4) | – | 600 | – / 30 |
| **Toplam** | **4.540** | **1.262** | **724 cümle** |

`edge_train_v4_ek` 5.802 örnek: 2.747 organik, 3.063 haber. Sızıntı taraması (`--step leakage_v4`) üç dosyada da çakışma bulmadı.

**D2-v4: 73.863 örnek** (63.901 + 4.399 + 5.802 − 239).
- Yaklaşık 4.616 adım; T4'te yaklaşık 3,9 saat.
- D1 (35.143) ve D2 (63.901) değişmedi; `load_training_records` ile yeniden sayıldı.

### 7.5 Okuma: ne düzeltildi?

Üretilen örnekler kategori başına okundu. Okumada bulunan üç sorun düzeltildi.

**1. Eş biçim dokunulmazlarının bir kısmı yanlıştı.** İlk sürümde örnek olarak seçilen cümleler: `bende yapmak istiyorum`, `bende ... taklit edip duruyorum`, `onlarda doymuyor`, `hata tabi.`, `Yine de tabi`. Bunlar değişmeden eğitime girseydi model yanlışı korumayı öğrenecekti. Üç nedeni vardı:
- **Çekimsiz fiiller yüklem sayılıyordu.** Zemberek yardımcısı `yapmak` ve `edip` gibi biçimleri yüklem kabul ediyordu. Artık yalnızca çekimli biçimler sayılıyor.
- **Uyan yüklem gözden kaçıyordu.** Seçim, zamirden sonraki ilk fiile bakıyordu. Bu yüzden cümlenin başka bir yerindeki uyan yüklem atlanıyordu (`bende ... başlamıştım`). Ayrıca büyük harfli bir soyadı (`KOCA`) fiil sanılıyordu.
- **`tabi` kuralı gevşekti.** Önündeki sözcüğün yönelme ekine bakıyordu, ama `hata` ve `de` de a/e ile bitiyor.

Şimdiki kurallar şunlar:
- `bende`, `bizde` gibi biçimler yalnızca `var/yok` ya da `kal-` ile seçilir, cümlede zamirle uyan bir yüklem de olmamalıdır.
- `oda` yalnızca ad bağlamı kesinse seçilir (`bu oda`, `oda arkadaşı`).
- `tabi` yalnızca `tabi ol-/tut-/değil` kalıbıyla seçilir.

Seçilen 61 cümlenin hepsi tek tek okundu ve hepsi doğru kullanım. Bedeli, sayının az olması (42 + 19).

**2. Kotalar taşıyıcıya göre ayarlandı** (bölüm 7.4).

**3. Hedef temizliği büyüdü.** Yeni denetimler (`tabi ki`, cümle başında `Tabi`, kişi eki uyan `bende/sende/bizde/sizde`) 122 hedef daha buldu. Toplam 239 oldu.
- 96'sı `bende geliyorum` türü; 94'ü organik dosyalardan (GPT GEC hedefleri ve organik taşıyıcılar).
- Okunan örneklerin hepsi gerçek yanlış: `Bende o sırada dükkanlara bakıyorum`, `sizde biliyorsunuz ki`.
- D2 bu yanlışları "doğru" diye gördü. Kullanıcının denemesinde `Oda beni seviyor` cümlesine dokunmamasının bir nedeni bu olabilir. D2-v4'te bu hedefler yok.
