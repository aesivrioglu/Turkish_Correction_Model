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
