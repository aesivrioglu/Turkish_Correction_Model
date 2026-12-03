# Rapor 04: Eğitim verisinin kalitesi

Tarih: 2026-12-01. Amaç: ana eğitimden önce eğitim hedeflerinin ne kadar temiz olduğunu ölçmek ve veri önerisi hazırlamak. Test setlerine bakılmadı (K16); `scripts/audit_data.py` onları kabul etmez.

## 1. Yöntem ve sınırı

İki yol birlikte kullanıldı:

- **Kurallı denetim** (`trgec.quality`, `scripts/audit_data.py`): Zemberek'in tanımadığı küçük harfli kelime, noktalamadan sonra eksik boşluk, yaygın yanlışlar (`herkez`, `yada`), küçük harfle başlama, bozuk kodlama, kişisel bilgi ve uygunsuz içerik. Yalnızca bağlama bakmadan söylenebilen durumlar aranır; `sure` (süre) gibi sözlükte olan yanlışlar kaçar.
- **Okuma:** rastgele seçilen örnekleri asistan (Claude) tek tek okudu. Bu etiketler kullanıcı tarafından doğrulanmadı; oranlar kabadır.

Kuralların güvenilirliği: okunan 50 hatasız OSCAR örneğinde asistanın hatalı dediği 35 cümlenin 27'sini yakaladı, temiz dediği 15 cümlenin 1'ini yanlış işaretledi. Yani kurallı oran, gerçek hata oranının altında kalıyor.

## 2. Bugünkü veriler

Hedef cümlesinde en az bir işaret olanların oranı:

| Set | Grup | Cümle | İşaretli hedef | Başlıca neden |
| --- | --- | --- | --- | --- |
| `gecturk_train_12k` | hatalı / hatasız | 6.000 / 6.000 | %3,8 / %2,9 | bilinmeyen kelime |
| `gecturk_dev_2k` | hatalı / hatasız | 1.000 / 1.000 | %3,8 / %2,3 | bilinmeyen kelime |
| `oscar_train_12k` | hatalı | 8.993 | **%45,5** | bilinmeyen kelime %36,9, noktalama boşluğu %12,8 |
| `oscar_train_12k` | hatasız | 3.007 | **%46,7** | bilinmeyen kelime %38,2, noktalama boşluğu %13,0 |
| `oscar_dev` | hatalı | 500 | **%49,8** | bilinmeyen kelime %40,0 |
| `oscar_dev_clean` | hatasız | 250 | **%42,4** | bilinmeyen kelime %31,6 |

Okuma sonuçları (OSCAR, tohum 7):

- **"Hatasız" örnekler:** okunan 50 cümlenin 35'inde en az bir yazım ya da noktalama hatası var (`mıgde`, `isletim`, `birşey`, `geldi.Bir`). K27 ile eklenen 3.000 hatasız örnek modele bu hataları "doğru" diye öğretiyor.
- **Hatalı örnekler:** okunan 30 satırın (ilk 200 karakter) yaklaşık 20'sinde hedefte düzeltilmemiş hata kaldı.
- **Hedefin bozduğu kelimeler:** `.com → .çöm`, `başlasana → başlaşana`, `9,500 gr → 9,500 gör`, `pure → püre`. Bağlama bakmadan yapılmış kelime değiştirmesine benziyor; bu hedefler modele yanlış düzeltme öğretir.
- Ayrıca reklam ve müstehcen metin, makine çevirisi, bozuk kodlama (`geliþim`) ve birkaç telefon numarası var.

**Sonuç: GECTurk temiz, OSCAR alt kümesi "gümüş"ten de zayıf.**

## 3. Doğrulama setine etkisi

`oscar_dev_clean` üzerinde ölçtüğümüz "gereksiz düzeltme" oranı, modelin hatasından çok setin hatasını ölçüyor. Mecellem (6.000 örnek, "yalnızca düzelt") 250 cümlenin 56'sını (%22,4) değiştirdi. Asistan 56 değişikliği okudu:

| Değerlendirme | Sayı | Örnek |
| --- | --- | --- |
| Gerçek düzeltme | yaklaşık 44 | `Insan → İnsan`, `asırı → aşırı`, `topraqa → toprağa`, `hemde → hem de` |
| Yanlış düzeltme | yaklaşık 6 | `su- → suç-`, `değişiyle → değişimiyle`, `Derse` içinde Kiril harfi |
| Bağlama bağlı | yaklaşık 6 | `kusumu → kuşumu`, `bunlarda → bunlar da` |

Buna göre gerçek gereksiz düzeltme oranı bu okumayla yaklaşık %2–5 (6–12 / 250). Rapor 03'teki %22–41 sayıları doğru ölçüldü ama "aşırı düzeltme" diye yorumlanamaz.

`oscar_dev` için de aynı sınırlılık geçerli: altın cümlelerin yarısı işaretli. Model kalan bir hatayı düzeltirse puan kaybediyor. `oscar_dev` skoru OSCAR'ın düzeltme alışkanlığına benzerliği de ölçer.

## 4. Aday: GPT GEC

| Özellik | Bulgu | Nasıl bakıldı |
| --- | --- | --- |
| Kimlik | `asimokby/Turkish-GPT-GEC` | HF API |
| Lisans | MIT (veri kartı) | HF API |
| Boyut | train 79.164, validation 19.791 satır; 13,8 + 3,4 MB | HF API, önizleme servisi |
| Sütunlar | `sentence`, `correction` | önizleme |
| Hedefte işaret | **%14,7** (OSCAR %42–50, GECTurk %2–4) | 600 satırlık örnek |
| Yeniden yazma şüphesi | %6,3 (`kuralım → gönderelim`) | `trgec.quality.rewrites` |
| Süzgeçten geçen | **%79,0** (474 / 600); bütün sete oranlanırsa yaklaşık 62 bin satır | iki süzgeç birlikte |
| Uzunluk | ortalama 10, en uzun 15 kelime | 600 satırlık örnek |
| Kaynak = hedef | 25 / 600 | 600 satırlık örnek |

- Örnek, train ayrımının altı rastgele yerinden alınan 100'er satır; bütün set ölçülmedi. Dosya indirilmedi.
- Süzgeçten geçen 40 satır okundu; yaklaşık 5'inde sorun kaldı (`Onunda → Onunla`, `tasıkardısı → tıkanıklığı`, düzeltilmemiş `Okuyani`). Yeniden yazma kuralı hepsini yakalamıyor.
- Ersoy ve Yıldız'ın tablosunda GPT GEC ile eğitilen mT5 OSCAR testinde OSCAR GEC ile eğitilenden iyi (62,8 ve 55,4), tweetlerde biraz geride (75,8 ve 79,0). Veri miktarı OSCAR'ınkinin yaklaşık yirmide biri (79 bin ve 1,74 milyon train satırı).
- **Sızıntı riski ölçülmedi.** Kaynak cümlelerin OSCAR testiyle çakışıp çakışmadığı indirildikten sonra taranmalı.
- Zayıf yanı: cümleler kısa. Uzun, çok cümleli organik metni temsil etmez; süzülmüş OSCAR bu boşluğu doldurabilir (havuzun %55'i iki süzgeçten geçiyor).

## 5. Öneri (2026-12-01'de kullanıcı veri karışımının hazırlanmasını onayladı)

Eğitim karışımı, D2 için:

| Kaynak | Bugün | Öneri | Neden |
| --- | --- | --- | --- |
| GECTurk | 12.000 | 24.000 (yarısı hatasız) | Temiz; skor veriyle hâlâ artıyordu (79,5 → 88,7) |
| GPT GEC, süzülmüş | yok | 24.000 | Organik hata, çok daha temiz hedef |
| OSCAR hatalı, süzülmüş | 9.000 (süzülmemiş) | 6.000 | Uzun ve çok cümleli metin |
| Organik hatasız | 3.000 (OSCAR; okunan 50'nin 35'i hatalı) | 6.000; yalnızca hiç işareti olmayan hedeflerden | "Doğruya dokunma" bilgisini temiz veriden öğretmek |
| **Toplam** | **24.000** | **60.000** | |

- **Süre:** Mecellem'de 16 örneklik adım 3,5 sn ölçüldü; 60.000 örnek yaklaşık 3,7 saat, iki tur yaklaşık 7,3 saat. 12 saatlik oturuma sığar. Tahmindir.
- **Eğitim döngüsü:** iki tur, her turun sonunda doğrulama kaybı ve F0.5; ikinci tur iyileştirmiyorsa birincinin adaptörü kullanılır.
- **Sentetik gürültü** (K25, birinci teknik) temiz GECTurk hedeflerinden üretilir: Türkçe karaktersiz yazım, klavye hatası, bitişik ve ayrı yazım.
- **Doğrulama:** GPT GEC'in `validation` ayrımından süzülmüş 500 hatalı + 250 hatasız cümle; kullanıcı bunlardan 100'ünü okur. `oscar_dev` geçmişle kıyas için kalır.
- **Değişecek kararlar:** K5 (D2'nin içeriği), K6 (veri boyutu ve tur sayısı), K10 (GECTurk 24.000), K25 (GPT GEC keşif maddesi olmaktan çıkar), K27 (hatasız örneğin kaynağı), K16 (doğrulama seti), araştırma sorusu 2'nin "OSCAR GEC" ifadesi. Danışmana da bildirilmeli.

## 6. Önce ölçülecekler

1. **Talimat denemesi** (`configs/pilot3_talimat.yaml`): pilot2 ile aynı 3.000 + 3.000 kayıt; tek fark GECTurk kayıtlarının yarısının "yalnızca düzelt" talimatı alması (K9 notu).
2. **Veri denemesi** (onaylanırsa): aynı boyut, OSCAR yerine süzülmüş GPT GEC. Aradaki fark yalnızca veriye bağlanabilir.
3. Sonra 60.000 örnekle ana eğitim.

## 7. Hazırlanan setler (2026-12-01)

Komut: `python scripts/prepare_data.py --step sample_v2`, sonra `--step leakage_v2`. GPT GEC `data/raw/gpt_gec/` altında, sürüm `646e9c6` (sha256 ilk 16: train `99a6875ff2429b6b`, val `740e6c52545b6ce9`). Eski alt kümelere dokunulmadı.

| Dosya | Örnek | İçerik | Kaynak kelime (ort. / %95 / en uzun) |
| --- | --- | --- | --- |
| `gecturk_train_24k` | 24.000 | 12.000 hatalı + 12.000 hatasız, katmanlı (K10) | 11,3 / 26 / 103 |
| `gpt_train_24k` | 24.000 | süzülmüş GPT GEC, hatalı | 10,1 / 15 / 15 |
| `oscar_train_6k` | 6.000 | süzülmüş OSCAR, hatalı | 16,6 / 35 / 70 |
| `organic_clean_6k` | 6.000 | kullanılmayan GPT GEC hedefleri, hatasız | 10,4 / 15 / 18 |
| `gpt_dev` | 500 | GPT GEC validation, hatalı | 10,4 / 15 / 15 |
| `gpt_dev_clean` | 250 | GPT GEC validation hedefleri, hatasız | 10,3 / 15 / 16 |

Süzme ve sızıntı sayıları (`splits/v2_sample_stats.json`):

| Kaynak | Satır | Tam eşleşme ile çıkan | Ortak kelime dizisiyle çıkan | Süzgeçten geçen |
| --- | --- | --- | --- | --- |
| GPT GEC validation | 19.791 | 102 (101'i `oscar_train_12k`) | 35 | 15.100 |
| GPT GEC train | 79.164 (38 yineleme) | 29 (3'ü OSCAR testi, 19'u `oscar_dev`) | 65 | 60.806 |
| OSCAR hatalı havuzu | 13.499 | 157 (154'ü `gpt_train_24k`) | 16 | 7.185 |

- **Ortak kelime dizisi taraması yeni** (`trgec.leakage.split_by_shared_run`): ardışık 8 kelimesi, kısa cümlede (5–7 kelime) tamamı bir test ya da organik doğrulama satırında geçen kayıt atılır. Tam eşleşme bunu yakalamıyordu (`01_veri_raporu.md`, sınırlılıklar).
- **OSCAR ile GPT GEC aynı derlemden geliyor;** çakışmalar bunu doğruluyor. Bu yüzden doğrulama setleri ilk karışımın eğitim dosyalarına karşı da tarandı.
- **Bağımsız tarama:** altı yeni dosyada bütün çiftlerde 0 çakışma; eski dosyaların taraması da 0.
- **Token uzunluğu** (Mecellem, 60.000 örnek): ortalama 135, %95 217, en uzun 753; 512'yi 10 örnek aşıyor. K11'in %95 kuralı 224 öneriyor (örneklerin %4,2'si elenir). Öneri: 512; gruplar uzunluğa göre kurulduğu için yavaşlatmaz.
- **Karışımlar:** `d2_v2` 60.000 örnek, %30 hatasız (ilk D2'de %37,5; `d1_v2` %50). `pilot4_veri`, `pilot3_talimat` ile aynı 3.000 GECTurk kaydını ve aynı hatasız oranını (%37,5) kullanıyor; tek fark organik kaynağı.

### 7.1 Okuma: süzgeçten geçen veride ne kaldı?

Asistan her dosyadan rastgele örnek okudu (tohum 11); kullanıcı doğrulamadı.

| Dosya | Okunan | Sorunlu | Örnek |
| --- | --- | --- | --- |
| `gpt_train_24k` | 40 | yaklaşık 4 | `sikacagina itiyor → stresinden çıldırtıyor`, `Umarim → Ümarım`, `kamerayıda → kamerasıyla` |
| `organic_clean_6k` | 40 | yaklaşık 3–4 | `Bende güldüm`, `64,8i`, `nerdeyse` |
| `oscar_train_6k` | 25 | **yaklaşık 10; 5'i kelimeyi yanlışa çeviriyor** | `aslinda → aslin de`, `isida → isi de`, `testde → test de de`, `sevklerinin → şevklerinin`, `pit → pıt` |

- **OSCAR süzüldükten sonra da sorunlu.** Bulunma ekini bağlaç gibi ayırıyor: `oscar_train_6k` içinde `de/da` ayıran 938 değişiklik var; rastgele 40 tanesinin yaklaşık 9'u yanlış (`isiminde → isimin de`, `Hatda → Hat da`, `hayatimda → hayatim de`). GPT GEC'in 2.176 ayırmasından okunan 40 tanesinde böyle açık bir yanlış görülmedi. Bu, GECTurk'ün en sık kuralı olan `rule_6` ile çelişen bir sinyaldir.
- **Öneri (karar kullanıcıda):** OSCAR'ı ana karışımdan çıkarmak, yerine 6.000 GPT GEC çifti eklemek. Bedeli: 15 kelimeden uzun organik cümle kalmaz; uzun cümleyi yalnızca GECTurk temsil eder. Araştırma sorusu 2'deki "OSCAR GEC" ifadesi de değişir.
- **Müstehcen içerik** süzgeci kısmi: birkaç cümle kaldı. Demo verisi ve rapor örnekleri seçilirken dikkat edilmeli.
- GPT GEC hedefleri cümle sonuna nokta ve araya virgül ekliyor; model noktalama eklemeye yatkın olabilir. Veri denemesinde bakılacak.

## 8. Talimat ve veri denemesinin sonucu (pilot3 ve pilot4, 2026-12-02)

Kaggle, 6.000 örnek, 1 tur, Mecellem. `pilot3` (`configs/pilot3_talimat.yaml`): `pilot2` ile aynı veri; tek fark GECTurk kayıtlarının yarısının "yalnızca düzelt" talimatı alması. `pilot4` (`configs/pilot4_veri.yaml`): aynı GECTurk, OSCAR yerine süzülmüş GPT GEC (2.250 hatalı + 750 hatasız). Her eğitim bir koşudur; farklı tohumla yinelenmedi. `pilot4` 4x4, `pilot3` 2x8 grupla eğitildi (bellek geri düşmesi); etkin grup ikisinde de 16.

### 8.1 Skorlar (ERRANT-TR `cs`, P / R / F0.5; parantez içinde %95 güven aralığı)

| Set | Talimat | pilot2 | pilot3 | pilot4 |
| --- | --- | --- | --- | --- |
| `gecturk_dev_2k` | düzelt ve etiketle | 91,1 / 80,1 / 88,7 (86,9–90,3) | 92,2 / 80,9 / 89,7 (88,2–91,0) | 88,9 / 77,6 / 86,4 (84,5–88,0) |
| `gecturk_dev_2k` | yalnızca düzelt | 92,1 / 59,8 / 83,1 (81,2–84,9) | 92,6 / 79,5 / 89,7 (88,1–91,0) | 86,0 / 80,3 / 84,8 (82,9–86,5) |
| `gpt_dev` | düzelt ve etiketle | ölçülmedi | 87,5 / 68,5 / 82,9 (80,8–84,8) | 87,8 / 78,6 / 85,8 (84,0–87,6) |
| `gpt_dev` | yalnızca düzelt | ölçülmedi | 88,4 / 68,5 / 83,5 (81,6–85,5) | 87,6 / 81,4 / 86,3 (84,5–88,1) |
| `oscar_dev` | düzelt ve etiketle | 78,7 / 80,8 / 79,1 (77,1–81,0) | 82,0 / 74,9 / 80,5 (78,6–82,3) | 65,5 / 81,3 / 68,1 (65,5–70,6) |
| `oscar_dev` | yalnızca düzelt | 83,4 / 75,7 / 81,8 (79,8–83,4) | 82,9 / 73,8 / 80,9 (79,0–82,5) | 60,8 / 81,8 / 64,1 (61,4–66,6) |

Hatasız cümlede değiştirilen oran (yalnızca düzelt): `gecturk_dev_2k` %1,5 → %2,6 → %4,2; `gpt_dev_clean` ölçülmedi → %5,2 → %8,0; `oscar_dev_clean` %22,4 → %26,8 → %60,4. `gpt_dev`, `pilot4`'ün eğitim verisiyle aynı kaynaktandır (test satırı eğitimde yoktur, ama aynı dağılım) ve `pilot4`'ü kayırır.

### 8.2 Talimat denemesi: sonuç

- **K9 bağlantısı koptu.** "Yalnızca düzelt" talimatında GECTurk F0.5 83,1'den 89,7'ye (R 59,8 → 79,5); "düzelt ve etiketle" talimatında 88,7 → 89,7 (aralıklar örtüşüyor, kayıp yok). Tam doğru cümle: 508 → 698 / 1.000.
- **OSCAR'da fark yok** (81,8 → 80,9; aralıklar örtüşüyor), `oscar_dev_clean`'de "düzelt ve etiketle" ile değişiklik %41,2'den %27,2'ye indi.
- **Bedel, kural listesi (iç analiz):** değişen hatalı cümlede liste P / R %84,6 / %72,2 → %84,0 / %60,0; eşleşenlerde doğru kural %62,8 → %46,6. Etiketli örnek 3.000'den yaklaşık 1.500'e indiği için. Ana eğitimde 24.000 GECTurk kaydının yaklaşık 12.000'i etiketli olacağı için bu bedel orada küçülebilir; ölçülmedi.

### 8.3 Veri denemesi: sonuç

GPT GEC `pilot4`'ü daha cesur yapıyor: organik hatanın daha çoğunu yakalıyor (`gpt_dev` R 68,5 → 81,4) ama daha çok gereksiz değişiklik yapıyor ve bu yalnızca OSCAR'ın kirli altından kaynaklanmıyor.

**Gizli okuma** (asistan, kullanıcı doğrulamadı; değişiklik çokluğu hangi koşunun olduğunu ele verebilir, bu yüzden tam gizli sayılmaz; yalnızca ayrışan cümleler okundu, oranlar bütün sete taşınmaz): iki koşunun "yalnızca düzelt" çıktıları ayrıştığı cümlelerden rastgele seçildi, hangi çıktının hangi koşuya ait olduğu gizlendi. "Zarar": en az bir yanlış ya da gereksiz değişiklik yapılan cümle.

| Set | Okunan | pilot4 daha iyi | pilot3 daha iyi | Eşit | Zarar, pilot3 | Zarar, pilot4 |
| --- | --- | --- | --- | --- | --- | --- |
| `oscar_dev_clean` (ayrışan 136 cümle) | 40 | 27 | 5 | 8 | 3 | 11 |
| `oscar_dev` (ayrışan 353 cümle) | 40 | 31 | 3 | 6 | 4 | 12 |
| `gecturk_dev_2k` (ayrışan 251 cümle) | 45 | 18 | 21 | 6 | 3 | 23 |

- OSCAR'daki "daha iyi" çoğunluğu, kirli altının saymadığı gerçek düzeltmelerden gelir (`sekilde → şekilde`, `yIlIn → yılın`); altınla tam eşleşme 160 → 108 bu yüzden yanıltıcıdır. Ama `pilot4`'ün zararı iki OSCAR setinde yaklaşık üç kat.
- **GECTurk'te zarar gerçek:** `pilot4`'ün yanlış ekleri arasında `oluncada → olunca`, `denizede → denizde`, `kayıp ettiğimi → kaybettim`, `miki → mi?`, `Sıtelyo → Sıtlıyo`, `tıkan → tıkayan` var. Doğru ekleri de var (`Bir çok → Birçok`, `Kimbilir → Kim bilir`). `gecturk_dev_2k`'de altında olmayan harf düzeyindeki değişiklik 62'den 142'ye çıktı (iç sayım).
- Hatasız cümlelerdeki yanlış değişiklik (okuma): `gecturk_dev_2k` yaklaşık 8 → 13 / 1.000; `gpt_dev_clean` yaklaşık 3 → 6–8 / 250. Oran hâlâ düşük.
- Kural listesi `pilot4`'te daha zayıf: P / R %73,3 / %53,0, doğru kural %35,1.

### 8.4 Olası nedenler

- **Değişiklik yoğunluğu:** hatalı cümlede değişen sözcük oranı GPT GEC'te %39, OSCAR'da %16, GECTurk'te %12 (`gpt_dev` %38). Model eğitimde gördüğü yoğunlukta değiştirmeye alışıyor.
- **Süzgecin kaçırdığı yeniden yazmalar:** `trgec.quality.rewrites` değişiklikleri blok olarak karşılaştırıyor; uzun bir blokta `cesidini → türünü` ya da `Antep → Gaziantep` gözden kaçıyor. Sözcük sözcük hizalanınca (harf iskeleti uzaklığı > 0,4) `gpt_train_24k`'nin %4,3'ü (1.029 kayıt) reddediliyor; OSCAR'da %0,2. Bazıları yanlış alarm (`baız → bazı`), bu yüzden kısa sözcük ve yer değişen harf istisnası gerekir. Oran düşük olduğu için zararın tamamını açıklamaz.
- Düşük yoğunluklu kayıt yeterli: en çok 2 sözcük değişen 7.923, en çok 3 sözcük değişen 11.905 kayıt var (24.000'de).

### 8.5 Öneri (karar kullanıcıda)

1. **K9:** GECTurk'ün yarısı "yalnızca düzelt" talimatı alır; bu oran D1 ve D2 için korunur.
2. **Veri:** GPT GEC bu haliyle ana karışıma girmesin. Önce düşük yoğunluklu ve sözcük düzeyinde süzülmüş sürümle kısa bir deneme (`pilot5`) yapılsın; ölçü `gecturk_dev_2k` ve `gpt_dev` birlikte, ayrıca yukarıdaki gizli okuma. OSCAR hâlâ dışarıda kalır (7.1).

