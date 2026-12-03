# Rapor 05: Uç durum verisi ve ana karışım önerisi

Tarih: 2026-12-02; uygulama 2026-12-03. Durum: kullanıcı onayladı ve uç durum denetimini asistana bıraktı; setler üretildi (bölüm 11), pilot5 yapıldı (bölüm 12); GECTurk örneklemesi kullanıcı onayıyla değişti, veri yeniden üretildi ve pilot6 ile doğrulandı (bölüm 13, 2026-12-04). Üçüncü karışım Kapı B için hazır. Karar bağlamı: K29 (kural etiketi çıkarıldı), K30 (uç durum verisi ana karışıma girer). Görev dosyası: `gorevler/03b_uc_durum_verisi.md`.

Yalnızca eğitim kaynakları okundu (GECTurk train hedefleri, GPT GEC `train.csv` düzeltmeleri). Düzeltme işareti sayımında doğrulama setlerinin altın cümleleri de sayıldı. Test setlerine bakılmadı.

## 1. GECTurk neyi zaten kapsıyor?

Kuralların anlamı, eğitim verisindeki örnek düzenlemelerden çıkarıldı (`n` = train'deki düzenleme sayısı).

| Kural | n | Ne yapıyor (örnek: hatalı → doğru) |
| --- | --- | --- |
| `rule_1` | 9.115 | Bağlaç de/da bitişik yazılmış: `hemde → hem de` |
| `rule_2` | 72 | Bağlaç de/da'nın ünlüsü yanlış: `de → da` |
| `rule_3` | 66 | Bağlaç de/da sert ünsüzle yazılmış: `ta → da` |
| `rule_4` | 330 | `yada → ya da` |
| `rule_5` | 7.588 | Bağlaçtan önce kesme işareti: `Parası'da → Parası da` |
| `rule_6` | 26.304 | Bulunma eki ayrı yazılmış: `bağlam da → bağlamda` |
| `rule_7` | 1.263 | Bağlaç ki bitişik yazılmış: `varki → var ki` |
| `rule_8` | 1.010 | Bitişik yazılan ki ayrılmış: `bel ki → belki` |
| `rule_9` | 200 | Alıntı kelimede araya ünlü girmiş: `gırup → grup` |
| `rule_10` | 268 | İkileme bitişik yazılmış: `çokçok → çok çok` |
| `rule_11` | 4.030 | Soru eki bitişik yazılmış: `uygunmudur → uygun mudur` |
| `rule_12` | 8.896 | Ünlü daralması yazıya geçmiş: `koşmıya → koşmaya` |
| `rule_13` | 1.115 | Ünlü düşmesi yapılmamış: `oğulu → oğlu` |
| `rule_14` | 625 | Konuşma dili kısaltması: `burda → burada` |
| `rule_15` | 228 | Ünsüz yumuşaması ya da benzeşmesi yapılmamış: `kitapa → kitaba` |
| `rule_16` | 291 | Gereksiz yumuşama: `hukuğun → hukukun` |
| `rule_17` | 323 | Ses olayı olmayan etmek/olmak birleşimi bitişik: `kabuleder → kabul eder` |
| `rule_18` | 402 | Ses olaylı birleşim ayrı: `kayıp etmiş → kaybetmiş` |
| `rule_19` | 3 | Birleşik bitki/yemek adı ayrı: `keçi boynuzu → keçiboynuzu` |
| `rule_20` | 5.490 | Yeterlilik fiili ayrı: `anlata biliyor → anlatabiliyor` |
| `rule_21` | 38 | -hane birleşiği ayrı: `hapis hane → hapishane` |
| `rule_22` | 2.662 | `bir çok → birçok`, `hiç bir → hiçbir`, `her hangi → herhangi` |
| `rule_23` | 1.828 | Cümle başı ve özel ad büyük harfi: `böyle → Böyle` |
| `rule_24` | 601 | Düzeltme işareti: `milli → millî`, `kağıt → kâğıt` |
| `rule_25` | 249 | Kısaltma noktası: `Dr → Dr.` |

**Sonuç:** de/da, ki, mi ve birleşik yazımın temel biçimleri GECTurk'te güçlü. Eksik olanlar:

- özel ad, sayı ve kısaltmalara gelen ekler;
- yapım eki ve kurum adlarında kesme işareti;
- -ki ekinin ayrı yazılması;
- soru ekinin ünlü uyumu ve kişi ekleri;
- cümle başı dışındaki büyük harf;
- alıntı kelimelerde ünlü uyumu istisnaları;
- sık yanlış yazılan kelimeler;
- Türkçe karaktersiz yazım;
- klavye hataları;
- konuşma dili yazımı.

Organik metindeki hataların büyük kısmı da bu son gruplarda.

## 2. Taşıyıcı cümle bulunur mu?

Taşıyıcı cümle: içinde ilgili kuralın **doğru** bir örneği bulunan temiz cümle. Hata biz eklendiği için hedef cümle taşıyıcının kendisidir.

Sayılar kaba düzenli ifadelerle alındı. GECTurk sütunu, 24.000'lik eğitim alt kümesinde kullanılmayan 72.919 hedef cümleyi kapsıyor. GPT GEC sütunu, kullanılmayan 49.164 düzeltmeyi kapsıyor.

| Kategori | GECTurk | GPT GEC |
| --- | --- | --- |
| Özel ad + kesme + ek | 15.140 | 3.768 |
| Sayı + kesme + ek | 1.533 | 520 |
| Kısaltma + kesme + ek | 2.001 | 460 |
| Kesme + de/da bağlacı (`Ankara'da da`) | 503 | 75 |
| -ki eki (`evdeki`, `dünkü`) | 3.436 | 2.050 |
| Bağlaç ki (ayrı) | 2.425 | 1.099 |
| Bitişik yazılan ki (`belki`, `sanki`) | 962 | 545 |
| Soru eki + kişi eki (`musun`, `miydi`) | 933 | 964 |
| Gün ve ay adı | 1.518 | 514 |
| Dil adı (`Türkçe`) | 265 | 248 |
| İnce ünlülü alıntı kelime (`saate`, `rolü`) | 1.407 | 685 |
| Düzeltme işareti | 2.581 | 572 |
| Sayı adı (`on beş`, `yüz`) | 764 | 184 |
| Sık yanlış yazılan kelimenin doğru hali | 20.650 | 11.422 |
| Türkçe harfli kelime | 69.786 | 48.462 |

Her kategoride en az birkaç yüz taşıyıcı var. Taşıyıcı sıkıntısı yok; bu yüzden şu aşamada bir dil modeliyle cümle üretmeye gerek görünmüyor (bölüm 5).

## 3. Düzeltme işareti: kaynaklar tutarsız

Hedef cümlelerde işaretli ve işaretsiz yazımın sayısı (işaretli / işaretsiz):

| Set | hâlâ/hala | millî/milli | kâğıt/kağıt | kâr/kar | resmî/resmi |
| --- | --- | --- | --- | --- | --- |
| GECTurk (kullanılmayan) | 271/121 | 18/379 | 32/27 | 14/137 | 36/153 |
| GPT GEC (kullanılmayan) | 24/239 | 2/53 | 4/40 | 2/46 | 1/75 |
| `gpt_dev` (altın) | 0/2 | 0/1 | 0/0 | 0/0 | 0/2 |
| `oscar_dev` (altın) | 0/7 | 0/1 | 0/2 | 0/2 | 0/1 |
| `gecturk_dev_2k` (altın) | 6/1 | 1/8 | 1/1 | 0/4 | 1/5 |

- GECTurk'ün `rule_24`'ü işareti geri koyduruyor, ama GECTurk'ün kendi hedeflerinde de `milli` `millî`'den 20 kat sık. Görünüşe göre kural yalnızca özgün metinde işaret varsa uygulanıyor; modelin aynı kelimeyi bazen düzeltip bazen bırakmasını öğretiyor.
- Organik setlerin altın cümleleri neredeyse hiç işaret kullanmıyor.

**Öneri:** Düzeltme işareti uç durum verisine alınmaz; ne eklenir ne silinir, iki yazım da kabul edilir. GECTurk'ün `rule_24` örnekleri olduğu gibi kalır (film yorumları GECTurk alanından). Raporda bilinçli bir seçim olarak yazılır.

## 4. Zemberek doğrulayıcı olarak ne kadar güvenilir?

`zemberek-python` (ERRANT-TR için zaten kurulu) ile kelime çözümlemesi denendi:

| Doğru | Zemberek | Yanlış | Zemberek |
| --- | --- | --- | --- |
| `herkes` | geçerli | `herkez` | geçersiz |
| `saate` | geçerli | `saata` | geçersiz |
| `rolü` | geçerli | `rolu` | geçersiz |
| `kitapta` | geçerli | `kitapda` | geçersiz |
| `yalnız` | geçerli | `yanlız` | **geçerli** |
| `orijinal` | geçerli | `orjinal` | **geçerli** |
| `şoför` | geçerli | `şöför` | **geçerli** |

- **Kullanılabilir:** Ek uyumu ve klavye hatası için "eklenen hata gerçekten geçersiz bir kelime mi" süzgeci olarak.
- **Kullanılamaz:** Sık yanlış yazılan kelimelerde yargıç olarak, çünkü sözlüğü bazı yaygın yanlışları içeriyor. Bu listedeki her çift elle derlenir ve doğru hali TDK Güncel Türkçe Sözlük'te tek tek kontrol edilir.

## 5. Bir dil modelinden damıtma (distillation)

Şu aşamada önerilmez:

- GPT GEC zaten bir dil modelinden damıtılmış veri. Ölçtüğümüz sorunlar (hatalı cümlede kelimelerin %39'unu değiştirmesi, düzeltme işaretini hiç kullanmaması) damıtmanın tipik bedelleri.
- Büyük dil modelleri TDK'nin uç durumlarında (de/da, birleşik yazım, kesme işareti) kendileri de hata yapıyor. Öğretmenin hatası öğrenciye geçer; hedefimiz tam da bu uç durumlar.
- Kurala dayalı üretimde doğru cevap kesin. Damıtmada her örnek ayrıca denetlenmeli.
- Ücretli API, anahtar, maliyet ve yeniden üretilebilirlik (model sürümleri değişiyor) sorunları var. Ticari API'lerin kullanım koşulları çıktılarla model eğitmeyi kısıtlayabiliyor; kullanılacaksa önce koşullar okunmalı.

Yeniden düşünülecek tek durum: uç durum doğrulama setinde bir kategori çeşitlilik yüzünden zayıf çıkarsa, bir dil modeline yalnızca **temiz taşıyıcı cümle** ürettirmek. Hatayı yine biz ekleriz.

## 6. Önerilen karışım

| Parça | D1 | D2 | Not |
| --- | --- | --- | --- |
| GECTurk (yeniden dengelenmiş) | 24.000 | 24.000 | %50 hatasız. Etiket kalktığı için seçim serbest: kural başına üst sınır, nadir kuralların hepsi |
| Uç durum, hatalı | 9.000 | 9.000 | Bölüm 7; cümle başına 1–3 hata |
| Uç durum, dokunulmaz | 3.000 | 3.000 | Doğru uç durum içeren, değişmeden kalan cümleler |
| GPT GEC (kelime düzeyi süzgeç, az değişiklik) | – | 18.000 | 24.000'den indi |
| Organik hatasız | – | 6.000 | GPT GEC hedeflerinden (K28) |
| OSCAR | – | – | Rapor 04, 8.5'teki öneri; kararı Kapı B'de |
| **Toplam** | **36.000** | **60.000** | |

- **Uç durum verisi D1'e de girer** (K30'daki açık madde; kullanıcı kararı asistana bıraktı). Taşıyıcılar yalnızca GECTurk'ten alınır. Böylece D1 tamamen sentetik kalır; D1 ile D2 arasındaki tek fark organik veri olur ve AS2'nin kıyası temizdir.
- **Hatasız oranı:** D1 %42 (15.000 / 36.000), D2 %35 (21.000 / 60.000).
- **Süre, 2 epoch:** D1 4.500 adım, yaklaşık 2,7–4,4 saat; D2 7.500 adım, yaklaşık 4,5–7,3 saat. İkisi de tek Kaggle oturumuna sığar.

## 7. Uç durum kategorileri

Her kategori, doğru biçimi yanlışa çeviren küçük bir fonksiyondur (`trgec.edgecases`). Hedef her zaman değişmemiş taşıyıcıdır.

| # | Kategori | Hata üretimi (doğru → yanlış) | Dokunulmaz örnek | Sayı |
| --- | --- | --- | --- | --- |
| 1 | Özel ad ve kesme işareti | `Ankara'ya → Ankaraya`; yapım ekine kesme: `Ankaralı → Ankara'lı`; kurum adına kesme: `Bakanlığına → Bakanlığı'na` | `Türkiye'de`, `Ankaralı`, `Kurumuna` | 1.200 |
| 2 | Sayı ve kısaltmaya gelen ek | Uyumu bozmak: `3'te → 3'de`, `TDK'ye → TDK'ya`; kesmeyi silmek: `1990'da → 1990da` | `5'te`, `1990'da`, `NATO'ya` | 1.000 |
| 3 | -ki ekinin ayrı yazılması | `evdeki → evde ki`, `yarınki → yarın ki`, `seninki → senin ki` | `Öyle ki`, `belki` | 800 |
| 4 | Soru eki: uyum ve kişi eki | `musun → misin`, `miydi → mıydı`, `geliyor musun → geliyormusun` | `gelecek misiniz` | 600 |
| 5 | Büyük harf (cümle başı dışı) | `Türkçe → türkçe`, `İstanbul → istanbul`, tarihteki ay adı küçük; gereksiz büyük harf: `pazartesi günü → Pazartesi günü` | `ekim ayında`, `29 Ekim 1923` | 1.000 |
| 6 | İnce ünlülü alıntı kelimeler | `saate → saata`, `rolü → rolu`, `kalbe → kalba` | `saate`, `rolü` | 500 |
| 7 | Sık yanlış yazılan kelimeler | Elle derlenen, TDK sözlüğüyle doğrulanan liste: `herkes → herkez`, `yanlış → yalnış`, `yalnız → yanlız`, `orijinal → orjinal` | aynı kelimelerin doğru kullanımı | 1.200 |
| 8 | Türkçe karaktersiz yazım | Bir, birkaç ya da bütün kelimelerde `ç ğ ı ö ş ü → c g i o s u` | – | 1.500 |
| 9 | Klavye hataları | Komşu tuş (Türkçe Q), harf düşmesi, harf ikilenmesi, yer değiştirme. Sonuç Zemberek'e göre geçersiz olmalı | – | 1.000 |
| 10 | Konuşma dili yazımı | `geliyorum → geliyom`, `yapacağım → yapcam`, `bir → bi`, `şöyle → şöle` | – | 500 |
| 11 | GECTurk dışı bitişik/ayrı yazım | `her şey → herşey`, `bir şey → birşey`, `pek çok → pekçok`, `on beş → onbeş`, `gelirken → gelir ken` | `birçok`, `her şey` | 700 |

Toplam yaklaşık 10.000 düzenleme, 9.000 cümle; cümlelerin yaklaşık %60'ında 1, %30'unda 2, %10'unda 3 hata olur.

**Bilinçli olarak dışarıda bırakılanlar:**
- Düzeltme işareti (bölüm 3).
- Virgül ve üslup (yazarına göre değişir).
- Anlamı bağlama bağlı çiftler: `bende` (bulunma eki) ile `ben de` (bağlaç) ikisi de doğru olabilir. Bunlar yalnızca dokunulmaz örneklerde ve doğrulama setinde yer alır.

**Taşıyıcı denetimi:**
- Sayılara gelen ekte taşıyıcının kendisi okunuşa göre denetlenir (`5'te`: beş-te). Uyuşmayan taşıyıcı atılır.
- Kısaltmalarda okunuş kural dışı olabildiği için (`NATO'ya` ama `TDK'ye`) taşıyıcıdaki ek doğru kabul edilir; yalnızca yanlış türev üretilir.

## 8. Uç durum doğrulama seti

- **Kaynak:** Kullanılmayan GECTurk havuzunun kimliğe göre ayrılmış %15'lik bölümü. Bu cümleler eğitim üretiminde hiç kullanılmaz.
- **Boyut:** Her kategoriden 30 hatalı ve 15 dokunulmaz cümle; 11 kategoride yaklaşık 500 cümle.
- **Denetim:** Kullanıcı hepsini okur ve onaylar. Altının doğruluğu ancak böyle güvence altına alınır.
- **Sınırlılık:** Hatalar eğitimdekiyle aynı fonksiyonlarla üretildiği için bu set "kuralı öğrendi mi" sorusunu ölçer, gerçek hata dağılımına genellemeyi değil. Genelleme üç test seti ve BOUN de/da testiyle (K26) ölçülür.
- **Sonuç:** Kategori başına recall, yanlış düzeltme oranı ve F0.5 (ERRANT-TR `cs`).

## 9. Riskler

- **Kirli taşıyıcı:** GECTurk hedeflerinin %2–4'ünde hata izi var (rapor 04). Taşıyıcıdaki bir hata doğru diye öğretilir. Önlem: `trgec.quality` denetimi ve kategori başına 20 örneklik elle kontrol.
- **Sentetik dağılım:** Eklenen hatalar gerçek hataların sıklığını yansıtmaz. Önlem: uç durum payı D2'de %20 (D1'de %33) ile sınırlı tutulur ve organik doğrulama setlerinde yanlış düzeltme izlenir.
- **Takvim:** Yaklaşık 3–4 gün; Kapı B buna göre kayar.

## 10. TDK kılavuzuyla denetim (2026-12-03)

Kullanıcı uç durumların denetimini asistana bıraktı. Kategoriler ve örnekler TDK Yazım Kılavuzu'nun güncel "Yazım Kuralları" sayfalarıyla (tdk.gov.tr/icerik/yazim-kurallari/) tek tek karşılaştırıldı. Kelime listeleri TDK Güncel Türkçe Sözlük'ün (sozluk.gov.tr/gts) cevaplarıyla doğrulandı. Okunan sayfalar:

- kesme işareti;
- büyük harflerin kullanıldığı yerler;
- bağlaç olan ki;
- soru eki;
- sayıların yazılışı;
- kısaltmalar;
- büyük ve küçük ünlü uyumu;
- ek-fiil;
- ile;
- ayrı ve bitişik yazılan birleşik kelimeler.

### 10.1 Kılavuza göre doğrulanan ya da eklenen uç durumlar

| Kural (TDK sayfası) | Örnek: doğru / yanlış | Bizde |
| --- | --- | --- |
| Kurum, kuruluş, kurul ve iş yeri adlarına gelen ek kesmeyle ayrılmaz (Kesme İşareti, uyarı) | Türk Dil Kurumundan / Kurumu'ndan | `kesme_fazla` + normalleştirme |
| Özel ada gelen yapım eki ve çokluk eki ayrılmaz (aynı) | Ankaralı, Türkler, Türkçenin / Ankara'lı, Türk'ler, Türkçe'nin | `kesme_fazla` + normalleştirme |
| Avrupa Birliği istisnası: kesmeyle yazılır (aynı) | Avrupa Birliği'ne | "Birliği" kurum listesinde yok |
| Sayıya gelen ek kesmeyle ayrılır ve okunuşa uyar (Kesme İşareti; Sayıların Yazılışı) | 1985'te, 2'nci, 17.30'da / 1985'de | `sayi_eki` + normalleştirme |
| Sıra sayısında nokta ile ek birlikte kullanılmaz (Sayıların Yazılışı, 9) | 2'nci / 2.'nci | `sayi_eki` + normalleştirme |
| Üleştirme sayısı yazıyla yazılır (Sayıların Yazılışı, 10) | ikişer / 2'şer | `sayi_eki` |
| Birden çok kelimeli sayı ayrı yazılır (Sayıların Yazılışı, 2) | on beş / onbeş | `bitisik_ayri` |
| Büyük harfli kısaltmada ek son harfin okunuşuna uyar (Kısaltmalar) | TDK'den, THY'de / TDK'dan | `kisaltma_eki`; yalnızca ünlüsüz kısaltmalar, çünkü NATO gibi kelime olarak okunanlar yazımdan çıkarılamaz |
| -ki aitlik eki uyuma girmez; yalnızca bugünkü, dünkü, öbürkü uyar (Ünlü Uyumu) | akşamki, dünkü / dünki | `ki_eki` |
| Bağlaç ki ayrı; belki, çünkü, hâlbuki, mademki, meğerki, oysaki, sanki bitişik (Bağlaç Olan ki) | GECTurk'te var (`rule_7`, `rule_8`) | `ki_eki` ekin ayrı yazılmasını ekler |
| Soru eki ayrı yazılır ve uyar; sonraki ekler ona bitişir (Soru Eki) | Gelecek misin? Okuyor muyuz? | `soru_eki` |
| Belirli tarih bildiren ay ve gün adı büyük; diğerleri küçük (Büyük Harfler, Ç) | 29 Ekim 1923; perşembe günleri | `buyuk_harf` yalnızca tarihteki ay adı |
| Akrabalık sözü ve para birimi küçük (Büyük Harfler, uyarılar) | Ayşe teyzem, dolar | eklenmedi; taşıyıcıda doğruluğu denetlenemiyor |
| Son sesi ince söylenen alıntı kelime ince ek alır (Büyük Ünlü Uyumu) | saate, kontrolü, kalbi / saata | `alinti_uyum`; her kelimenin sözlükteki ek bilgisi ince ünlülü |
| -ken eki bitişik yazılır ve ünlüsü değişmez (Ek-fiil) | gelirken, çocukken / gelir ken | `bitisik_ayri` |
| Dış, iç, sıra ile kurulanlar ayrı yazılır (Ayrı Yazılan Birleşikler, 8) | yurt dışı, yanı sıra / yurtdışı | `bitisik_ayri` + normalleştirme |
| Biraz, birçok, birkaç, birtakım, herhangi, hiçbir bitişik (Bitişik Yazılanlar, 14) | GECTurk'te var (`rule_22`) | dokunulmaz örneklerde |

### 10.2 Önceki önerimde düzeltilenler

- **`futbol`, alıntı kelime listesinden çıktı.** Sözlükte ek bilgisi yok ve kalın ek alıyor (futbolu). Liste yalnızca sözlüğün ek bilgisi ince ünlülü olan kelimelerden oluşuyor: `saat` -ti, `kontrol` -lü, `kalp` -bi.
- **Sık yanlışlar listesinden 5 çift çıktı.** `makina`, `mütevazi`, `atelye` ve `ahçı` sözlükte madde olarak geçiyor. `taktir` ise başka anlamı olan bir kelime. `ambulans` çiftinin yönü de düzeltildi: doğrusu `ambulans`.
- **Hata üretilmeyen yazımlar:** `ile`, `idi`, `imiş`, `ise` ve `iken` kılavuza göre hem ayrı hem bitişik yazılabilir; bunlar için hata üretilmez.
- **`ön söz`, `bir an` gibi birleşikler** sözlükte ayrı madde. Normalleştirmeye yalnızca verimizde sık bitişik yazılanlar alındı.

### 10.3 Verimiz bu kurallara uyuyor mu?

Hedef cümlelerde TDK'ye aykırı ve uygun biçim sayıları (aykırı / uygun):

| Kural | GECTurk train | gecturk_train_24k | GPT GEC train | gecturk_dev_2k | gpt_dev | oscar_dev |
| --- | --- | --- | --- | --- | --- | --- |
| Kurum adı + kesme | 833 / 43 | 207 / 12 | 102 / 65 | 11 / 1 | 0 / 1 | 1 / 1 |
| Dil adı + kesme | 50 / 51 | 11 / 5 | 28 / 68 | 1 / 0 | 0 / 0 | 0 / 0 |
| Özel ad + kesme + yapım/çokluk eki | 117 | 20 | 61 | 1 | 0 | 1 |
| yurtdışı / yurt dışı | 63 / 28 | 18 / 10 | 71 / 44 | 2 / 0 | 0 / 0 | 0 / 1 |
| herşey / her şey | 54 / 464 | 10 / 130 | 102 / 324 | 0 / 9 | 0 / 2 | 4 / 0 |
| birşey / bir şey | 40 / 1.087 | 12 / 255 | 54 / 894 | 0 / 15 | 0 / 4 | 3 / 8 |
| 2.'nci / 2'nci | 3 / 124 | 2 / 36 | 1 / 12 | 0 / 2 | 0 / 1 | 0 / 0 |

- **Kurum adındaki kesme** GECTurk'te kural değil alışkanlık: haber dilinde `Üniversitesi'nin` 20 kat daha sık. Hedefler olduğu gibi kalsaydı model aynı yapıyı bir örnekte doğru, uç durum verisinde yanlış diye görecekti.
- **Karar (kullanıcı uç durum denetimini asistana bıraktı):** Bütün eğitim hedefleri `trgec.edgecases.tdk_normalize` ile TDK'ye göre normalleştirilir. Yalnızca bağlama bakmadan kesin söylenebilen kurallar düzeltilir.
- **Resmî doğrulama altınları değişmez.** Normalleştirilmiş kopyaları (`*_tdk`) yalnızca ikincil ölçüm içindir.
- **Bedel:** `gecturk_dev_2k`'nın altınında bu kurallara aykırı yaklaşık 18 yer var. TDK'ye göre düzelten model orada yanlış pozitif alır; precision'da yaklaşık 1 puanlık düşüş beklenir. Test setlerinin altınlarına bakılmadığı için oradaki etkisi bilinmiyor. Raporda bu, "TDK'ye uygun düzeltme ile altın cümlenin alışkanlığı çatışıyor" diye sınırlılık olarak yazılacak.
- **Düzeltme işareti** kılavuzda zorunlu olduğu hâlde bu karara dahil edilmedi (bölüm 3). Organik altınlar onu hiç kullanmıyor; modele eklettirmek organik setlerde doğrudan yanlış pozitif üretir.

## 11. Üretilen setler (2026-12-03)

Komut: `python scripts/prepare_data.py --step sample_v3`. Uç durum kuralları değişirse yalnızca `--step edge_v3` çalıştırılır; GPT GEC'in yavaş süzgeci yeniden koşmaz. Sayılar `data/processed/splits/v3_sample_stats.json` içinde; sızıntı taraması `leakage_v3`: bütün dosyalarda 0 çakışma.

| Dosya | Satır | Not |
| --- | --- | --- |
| `gecturk_train_v3` | 24.000 | 11.785 hatasız; 534 hedef TDK'ye göre düzeltildi |
| `edge_train_12k` | 11.998 | 9.000 hatalı + 2.998 dokunulmaz; hatalıların 885'inde iki, 8'inde üç hata |
| `gpt_train_v3` | 18.000 | 19.759 çift incelendi: 843'ü sözcük düzeyinde yeniden yazma, 916'sı yoğunluk yüzünden elendi |
| `organic_clean_v3` | 6.000 | kullanılmayan GPT GEC hedeflerinden |
| `edge_dev` | 540 | 13 kategori x 30 hatalı + 10 kategori x 15 dokunulmaz |
| `*_tdk` | – | normalleştirmeyle değişen altın: `gecturk_dev_2k` 36, `oscar_dev` 17, `gpt_dev` 4 cümle |

**Taşıyıcılar:** 60.706 temiz cümle; kesmeyle ek almış 1.567 özel ad gövdesi.

### 11.1 GECTurk'ün kural dağılımı (cümle sayısı, 24.000'lik alt küme)

| Kural | v2 (katmanlı) | v3 (üst sınır 2.500) |
| --- | --- | --- |
| `rule_6` bulunma eki ayrı | 5.429 | 2.500 |
| `rule_1` de/da bitişik | 2.094 | 1.056 |
| `rule_12` ünlü daralması | 1.961 | 1.197 |
| `rule_5` kesme + da | 1.769 | 906 |
| `rule_20` yeterlilik fiili | 1.221 | 687 |
| `rule_11` soru eki bitişik | 904 | 2.234 |
| `rule_22` birçok, hiçbir | 610 | 2.057 |
| `rule_23` büyük harf | 516 | 1.824 |
| `rule_2`, `rule_3`, `rule_21`, `rule_19` | 54, 52, 38, 3 | 72, 66, 38, 3 (hepsi) |

- **Sonuç:** Dağılım belirgin biçimde düzleşti. Bedeli, de/da kurallarının (`rule_1`, `rule_5`, `rule_6`) yarıya inmesi.
- **İzlenecek:** Bu kurallar gerçek metinde de en sık hatalar arasında. pilot5'te `gecturk_dev_2k` belirgin düşerse üst sınır yükseltilir (ör. 4.000).

### 11.2 Okuma: üretilen örneklerin denetimi

İlk üretimden kategori başına 4–10 örnek okundu. Aşağıdaki sorunlar düzeltilip setler yeniden üretildi; testler `tests/test_edgecases.py` içinde.

| Görülen | Sorun | Düzeltme |
| --- | --- | --- |
| `Meclis'e -> Meclise`, `Cemiyeti'nin -> Cemiyetinin` | Üretilen "hata" TDK'ye göre doğru biçim (kurum adı) | Kurum listesi genişledi; tek sözcüklü kurum adları (`Meclis`, `Bakanlık`) normalleştiriliyor; `kesme_eksik` yalnızca tek sözcüklü, kurum olmayan özel adlarda |
| `X Pastaneleri'nin -> Pastanelerinin` | İş yeri adı | İyelik ekiyle biten ve önünde büyük harfli sözcük olan adlar kullanılmıyor |
| `Denizli -> Deniz'li` | Şehir adı, Deniz'den türemiyor | Sözcüğün kendisi özel adsa bölünmüyor |
| `Petroleum -> Petrolaum` | Yabancı sözcük | Alıntı kuralı yalnızca Zemberek'in tanıdığı sözcüklerde |
| `n -> f` klavye hatası | q, w, x çıkarılınca sıralar kaymıştı | Klavye sıraları tam; Türkçe olmayan harfler yalnızca üretilmiyor |
| Konuşma dili hatalarının çoğu `bir -> bi` | Çeşitlilik yok | `bir` yalnızca başka aday yoksa ve olasılıkla; payı 500'de 93 |
| `eşkıya` normalleştirmede hata verdi | Python'un büyük-küçük harf duyarsız eşleşmesi ı ile i'yi aynı sayıyor | Duyarsız eşleşme kaldırıldı; küçük ve ilk harfi büyük biçimler açıkça yazılıyor |

Son haliyle okunan örnekler:
- **Kesme işareti eksik:** `Berlin'de -> Berlinde`, `Kazım'ın -> Kazımın`.
- **Gereksiz kesme:** `Fransızlar -> Fransız'lar`, `Kurulunda -> Kurulu'nda`.
- **Sayı eki:** `1925'te -> 1925'de`, `1990'lı -> 1990lı`.
- **Kısaltma eki:** `STK'lerin -> STK'ların`, `TBMM'de -> TBMM'da`.
- **ki eki:** `önümüzdeki -> önümüzde ki`, `Bugünkü -> Bugünki`.
- **Soru eki:** `der misiniz? -> dermisiniz?`.
- **Alıntı kelime:** `saatlerce -> saatlarca`, `idraki -> idrakı`.
- **Bitişik/ayrı:** `koşarken -> koşar ken`, `On sekiz -> Onsekiz`.
- **Yaygın yanlış:** `herkesten -> herkezten`.
- **Konuşma dili:** `düşünüyorum -> düşünüyom`.

Asistanın gözüyle hepsi gerçekçi ve hedefleri TDK'ye uygun.

**Açık kalan:** Kullanıcının `edge_dev`'in 540 cümlesini okuması (görev 03b, adım 4). Okunmadan önce bu setin skoru "doğrulanmamış altın" notuyla raporlanır.

## 12. pilot5 sonuçları (2026-12-03)

Kaggle `trgec-pilot` v7, T4. 6.000 örnek (GECTurk v3 2.400, uç durum 1.200, GPT GEC v3 1.800, organik hatasız 600), 1 epoch, yalnızca düzelt, Mecellem. İki kol: learning rate 2e-4 ve 1e-4; başka her şey aynı. Bellek yüzünden 4x4 grupla eğitildi (etkin 16), 375 adım, kol başına yaklaşık 13 dakika. Loss 0,33 → 0,04 (2e-4) ve 0,44 → 0,04 (1e-4). Her kol tek koşudur; farklı tohumla yinelenmedi. pilot3 ve pilot4 değerleri rapor 04, bölüm 8.1'den ("yalnızca düzelt").

### 12.1 Skorlar (ERRANT-TR `cs`, P / R / F0.5; parantez içinde %95 güven aralığı)

| Set | pilot3 | pilot4 | pilot5, 2e-4 | pilot5, 1e-4 |
| --- | --- | --- | --- | --- |
| `gecturk_dev_2k` | 92,6 / 79,5 / 89,7 (88,1–91,0) | 86,0 / 80,3 / 84,8 (82,9–86,5) | 82,7 / 81,3 / 82,4 (80,5–84,3) | 82,3 / 79,4 / 81,7 (79,6–83,6) |
| `gecturk_dev_2k_tdk` | ölçülmedi | ölçülmedi | 83,5 / 80,4 / 82,8 (81,0–84,7) | 82,8 / 78,3 / 81,9 (79,8–83,7) |
| `gpt_dev` | 88,4 / 68,5 / 83,5 (81,6–85,5) | 87,6 / 81,4 / 86,3 (84,5–88,1) | 86,5 / 82,0 / 85,5 (83,7–87,3) | 85,5 / 81,0 / 84,6 (82,8–86,6) |
| `gpt_dev_tdk` | ölçülmedi | ölçülmedi | 86,7 / 82,0 / 85,7 (83,8–87,5) | 85,7 / 81,0 / 84,7 (82,9–86,7) |
| `oscar_dev` | 82,9 / 73,8 / 80,9 (79,0–82,5) | 60,8 / 81,8 / 64,1 (61,4–66,6) | 59,4 / 81,3 / 62,8 (59,9–65,6) | 58,4 / 80,4 / 61,8 (59,0–64,6) |
| `oscar_dev_tdk` | ölçülmedi | ölçülmedi | 59,8 / 81,2 / 63,1 (60,3–65,9) | 58,7 / 80,3 / 62,1 (59,3–64,8) |
| `edge_dev` | ölçülmedi | ölçülmedi | 90,1 / 84,1 / 88,8 (85,9–91,6) | 88,5 / 82,6 / 87,2 (84,1–90,1) |

Hatasız cümlede değiştirilen oran (pilot3 / pilot4 / pilot5 2e-4 / pilot5 1e-4): `gecturk_dev_2k` %2,6 / %4,2 / %5,8 / %4,9; `gpt_dev_clean` %5,2 / %8,0 / %8,8 / %10,4; `oscar_dev_clean` %26,8 / %60,4 / %62,4 / %65,2. `edge_dev`'in 150 dokunulmaz cümlesinde %2,0 ve %3,3.

- **`edge_dev` altını kullanıcı tarafından doğrulanmadı;** skor bu notla okunmalı.
- TDK kopyaları skoru yalnızca 0,1–0,4 puan değiştiriyor; normalleştirmenin (K31) doğrulama skorlarına bedeli küçük.
- `oscar_dev`'in altını kirli (rapor 04); organik veriyle eğitilen her koşu orada düşük görünüyor. Karar için kullanılmadı.

### 12.2 Learning rate

2e-4, yedi setin hepsinde 0,7–1,6 F0.5 puan önde; aralıklar her yerde örtüşüyor. Hatasız cümledeki değişiklikte yön karışık. 1e-4'ü seçmek için bir kanıt yok: **learning rate 2e-4 kalır.**

### 12.3 Uç durum seti, kategori başına (2e-4; `scripts/summarize_edge.py`)

| Kategori | Tam doğru % | P | R | F0.5 | Dokunulmazda bozma % |
| --- | --- | --- | --- | --- | --- |
| alıntı kelime uyumu | 93,3 | 96,6 | 93,3 | 95,9 | 0 |
| bitişik/ayrı | 76,7 | 82,4 | 93,3 | 84,3 | 0 |
| büyük harf | 76,7 | 82,8 | 80,0 | 82,2 | 6,7 |
| kesme eksik | 66,7 | 95,2 | 66,7 | 87,7 | 0 |
| gereksiz kesme | 46,7 | 88,2 | 50,0 | 76,5 | 6,7 |
| -ki eki | 63,3 | 80,8 | 70,0 | 78,4 | 6,7 |
| kısaltma eki | 80,0 | 96,2 | 83,3 | 93,3 | 0 |
| klavye | 83,3 | 89,7 | 86,7 | 89,0 | yok |
| konuşma dili | 93,3 | 93,5 | 96,7 | 94,2 | yok |
| sayı eki | 86,7 | 96,4 | 90,0 | 95,1 | 0 |
| soru eki | 96,7 | 93,8 | 100,0 | 94,9 | 0 |
| Türkçe karakter | 93,3 | 96,6 | 93,3 | 95,9 | yok |
| sık yanlış | 86,7 | 90,0 | 90,0 | 90,0 | 0 |

Her kategoride 30 hatalı ve (üç geniş kategori dışında) 15 dokunulmaz cümle var; tek bir cümle 3,3 puan eder.

- **Gereksiz kesme:** yanlış 16 cümlenin 8'i kurum adı (`Bakanlığı'nın`, `Lisesi'nin`, `Bankası'nın`): model kesmeyi kaldırmıyor. Eğitimdeki GECTurk ve GPT GEC kaynaklarının çoğunda bu biçim düzeltilmeden geçiyor; 6.000 örnekte uç durum verisi bunu yenemedi.
- **-ki eki:** `arasında ki`, `altında ki`, `yaşta ki` olduğu gibi bırakılıyor. Bağlaç olan "ki" de ayrı yazıldığı için model temkinli.
- **Kesme eksik:** `İsraile`, `Hopada`, `Semihi` kaçırılıyor.

### 12.4 GECTurk neden düştü?

- **Çoğu organik veriden:** pilot3'ten pilot4'e (aynı GECTurk, OSCAR yerine GPT GEC) 89,7 → 84,8. pilot4'ten pilot5'e 84,8 → 82,4; aralıklar örtüşüyor.
- **Kural başına tam doğru cümle, pilot3 → pilot5:** nadir kurallar belirgin arttı (`rule_10` %24 → %64, `rule_24` %18 → %41, `rule_4` %43 → %75, `rule_21` %14 → %57, `rule_22` %61 → %78). de/da kuralları düştü (`rule_1` %56 → %43, `rule_5` %76 → %69, `rule_6` %71 → %68). Hatasız cümle %97,4 → %94,2.
- **Örneklemenin payı:** v3, de/da'yı üst sınırla değil, sıralamayla kesiyor. Kota en nadir kuraldan başlayarak doluyor; sık kurallar sona kalıyor. Üst sınır hiç olmasa bile `rule_1` 1.102'de kalıyor (v2'de 2.014).

Seçenekler (24.000'lik alt kümede kural başına hatalı cümle; yineleme ve sızıntı süzgecinden önceki yaklaşık sayım):

| Seçenek | rule_1 | rule_5 | rule_6 | rule_12 | rule_11 | rule_22 | rule_10 | rule_24 | rule_4 | rule_3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v2 (alt sınır 50, gerisi rastgele) | 2.014 | 1.808 | 5.293 | 2.019 | 908 | 659 | 95 | 193 | 123 | 52 |
| v3 şimdiki (nadir önce, üst 2.500) | 1.053 | 916 | 2.500 | 1.183 | 2.229 | 2.055 | 266 | 583 | 330 | 66 |
| Önerilen: alt 500, üst 3.500 | 2.102 | 1.733 | 3.500 | 2.001 | 1.031 | 757 | 266 | 531 | 330 | 66 |

Önerilen seçenekte önce her kurala 500 cümleye kadar yer açılır (nadir önce), kalan kota rastgele dolar ve hiçbir kural 3.500'ü geçmez. Nadir kuralların bütün örnekleri korunur, de/da v2 düzeyine döner. Bedeli: v3'te 2.000'i aşan `rule_11`, `rule_22`, `rule_23` yaklaşık 750–1.050'ye iner.

**Görülen anlam değişiklikleri:** Model çıktısında az ama ciddi anlam değişiklikleri görüldü: `Olması gereken → Olmaması gereken`, `Bilmeceyi → Bilmecesi`, `Dekonomi → Dekonominin`. Tam eğitimde izlenecek.

### 12.5 TDK denetimi, ikinci bakış

Uç durum hatalarını okurken bazı altınlar şüpheli göründü. TDK "Kesme İşareti" sayfası yeniden okundu (2026-12-03):

- Belli bir kanun kastedildiğinde büyük harfle yazılan sözlere gelen ek kesmeyle ayrılır. Bu yüzden `Anayasa'nın` doğru.
- Kişi adından sonra gelen unvana gelen ek de kesmeyle ayrılır (kılavuzun örneği: `Türk Dil Kurumu Başkanı'na`). Bu yüzden `Dışişleri Bakanı'nın` ve `Belediye Başkanı'na` doğru.
- **Şüpheli kalan:** önünde kişi adı olmayan `Başbakan'ın` (eğitimde 21, `edge_dev`'de 2 cümle) ve kurul adı olduğu için kesmesiz yazılması gereken `Kongre'de` (`edge_dev`'de 1 cümle). Kullanıcı okumasında karar verilecek.

### 12.6 Sonuç ve açık karar

- learning rate 2e-4 kalır.
- GECTurk örneklemesi için öneri: alt 500, üst 3.500 (12.4). Kullanıcı 2026-12-04'te onayladı; uygulama bölüm 13'te.
- Örnekleme değişirse taşıyıcı havuzu (kullanılmayan GECTurk cümleleri) ve dolayısıyla `edge_dev` değişir. Bu yüzden kullanıcı okumayı yeni setle yapmalı.

## 13. GECTurk örneklemesi: alt sınır (2026-12-04)

Kullanıcı 12.4'teki öneriyi onayladı (K10, 2026-12-04 notu).

### 13.1 Ne değişti?

`sampling.capped_sample` artık üç aşamada seçiyor:

1. **Alt sınır:** Hatalı cümleler en nadir kurallarına göre sıralanır. Bir cümle, kurallarından biri henüz 500'e ulaşmamışsa ve hiçbiri 3.500'e ulaşmamışsa alınır.
2. **Rastgele doldurma:** Kalan kota rastgele sırayla dolar; üst sınır burada da geçerli.
3. **Tamamlama:** Kota yine dolmazsa sınır aşılarak tamamlanır. 24.000'lik alt kümede bu aşamaya gerek kalmadı.

Alt sınır verilmezse fonksiyon pilot5'teki alt kümeyi birebir üretir; bu, gerçek havuzda denendi. Böylece pilot5'in verisi yeniden üretilebilir kalır.

### 13.2 Kural dağılımı (24.000'lik alt küme, kural başına hatalı cümle; yineleme ve sızıntı süzgecinden sonra)

| Kural | v2 (pilot4) | v3 (pilot5) | v3 (pilot6) |
| --- | --- | --- | --- |
| `rule_1` (de/da bitişik) | 2.094 | 1.056 | 2.068 |
| `rule_5` | 1.769 | 906 | 1.862 |
| `rule_6` | 5.429 | 2.500 | 3.500 |
| `rule_12` | 1.961 | 1.197 | 1.984 |
| `rule_20` | 1.221 | 687 | 1.336 |
| `rule_11` | 904 | 2.234 | 1.017 |
| `rule_22` | 610 | 2.057 | 768 |
| `rule_23` | 516 | 1.824 | 595 |
| `rule_7` | 343 | 1.249 | 613 |
| `rule_13` | 294 | 1.086 | 670 |
| `rule_8` | 278 | 976 | 689 |
| `rule_24` | 197 | 583 | 533 |
| `rule_4` | 111 | 330 | 330 |
| `rule_10` | 110 | 265 | 265 |
| `rule_3` | 52 | 66 | 66 |
| `rule_21` | 38 | 38 | 38 |

500'ün altında kalan bütün kurallar (`rule_2`, `rule_3`, `rule_4`, `rule_9`, `rule_10`, `rule_15`–`rule_19`, `rule_21`, `rule_25`) havuzdaki örneklerinin hepsiyle girdi; pilot5 ile aynı sayılar. Yeni dağılımda `rule_6` dışında her kural v2'deki sayısını koruyor ya da artırıyor. `rule_1` yalnızca çok az geride (2.094 → 2.068). Hatasız oran değişmedi (%49,1).

### 13.3 Uç durum setleri

- Taşıyıcı havuzu, seçilmeyen GECTurk cümlelerinden oluşuyor; bu yüzden değişti. Taşıyıcı sayısı 60.706'dan 60.536'ya, üretim payı 51.268'e, doğrulama yedeği 9.268'e indi. Kategori kotaları aynen doldu: 9.000 hatalı ve 2.998 dokunulmaz.
- Yeni `edge_dev`'in 540 cümlesinden yalnızca 74'ü pilot5'teki setle ortak. Okuma yeni setle yapılmalı: `outputs/okuma_edge_dev.csv`. Yeri bulunamayan dokunulmaz cümle kalmadı.
- **Sızıntı düzeltmesi:** Sızıntı taraması v3, eğitimdeki bir dokunulmaz cümlenin `edge_dev`'deki bir cümleyle 8 kelimelik ortak dizi paylaştığını buldu. İkisi de aynı haberden; Mehdi Eker'in toprak reformuyla ilgili sözlerini aktarıyorlar. Taşıyıcılar tekilleştirilse de GECTurk'te aynı metinden gelen yakın cümleler bulunuyor. `_build_edge_sets` artık doğrulama setini önce kuruyor (kendi tohumuyla, aynı sonuç), ardından onunla ortak dizi paylaşan üretim taşıyıcılarını atıyor. Bu kez yalnızca bir taşıyıcı atıldı. Tarama temiz.
- GPT GEC ve organik hatasız dosyalar değişmedi; `--step edge_v3` bu adımları yeniden koşmuyor.

### 13.4 Sıradaki: pilot6

`configs/pilot6.yaml`: pilot5 ile aynı ayarlar ve oranlar (6.000 örnek, learning rate 2e-4, tek kol), yalnızca veri yeni. Bakılacaklar:

- **de/da kuralları:** `gecturk_dev_2k`'de `rule_1`, `rule_5` ve `rule_6` pilot5'e göre geri geliyor mu?
- **Nadir kurallar:** `rule_10`, `rule_21` ve `rule_24`'teki kazanç korunuyor mu?
- **Hatasız cümle:** Değişiklik oranı düşüyor mu?

`edge_dev` skoru pilot5 ile doğrudan kıyaslanamaz, çünkü set değişti.

### 13.5 pilot6 sonuçları (2026-12-04)

Kaggle'da sürüm 8 olarak koştu ve 34 dakika sürdü. Eğitim pilot5 ile aynı koşullarda yapıldı: 375 adım, 4×4 grup (bellek yetmeyince pilot5'teki gibi otomatik küçüldü), loss 0,334 → 0,048. Skorlar ERRANT-TR `cs`, F0.5 (parantez içinde %95 güven aralığı):

| Set | pilot3 | pilot4 | pilot5 | pilot6 |
| --- | --- | --- | --- | --- |
| `gecturk_dev_2k` | 89,7 | 84,8 | 82,4 (80,5–84,3) | **84,3** (82,4–86,0) |
| `gecturk_dev_2k_tdk` | – | – | 82,8 | 84,8 |
| `gpt_dev` | 83,5 | 86,3 | 85,5 (83,7–87,3) | 85,2 (83,4–87,0) |
| `oscar_dev` | 80,9 | 64,0 | 62,8 | 62,2 |
| `edge_dev` | – | – | 88,8 (eski set) | 89,3 (86,0–91,9; yeni set) |

Hatasız cümlede değişiklik oranı:
- `gecturk_dev_2k`: %5,8 → %5,5.
- `gpt_dev_clean`: %8,8 → %10,4 (22 → 26 cümle).
- `edge_dev` dokunulmaz: %2,0 → %2,0.
- `oscar_dev_clean`: %62,4 → %64,4.

GECTurk'te kural başına tam doğru cümle oranı (`gecturk_dev_2k`, %):

| Kural | n | pilot3 | pilot4 | pilot5 | pilot6 |
| --- | --- | --- | --- | --- | --- |
| `rule_6` | 417 | 70,7 | 70,0 | 67,6 | 73,1 |
| `rule_12` | 158 | 67,1 | 67,7 | 67,1 | 72,2 |
| `rule_1` | 146 | 56,2 | 47,9 | 43,2 | 49,3 |
| `rule_5` | 121 | 76,0 | 66,1 | 68,6 | 78,5 |
| `rule_22` | 51 | 60,8 | 70,6 | 78,4 | 82,4 |
| `rule_4` | 28 | 42,9 | 67,9 | 75,0 | 75,0 |
| `rule_10` | 25 | 24,0 | 48,0 | 64,0 | 56,0 |
| `rule_24` | 22 | 18,2 | 13,6 | 40,9 | 40,9 |
| `rule_21` | 7 | 14,3 | 42,9 | 57,1 | 57,1 |
| hatasız | 1.000 | 97,4 | 95,8 | 94,2 | 94,5 |
| **toplam tam doğru** | 2.000 | 1.672 | 1.644 | 1.633 | 1.667 |

Yorum:

- **Örnekleme düzeltmesi amacına ulaştı.**
  - de/da kuralları geri geldi. `rule_5` ve `rule_6` pilot3'ü de geçti; `rule_1` hâlâ pilot3'ün yaklaşık 7 puan gerisinde.
  - GECTurk F0.5 1,9 puan arttı. Artış büyük ölçüde recall'dan geliyor: 81,3 → 84,6. Güven aralıkları örtüşüyor, ama kural başına tablo da aynı yönü gösteriyor.
- **Nadir kurallardaki kazanç korundu.** `rule_10`'daki düşüş 2 cümle (n = 25).
- **Diğer setler:** GPT GEC ve OSCAR değişmedi (fark güven aralığı içinde). Bu beklenen bir sonuç, çünkü bu veriler değişmedi.
- **`gpt_dev_clean`'deki artış 4 cümle.** 26 değişikliğin çoğu gerçek düzeltme, çünkü bu setin "hatasız" altınları gerçekte yazım hataları içeriyor: `Yenı → Yeni`, `yanısıra → yanı sıra`, `Trabzondan → Trabzon'dan`, `Bir çok → Birçok`. Anlamı bozan düzeltme az: `Arpad → Arpa`, `tanıdığınızın → tanıdığımızın`. Bu yüzden bu oran aşırı düzeltmeyi olduğundan yüksek gösteriyor; ayrıntı `outputs/eval/gpt_dev_clean_p6_changes.txt`.
- **`edge_dev`:** Yeni setin kategori özetine göre en zayıf iki kategori pilot5'tekiyle aynı. Gereksiz kesmede recall %53,3, özel ada gelen ekte %70. Altınlar kullanıcı okuyana kadar bu skor kesin değil.
- **pilot3 ile kalan fark** (89,7 → 84,3) çoğunlukla pilot4'te, organik veri karışıma girdiğinde ortaya çıktı (12.4). Karşılığında `gpt_dev` 83,5'ten 85,2'ye çıktı ve uç durum yeteneği kazanıldı.

**Sonuç:** Yeni örnekleme kalır. Üçüncü karışım (v3) Kapı B için hazır; yeni bir pilot gerekmiyor.
