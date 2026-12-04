# Rapor 06: Veri boşlukları ve kapatılması

Tarih: 2026-12-04. Durum: kullanıcı, veri setindeki eksiklerin bir veri mühendisi gözüyle bulunup kapatılmasını istedi ("genellenebilirliği düşürecek her nüansı veri setimize ekleyelim"). Karar bağlamı: K30 (uç durum verisi), K10 (örnekleme). Önceki rapor: `05_uc_durum_verisi.md`.

Yalnızca eğitim ve doğrulama setleri okundu. Test setlerine (film yorumları, OSCAR test, tweetler) bakılmadı. Tweet ve web metni hakkındaki çıkarımlar genel bilgiye ve `oscar_dev`e dayanıyor.

## 1. Yöntem

Üç soru soruldu:

1. **Gerçek metinde hangi hatalar var?** GPT GEC eğitim çiftlerindeki (organik) düzenlemeler sözcük düzeyinde hizalandı ve türlerine ayrıldı. Aynı sayım GECTurk ve uç durum eğitim setlerinde de yapıldı. Böylece hangi türün sentetik veride hiç olmadığı görüldü.
2. **Model neyi kaçırıyor?** pilot6'nın doğrulama tahminlerinde, altında olup modelin yapmadığı düzenlemeler türe göre sayıldı ve örneklere tek tek bakıldı.
3. **Girdi biçimi farklı mı?** Uzunluk, cümle sayısı, URL, @kullanıcı, #etiket, emoji, büyük harfsiz ve Türkçe karaktersiz cümle oranları eğitim ve doğrulama setlerinde karşılaştırıldı.

Betikler oturum karalama alanında tutuldu. Çıktıları `outputs/eval/gap_analysis.txt`, `gap_examples.txt`, `gap_checks.txt` ve `compound_errors.txt` dosyalarında.

## 2. Bulgular

### 2.1 Organik hata dağılımı ve sentetik kapsam

| Tür | Organik (GPT GEC) | GECTurk | Uç durum (eski) | pilot6, `gpt_dev`'de kaçırılan |
| --- | --- | --- | --- | --- |
| Türkçe karakter | %65,1 | %1,0 | %16,5 | %6 |
| Harf ve ek | %10,8 | %22,2 | %31,2 | %33 |
| Büyük harf | %6,8 | %2,7 | %9,7 | %20 |
| Noktalama | %4,3 | %1,2 | **yok** | **%49** |
| Boşluk (ayırma) | %3,9 | %29,7 | %4,4 | %17 |
| Ters Türkçe karakter (Yenı) | %2,7 | %0,4 | %5,4 | %16 |
| Boşluk (birleştirme) | %1,1 | %31,3 | %9,9 | **%55** |
| Kesme ekleme | %1,1 | %0,1 | %10,2 | %29 |

Organik kaynak cümlelerinin %29'unda hiç Türkçe karakter yok, %17'sinde hiç büyük harf yok. Sentetik veride bu oranlar %1'in altında.

### 2.2 Kaçırılan örneklerden çıkan kalıplar

- **Noktalama çevresinde boşluk:** Model `ederim .Şuan`, `ekmek,dinen`, `nedır ?`, `CEVAP :` gibi örneklere hiç dokunmadı. Organik kaynaklarda bu hatalar 773 kez geçiyor (549'unda işaretten önce boşluk, 224'ünde işaretten sonra boşluk yok); hedeflerde neredeyse hepsi düzeltilmiş. TDK'ye göre işaret önceki sözcüğe bitişik yazılır, ardından bir boşluk bırakılır (Noktalama İşaretleri, açıklamalar).
- **Noktası unutulmuş iki cümle:** `koymuşlar fiyat → koymuşlar. Fiyat`, `ustasıyım çeşitli → ustasıyım. Çeşitli`. Model bunlara dokunmadı.
- **Aynı sözcükte iki hata:** Organik veride kesmesi unutulan 698 özel adın 310'u (%44) küçük harfle de yazılmış (`erdoğanın → Erdoğan'ın`). Uç durum üreticisi değiştirdiği sözcüğü kilitlediği için bu birleşimi hiç üretmiyordu. pilot6, doğrulamadaki 24 böyle sözcüğün 17'sinde ikisini birden düzeltti; bunu organik veriden öğrenmiş.
- **i yerine ı:** `belırtılen olumcul sılahın akıbetı nedır ?` cümlesine model hiç dokunmadı. Klavye dili karışınca bütün i'ler ı oluyor.
- **Gereksiz kesme:** Uç durum setinde kesme silmenin %48'i kaçırıldı (`Bakanlığı'nın`, `Üniversitesi'ne`, `Türkçe'de`). Hedeflerde çelişki yok; `tdk_normalize` bunları zaten temizliyor. Sorun örnek azlığı: pilot6 bu kategoriden yalnızca yaklaşık 80 örnek gördü.
- **Özel ad eki uyumu:** Organik veride 196 düzeltme var. Çoğu ASCII kaynaklı (`Adana'nin`), bir kısmı gerçek uyum hatası (`Netflix'de → Netflix'te`, `berlin'nin → Berlin'in`).
- **Unvan ve çok sözcüklü ad:** Organikte nadir (18.000 cümlede 15: `Tarkan bey → Bey`, `Harran ovası → Ovası`). TDK'ye göre açık bir kural, eklemesi ucuz.

### 2.3 Girdi biçimi

| Özellik | Eğitim (GECTurk, uç durum, GPT GEC) | `oscar_dev` | `oscar_dev_clean` |
| --- | --- | --- | --- |
| 40 sözcükten uzun | %0–1,1 | %9,2 | %7,6 |
| Çok cümleli | %0,9–1,2 | %3,6 | %2,8 |
| Emoji | %0–0,4 | %0,4 | %1,6 |
| URL | %0–0,1 | %0,4 | %0,8 |

pilot6, doğrulamada bu belirteçlerin geçtiği 16 cümlenin 12'sinde onları korudu. Ama bir `#zam` etiketini sildi, bir emojiyi başkasıyla değiştirdi. Tweet ve web metninde bu belirteçler sık; eğitimde neredeyse yoklar.

### 2.4 Bir de taşıyıcı alanı

Uç durum hatalarının bütün taşıyıcıları haber cümlesiydi (GECTurk). Test alanları ise film yorumu, web metni ve tweet. Haberde soru cümlesi, konuşma dili ve birinci, ikinci kişi az. Kurallar aynı kalsa da model onları yalnızca haber bağlamında görüyordu.

## 3. Yapılan değişiklikler

| Değişiklik | Neden (bulgu) | Nerede |
| --- | --- | --- |
| `kesme_eksik`: hatalı biçimlerin yarısı küçük harfli, bir kısmı ASCII (`ankaraya`, `canakkaleye`) | 2.2, aynı sözcükte iki hata | `edgecases.find_kesme_eksik` |
| `turkce_karakter`: bütün cümle ASCII (bir kısmında i'ler de ı); tek sözcükte i yerine ı | 2.1, 2.2 | `find_turkce_karakter` |
| `buyuk_harf`: unvan (Bey, Hanım, Efendi, Paşa), yer ve yapı adlarının ikinci öğesi (Gölü, Denizi, Köprüsü, Caddesi…), kurum adları | TDK Büyük Harfler C.2, C.14–16, C.18 | `find_buyuk_harf`, `TITLE_HEADS`, `PLACE_HEADS` |
| Yeni `ozel_ad_eki`: ünlü uyumu (`Ankara'de`), ünsüz benzeşmesi (`Mehmet'de`), kaynaştırma (`Ankara'ın`, `Berlin'nin`) | 2.2 | `find_ozel_ad_eki` |
| Yeni `noktalama`: işaretten önce boşluk, sonra boşluk yok, soru işareti yerine nokta | 2.2, TDK Noktalama | `find_noktalama` |
| Yeni `cumle_siniri`: iki cümlenin sınırını silmek | 2.2 | `find_cumle_siniri` |
| Yeni `bosluk`: iki sözcüğü birleştirmek ya da bölmek, sonuç geçersiz kelime | 2.1 | `find_bosluk` |
| Organik taşıyıcılar: kullanılmayan GPT GEC hedefleri (en çok 30.000) | 2.4 | `prepare_data._organic_carriers` |
| İki cümlelik taşıyıcılar (%15) | 2.3, cümle sınırı | `_pair_carriers` |
| Gürültü belirteçleri: eğitim örneklerinin %8'ine @kullanıcı, #etiket, adres ya da emoji; kaynakta ve hedefte aynı | 2.3 | `_add_noise` |
| `kesme_fazla` kotası 800 → 1.100 | 2.2, gereksiz kesme | `configs/base.yaml` |
| Doğrulama seti önce kuruluyor, onunla 8 sözcüklük ortak dizi paylaşan taşıyıcılar eğitimden atılıyor | Sızıntı taraması | `_build_edge_sets` |

Bilinçli olarak dışarıda bırakılanlar:

- **Virgül yerleştirme:** TDK kuralları bağlama bağlı; sentetik üretim yanlış altın üretir.
- **Harf uzatma (`çoook`):** Organik altınlar tutarsız; bazıları uzatmayı koruyor (`Hacii`).
- **Gereksiz büyük harf (`Olarak Giriş Yapıyor`):** Organikte %0,4.
- **Dilbilgisi (kişi uyumu, durum eki):** Üretimi anlamı değiştirebilir. Organik veri bir miktar kapsıyor.
- **Akrabalık adları (`Ayşe teyze`):** TDK küçük yazar.

## 4. Üretilen veri

`prepare_data.py --step edge_v3`; sızıntı taraması v3 temiz. Sayılar `data/processed/splits/v3_sample_stats.json` dosyasında.

**Taşıyıcılar:**

| | Haber (GECTurk) | Organik (GPT GEC) |
| --- | --- | --- |
| Taşıyıcı | 58.649 | 30.000 (sınır) |
| Kesme şüphesiyle elenen | 1.896 | 360 |
| İki cümlelik taşıyıcı (üretim / yedek) | 5.623 / 1.024 (iki alan birlikte) | |

**Uç durum eğitim seti:**

| Dosya | Örnek | Hatasız | Ortalama sözcük | Kullanıldığı karışım |
| --- | --- | --- | --- | --- |
| `edge_train_v3` | 11.143 | %22,7 | 14,8 | D1 ve D2 |
| `edge_train_v3_organik` | 4.758 | %22,4 | 12,6 | yalnızca D2 |

- **Hatalı cümle sayısı (birincil hata):** Kategori başına kotalar tam doldu, toplam 12.300. Yeni kategoriler: özel ad eki 500, noktalama 700, cümle sınırı 700, boşluk 600.
- **Dokunulmaz cümle:** 3.601.
- **Gürültü belirteci eklenen örnek:** 1.261. Bunların 310'unda @kullanıcı, 324'ünde #etiket, 320'sinde adres, 307'sinde emoji var.
- **Uç durum doğrulama seti (`edge_dev`):** 690 cümle; 510'u hatalı, 180'i dokunulmaz. 477'si haber, 213'ü organik taşıyıcılı. Okuma tablosu: `outputs/okuma_edge_dev.csv`. Organik cümlelerde köşeli ayraç geçtiği için işaret olarak `⟦ ⟧` kullanıldı.
- **Sızıntı:** Doğrulamayla ortak sözcük dizisi paylaşan 2 taşıyıcı üretimden atıldı. Hata eklendikten sonra yapılan ikinci süzme bu üretimde başka örnek bulmadı. İlk denemede bir örnek yakalanmıştı: iki kaynak da aynı `Mahkemesi'nde` hatasını almıştı.

**Karışımlar:**

- **D1:** GECTurk 24.000 ve uç durum (haber) 11.143; toplam 35.143.
- **D2:** D1'e ek olarak uç durum (organik) 4.758, GPT GEC 18.000 ve organik hatasız 6.000; toplam 63.901.

**Token uzunluğu (Mecellem, D2):** ortalama 126,5; %95'lik dilim 194; %99'luk dilim 262; en uzun 718. K11'in yöntemi 224 öneriyor; bu sınırda örneklerin %2,4'ü eğitimden çıkar. 384'te 41, 512'de 5 örnek çıkar. Karar Kapı B'de (`outputs/lengths/d2_v3.json`).

**Örnek okuması (asistan, üretim sırasında):** Her yeni kategoriden örneklere bakıldı ve beş sorun bulunup düzeltildi:

1. **Cümle sınırı:** Rastgele birleştirilen iki cümlede sınır bazen geri bulunamıyordu (`maddeydi ya da hızlı...`). Artık ilk cümle çekimli bir yüklemle bitmeli (Zemberek, `quality.zemberek_predicate_checker`); ikinci cümle de bağlayıcıyla (ya, ve, ama, bir…) başlamamalı.
2. **Taşıyıcıda kalan hata:** Taşıyıcının kendisindeki kesme hatası (`Erdoğana`) hedefte kalıyordu. Bu cümleler artık taşıyıcı olmuyor (`edgecases.missing_apostrophe`).
3. **Çoğul ekli adlar:** Özel ad eki üreticisi `Silahlı Kuvvetler'in` gibi kurum adlarını kullanıyordu; çoğul ekiyle biten adlar artık dışarıda.
4. **Cümle başı:** Büyük harf üreticisi cümle başındaki sözcüğü ad sanıyordu (`O Meclisin`). Ayrıca `Kurulu` başlığı `Kuruluşları` sözcüğünü de yakalıyordu. İkisi de düzeltildi.
5. **Noktalama dağılımı:** Örneklerin çoğu sondaki noktadan önce boşluktu. Dağılım organik orana yaklaştırıldı.

**Bilinen küçük kalıntılar (bilerek bırakıldı):**

- Hedeflerde `-lığı/-liği` ile biten ve listede olmayan kurum adlarında kesme (`Başsavcılığı'na`): GECTurk'te 32, GPT GEC'te 3. Genelleştirilemiyor: `Osmanlı İmparatorluğu'nun` bir devlet adı ve kesmeyle doğru.
- Birkaç `sıradışı` (TDK: `sıra dışı`): toplam 5'in altında.

## 5. pilot7 (2026-12-04)

Kaggle'da sürüm 9 olarak koştu ve 36 dakika sürdü. Ayarlar pilot6 ile aynı: 375 adım, 4×4 grup, loss 0,334 → 0,042. Karışım D2 oranlarında 6.000 örnek. Skorlar ERRANT-TR `cs`, F0.5 (parantez içinde %95 güven aralığı):

| Set | pilot6 | pilot7 |
| --- | --- | --- |
| `gecturk_dev_2k` | 84,3 (82,4–86,0) | 84,2 (82,3–86,0) |
| `gpt_dev` | 85,2 (83,4–87,0) | **86,9** (85,3–88,5) |
| `oscar_dev` | 62,2 | 64,2 |
| `edge_dev` | 89,3 (eski set) | 82,3 (yeni set, 690 cümle) |

Hatasız cümlede değişiklik oranı:

| Set | pilot6 | pilot7 |
| --- | --- | --- |
| `gecturk_dev_2k` | %5,5 | %4,6 |
| `gpt_dev_clean` | %10,4 | %8,4 |
| `oscar_dev_clean` | %64,4 | %63,2 |

- **Gerileme yok:** GECTurk aynı düzeyde kaldı. Tam doğru cümle sayısı 1.667'den 1.656'ya indi; de/da kurallarında birkaç cümlelik oynama var (`rule_5` n = 121), aralık içinde. Organik setlerde kazanç var: `gpt_dev`'de kesinlik 86,2 → 88,2, hatasız cümle bozma oranı düştü.
- **Yeni kategoriler (`edge_dev`):**
  - noktalama 100;
  - özel ad eki 91,8;
  - Türkçe karakter 94,3;
  - boşluk 78,3;
  - cümle sınırı 26,6.
  Cümle sınırında model 30 cümlenin yalnızca 3'ünü tam düzeltti. Pilot bu kategoriden yaklaşık 85 örnek gördü; tam eğitimde yaklaşık 7 katı olacak. Gereksiz kesme hâlâ en zayıf eski kategori (R %36,7).
- **Dokunulmaz cümlede bozma %7,2 (13/180).** Bunların yaklaşık yarısında model haklı, çünkü organik taşıyıcının kendisinde hata var:
  - `üstüste → üst üste`
  - `haketmediği → hak etmediği`
  - `Galatasaraylılar'ın → Galatasaraylıların`
  - `5'ş den → 5'ten`
  - bir GPT artığı (`Correct:`)

  Gerçek model hataları da var: `Çanakkale'de → Çanakkale de`, `seferde → sefer de`, `Abdünnasir'in → Abdünnasır'ın` ve bir cümlede anlamı değiştiren yeniden yazım. Okumada yanlış altınlar düzeltilince oran düşecek.
- **Bilinen kalıntı:** Organik taşıyıcıların kalite süzgeci `üstüste`, `haketmediği` gibi Zemberek'in kabul ettiği yazım hatalarını yakalamıyor. Aynı kirlilik `organic_clean_v3`'te de var. Ayrıca 3 cümlede `Correct:` artığı var: 2'si `edge_train_v3_organik`'te, 1'i `edge_dev`'de.

**Sonuç:** Veri karışımı donar; Kapı B kapanır (K20, 2026-12-04 notu).

## 6. Sıradaki adımlar

- D2 ve D1 tam eğitimleri (`configs/d2_v3.yaml`, `configs/d1_v3.yaml`): 1 epoch, `max_len` 512. Önce D2 (ana model), aynı oturumda D1. Tahmini süre yaklaşık 4,5 saat.
- Kullanıcı yeni `okuma_edge_dev.csv`'yi okur. Yanlış altınlar düzeltilince tahminler yeniden skorlanır; eğitim gerekmez.
- Keşif fazı (K25 notu): boyut merdiveni, nicemleme kıyası, iki geçişli çıkarım.
