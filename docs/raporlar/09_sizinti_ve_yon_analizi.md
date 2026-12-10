# Rapor 09: Sızıntı denetimi ve yön analizi

Tarih: 2026-12-09. Bu rapor kullanıcının dört sorusunu cevaplıyor:

1. Eğitim verisine test setlerinden bir şey sızdı mı?
2. Veride eksik ne var?
3. Üç test setinde yükselmek için hangi yöne gitmeliyiz?
4. Mimari ve matematik açısından ne yapılabilir?

Ölçümlerin hepsi doğrulama setlerinden ve mevcut tahmin dosyalarından geliyor (D1, D2, D2-v4; üretim sınırı 512). Hiçbir model test setlerinde çalıştırılmadı. Test setlerine yalnızca sızıntı taraması için metin karşılaştırmasıyla bakıldı. Kararlar değişmedi: buradaki seçenekler kullanıcının onayını bekliyor.

## 1. Sızıntı denetimi

### 1.1 Yöntem

Projedeki tarama (`prepare_data.py`, `leakage_v3` ve `leakage_v4`) iki katmana bakıyordu:

- **L1:** `normalize_for_match` ile tam eşleşme (Türkçe küçük harf, noktalama yok);
- **L3A:** eğitim cümlesinin 5–8 kelimelik dizilerinin test satırlarında aranması.

Bağımsız denetim iki katman ekledi:

- **L2:** ASCII'ye katlanmış tam eşleşme. ç→c, ğ→g, ı→i, ö→o, ş→s, ü→u dönüşümü yapılır ve tekrarlanan harf teke iner. Test kaynağı Türkçe karaktersiz yazılmışsa ("bugun cok guzel"), eğitimdeki düzeltilmiş hali ancak böyle yakalanır.
- **L3B:** ters yön. 5–7 kelimelik kısa bir test cümlesinin daha uzun bir eğitim cümlesinin içinde geçip geçmediğine bakılır.

Kapsam:

- **Eğitim:** D2-v4'ün yedi dosyası, 74.101 satır. D1 ve D2'nin dosyalarını da içerir.
- **Doğrulama:** yedi set.
- **Test:** film yorumları, OSCAR testi, tweetler.

Betik `sizinti_denetimi.py`. Çalışma 31 saniye sürdü.

### 1.2 Sonuç

| Çift | L1 | L2 | L3A | L3B | Yorum |
| --- | --- | --- | --- | --- | --- |
| Eğitim (7 dosya) × test (3 set) | 0 | 0 | 0 | 1 | Tek eşleşme genel bir kalıp: "emeği geçen herkese sonsuz teşekkürler" (bir GECTurk cümlesinin içinde, bir tweet). Sızıntı değil. |
| Doğrulama (7 set) × test (3 set) | 0 | 0 | 1 | 0 | `oscar_dev_clean`'deki bir satır bir OSCAR test satırıyla 8 kelime paylaşıyor ("selamlar wikiloc dünyadaki gps rotaları…", aynı site metni). Doğrulama eğitime girmediği için sızıntı değil. Emniyet kemeri ayarında bu satır dışarıda bırakılabilir. |
| Eğitim × doğrulama | 0 | 3 | 4 | 1 | `gpt_train_v3`'teki 3 cümle, Türkçe karakter farkıyla, `oscar_dev_clean`'de (2) ve `edge_dev`'de (1) var. Ayrıca `edge_dev_v4` ile bir GECTurk cümlesi 5 kelimelik bir kalıp paylaşıyor ("kime ve neye oy vereceğiz"). Etkisi binde 1–8, skorları değiştirmez. |

**Eğitim verisinde üç test setinden hiçbir cümle yok:**

- tam eşleşmeyle de, Türkçe karakter farkını yok sayan eşleşmeyle de;
- iki yönlü ortak kelime dizisiyle de.

### 1.3 Overfitting ve sızıntının diğer yolları

- **Klasik overfitting:** Eğitim 1 epoch sürdü; her örnek bir kez görüldü. Bu yüzden eğitim loss'u, modelin henüz görmediği örneklerdeki loss'un tahminidir, ezberin işareti değildir. Loss yalnızca cevap tokenlarında hesaplanıyor (`trgec.examples`, istem konumlarında `IGNORE_INDEX`).
- **Doğrulama setlerine uyum:** Pilotlar, K28–K32 ve emniyet kemeri kararları aynı doğrulama setlerinde verildi. Bu, doğrulama skorlarını bir miktar iyimser yapar. Test setleri hiç kullanılmadığı için nihai sayılar bu yanlılıktan arınmış olacak.
- **Ön eğitim:** Mecellem'in yaklaşık 225B tokenlık Türkçe ön eğitimi (rapor 03) web metni içeriyorsa, OSCAR test cümlelerinin hatalı ham hali görülmüş olabilir.
  - Düzeltilmiş altın cümleler webde olmadığı için bu, cevabın sızması değildir.
  - Doğrulanamaz. mT5'in ön eğitimi (mC4) için de aynı durum geçerli. Sınırlılık olarak yazılmalı.
- **Kapı A:** Test setleri yalnızca temel model mT5 ile çalıştırıldı (rapor 02). Tweet dönüşümleri yayımlanmış 79,0'ı yeniden üretmek için o sırada sabitlendi; bizim modellerimizin hiçbir ayarı test sonucuna dayanmıyor.

## 2. D2'nin doğrulama hatalarının yapısı

### 2.1 Düzeltme sınıfları

ERRANT-TR düzeltmeleri, sırayla ilk uyan sınıfa göre ayrıldı:

1. büyük/küçük harf;
2. boşluk;
3. kesme işareti;
4. Türkçe karakter;
5. noktalama;
6. yakın yazım (harf uzaklığı en çok 2 ya da kelimenin üçte biri);
7. uzak sözcük değişimi.

Sayımlar `evaluate.py` ile birebir aynı (örneğin `oscar_dev`: TP 1.853, FP 1.093, FN 361).

"Hiç yapmasa ΔF": o sınıftaki bütün düzeltmeler yapılmasaydı F0.5'in kaç puan değişeceği.

| Sınıf | `gecturk_dev_2k` P / ΔF | `gpt_dev` P / ΔF | `oscar_dev` P / ΔF | `edge_dev` P / ΔF |
| --- | --- | --- | --- | --- |
| Türkçe karakter | 0,90 / −2,1 | 0,95 / −44,1 | 0,84 / −44,7 | 0,92 / −6,2 |
| Yakın yazım | 0,84 / −3,8 | 0,77 / −0,7 | **0,22 / +5,7** | 0,90 / −10,0 |
| Boşluk (bitişik/ayrı) | 0,97 / −24,4 | 0,70 / +0,1 | 0,53 / 0,0 | 0,90 / −3,9 |
| Büyük/küçük harf | 0,88 / −0,5 | 0,84 / −0,7 | 0,41 / +0,9 | 0,89 / −1,0 |
| Kesme işareti | 0,00 / +0,9 (20 FP) | 0,45 / +0,3 | 0,21 / +0,3 | 0,95 / −3,4 |
| Noktalama ekleme | 0 / +0,1 (2 FP) | 0,75 / −0,1 | **0,00 / +1,9** (96 FP) | yok |
| Uzak sözcük değişimi | 0,73 / 0,0 | **0,47 / +0,5** | **0,01 / +1,9** | **0,00 / +1,7** |

- **Uzak sözcük değişimi her sette zararlı.** Model burada kelimeyi başka bir kelimeyle değiştiriyor. "Alışık olduğunuz → Alışıldığınız" bu türden.
- **`oscar_dev`'deki kaybın çoğu altının kapsamından geliyor** (bölüm 3):
  - Yakın yazım düzeltmelerinin (`diyo → diyor`, `bi → bir`) yalnızca %22'si altında var.
  - Altın hiçbir cümleye noktalama eklemiyor.
  - Büyük harf düzeltmelerinin %41'i altında var.
- **GECTurk'teki 20 kesme işareti FP'si K31'in bilinen bedeli.** TDK normalleştirmesi kurum ve dil adlarındaki kesmeyi kaldırıyor (`Türkçe'de → Türkçede`); GECTurk altını kaynak metnin yazımını koruyor. `gecturk_dev_2k` ile `_tdk` sürümü arasındaki 1,5 puanlık farkın kaynağı bu.

### 2.2 Uzunluk

| Kaynak uzunluğu (token) | `oscar_dev` cümle / F0.5 | `gecturk_dev_2k` cümle / F0.5 |
| --- | --- | --- |
| 0–10 | 70 / 76,1 | 919 / 89,2 |
| 11–20 | 194 / 68,1 | 728 / 91,5 |
| 21–40 | 166 / 66,1 | 316 / 93,5 |
| 40'tan uzun | 70 / 62,3 | 37 / 85,4 |

- Uzun satırlarda skor düşüyor. Asıl düşüş, eğitimde neredeyse hiç görülmeyen 40 tokendan uzun girdilerde.
- Eğitim verisi kısa (bölüm 4). OSCAR testindeki satırların %40'ı 48 mT5 tokenından uzun (rapor 02).

**2026-12-10 ek ölçümü: düşüş modelin değil, `oscar_dev` altınının kapsamından geliyor.** D2-v4'ün ham çıktısı, bu kez kelime sayısına göre (ERRANT-TR `cs`; parantez içi %95 aralık):

| Kaynak uzunluğu (kelime) | `oscar_dev` satır / P / R / F0.5 | `gecturk_dev_2k` satır / F0.5 |
| --- | --- | --- |
| 1–10 | 98 / 74,6 / 89,1 / 77,1 | 1.108 / 90,2 |
| 11–20 | 197 / 65,1 / 82,5 / 68,0 | 667 / 92,1 |
| 21–40 | 159 / 62,0 / 84,7 / 65,5 | 208 / 92,2 |
| 41 ve üstü | 46 / 56,2 / 84,3 / 60,2 (51,4–68,3) | 17 / 92,5 |

- **GECTurk'te uzunlukla düşüş yok.** Uzun tek cümle model için sorun değil.
- **`oscar_dev`'de recall sabit, düşen precision.** İç fark hesabıyla (`trgec.postprocess.split_edits`; raporlanan skor değil) modelin düzeltmelerinin altında bulunma oranı:
  - Türkçe karakter sınıfında her dilimde %83–86. Altının güvenilir biçimde kapsadığı sınıfta uzunluk etkisi yok.
  - Noktalama: 158 düzeltmenin hiçbiri altında yok; payı %5,2'den (1–10 kelime) %8,7'ye (41+) çıkıyor.
  - Büyük harf: altında bulunma %69 → %18; payı %5,2 → %11,1.
  - Bitişik/ayrı: %70 → %27.
- **Uzun satırlar ne?** 40 kelimeden uzun 46 satır okundu (asistan; kullanıcı doğrulamadı). Yaklaşık 34'ü tek nefeste yazılmış birkaç cümle (çoğunda nokta yok ya da noktadan sonra boşluk yok), 9'u tek uzun resmi cümle, 3'ü liste ya da ilan. Model bu satırlara nokta ve büyük harf ekliyor; altın eklemiyor.
- **Çok cümleli satırlar** (hedefte noktalama ve büyük harfle sayıldı; noktasız art arda cümleler bu sayıma girmez):
  - Eğitimde zaten var: D2-v4'ün 73.863 satırının 4.527'si (%6,1). 40 kelimeden uzun satır 524 (%0,7).
  - `edge_dev_v4`: çok cümleli 108 satır 92,9; tek cümleli 616 satır 93,2. Fark yok.
  - `edge_dev`: cümle sınırı kategorisi dışındaki çok cümleli 81 satır 82,6 (71,8–92,8); tek cümleli 579 satır 90,1 (86,9–92,7). Aralıklar örtüşüyor.
  - `gpt_dev`: çok cümleli 28 satır 80,6 (74,0–86,4); tek cümleli 472 satır 88,4 (86,6–90,0). Kaçanlar çoğunlukla cümle başı büyük harf (altındaki 24 düzeltmenin %50'si yapılmış) ve noktalama (21 düzeltmenin %57'si).
- **Sonuç:** "uzun girdi açığı" kanıtı zayıf; bölüm 4'teki 1. eksik ve bölüm 7'deki "uzun ve çok cümleli eğitim örnekleri" satırı bu notla okunmalı. İlgili zayıf kategori cümle sınırı (`edge_dev`: 30 satır, R %60, F0.5 69,2). Bunu veriyle zorlamak riskli: film yorumlarının altını yalnızca kural düzeltmelerini sayıyor, tweet protokolü noktalamayı siliyor (bölüm 3).
- Betikler oturum karalama klasöründe (`uzunluk_olcumu.py`, `uzunluk_ek.py`); depoya girmedi.

## 3. Test setlerinin altınları neyi düzeltiyor?

Kaynak makalelerden (2026-12-09'da okundu):

| Set | Altın nasıl üretildi | Sonuç |
| --- | --- | --- |
| Film yorumları (Kara vd. 2023, bölüm 3.4) | Bir alan uzmanı cümleleri "önerilen hata türleri için" (GECTurk'ün 25 kuralı) etiketledi. Cümlelerin yarısı hatasız. Rapor 01'e göre 227 düzeltmenin hepsi kural etiketi taşıyor. | Kural dışı düzeltmeler (Türkçe karakter, yazım hatası, noktalama) M2 scorer'da FP sayılır. |
| OSCAR testi (Ersoy ve Yıldız 2024, bölüm 3.3) | OSCAR GEC'ten rastgele 2.408 cümle seçilip elle düzeltildi. Hata türleri tablosunda SPELL, ORTH ve PUNC var. Yönerge yayımlanmamış. | İnsan altını; kapsamı OSCAR eğitim hedeflerinden geniş olmalı. |
| `oscar_dev` (OSCAR GEC eğitim verisinden) | "Temiz ekleme": elle hazırlanıp deasciifier ve yazım denetleyicisiyle genişletilen yanlış→doğru sözlüğü metne uygulanmış. Yazarların ifadesiyle "kısmen doğru" paralel metin. | Altın çoğunlukla Türkçe karakter ve sözlükteki yazım hatalarını düzeltiyor. **OSCAR testinin yanlı bir vekili.** |
| `gpt_dev` (GPT GEC) | OSCAR GEC'ten örneklenen cümleler ChatGPT'ye düzelttirilmiş. | İnsan altını değil; geniş kapsamlı. |
| Tweetler (Köksal vd. 2020) | Metin düzeltme ve normalleştirme ölçütü. Değerlendirmede çıktıdaki noktalama silinir ve ilk harf büyütülür. | Noktalama skoru etkilemez. Kısaltma ve argo eğitimde zayıf. Makalenin PDF'i okunamadı; yönerge ayrıntısı doğrulanmadı. |

Bu tablonun üç sonucu var:

- **Üç test seti farklı şeyleri ödüllendiriyor.**
  - Film yorumları yalnızca kural düzeltmesini sayıyor.
  - OSCAR testi ve tweetler geniş düzeltmeyi istiyor.

  Tek davranışlı bir model üçünde birden en iyi olamaz. Yayımlanmış modellerin her birinin tek bir sette güçlü olmasının nedeni büyük olasılıkla bu.
- **mT5'in film yorumlarındaki tablosu bu okumayla uyumlu.** 120 FP'si var ve precision'ı %30. Bu FP'lerin bir kısmı büyük olasılıkla kural dışı ama doğru düzeltmeler (doğrulanmadı).
- **`oscar_dev`'e göre ayar yapmak OSCAR testinde zarar verebilir.** Örneğin yakın yazım ya da noktalama düzeltmelerini kısmak, insan altınında doğru sayılacak düzeltmeleri de keser.

Ek olarak, Ersoy ve Yıldız'ın Tablo 4'ünde GECTurk ile eğitilen mT5 de var: film yorumlarında 72,8, OSCAR testinde 18,2, tweetlerde 42,3. Kara vd.'nin Tablo 3'üne göre film yorumlarında:

- NMT: 0,35;
- mGPT (prefix tuning): 0,72;
- sıralı etiketleyici: 0,84.

## 4. Eğitim verisi ile hedef alanlar

Kelime düzeyinde `difflib` farkıyla yaklaşık dağılım (`egitim_profili.py`):

| Dosya | Örnek | Hatasız | Ort. kelime | %95 | 40+ kelime | Türkçe kar. | Yakın yazım | Boşluk | Büyük harf | Kesme | Noktalama ekleme |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `gecturk_train_v3` | 24.000 | %49 | 11,4 | 27 | 228 | %14 | %24 | %56 | %3 | %2 | %1 |
| `edge_train_v3` | 11.143 | %23 | 14,8 | 32 | 194 | %22 | %31 | %21 | %9 | %17 | 0 |
| `edge_train_v3_organik` | 4.758 | %22 | 12,6 | 23 | 0 | %22 | %36 | %25 | %5 | %12 | 0 |
| `gpt_train_v3` | 18.000 | 0 | 10,3 | 15 | 0 | %65 | %21 | %6 | %4 | %1 | %2 |
| `organic_clean_v3` | 6.000 | %100 | 10,2 | 15 | 0 | | | | | | |
| `gecturk_dada_v4` | 4.399 | 0 | 14,7 | 32 | 65 | %7 | %8 | %82 | %1 | %1 | 0 |
| `edge_train_v4_ek` | 5.802 | %22 | 13,2 | 27 | 43 | 0 | %65 | %27 | 0 | %6 | 0 |
| `oscar_dev` (altın) | 500 | 0 | 21,2 | 51 | 46 | %77 | %9 | %8 | %5 | 0 | 0 |

Eksikler:

1. **Uzun ve çok cümleli girdi.**
   - Eğitim örneklerinin ortalaması 10–15 kelime; 40 kelimeyi aşan örnek 74.101 örnekte 530 (%0,7).
   - OSCAR testi uzun web satırlarından oluşuyor. Bölüm 2.2'deki düşüş bununla uyumlu.
   - 2026-12-10 düzeltmesi: bölüm 2.2'nin ek ölçümüne göre o düşüşün çoğu `oscar_dev` altınının kapsamından geliyor. Bu eksiğin kanıtı zayıf.
2. **Alan.**
   - Film yorumu ve sosyal medya dili yok. Organik verinin tamamı OSCAR web metni ve en çok 15 kelime.
   - Tweet kısaltmaları yalnızca D2-v4'te var (500 örnek); D2'de 8 örnek.
3. **Düzeltme kapsamı.** Eğitim modele "her şeyi TDK'ye göre düzelt" diyor. Film yorumlarının altını ise yalnızca kural düzeltmelerini sayıyor.
4. **Hatasız oranı.** D2'de yaklaşık %33. Film yorumlarında bu oran %50, OSCAR testinde %1, tweetlerde %4,5 (rapor 01).

## 5. Matematik: F0.5 neden precision'ı ödüllendiriyor?

F0.5 = 1,25·TP / (1,25·TP + 0,25·FN + FP).

**Marjinal değer.** ∂F/∂P : ∂F/∂R = 4·(R/P)². Bizim çalışma noktalarımızda 1 puan precision, 1 puan recall'dan şu kadar değerli:

- `gecturk_dev_2k`: 4,2 kat;
- `gpt_dev`: 3,6 kat;
- `oscar_dev`: 7,1 kat (P 62,9, R 83,7).

mT5'in OSCAR testinde (P 68,5, R 30,8) bu oran 0,8. Yani mT5 için recall daha değerli, bizim için precision.

**Bir düzeltme grubunu yapmamak ne zaman kazandırır?** t doğru ve f yanlış düzeltmeden oluşan bir grup atılırsa F0.5 ancak şu koşulda artar:

t / (t + f) < 0,8 · F0.5

Eşikler:

- `gecturk_dev_2k`: 0,73;
- `gpt_dev`: 0,71;
- `oscar_dev`: 0,53.

Uzak sözcük değişimleri ve Zemberek'in geçerli saymadığı çıktılar her sette bu eşiğin altında kalıyor. Bölüm 6'daki süzgeçler bu yüzden çalışıyor.

Aynı hesap iki geçişli çıkarım (K25, madde 3) için bir beklenti de veriyor. İkinci geçiş çoğunlukla düzeltme ekler; yani recall'u artırırken precision'ı düşürür. Bizim noktamızda bunun F0.5'e katkısı muhtemelen sıfır ya da eksi. Önceden kayıtlı olduğu için yine ölçülmeli.

## 6. Çıkarım sonrası seçenekler (doğrulamada benzetim)

Hiçbiri yeniden eğitim istemiyor. Mevcut tahmin dosyalarından hesaplandı (`oylama.py`, `zemberek_suzgec.py`, `birlesik.py`).

| Yapılandırma | `gecturk_dev_2k` | `gpt_dev` | `oscar_dev` | `edge_dev` | Üç set ort. |
| --- | --- | --- | --- | --- | --- |
| D2 (bugün) | 91,3 (P 91, R 93) | 88,5 (P 90, R 85) | 66,2 (P 63, R 84) | 89,2 | 81,99 |
| D2 + Zemberek süzgeci | 91,7 | 89,1 | 67,7 | 89,7 | 82,81 |
| D2 + uzak değişim süzgeci | 91,3 | 89,0 | 68,1 | 90,9 | 82,79 |
| D2 + iki süzgeç | 91,6 (P 92, R 91) | 89,5 (P 91, R 83) | 69,6 (P 67, R 83) | 91,1 | 83,59 |
| D2 ∩ D2-v4 (iki adaptörün ortak düzeltmeleri) | 92,7 | 89,4 | 69,5 | 91,4 | 83,88 |
| **D2 ∩ D2-v4 + iki süzgeç** | **92,8** (P 93, R 91) | **90,0** (P 92, R 81) | 72,1 (P 70, R 82) | **91,8** | **84,98** |
| D1, D2 ve D2-v4 oybirliği + iki süzgeç | 93,4 (P 94, R 89) | 89,1 (P 94, R 73) | 74,9 (P 75, R 74) | 92,7 | 85,80 |

- **Zemberek süzgeci:** Düzeltmenin yeni metninde Zemberek'in çözümleyemediği bir sözcük varsa düzeltme geri alınır. İşaretlenen düzeltmelerin büyük çoğunluğu FP: `gecturk_dev_2k`'da 10 FP / 5 TP, `gpt_dev`'de 19 / 8, `oscar_dev`'de 81 / 5, `edge_dev`'de 5 / 3. Bu, Türkçeye özgü bir precision kalkanı.
- **Uzak değişim süzgeci:** Bölüm 2.1'deki "uzak sözcük değişimi" sınıfını yapmaz.
  - Tweetlerdeki kısaltma açılımlarını (`tşk → teşekkürler`) da keser.
  - Uygulanacaksa bilinen kısaltmalar için bir istisna listesi gerekir.
- **İki adaptör uzlaşması:** D2 ve D2-v4'ün ikisinin de yaptığı düzeltmeler tutulur.
  - Dört sette de D2'den iyi.
  - Recall kaybı `gpt_dev`'de 4 puan.
  - Çıkarım iki kat sürer (aynı temel model, iki adaptör).
- **Üçlü oybirliği:** `gpt_dev`'de recall'u 85'ten 73'e düşürüyor. D1'in organik verisi olmadığı için onun itirazı doğru organik düzeltmeleri de siliyor. Recall isteyen OSCAR testi ve tweetler için riskli; önerilmez.

**Sınırlılıklar:**

- **Sayımlar yaklaşık.** Düzeltmeler birleştirilip çıktı ERRANT-TR ile yeniden hizalanmadı; uygulamada birkaç düzeltme farklı bölünebilir.
- **Süzgeçler doğrulama hataları incelenerek tasarlandı.** Bu yüzden kazanç iyimser. Ayarlanmış bir eşik yok, bu riski azaltıyor.
- **`oscar_dev`'deki kazancın bir kısmı altının dar kapsamından geliyor** (bölüm 3). Güvenilir kanıt üç temiz altınlı settir: `gecturk_dev_2k` +1,5, `gpt_dev` +1,5, `edge_dev` +2,6.

## 7. Mimari ve Türkçeye özgü seçenekler

**Ölçülen durum:**

- Mecellem, Qwen3-1.7B'nin mimarisini ve tokenizer'ını kullanıyor (sözlük 151.669) ve yaklaşık 225B token Türkçe sürekli ön eğitimden geçmiş; ön eğitim hukuk ağırlıklı (rapor 03).
- Organik Türkçe metinde kelime başına 2,59 token düşüyor. Aynı metin Türkçe karaktersiz yazılınca 2,78 oluyor. Türkçe harf içeren kelimelerde fark 2,85'ten 3,29'a.
- Kumru'nun Türkçe tokenizer'ı kelime başına 1,81 token kullanıyor (rapor 03). Buna rağmen pilotta Mecellem önde çıktı. Tokenizer kaliteyi belirleyen etken olmadı; hızı etkiliyor.
- Türkçe karakter sınıfında precision zaten yüksek: `gpt_dev`'de 0,95, `oscar_dev`'de 0,84. Karakter düzeyinde bir model bu sınıfta büyük kazanç vaat etmiyor.

| Seçenek | Beklenen etki | Maliyet ve uygunluk |
| --- | --- | --- |
| Zemberek geçerlilik süzgeci (bölüm 6) | Bütün setlerde +0,4 ile +1,5 | Düşük. Yerelde çalışır, bağımlılık zaten var. |
| Uzun girdiyi cümlelere bölerek düzeltme | OSCAR testi ve uzun satırlar; ölçülmedi | Düşük-orta. Kaggle'da `oscar_dev` ile ölçülmeli. Yeni karar ister. |
| Token olasılığına göre düzeltme eşiği | Precision ve recall dengesini tek bir eşikle ayarlar | Orta. Tahminler olasılıklarla yeniden üretilmeli (Kaggle). |
| Uzun ve çok cümleli eğitim örnekleri | Uzun satır açığı (2026-12-10: kanıtı zayıfladı, bölüm 2.2 ek ölçümü) | Yeni eğitim (yaklaşık 4 GPU saati). Kapı B'yi açar. |
| Kapsam talimatı ("yalnızca kural hataları" ya da "bütün hatalar") | Film yorumlarında kural dışı FP'ler | Yeni veri ve eğitim. Kapı B'yi açar, "tek davranış" iddiasını "tek model, iki kip"e çevirir. pilot3'te modelin talimatı bir kapsam işareti gibi kullandığı görülmüştü (rapor 03_pilot, 10.5). |
| Daha büyük Türkçe taban (Mecellem-4B, 8B modeller) | Genel artış beklenir | "Hafif" hedefiyle ve Kapı B ile çelişir. Ancak referans olarak raporlanabilir. |
| Türkçe tokenizer, karakter düzeyi model, tespit ile kapılanan düzeltme | Hız ve morfoloji | Ön eğitim ya da ikinci bir model ister. Bitirme projesi kapsamında değil; gelecek çalışma. |
| LoRA rank, DoRA, aşamalı eğitim (önce sentetik, sonra organik) | Küçük ve belirsiz | Yeni eğitim. Veri artışı genel setlerde doymuş görünüyor (D2 → D2-v4: +10.000 örnek, genel setlerde fark yok). |

## 8. Önerilen sıra ve kullanıcı kararı gerektirenler

1. **Ölçüm.**
   - `oscar_dev`'i emniyet kemeri ayarında tek başına kullanmamak; `gecturk_dev_2k`, `gpt_dev` ve `edge_dev` ile birlikte okumak (görev 04'teki "GECTurk dev ve OSCAR dev üzerinde seç" maddesi buna göre güncellenmeli).
   - İsteğe bağlı: kullanıcının 150–200 `oscar_dev` cümlesini eksiksiz düzeltmesiyle küçük bir insan altını kurmak (02_IS_PLANI'ndaki "kendi etiketlediğimiz set" maddesi).
2. **Çıkarım sonrası precision kalkanı.**
   - Zemberek süzgeci ve uzak değişim süzgeci (kısaltma istisnasıyla) emniyet kemerinin parçası olur. Bunun için K14'e not gerekir.
   - İsteğe bağlı olarak D2 ∩ D2-v4 uzlaşması da eklenir. Bu yeni bir yapılandırmadır ve K25'e not gerekir. D2 mi D2-v4 mü sorusuna üçüncü bir cevap olur: ikisinin uzlaştığı düzeltmeler.

   İkisi de test setleri açılmadan, K32 gibi önceden kayda geçirilmeli.
3. **Önceden kayıtlı teknikler.** İki geçişli çıkarım, boyut merdiveni, nicemleme.
4. **Yeniden eğitim.** Yalnızca kullanıcı Kapı B'yi bilinçli olarak yeniden açarsa: uzun girdi verisi ve kapsam talimatı. Her biri yaklaşık 4 GPU saati ve yeni bir ön kayıt ister.
5. **Raporlama.** Üç test setinin farklı kapsamları ve `oscar_dev`'in yanlılığı sonuç bölümünde açıkça yazılmalı. "Tek modelin üç sette birden en iyi olamaması" bir bulgu olarak sunulabilir.

## Betikler ve çıktılar

Oturum karalama klasöründe; depoya girmedi:

- `sizinti_denetimi.py` ve `sizinti_denetimi.json`
- `tur_uzunluk.py`, `duzeltme_sinifi.py`, `egitim_profili.py`
- `oylama.py`, `zemberek_suzgec.py`, `birlesik.py`
- `token_dogurganligi.py`

Sızıntı denetiminin ASCII katlama katmanı kalıcı olarak `trgec.leakage`'a eklenebilir.
