# Rapor 10: Çıkarım sonrası süzgeçler, iki adaptör uzlaşması ve emniyet kemeri

Tarih: 2026-12-10. Kullanıcı yönü seçti: "Önce çıkarım tarafı". Rapor 09'daki benzetimler kesinleştirildi.

Bu rapor neyi kapsıyor:

- Süzgeçler ve uzlaşma koda döküldü: `src/trgec/postprocess.py`, `scripts/postprocess.py`, 11 test.
- Emniyet kemerinin (K14) eşiği tarandı. Token oranlı tanım zararlı çıktı; harf düzeyinde yeni tanım `src/trgec/guard.py`'ye eklendi (3 test).
- Doğrulama setleri ERRANT-TR ile yeniden skorlandı.

Hiçbir model yeniden eğitilmedi ya da çalıştırılmadı; var olan tahminler (üretim sınırı 512) süzüldü. Test setlerine dokunulmadı. Önerilen karar notu (K33) bölüm 5'te; kullanıcı onayı bekliyor.

## 1. Ne yapıldı?

`trgec.postprocess` model çıktısını kaynak cümleye göre kelime düzeyinde düzeltmelere ayırır. Her düzeltme ayrı ayrı tutulur ya da geri alınır. Çıktı, tutulan düzeltmeler kaynağa uygulanarak yeniden kurulur. Düzeltmeler kendi fark hesabımızla çıkarılır; skorlayıcı (ERRANT-TR) sistemin içinde kullanılmaz.

- **Hizalama:** Tokenlar önce harf anahtarına göre eşlenir: küçük harf, noktalama yok, Türkçe karakter ASCII'ye katlanmış. "yarin" ile "Yarın" aynı yerde eşleşir. Böylece bir cümlede hiç aynı kalan token olmasa bile her kelimenin düzeltmesi ayrı çıkar. Bütün düzeltmeler uygulanırsa hipotez aynen geri gelir (testte doğrulandı).
  - Eşit uzunluktaki çok tokenlı bir blok token token bölünür. İstisna, kelimelerin yeniden bölündüğü bloklar: "yada her hangi → ya da herhangi" tek düzeltme kalır.
  - Ölçüt: blokta harfler birleştirilince kalan fark, token token farkların toplamının yarısından azsa blok bölünmez.
  - **Kesin skorlamada bulunan hata:** İlk sürüm bu istisnayı yapmıyordu. Blok kelime kelime bölününce eşleşmeler kayıyordu ("yada → ya", "her → da", "hangi → herhangi"). "her → da" uzak değişim sayılıp geri alınıyor, cümle bozuluyordu.
    - D2'nin `gecturk_dev_2k`'da uzak sayılıp geri alınan 57 düzeltmesinin 48'i altında vardı (precision 0,84; geri almanın işe yaradığı eşik 0,8 × F0.5 ≈ 0,73).
    - Düzeltmeden sonra 18 düzeltme geri alınıyor, 12'si altında var (0,67). Öbür setlerde sayı değişmedi.
    - Bölüm 3'teki sayılar düzeltilmiş sürümle.
  - **Kalan sınırlılık:** SequenceMatcher bazen bir "de"yi uzaktaki başka bir "de" ile eşliyor. O zaman tek bir düzeltme bir ekleme ile bir silmeye bölünüyor ("için de olduğunu kimse'de → içinde olduğunu kimse de"). `gecturk_dev_2k`'da yaklaşık 5 düzeltme; düzeltilmedi.
- **Uzak değişim süzgeci:** Kelime harf düzeyinde en az 3 harf ve üçte birden fazla değişmişse düzeltme geri alınır ("övmüyorum → seviyorum"). Eşik rapor 09'daki sınıflandırmanın eşiği; ayarlanmadı.
  - Uzak sayılmayanlar: büyük harf, bitişik/ayrı yazım, kesme, noktalama ve Türkçe karakter değişikliği.
  - İstisna: kaynakta uç durum üreticisinin listesindeki bir sosyal medya kısaltması varsa ("slm", "tşk", "nbr"; 18 biçim). Karşılaştırma katlanmış biçimde yapılır, Türkçe karaktersiz yazılış da tanınır ("tsk").
  - En az 3 harfli kelime ekleme ya da silme de uzak sayılır.
- **Geçersiz sözcük süzgeci:** Düzeltmenin yeni metninde Zemberek'in çözümleyemediği bir sözcük varsa düzeltme geri alınır.
  - Sözcük geçerli sayılır, eğer kendisi, küçük harfli hali, kesmeden önceki kökü ya da kökün küçük harfli hali geçerliyse.
  - Kullanıcı adı, etiket ve adres atlanır.
  - Örnek: "paylasip → paylaşip". Zemberek "paylaşip"i reddeder, "paylaşıp"ı kabul eder.
  - **Düzeltme:** Rapor 09'u anlatırken verdiğim "Araçın" örneği yanlıştı; Zemberek bu biçimi kabul ediyor.
  - Zemberek konuşma dili biçimlerini de reddeder ("diyo", "gelcem"). Süzgeç bu yüzden yalnızca çıktıya bakar.
- **Uzlaşma:** İkinci bir hipotez verilirse yalnızca ikisinde de bulunan düzeltmeler tutulur. Burada D2 ve D2-v4.

## 2. Emniyet kemeri (K14) taraması

K14'teki kemerin çalışma biçimi: token düzeyinde değişim oranı eşiği aşarsa bütün cümle kaynağa döner. Kemer bir cümleyi geri alınca o cümlenin sayıları (tp, fp, fn) → (0, 0, tp + fn) olur. Bu yüzden etki, `evaluate.py`'nin cümle bazlı sayılarından kesin olarak hesaplandı.

**Token oranlı kemer (K14'teki tanım), D2.** F0.5; parantez içinde geri alınan cümle sayısı:

| Eşik | `gecturk_dev_2k` | `gpt_dev` | `oscar_dev` | `edge_dev` | `gpt_dev_clean` değişiklik |
| --- | --- | --- | --- | --- | --- |
| 0,30 | 85,0 (234) | 45,3 (286) | 41,8 (269) | 86,8 (29) | %4,8 |
| 0,40 | 89,6 (97) | 64,1 (199) | 55,2 (191) | 87,0 (10) | %4,8 |
| 0,50 | 90,7 (35) | 76,7 (123) | 62,3 (113) | 87,1 (8) | %5,2 |
| 0,80 | 91,1 (12) | 87,0 (22) | 65,9 (13) | 89,2 (0) | %5,2 |
| 1,00 | 91,2 (5) | 88,3 (2) | 66,2 (0) | 89,2 (0) | %5,2 |
| kemer yok | **91,3** | **88,5** | **66,2** | **89,2** | %5,2 |

- **Kemer hiçbir eşikte F0.5'i artırmıyor.** D2'nin hataları yereldir; cümleyi baştan yazmıyor.
- **Neden zararlı:** Token oranı kısa cümlelerdeki doğru düzeltmeleri cezalandırıyor. "İsrailmi? → İsrail mi?" oranı 2,0 yapar. "Karnimin altiyani… → Karnımın altı yanı…" da tamamen doğru bir düzeltme ama oranı 1'i aşıyor.
- **Görev 04'teki seçim maddesi** şöyle diyordu: "F0.5'i en çok artıran ya da aşırı düzeltmeyi %5'in altına indiren en gevşek eşik". Bu kural 0,40'ı seçerdi ve `gpt_dev`'de 24 puan kaybettirirdi.

**Harf düzeyinde kemer (öneri).** Karşılaştırma katlanmış harf dizisinde yapılır: büyük/küçük harf, Türkçe karakter, boşluk ve noktalama yok sayılır. Ayrıca çıktı boşsa ya da üretim sınırına dayandıysa kemer devreye girer. D2'de, Levenshtein / kaynağın harf sayısı tanımıyla:

| Eşik | `gecturk_dev_2k` | `gpt_dev` | `oscar_dev` | `edge_dev` |
| --- | --- | --- | --- | --- |
| 0,3 | 91,3 (0) | 88,5 (0) | 66,4 (2) | 89,2 (0) |
| 0,5 | 91,3 (0) | 88,5 (0) | 66,4 (1) | 89,2 (0) |
| 0,7 | 91,3 (0) | 88,5 (0) | 66,4 (1) | 89,2 (0) |

- Doğrulamada neredeyse hiç devreye girmiyor ve zarar vermiyor.
- 0,5'te devreye girdiği tek cümle `oscar_dev`'de üretim sınırına dayanmış bir çıktı; geri alınması skoru 66,2'den 66,4'e çıkarıyor.
- Görevi bir sigorta: model tekrar döngüsüne girerse ya da cümleyi bambaşka bir cümleye çevirirse kaynağı korur. Harf uzatmalı girdilerdeki döngü riski K32'de kemere bırakılmıştı.

### 2.1. Hangi harf oranı?

Üç tanım karşılaştırıldı:

| Tanım | Oran |
| --- | --- |
| `kaynak` | Levenshtein / kaynağın harf sayısı |
| `uzun` | Levenshtein / uzun olan metnin harf sayısı |
| `kayıp` | 1 − LCS / kaynağın harf sayısı: kaynağın harflerinden çıktıda aynı sırayla bulunmayanların payı. Eklemeyi hiç cezalandırmaz. |

Model çıktıları tanımı seçtirmiyor. D2, D2-v4 ve en iyi yapılandırmada (bölüm 3) üç tanım da 0,3–0,7 arasında hiçbir cümlede devreye girmedi. Tek istisna üretim sınırına dayanan cümleler: her modelde `oscar_dev`'de bir cümle.

Bu yüzden tanımlar doğrulama altınlarıyla ve yapay bozuk çıktılarla sınandı. Test setlerine dokunulmadı. Büyük setlerden 600 cümlelik örneklem alındı (sabit tohum).

- **Yanlış alarm:** Kemer (kaynak, altın) çiftinde devreye giriyor mu? Doğru düzeltmede girmemeli.
- **Yakalama:** Altından türetilen üç bozuk çıktıda devreye giriyor mu?
  - **kesik:** altının ilk yarısı; model erken durmuş.
  - **alakasız:** aynı setten başka bir cümlenin altını; model cümleyi baştan yazmış.
  - **ekleme:** altın + başka bir cümle; model düzeltmek yerine devam etmiş ya da cevap vermiş.

Eşik 0,5, beş doğrulama seti. Aralık, setlerin en düşüğü ve en yükseği:

| Tanım | Yanlış alarm | Kesik | Alakasız | Ekleme |
| --- | --- | --- | --- | --- |
| `kaynak` | %0 | %64–73 | %100 | %76–89 |
| `uzun` | %0 | %64–73 | %100 | %46–52 |
| `kayıp` | %0 | %64–73 | %72–84 | %0 |

**`kaynak` seçildi.** İlk akla gelen aday `kayıp`tı, çünkü kısaltma açılımını cezalandırmıyor. Ama eklemeyi hiç yakalamıyor ve uzun bir cümleyle baştan yazılmış çıktıyı da kaçırıyor; harfler seyrek de olsa sırayla eşleşiyor.

**Eşik 0,5.** Altın düzeltmelerde `kaynak` oranı:

| | `gecturk_dev_2k` | `gpt_dev` | `oscar_dev` | `edge_dev` | `edge_dev_v4` |
| --- | --- | --- | --- | --- | --- |
| %99'luk dilim | 0,04 | 0,15 | 0,06 | 0,05 | 0,09 |
| En büyük | 0,08 | 0,18 | 0,12 | 0,09 | 0,27 |

- En büyük değer `edge_dev_v4`'te bir kısaltma açılımı: "Güzel bir konuya değinmişsiniz tşk. → … teşekkürler."
- Eşik 0,3'te de yanlış alarm yok ve yakalama %89–100'e çıkıyor. Ama 0,3 en büyük altın değerine (0,27) çok yakın.
- 0,5 bu değerin neredeyse iki katı. 0,7'de kesik çıktıların ancak %2–7'si yakalanıyor.

**Kısaltma istisnası.** Kısa bir tweette tek bir açılım oranı 1'in üstüne çıkarabilir: "Çok tşk. → Çok teşekkürler." 1,33 verir.

- Bu yüzden bilinen kısaltma açılımları, oran hesaplanmadan önce geri alınır. Liste, uzak değişim süzgecindeki listenin aynısı.
- İstisna oranı yalnızca düşürür. Yukarıdaki sınama istisnasız tanımla yapıldı; yanlış alarm oranı istisnayla da %0'dır.
- Liste artık katlanmış biçimde karşılaştırılıyor, yani Türkçe karaktersiz yazılış da tanınıyor ("tsk" = "tşk"). Tweetlerde bu yazılış yaygın olabilir.
- Bu değişiklik uzak değişim süzgecinin kararını D2 ve D2-v4'ün 16.038 düzeltmesinden 3'ünde değiştirdi; hepsi "tsk → teşekkür". Etkilenen setler yeniden skorlandı (bölüm 3).

**Nerede uygulanır:** Kemer her modelin ham çıktısına, uzlaşmadan ve süzgeçlerden önce uygulanır.

- Bir modelin çıktısı kemere takılırsa, o model bu cümlede kaynak cümleyi önermiş sayılır. Uzlaşmada da cümleye hiç dokunulmaz.
- Kemerin kaçırabileceği iki tür kalıyor: sonuna kısa metin eklenmiş çıktı ve yarısından azı kesilmiş çıktı. Uzak değişim süzgeci bunları kelime düzeyinde yakalar, çünkü en az 3 harfli kelime eklemeyi ve silmeyi uzak sayar.

Kod: `trgec.guard.char_change_ratio` ve `apply_char_guard`; `scripts/postprocess.py --guard 0.5`. Sınama betikleri oturumun geçici klasöründe; sonuçları buraya yazıldı.

## 3. Kesin doğrulama sonuçları

Bütün yapılandırmalarda kemer (0,5) var; "ham" satır yalnızca rapor 07 ile karşılaştırma için.

- Ölçüt: ERRANT-TR `cs`, F0.5.
- Üç set ortalaması K32'deki seçim setleri üzerinden: `gecturk_dev_2k`, `gpt_dev`, `oscar_dev`.
- Aşırı düzeltme: temiz setlerde değiştirilen cümle oranı.
- Taban "D2 + kemer": D2'nin ham çıktısına yalnızca kemer uygulanmış hali.

| Yapılandırma | `gecturk_dev_2k` | `gpt_dev` | `oscar_dev` | Üç set ort. | `edge_dev` | `edge_dev_v4` | `gpt_dev_clean` | `oscar_dev_clean` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| D2 (ham, rapor 07) | 91,3 | 88,5 | 66,2 | 82,0 | 89,2 | 85,1 | %5,2 | %59,2 |
| D2 + kemer (taban) | 91,3 | 88,5 | 66,4 | 82,1 | 89,2 | 85,1 | %5,2 | %59,2 |
| D2-v4 + kemer | 91,6 | 87,8 | 66,2 | 81,9 | 88,4 | **93,2** | %6,4 | %60,8 |
| D2 + süzgeç | 91,7 | 89,7 | 69,2 | 83,5 | 90,4 | 86,3 | %4,8 | %58,0 |
| D2-v4 + süzgeç | 92,1 | 89,0 | 69,1 | 83,4 | 88,7 | **93,8** | %6,0 | %59,6 |
| D2 ∩ D2-v4 | 92,5 | 89,2 | 70,2 | 84,0 | 90,9 | 89,1 | %4,4 | %56,4 |
| **D2 ∩ D2-v4 + süzgeç** | **92,8** | **90,0** | **72,0** | **84,9** | **91,2** | 89,5 | **%4,0** | **%55,6** |

Precision ve recall, üç seçim setinde:

| Yapılandırma | `gecturk_dev_2k` | `gpt_dev` | `oscar_dev` |
| --- | --- | --- | --- |
| D2 + kemer | P 90,8 / R 93,1 | P 89,5 / R 84,5 | P 63,1 / R 83,6 |
| D2 + süzgeç | P 91,7 / R 91,8 | P 91,3 / R 83,7 | P 66,4 / R 83,3 |
| D2 ∩ D2-v4 + süzgeç | P 93,3 / R 90,6 | P 92,3 / R 81,9 | P 69,9 / R 81,5 |

**Eşleştirilmiş bootstrap, D2 + kemer'e göre fark.** F0.5 puanı; parantezde %95 aralık; 2.000 yineleme. Kalın: aralığın tamamı sıfırın üstünde.

| Yapılandırma | `gecturk_dev_2k` | `gpt_dev` | `oscar_dev` | `edge_dev` | `edge_dev_v4` |
| --- | --- | --- | --- | --- | --- |
| D2-v4 + kemer | +0,3 (−0,6 / +1,1) | −0,7 (−1,5 / +0,2) | −0,2 (−1,0 / +0,6) | −0,8 (−2,8 / +1,2) | **+8,1** (+5,9 / +10,4) |
| D2 + süzgeç | +0,4 (−0,0 / +0,9) | **+1,2** (+0,7 / +1,7) | **+2,8** (+2,2 / +3,4) | **+1,2** (+0,2 / +2,5) | **+1,2** (+0,3 / +2,3) |
| D2-v4 + süzgeç | +0,8 (−0,0 / +1,7) | +0,6 (−0,3 / +1,5) | **+2,7** (+1,8 / +3,7) | −0,4 (−2,6 / +1,8) | **+8,7** (+6,3 / +11,2) |
| D2 ∩ D2-v4 | **+1,2** (+0,7 / +1,8) | **+0,7** (+0,2 / +1,3) | **+3,8** (+3,0 / +4,6) | **+1,7** (+0,4 / +3,1) | **+4,0** (+2,5 / +5,6) |
| D2 ∩ D2-v4 + süzgeç | **+1,5** (+0,8 / +2,2) | **+1,5** (+0,8 / +2,2) | **+5,6** (+4,7 / +6,4) | **+2,0** (+0,5 / +3,7) | **+4,4** (+2,7 / +6,1) |

**Birincil adayın (D2 ∩ D2-v4 + süzgeç) öbür sistemlere göre farkı:**

- **D2 + süzgeç'e göre:** `gecturk_dev_2k` +1,0 (+0,5 / +1,6), `gpt_dev` +0,3 (−0,2 / +0,8), `oscar_dev` +2,8 (+2,1 / +3,5), `edge_dev` +0,8 (−0,5 / +2,0), `edge_dev_v4` +3,2 (+1,8 / +4,6).
  - Uzlaşma, süzgeçlerin üstüne `gecturk_dev_2k`, `oscar_dev` ve `edge_dev_v4`'te anlamlı katkı yapıyor.
  - `gpt_dev` ve `edge_dev`'de fark anlamlı değil.
- **D2-v4 + kemer'e göre:** `gecturk_dev_2k` +1,2, `gpt_dev` +2,2, `oscar_dev` +5,8, `edge_dev` +2,8; dördü de anlamlı. `edge_dev_v4`'te ise −3,7 (−5,5 / −2,1), anlamlı biçimde kötü (bölüm 4).

**Sağlamlık.** Setler tek ve çift sıradaki cümlelere bölündü. Birincil adayın D2 + kemer'e göre farkı:

| | `gecturk_dev_2k` | `gpt_dev` | `oscar_dev` | `edge_dev` | `edge_dev_v4` |
| --- | --- | --- | --- | --- | --- |
| Tek / çift yarı | +1,0 / +1,9 | +1,6 / +1,4 | +5,5 / +5,7 | +2,8 / +1,3 | +2,7 / +6,0 |

Kazanç her sette iki yarıda da var.

**Kemer hesabının denetimi.** Bölüm 2'deki taramada kemerin etkisi cümle sayılarından hesaplandı: geri alınan cümlenin sayıları (tp, fp, fn) → (0, 0, tp + fn). Kemerli çıktılar ayrıca gerçekten skorlandı ve iki yol aynı sonucu verdi:

- D2: 66,40 ve 66,40;
- D2-v4: 66,21 ve 66,21.

**Rapor 09'daki benzetimle karşılaştırma.** Benzetim düzeltmeleri ERRANT-TR ile yeniden hizalamadan sayıyordu ve kemer içermiyordu. Setlerde en fazla 0,7 puan sapıyor.

| Yapılandırma | Benzetim (`gecturk` / `gpt` / `oscar` → ort.) | Kesin |
| --- | --- | --- |
| D2 + iki süzgeç | 91,6 / 89,5 / 69,6 → 83,59 | 91,7 / 89,7 / 69,2 → 83,5 |
| D2 ∩ D2-v4 | 92,7 / 89,4 / 69,5 → 83,88 | 92,5 / 89,2 / 70,2 → 84,0 |
| D2 ∩ D2-v4 + iki süzgeç | 92,8 / 90,0 / 72,1 → 84,98 | 92,8 / 90,0 / 72,0 → 84,9 |

Bölme hatası (bölüm 1) düzeltilmeden önceki ilk kesin skorlamada `gecturk_dev_2k` D2 + süzgeç için 90,8, birincil aday için 91,9 çıkmıştı. Benzetimle kesin sonuç arasındaki fark bu hatayı ortaya çıkardı.

## 4. Yorum ve çekinceler

- **Kazanç precision'dan geliyor.** Süzgeçler ve uzlaşma, riskli düzeltmeyi yapmamayı seçiyor.
  - Birincil adayda, tabana göre recall en fazla 2,6 puan düşüyor, precision 2,5–6,8 puan artıyor. Örneğin `gpt_dev`'de P 89,5 → 92,3, R 84,5 → 81,9.
  - F0.5 precision'ı recall'dan 3,6–7 kat değerli sayıyor (rapor 09, bölüm 5). Bu yüzden toplam artıyor.
- **`oscar_dev` kazancı iyimser olabilir.** En büyük kazanç burada (+5,6).
  - Bu setin altını OSCAR GEC'in sözlükle "temiz ekleme" yöntemiyle üretildi ve kısmen doğru (rapor 09, bölüm 3). Sözlükte olmayan düzeltmeleri içermediği için tutucu davranışı ödüllendiriyor.
  - OSCAR testinin altını elle işaretlendi ve kapsamı daha geniş; kazanç orada daha küçük olabilir.
  - Altını temiz olan üç setteki kazanç daha güvenilir kanıt: `gecturk_dev_2k` +1,5, `gpt_dev` +1,5, `edge_dev` +2,0.
- **Uzlaşma, D2-v4'ün yeni kategorilerdeki kazancını kısmen siliyor.** `edge_dev_v4`'te D2-v4 + kemer 93,2, birincil aday 89,5.
  - Recall 93,5'ten 71,1'e iniyor. Bu kategorileri (de/da eki, sosyal medya kısaltması, konuşma dili yazımı) D2-v4 biliyor, D2 bilmiyor. D2 bu düzeltmeleri yapmadığı için uzlaşmada düşüyorlar.
  - Precision 95,6 ile en yüksek.
  - Alternatif D2-v4 + süzgeç. `edge_dev_v4`'te 93,8 ama öbür setlerde geride: `gecturk_dev_2k` 92,1, `gpt_dev` 89,0, `oscar_dev` 69,1, `edge_dev` 88,7. Birincil adayda bunlar 92,8, 90,0, 72,0 ve 91,2; üç set ortalaması 83,4'e karşı 84,9.
  - K32'nin kuralında yeni kategoriler seçimde kullanılmıyordu. Bu nedenle bu fark seçimi değiştirmez, ama sınırlılık olarak raporlanır.
- **Tasarım doğrulamaya bakılarak yapıldı.**
  - Süzgeçlerin hangi düzeltme türlerine yöneleceği, D2'nin doğrulama hataları incelenerek seçildi (rapor 09).
  - Bölme hatası da doğrulama skorlamasında bulunup düzeltildi.
  - Eşikler F0.5'e göre ayarlanmadı: uzak değişim eşiği rapor 09'daki sınıflandırmadan, kemer eşiği altın düzeltmelerin dağılımından geliyor.
  - Kazanç her sette iki yarıda da görülüyor. Yine de doğrulama kazancı iyimser bir tahmin; asıl ölçü test setleri.
- **Aşırı düzeltme azalıyor.** `gpt_dev_clean`'de %5,2'den %4,0'a iniyor. `oscar_dev_clean`'de %59,2'den %55,6'ya.
  - Ama `oscar_dev_clean`'in "temiz" cümlelerinde işaretlenmemiş hatalar var. Örnek: "Başkada yemez.bu nedenle biraz üzgünüz.ama…"
  - Bu yüzden bu oran saf bir aşırı düzeltme ölçüsü değil.
- **Film yorumları ve tweetler için doğrulama verisi yok (K16).**
  - Film yorumlarının altını yalnızca GECTurk hata türlerini kapsıyor; tutucu sistem orada precision kazanabilir.
  - Tweetlerin altını geniş bir normalleştirme; recall kaybı orada daha pahalı olabilir.
  - Kısaltma istisnası ve harf kemeri açılımları korumak için tasarlandı. Listede olmayan bir kısaltmanın açılımını ("msl → mesela") uzak değişim süzgeci yine geri alır.
- **Maliyet.**
  - Birincil sistem aynı taban modelde iki adaptör çalıştırır; çıkarım yaklaşık iki kat sürer. T4'te `edge_dev` için yaklaşık 215 sn yerine 430 sn.
  - Süzgeçler CPU'da çalışır. Zemberek'in ilk yüklemesi yaklaşık 5 sn sürüyor. Yedi doğrulama setinin (4.914 cümle) son işlemi bir yapılandırma için yaklaşık 20 sn.
  - Demo tek adaptörlü D2 + süzgeç ile çalışabilir.

## 5. Önerilen karar notu: K33 (taslak)

Kullanıcı onaylarsa `docs/01_KARARLAR.md`'ye eklenir. Görev 04'teki kemer maddesi de buna göre değişir.

> ### K33. Çıkarım sonrası işlem: yeni emniyet kemeri, süzgeçler ve iki adaptör uzlaşması (ön kayıt)
>
> Tarih: 2026-12-10. Test setleri bu tarihte hiç açılmadı. Ayrıntı: `raporlar/10_cikarim_sonrasi.md`.
>
> - **Karar:** Model çıktısı üç adımda işlenir. Kod `trgec.guard` ve `trgec.postprocess`'te; komut `python scripts/postprocess.py --a <D2> --b <D2-v4> --guard 0.5`.
>   1. **Emniyet kemeri (K14'ün yeni tanımı):** Her modelin ham çıktısına uygulanır. Şu durumlarda o model bu cümlede kaynak cümleyi önermiş sayılır:
>      - çıktı boş;
>      - çıktı üretim sınırına dayanmış;
>      - harf değişim oranı 0,5'i aşıyor. Oran, katlanmış harf dizisinde Levenshtein uzaklığının kaynağın harf sayısına bölümüdür; bilinen kısaltma açılımları sayılmaz.
>   2. **İki adaptör uzlaşması:** Yalnızca D2 ve D2-v4'ün ikisinin de yaptığı düzeltmeler tutulur.
>   3. **İki süzgeç:**
>      - uzak değişim: en az 3 harf ve üçte birden fazla değişen kelime; bilinen kısaltma açılımları hariç;
>      - geçersiz sözcük (Zemberek).
>
>   Eşikler (uzak değişim 3 harf ve 0,34, kemer 0,5) ve kısaltma listesi bu notla donar.
> - **Test setlerinde birer kez ölçülecek yapılandırmalar.** Hepsinde kemer var:
>   - D1, D2 ve D2-v4, ham model olarak (K32'deki üçlü). K14'ün bedel maddesi gereği kemersiz skorları da raporlanır.
>   - D2 + süzgeç: tek adaptörlü sistem.
>   - D2 ∩ D2-v4: uzlaşmanın tek başına katkısı.
>   - **D2 ∩ D2-v4 + süzgeç: birincil sistem.**
> - **Birincil sistem kuralı.** K32'deki iki koşul kullanıldı, taban D2 + kemer. D2 ∩ D2-v4 + süzgeç doğrulamada ikisini de sağlıyor:
>   - üç setin hiçbirinde anlamlı biçimde kötü değil; üçünde de anlamlı biçimde iyi: `gecturk_dev_2k` +1,5, `gpt_dev` +1,5, `oscar_dev` +5,6;
>   - üç set ortalaması 84,9; taban 82,1.
>
>   D2 + süzgeç de iki koşulu sağlıyor (83,5) ama ortalaması daha düşük. Test sonuçlarına göre birincil sistem değiştirilmez; altı yapılandırmanın hepsi raporlanır.
> - **Ana model değişmez (K32).** Tek adaptörlü ana model D2. Birincil sistem yeni bir eğitim değil; D2'nin düzeltmelerini D2-v4 ile denetleyen bir çıkarım düzeni.
> - **Neden:**
>   - Token oranlı kemer doğrulamada her eşikte F0.5'i düşürüyor. Görev 04'teki seçim maddesi 0,40'ı seçerdi ve `gpt_dev`'de 24 puan kaybettirirdi.
>   - Süzgeçler ve uzlaşma, precision'ı düşük düzeltme gruplarını yapmıyor. F0.5'te bu, kaybedilen recall'dan daha değerli.
>   - GPU ve yeniden eğitim gerektirmiyor. Kapı B'de donan model, veri, `max_len` ve epoch değişmiyor.
> - **Bilinçli dışarıda:**
>   - **D1, D2 ve D2-v4 oybirliği.** Benzetimde ortalaması daha yüksekti (85,80). Ama `gpt_dev`'de recall'u 85'ten 73'e düşürüyor, çünkü D1'in organik verisi yok. Recall isteyen OSCAR testi ve tweetler için riskli.
>   - **SequenceMatcher'ın kaymalı eşleşmeleri** (bölüm 1, kalan sınırlılık).
> - **Etkilenen kararlar:**
>   - **K14:** Tanım değişir: token oranı yerine harf oranı ve üretim sınırı, eşik 0,5. Eşik doğrulama F0.5'ine göre seçilmedi, çünkü doğrulamada hiçbir eşik skoru değiştirmiyor. Altın düzeltmelerdeki dağılıma ve yapay bozuk çıktılara göre seçildi (rapor 10, bölüm 2.1).
>   - **Görev 04:** "Emniyet kemeri eşiğini … seç" maddesi kaldırılır; yerine bu not gelir. Kemerli ve kemersiz üretim maddesi kalır.
>   - **K25:** Keşif listesine beşinci madde (çıkarım sonrası işlem) eklenmiş olur. İki geçişli çıkarım (3. madde) yerinde duruyor; denenirse doğrulamada bu boru hattının üstünde ölçülür.
>   - **K32:** Sonuç değişmez, D2 ana model kalır. D2-v4 birincil sistemin parçası olur.
>   - **K16:** Değişmez; bütün seçimler doğrulama setlerinde yapıldı.
> - **Bedel:**
>   - Birincil sistem iki kat çıkarım ister. Demo tek adaptörlü D2 + süzgeç ile çalışabilir.
>   - Süzgeçler D2'nin doğrulama hataları incelenerek tasarlandı. Doğrulama kazancı iyimser bir tahmindir.
>   - En büyük kazanç `oscar_dev`'de; bu setin sözlükle üretilmiş altını tutucu davranışı ödüllendiriyor.
>   - Uzlaşma, D2-v4'ün yeni kategorilerdeki kazancını kısmen siliyor: `edge_dev_v4` 93,2 → 89,5.
>   - Recall en fazla 2,6 puan düşüyor.
>   - Film yorumu ve tweet alanında doğrulama verisi yok (K16); süzgeçlerin oradaki etkisi bilinmiyor.
