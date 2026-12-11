# Rapor 12: QLoRA dışındaki teknikler, Bilge modelleri ve ekip hesapları

Tarih: 2026-12-11. Bu bir araştırma ve öneri raporudur. Hiçbir model eğitilmedi, test setleri açılmadı, karar değişmedi. Bölüm 7'deki öneriler kullanıcı onayını bekliyor.

## 1. Soru

Kullanıcı K34'ün birinci aşamasından sonra şunları sordu:

- QLoRA dışında düz LoRA, tam fine-tuning ("SFT") ya da continued pretraining yapılabilir mi?
- Bu görevde denenmemiş başka neler denenebilir? Hepsi T4'te çalışmalı.
- Ekip arkadaşlarının Kaggle hesapları kullanılabilir mi?
- `bilge.gov.tr`'deki modeller kullanılabilir mi?

## 2. Elimizdeki ölçümler neyi gösteriyor?

Teknik seçmeden önce modelin nerede takıldığına bakmak gerekiyor. Aşağıdaki sayıların hepsi var olan çıktılardan hesaplandı; yeni koşu yok.

**Eğitimin kendisi doymuş görünüyor (rapor 11).**

- learning rate dört kat aralıkta (1e-4, 2e-4, 4e-4) değişti; üç set ortalaması 81,2 / 81,9 / 81,2.
- validation loss ilk 400 adımda 1,50'den 0,09'a indi; 1.200. adımdan sonra 4.617. adıma kadar yatay.
- training loss son %10'da 0,030 civarında.

**Kaybın büyük kısmı kopyalamadan geliyor.**

- NevAI-v1'in eğitim verisinde (D2-v4) hedef cümlelerdeki 884.466 kelimenin 128.347'si kaynaktan farklı: %14,5. Kalan %85,5 aynen kopyalanıyor.
- Kaynağa göre: GECTurk %10,2, uç durum setleri %7–9, GPT GEC %36,1, de/da ek seti %15,8.
- Sonuç: loss düşük ve yatay olsa da bu, zor düzeltmelerin öğrenildiğini göstermez. Rapor 11'deki "loss aynı, F0.5 farklı" gözlemi bununla uyumlu.
- Kayıp yalnızca hedef tokenlarında hesaplanıyor (`run_meta.json`: 9.431.453 tokenın 2.378.696'sı). Talimat ve kaynak cümle kayba girmiyor; bu doğru kurulum.

**Hata nerede kalıyor? NevAI-v1, doğrulama setleri, ERRANT-TR `cs`:**

| Set | precision | recall | F0.5 | Yanlış düzeltme (fp) | Kaçan (fn) |
| --- | --- | --- | --- | --- | --- |
| `gecturk_dev_2k` | 90,8 | 94,7 | 91,6 | 156 | 86 |
| `gpt_dev` | 88,7 | 84,4 | 87,8 | 196 | 285 |
| `oscar_dev` | 62,8 | 84,4 | 66,2 | 1.105 | 346 |
| `edge_dev` | 87,7 | 91,1 | 88,4 | 65 | 45 |
| `edge_dev_v4` | 93,1 | 93,5 | 93,2 | 38 | 36 |

- Beş setin dördünde precision recall'dan düşük ya da ona yakın. F0.5 precision'ı iki kat sayar; yani en çok puan, **yanlış düzeltmeyi azaltmakta**.
- `oscar_dev`'deki 1.105 yanlış düzeltmenin bir kısmı altının eksik olmasından geliyor (rapor 09, bölüm 2.2); hepsi modelin hatası değil.
- Tek adaptörlü süzgeç (rapor 10) bu yönde çalışıyor: `gecturk_dev_2k` 91,6 → 92,1, `gpt_dev` 87,8 → 89,0, `oscar_dev` 66,2 → 69,1, `edge_dev_v4` 93,2 → 93,8.

**Hız ve bellek (NevAI-v1 koşusu, tek T4):**

- 9.431.453 token 14.935 saniyede işlendi: saniyede 631 token, saatte yaklaşık 2,27 milyon token.
- Tepe bellek 8,69 GB (grup 2 × biriktirme 8). Pilotta grup 4 bu modelde belleğe sığmamıştı (rapor 03, bölüm 2).

**Okuma:** Ağırlıkların nasıl güncellendiğini değiştiren teknikler (düz LoRA, tam fine-tuning, DoRA, rank) doymuş olan kısma dokunuyor. Kalan hata üç yerde: organik metinde yanlış düzeltme, eğitim hedeflerindeki gürültü (GPT GEC çiftlerinin %4,2'si; GUNLUK 2026-12-10) ve nadir uç durumlar. Bu projede şimdiye kadarki en büyük kazançlar da veriden geldi: D1 → D2 (organik veri) ve D2 → D2-v4 (`edge_dev_v4`'te +8,1).

## 3. Sorulan üç teknik: düz LoRA, tam fine-tuning, continued pretraining

### 3.1 Önce terimler

- **SFT (supervised fine-tuning):** modele "girdi → doğru çıktı" çiftleri gösterilerek yapılan eğitim. Bizim yaptığımız zaten bu. QLoRA, düz LoRA ve tam fine-tuning, SFT'nin üç ayrı *uygulama biçimi*: hangi ağırlıkların güncellendiği ve tabanın bellekte nasıl saklandığı değişiyor.
  - **Tam fine-tuning:** bütün ağırlıklar güncellenir.
  - **LoRA:** taban dondurulur; yanına eklenen küçük matrisler eğitilir. Bizde 17,4 milyon parametre, toplamın yaklaşık %1'i.
  - **QLoRA:** LoRA'nın aynısı; taban bellekte 4-bit saklanır.
- **Continued pretraining:** SFT'den önceki aşama. Etiketsiz düz metinle "sıradaki kelimeyi tahmin et" eğitimi sürdürülür.
- Bilge sitesindeki "SFT · RLHF" ifadesindeki RLHF, insan tercihleriyle pekiştirme demek. Bizde tercih verisi yok; kapsam dışı.

### 3.2 Düz LoRA (taban 4-bit değil, fp16)

- **T4'te yapılabilir.** `train.py`'de yol hazır: `training.load_in_4bit: false` tabanı fp16 yükler. Bellek tahmini: taban 4-bit'te yaklaşık 1,4 GB, fp16'da yaklaşık 3,4 GB (1,72 milyar benzersiz parametre × 2 bayt). Tepe bellek 8,7 GB'den yaklaşık 11 GB'ye çıkar; T4 15 GB. Tahmindir, Kaggle'da kısa bir denemeyle doğrulanmalı.
- **Kalite için kanıt karışık, fark küçük:**
  - QLoRA makalesi 4-bit'in 16-bit LoRA'yı ve tam fine-tuning'i yakaladığını bildiriyor (LLaMA, MMLU: 53,0 ve 53,1).
  - LoftQ (5 seed) QLoRA'yı 16-bit LoRA'nın biraz gerisinde ölçüyor: BART-large, XSum ROUGE-1 43,29 ve 43,95; Llama-2-7B, GSM8K 35,1 ve 36,9.
  - 2026 tarihli AQLoRA ön baskısı: phi-1.5'te (1,4B, altı seed) fp16 LoRA 74,8, QLoRA 74,7.
  - Okuma: fark göreve göre 0 ile 2 puan arasında. Bizim aradığımız farklar da bu büyüklükte; yani ölçmeden bilinemez.
- **Hız:** bitsandbytes her ileri geçişte 4-bit ağırlığı açıyor. AQLoRA ön baskısı fp16 LoRA'yı V100 kartında QLoRA'dan %17–42 hızlı ölçmüş. T4 için ölçüm bulunamadı.
- **Bize özgü neden:** Yerel CPU çıkarımı tabanı fp32 yüklüyor (`scripts/predict.py`), adaptör ise 4-bit tabanın üstünde eğitildi. Demo bu yüzden eğitimde görülmeyen bir tabanla çalışıyor. Düz LoRA bu farkı ortadan kaldırır. Farkın büyüklüğü ölçülmedi; keşif listesindeki nicemleme kıyası bunu ölçecek.
- **Maliyet:** bir tam koşu (3–4,5 saat) ve tek satırlık yapılandırma.

### 3.3 Tam fine-tuning

Bellek hesabı (aktivasyonlar hariç; parametre başına fp32 ağırlık 4 bayt + fp16 çalışma kopyası 2 + gradyan 4 + AdamW 8 = 18 bayt; 8-bit Adam ile 12 bayt):

| Model | Benzersiz parametre | AdamW | 8-bit Adam | T4'e (15 GB) sığar mı? |
| --- | --- | --- | --- | --- |
| Mecellem / Qwen3-1.7B | 1,72B | 31,0 GB | 20,6 GB | **Hayır** |
| Qwen3-0.6B | 0,60B | 10,7 GB | 7,2 GB | Evet, küçük grupla |

- **İki T4 belleği birleştirmez.** Olağan çok kartlı eğitim (DDP) her karta modelin tam kopyasını koyar.
  - **2026-12-12 düzeltmesi (kullanıcının sorusu üzerine):** bu cümle yalnızca DDP için doğru. Tek bir model, katmanları iki karta bölünerek de yüklenebilir (`device_map`). O zaman bellek toplanır (yaklaşık 2 × 15 GB), ama kartlar sırayla çalıştığı için hız artmaz.
  - Tablodaki sayılarla: AdamW ile 31,0 GB yine sığmaz. 8-bit Adam ile 20,6 GB artı aktivasyonlar kâğıt üstünde sığar. Denenmedi; süresi ölçülmedi.
  - Bedeli: iki kart tek koşuya bağlanır (yan yana ikinci deneme olmaz) ve `run_pilot.py` işi tek karta sabitlediği için kod değişir. Beklenen kazanç küçük (aşağıda: LoRA kazancın ortanca %98'ini yakalıyor).
  - Öneri: rank 64, rank 16'dan anlamlı biçimde iyi çıkarsa denemeye değer; çıkmazsa değmez.
  - Continued pretraining için bu bir şey değiştirmez: oradaki engel bellek değil, işlenebilen metin miktarı (bölüm 3.4).
- **fp16 ağırlıkla tam eğitim güvenilir değil:** küçük güncellemeler yuvarlanıp kayboluyor (Micikevicius vd. 2018); PyTorch'un karma duyarlık aracı fp16 ağırlıkların gradyanlarını işlemeyi reddediyor.
- **Kalite kanıtı:**
  - Biderman vd. 2024 (Llama-2-7B, yaklaşık 100 bin çift, kod görevi): LoRA rank 16 ile 0,358, rank 64 ile 0,417, rank 256 ile 0,498; tam fine-tuning 0,497.
  - O'Neill vd. 2026 (ön baskı; Qwen3-0.6B ve Qwen3-1.7B dahil dokuz model, 5.000 örnek, rank 64): tam fine-tuning 72 karşılaştırmanın 72'sinde daha düşük validation loss veriyor, ama LoRA kazancın ortanca %98'ini yakalıyor.
  - Okuma: tam fine-tuning'in avantajı var ama küçük. Düşük rank'ta fark açılabiliyor.
- **Önceki cevabımın düzeltmesi:** K34'te rank'i, QLoRA makalesine dayanarak ızgaradan çıkarmıştık ("adaptör bütün katmanlardaysa rank sonucu etkilemez"). Biderman'ın sonucu bunun her görevde doğru olmadığını gösteriyor. Rank bizde hiç ölçülmedi.
- **Bizdeki karşılığı:**
  - 1,7B'de tam fine-tuning tek kartta yapılamaz (iki karta bölme seçeneği yukarıdaki düzeltmede). Tek karta sığan yakın seçenek rank'i büyütmek: rank 64, alpha 128 (oran aynı kalır). Öğrenen parametre 17,4 milyondan 69,7 milyona, tepe bellek tahminen 8,7'den 9,5 GB'ye çıkar. Bir tam koşu.
  - 0,6B'de tam fine-tuning yapılabilir. Boyut merdiveni zaten keşif listesinde; 0,75B basamağına "QLoRA" ve "tam fine-tuning" diye iki kol konursa araştırma sorusu 1'e ("model küçüldükçe ne kaybediliyor?") bir cevap daha eklenir: kaybın ne kadarı yönteme, ne kadarı boyuta ait.

### 3.4 Continued pretraining

- **Bunu zaten kullanıyoruz.** Mecellem, Qwen3-1.7B'nin yaklaşık 225 milyar token Türkçe metinle ön eğitimi sürdürülmüş hali (rapor 03). Pilotta aynı mimarideki Qwen3-1.7B'yi GECTurk'te 19, OSCAR'da 10 puan geçti.
- **T4'te anlamlı bir miktar işlenemez.** Ölçülen hız saatte 2,27 milyon token. Haftalık kotanın tamamı iki kartla yaklaşık 136 milyon token eder: Mecellem'in ön eğitiminin on binde altısı.
- **Küçük bütçeli LoRA ön eğitiminin kanıtı olumsuz:**
  - Tipik bütçeler 0,25–20 milyar token.
  - 86,6 milyon tokenla, rank 16: Llama-3.1-8B iyileşti, Llama-3.2-1B genel olarak kötüleşti. Aynı çalışmada düzeltilmemiş metin, modellere yaygın hataları doğru kabul ettirdi (arXiv 2510.22747).
  - Türkçe LoRA ön eğitimi Mistral-7B'nin İngilizce ARC skorunu yaklaşık 50 milyon tokendan sonra 61,5'ten 56,1'e düşürdü (arXiv 2405.04685).
- **Bize özel risk:** Ham web metni yazım hatası içerir. Onunla ön eğitim, modeli hataları olağan saymaya iter; düzeltici için ters yön.
- **Sonuç:** önerilmiyor.

### 3.5 Küçük bayraklar ve araçlar

- **DoRA:** 2026 tarihli bağımsız bir denetim (Lee ve Kim, AACL) yayımlanmış 15 iddiadan yalnızca 2'sinin eşleştirilmiş çok seed'li sınamadan sağ çıktığını, DoRA'nın yedi hücresinin hiçbirinde desteklenen kazanç olmadığını bildiriyor. Hugging Face'in kendi kıyaslamasında eğitim süresi %26 uzuyor.
- **rsLoRA, PiSSA, LoRA+, OLoRA, AdaLoRA, LoRA-GA, VeRA:** learning rate ayarlandığında on yöntem Qwen3-0.6B'de 0,84 puanlık bir aralığa düşüyor (arXiv 2602.04998).
- **NEFTune:** kazancı sohbet kalitesinde ölçülmüş; çıktılar uzuyor ve referansa göre ROUGE-L ile BLEU düşüyor. Kaynağı büyük ölçüde aynen kopyalaması gereken bir görev için ters yön.
- **Unsloth:** son sürümü (2026.12.7) transformers ≤ 5.18.0 istiyor; Kaggle'da 5.24.0'a sabitliyiz (`requirements-kaggle.txt`). Sürümü geri almak, validation loss kaydının ve duman testlerinin yeniden doğrulanması demek. Hız iddiaları yalnızca üreticiden; bağımsız ölçüm bulunamadı. Önerilmiyor.
- **İki T4'ü tek koşuda birleştirmek (DDP):** mümkün, ama tavanı iki bağımsız koşunun toplam hızı. İki koşuyu yan yana çalıştırmak (bugünkü düzen) aynı işi daha az riskle yapıyor.

## 4. Bu görevde denenmemiş, darboğaza uyan teknikler

**Türkçede durum:** Yayımlanmış Türkçe çalışmalar encoder etiketleyici (GECTurk, 2023) ve mT5 (Ersoy ve Yıldız, 2024) kullanıyor. Cetvel (EACL 2026) 33 açık LLM'i ince ayarsız sınadı; en iyisi 46,0 makro-F1. Taramada ince ayarlı bir decoder-only LLM ile Türkçe düzeltme yayını ve 2025–2026'da üç test setimizde yeni skor bildiren çalışma **bulunamadı** (YÖK tez veritabanı taranmadı). Yani aşağıdakilerin hiçbiri Türkçede denenmiş görünmüyor.

Yöntem sınıfımız güncel: MultiGEC-2025 ortak görevinin iki kolunu da Gemma-2-9B'yi 4-bit QLoRA ile (rank 128, 2 epoch, sentetik veri yok) eğiten sistem kazandı (Staruch 2025).

Sıra, önerilen önceliğe göre.

### 4.1 Çıkarımda kopyalama eğilimi (`repetition_penalty` < 1)

- **Ne:** Üretim çağrısına tek parametre. Değer 1'in altındaysa girdide geçen tokenların puanı artar. Kaynak cümle girdide olduğu için model kopyalamaya biraz daha yatkın olur; emin olmadığı düzeltmeyi yapmaz.
- **Kanıt:** Staruch ve Graliński 2026 (ön baskı). Açgözlü kod çözme, ince ayarlı modeller:
  - Qwen3-4B, İngilizce BEA-test, 0,97: precision / recall / F0.5 69,57 / 65,00 / 68,61 → 71,80 / 62,22 / 69,65.
  - Qwen3-4B, Ukraynaca, 0,95: precision 74,16 → 79,86; F0.5 64,27 → 65,01.
  - Gemma-2-9B: F0.5 74,30 → 74,81.
  - İnce ayarlı modellerde kazanç en çok 1,07 puan; en iyi değer modele ve sete göre değişiyor.
  - Benzer fikrin eski biçimi: Sun ve Wang 2022 (BART, 73,8 → 75,0; özel kod çözücü gerektiriyor).
- **Neden uygun:** Darboğazımız precision (bölüm 2). Model ailesi aynı (Qwen3). Çıkarım hızı değişmez, tek adaptör kalır, eğitim gerekmez.
- **Maliyet:** yalnızca çıkarım. Yedi doğrulama seti tek T4'te yaklaşık 0,4 saat; üç değer için 1,2 saat, iki kartla yarısı. Kod: `predict.py`'de bir parametre, `inference.repetition_penalty` ayarı (varsayılan 1,0 bugünkü davranış), bir test.
- **Risk:** recall düşer; uç durumlarda kayıp olabilir. Rapor 10'daki süzgeçlerle aynı hataları hedeflediği için kazançlar toplanmayabilir; birlikte de ölçülmeli. Değer yalnızca doğrulama setlerinde seçilir.

### 4.2 Hedef temizliği (planlıydı; kanıtı güçlü)

- **Kanıt:**
  - Rothe vd. 2021 (cLang-8): gürültülü Lang-8 hedefleri en güçlü modelle yeniden yazılınca T5-base 60,56 / 67,12'den 65,05 / 69,38'e çıkıyor (CoNLL-2014 / BEA-test).
  - Mita vd. 2020: modelin kendi eğitim hedeflerini yeniden yazması 56,1 → 58,8. Gürültülü çiftleri atmak daha kötü sonuç veriyor.
  - Staruch vd. 2025: standart İngilizce eğitim setlerinde en az %4,9–6,0 hatalı etiket.
- **Bizdeki karşılığı:** GPT GEC çiftlerinin %4,2'sinde hedef bir kelimeyi başka bir kelimeyle değiştiriyor (GUNLUK 2026-12-10). Temizlik, çifti atmak değil o düzeltmeyi hedeften geri almak olmalı. `trgec.postprocess`'teki "uzak değişim" sınıflandırması aynı işi model çıktısında zaten yapıyor; eğitim hedeflerine uygulanır.
- **Maliyet:** veri adımı yerelde (CPU), sonra bir tam koşu (yaklaşık 4,6 saat).

### 4.3 Hatasız cümlelerle kısa son aşama

- **Kanıt:** Staruch vd. 2025 (BEA). Son aşamayı "önce yalnızca hatalı cümleler, sonra çok düşük learning rate ile yalnızca hatasız cümleler" diye bölmek, Gemma-2-9B'de BEA-test'i 74,86 / 71,35 / 74,13'ten 79,87 / 68,90 / 77,41'e çıkarıyor. Aynı çalışmada hatasız çift eklemek precision'ı 60,74'ten 71,42'ye yükseltiyor.
- **Uyarılar:** yalnızca İngilizce; LoRA mı tam fine-tuning mi belirtilmemiş; ikinci aşamanın learning rate'i kırılgan (recall 58'den 25'e düşebiliyor).
- **Bizdeki karşılığı:** Karışımın %30,6'sı zaten hatasız cümle. Fark, hatasız cümlelerin en sonda ve düşük learning rate ile gösterilmesi. NevAI-v1'in adaptöründen devam edilir; birkaç yüz adım.
- **Maliyet:** kol başına yaklaşık 15–30 dakika eğitim ve 0,4 saat çıkarım; learning rate kırılgan olduğu için 2–3 kol. `train.py`'ye "hazır adaptörden başla" seçeneği gerekir (bugün yok).
- **Risk:** recall ve uç durum kaybı. 4.1 ile aynı hedefe gidiyor; 4.1 bedava olduğu için önce o denenmeli.

### 4.4 Rank 64 ve düz LoRA

Bölüm 3.2 ve 3.3. İkisi de birer tam koşu; bir oturumda iki kartta yan yana çalışır.

### 4.5 LLM ile yapay hata üretimi

- **Ne:** Organik çiftlerle ters yönde bir model eğitilir (doğru → hatalı). Bu model temiz cümlelere gerçeğe benzeyen hatalar ekler; yeni eğitim çiftleri oluşur.
- **Kanıt:** Luhtaru vd. 2024. Yalnız altın / kural tabanlı sentetik + altın / LLM üretimi + altın: Estonca 67,54 / 68,14 / 69,97; Ukraynaca 72,12 / 72,92 / 74,09; Almanca 74,31 / 75,85 / 76,75. Dil başına 1 milyon üretilmiş cümle, 7B model, dört büyük GPU. Düşük kaynaklı dillerde benzer bulgu: Stahlberg ve Kumar 2024 (Almanca 65,6 → 70,5; Rumence 59,4 → 68,1; 2,5 milyon cümle).
- **Bizdeki karşılığı:** Kural tabanlı sentetik verimiz zaten var. İlgili fark "LLM üretimi eksi kural tabanlı": 0,9–1,8 puan, o da 1 milyon cümleyle. T4'te üretebileceğimiz miktar on binler.
- **Maliyet:** ters yönde eğitim + üretim + tam koşu, yaklaşık bir oturum (8–9 saat); üstüne 1–2 gün kod ve sızıntı denetimi.
- **Sonuç:** kanıt sağlam, ölçeğimizde beklenen kazanç küçük, maliyet en yüksek. Şimdilik önerilmiyor; zaman kalırsa Türkçe için özgün bir katkı olur.

### 4.6 Uzlaşmayı tek modele damıtma

- **Ne:** D2 ve D2-v4'ün ikisinin de yaptığı düzeltmeler (rapor 10: üç set ortalaması 84,9; NevAI-v1 81,9) etiketsiz organik cümlelerde hedef olarak kullanılır; tek adaptör bu hedeflerle eğitilir.
- **Kanıt zayıf:** Tarnavskyi vd. 2022'de topluluk 76,05, topluluğun düzelttiği 1,2 milyon cümleyle ön eğitilen tek model 73,21. Ama aynı modelin damıtılmış veri olmadan koşusu yok; öğrenci öğretmenin hatalarını devralıyor. LLM'lerle kontrollü bir çalışma bulunamadı.
- **Sonuç:** 4.1–4.3 aynı hedefe daha ucuz ve kanıtlı yoldan gidiyor. Yedek.

### 4.7 Aşamalı eğitim (alan içi veri sonda)

- **Kanıt:** Bout vd. 2023 (BART, İngilizce): bütün veri tek aşamada karışık 46,63; alan içi veri sonda 62,2–62,7. GECToR'un üç aşaması 33,2 → 44,4 → 50,3. Kiyono vd. 2019: sentetik veriyi ön aşamada kullanmak (44,5) karıştırmaktan (40,3) iyi.
- **Neden doğrudan taşınmıyor:** Bu çalışmalarda sentetik veri milyonlarca, altın veri küçük ve doğrulama seti altınla aynı alandan. Bizde 74 bin örnek ve üç ayrı alan var; "alan içi" tek bir set değil. Decoder-only LLM'ler için kontrollü karşılaştırma bulunamadı. 4.3 bunun dar ve ucuz bir biçimi.

### 4.8 Düzeltme ağırlıklı kayıp

- **Kanıt:** Junczys-Dowmunt vd. 2018: değişen tokenlara üç kat ağırlık 48,0 → 51,0 veriyor; precision 73,0 → 65,3, recall 20,2 → 27,1. Decoder-only LLM'de düz biçimi bulunamadı. Liang vd. 2025'in tercih kaybı LLaMA-2-7B'de 72,26 → 74,75 veriyor, ama 10 ışınlı olumsuz örnek ve dört ek hyperparameter istiyor.
- **Bizdeki karşılığı:** Kaybın %85,5'i kopyalama olduğu için akla yatkın, ama etkisi recall'u artırıp precision'ı düşürmek. Açığımız precision'da. Önerilmiyor.

### 4.9 Elenenler

- **Çıkarımı yavaşlatan ya da ikinci model isteyenler:** ışın araması, MBR, çoklu örnek oylaması, yeniden sıralama, eleştirmen model. Kullanıcı tercihi tek adaptör ve hız.
- **Karakter ya da bayt düzeyinde modeller (ByT5):** Türkçe aksan geri yüklemede %98,9–99,0 kelime doğruluğu bildirilmiş (Stankevičius vd. 2022). Yeni model ailesi; Kapı B'yi açar.
- **Tercih optimizasyonu ve RLHF:** veri yok, düzenek karmaşık.
- **Cümle yerine düzeltme listesi üretmek** (Kaneko ve Okazaki 2023): 68,2 → 69,1 ve 66,4 → 65,8; K29 ile ters yön.

**Boyut hakkında not (araştırma sorusu 1 için bağlam):** Staruch vd. 2025 aynı düzenekte Qwen2.5-1.5B ile 53,3–54,0, Llama-3.2-3B ile 58,5–59,4, Gemma-2-9B ile 65,8–66,5 bildiriyor (İngilizce, BEA-dev). Model boyutu İngilizcede yaklaşık 12 puan ediyor; hafif model hedefinin bedeli bu büyüklükte olabilir.

## 5. Bilge modelleri (`bilge.gov.tr`)

İncelenen sayfalar: ana sayfa, `acik-modellerimiz/`, `lisans/`, yarışma duyurusu; Hugging Face'te `BILGEM-AI` kuruluşu (2026-12-11). Bilge, TÜBİTAK BİLGEM'in model ailesi. Site, eğitim verisini yaklaşık 1 trilyon kelimelik ham havuzdan seçilmiş 250 milyar token olarak veriyor.

| Model | Ne | Parametre | Bugün indirilebilir mi? | Bizim için |
| --- | --- | --- | --- | --- |
| Bilge-1B-base | Sıfırdan eğitilmiş temel model | yaklaşık 1 milyar | **Hayır.** Sitede "Takipte kalın"; Hugging Face'te yok | Boyut olarak tam hedef aralığımızda; çıkınca pilot adayı |
| Bilge-9B-base | Sıfırdan eğitilmiş temel model, Qwen3 mimarisi | 9,03 milyar | Evet (`BILGEM-AI/Bilge-9B-base`, koşul onayıyla) | Fazla büyük (aşağıda) |
| Bilge-embedding-1B | Vektör dönüşüm modeli (çift yönlü, özel kod) | 1,27 milyar | Evet (`BILGEM-AI/Bilge-embedding-1B`, koşul onayıyla) | Metin üretmez; düzeltici olarak kullanılamaz |
| Bilge-gemma3-27B-translate | Çeviri modeli, Gemma 3 tabanlı | 27 milyar | Evet (Gemma koşulları + ek şartlar) | Kapsam dışı |
| Bilge-gemma3-27B-it | Komut alan model, Gemma 3 tabanlı | 27 milyar | Hayır. Sitede "Takipte kalın"; Hugging Face'te yok | Kapsam dışı |

**Lisans (doğrulandı):** "Tübitak Bilge Community License Agreement" sürüm 1.0 (son güncelleme 2026-12-10). Apache 2.0 üzerine ek hükümler; tanımlayıcısı `bilge-community-1.0`, yani düz Apache-2.0 sayılmıyor.

- İnce ayar, türev model ve dağıtım serbest.
- Türev modelin adı kendi ayırt edici adımızla başlamalı ("NevAI" buna uyar).
- Model kartında ya da "hakkında" sayfasında "Bilge ile geliştirilmiştir" ibaresi ve lisans bağlantısı zorunlu.
- İndirmek için Hugging Face hesabıyla koşulları kabul etmek gerekiyor (`gated: auto`). Bu onayı kullanıcı kendisi verir.

**Bilge-9B-base neden uygun değil:**

- Proje hedefi hafif model (yaklaşık 0,2–2,4B). 9,03B bu aralığın yaklaşık dört katı.
- T4'te tahmini maliyet (ölçüm değil, parametre sayısından oran): Mecellem 2,03B parametreyle epoch başına 4,15 saat sürüyor; 9,03B yaklaşık 4,4 kat hesap ister, yani en az 18 saat. Tek oturum 12 saat. Doğrulama çıkarımı da aynı oranda uzar.
- Bellek: Mecellem grup 2'de 8,69 GB kullanıyor; 9B'de 4-bit ağırlıklar tek başına yaklaşık 5–6 GB. Sığsa bile grup 1 ve gradient checkpointing gerekir, süre daha da uzar.
- Ana modeli değiştirmek Kapı B'yi yeniden açar.

**Bilge-1B-base çıkarsa neden ilginç:**

- Sıfırdan Türkçe öncelikli eğitilmiş ve bizim modelin yarısı boyutunda.
- Site, tokenizer'ın kelime başına 1,4 token harcadığını söylüyor (karşılaştırdığı `cl100k_base` 3). Bizim tokenizer'da bu oran 2,6–2,7 (rapor 03). Doğruysa aynı cümle yaklaşık yarı uzunlukta işlenir: eğitim ve çıkarım hızlanır. **Doğrulanmadı:** tokenizer dosyası koşul onayı olmadan inmiyor; 1B modeli yayımlanmadı.
- Sitenin Türkçe kıyaslamalarında (ortalama) Bilge-1B-base 46,40, Qwen3.5-2B-Base 43,06. Bunlar genel akıl yürütme testleri; yazım düzeltme için bir şey söylemez. Pilotumuzda sıralamayı belirleyen şey Türkçe ön eğitimdi: Mecellem, aynı mimarideki Qwen3-1.7B'yi GECTurk'te 19, OSCAR'da 10 puan geçmişti (rapor 03; istem biçimi farkı yüzünden kesin değil).
- Site modelin "kapsamlı bir son eğitim" istediğini yazıyor. Mecellem de base model; bizim düzenek düz istemle çalışıyor, bu bir engel değil.
- Yapılacak şey, yayımlanınca ikinci aşama pilotun aynısı (6.000 örnek; Mecellem'de 23 dakika eğitim). Ana modeli değiştirmek ayrı bir karardır.

**Not:** Sitede "Ulusal Bilge Yarışmaları 2027" duyurusu var: Bilge-9B ile model geliştirme ve Bilge-embedding ile uygulama geliştirme; başvuruların 2027'nin ilk aylarında açılması hedefleniyor; öğrenciler bireysel ya da takım halinde katılabiliyor; model yarışmasında hesaplama kaynağı desteği planlanıyor. Bu projenin kapsamında değil; veri ve değerlendirme düzeneğimiz oraya taşınabilir.

## 6. Ekip hesapları ve Kaggle kuralları

Kaggle kullanım koşulları (2025-06-22 sürümü, 2026-12-11'de okundu) şunları yasaklıyor:

- Bir kişinin birden fazla hesaba sahip olması, onları denetlemesi ya da onlar altında çalışması. Yaptırım: haber vermeden hesap kapatma.
- Hesabın ya da parolanın başkasıyla paylaşılması.
- Birden fazla kişinin tek hesap altında çalışması.
- Hizmetin üçüncü bir kişi adına ya da yararına kullanılması.

Kaggle'ın belgeleri ise iş birliğini destekliyor: özel bir not defterine ve veri setine görüntüleme ya da düzenleme yetkisiyle ortak eklenebiliyor.

**Bundan çıkan sınır:**

- **Olur:** Ekip arkadaşı, kendi hesabıyla, kendisi çalıştırır. Not defterine ve özel veri setine ortak olarak eklenir; koşu onun kotasından düşer. Bu, Kaggle'ın sunduğu iş birliği özelliğinin olağan kullanımı.
- **Olmaz:** Arkadaşların hesaplarına bizim girmemiz, parolalarını ya da API anahtarlarını (`kaggle.json`) almamız. Bu hem "hesap paylaşımı" hem "birden fazla hesap altında çalışma" maddesine girer; iki hesap da kapanabilir. Claude Code başkasının kimlik bilgisini kullanmaz.
- **Gri alan:** Arkadaş projede gerçekten çalışmıyor, yalnızca kota veriyorsa "üçüncü kişi yararına kullanım" maddesi gündeme gelebilir. Gerçek bir ekip çalışmasıysa sorun görünmüyor. Bu bir hukuk görüşü değil, metnin dikkatli okuması.

**Pratikte nasıl olur:**

1. Depo GitHub'da; not defteri oradan klonluyor. Arkadaş not defterinin kopyasını kendi hesabında açar ya da ortak olarak eklenir.
2. Özel veri seti (`trgec-pilot-veri`) arkadaşla paylaşılır.
3. Arkadaş `PARALLEL_RUNS` satırlarını bizim verdiğimiz gibi bırakır, "GPU T4 x2" seçip çalıştırır.
4. Bitince çıktı dosyasını (`pilot_outputs.zip`) indirip iletir. Skorlama yerelde aynı betiklerle yapılır.

**Karşılaştırılabilirlik:** Aynı platform, aynı donanım (T4), aynı depo sürümü ve aynı veri kullanıldığı için koşular bizimkilerle karşılaştırılabilir. Not defteri her koşuda depo sürümünü ve kütüphane sürümlerini günlüğe yazıyor; fark varsa raporda belirtilir.

**Rapora yazılacak:** Hesaplamanın bir kısmı ekip arkadaşlarının hesaplarında yapıldıysa bitirme raporunda açıkça belirtilmeli. `CLAUDE.md` projeyi tek kişilik olarak tanımlıyor; ekip varsa bu satır kullanıcı onayıyla güncellenir.

## 7. Öneri (2026-12-11; madde 0–2 K35 ile ön kayda alındı, bkz. bölüm 8)

**Özet:** Kalan hata precision'da ve veride. Önce oraya giden ucuz ve kanıtlı teknikler; sonra kullanıcının sorduğu iki yöntem için birer kontrol koşusu.

| Sıra | Ne | Tür | Kaggle süresi | Beklenti (ölçüm değil) |
| --- | --- | --- | --- | --- |
| 0 | K34 aşama 2: seed tekrarı ve 2 epoch (hazır, onay bekliyor) | eğitim | yaklaşık 9 saat | Gürültü ölçüsü. Onsuz 1 puanın altındaki hiçbir fark yorumlanamaz |
| 1 | Çıkarımda kopyalama eğilimi: `repetition_penalty` 0,90 / 0,95 / 0,97 (4.1) | yalnızca çıkarım | yaklaşık 1 saat | precision artar; F0.5'te 0–1 puan |
| 2 | Kapasite ve nicemleme oturumu: kart 1 düz LoRA, kart 2 rank 64 (3.2, 3.3) | eğitim | yaklaşık 5 saat | Büyük olasılıkla anlamlı fark yok. Değeri: iki soruya ölçümle cevap, düz LoRA'nın hızı ve demo ile uyumu |
| 3 | NevAI-v2 verisi: hedef temizliği (4.2) | veri + eğitim | yaklaşık 5 saat | Organik metinde precision kazancı |
| 4 (isteğe bağlı) | Hatasız cümlelerle kısa son aşama (4.3) | eğitim | yaklaşık 1,5 saat | Madde 1 yetmezse |
| 5 (isteğe bağlı) | 0,6B'de tam fine-tuning, boyut merdiveninin ikinci kolu (3.3) | eğitim | 2–3 saat | Araştırma sorusu 1'e ek cevap |

- Madde 0–3 toplam yaklaşık 20 saat oturum; 4 ve 5 ile yaklaşık 25. Haftalık kota 30 saat.
- **Seçim kuralı:** K34'teki üç koşulun aynısı (üç set ortalamasında en az 1 puan ve seed farkından büyük; farkın aralığı sıfırın üstünde; beş setin hiçbirinde anlamlı kayıp yok). Madde 1'de taban NevAI-v1'in ham çıktısıdır.
- **Madde 3 için ölçüm uyarısı:** `gpt_dev`'in altını eğitim verisiyle aynı kaynaktan, yani aynı gürültüyü taşıyor. Temizlenen düzeltmeler orada "kaçan düzeltme" sayılır. Aynı temizlik `gpt_dev` altınına da uygulanmış bir kopyayla birlikte raporlanmalı; bu kopya ön kayıtta tanımlanır.
- **Sonra:** kazananlar tek yapılandırmada birleştirilir (NevAI-v2), bir kez eğitilir ve test setlerinde bir kez ölçülür (K25).
- **Ekip hesaplarıyla:** madde 0 ile madde 2 aynı gün iki ayrı hesapta çalışabilir (bölüm 6'daki sınırlarla).

**Önerilmeyenler:** continued pretraining; 1,7B'de tam fine-tuning; Bilge-9B'ye geçiş; yapay hata üretimi (şimdilik); DoRA, NEFTune ve Unsloth; çıkarımı yavaşlatan yöntemler.

**Dürüst sınır:** Bu paketten beklenen kazanç büyük değil. Tek adaptörlü süzgeç (rapor 10) üç set ortalamasını 81,9'dan 83,4'e çıkarıyor; madde 1 ve 3 aynı yönde çalıştığı için kazançlar toplanmayabilir. Tahminim, hepsiyle birlikte doğrulama ortalamasında 1–3 puan. Hedefe uzaklığımızı test setleri açılmadan bilmiyoruz.

**Karar etkisi (onay verilirse):**

- **K25:** keşif listesine yeni maddeler girer (çıkarımda kopyalama eğilimi; düz LoRA ve rank; hedef temizliği). Liste K32 ve K34 ile beş maddeye çıkmıştı. Her ek karşılaştırma, doğrulama setlerine fazla uyum riskini büyütür; koruma, ön kayıtlı kural ve tek seferlik test ölçümüdür.
- **K20 (Kapı B):** `load_in_4bit`, `lora_r` ve çıkarım ayarı donmuş ayarlardır; K34'teki gibi yalnızca bu denemeler için açılır.
- **K34:** "rank ızgarada yok" gerekçesi güncellenir (bölüm 3.3).
- **Araştırma sorusu 2:** önerilen hiçbir teknik test alanlarından (film yorumu, tweet) metin kullanmıyor; "görülmemiş alan" iddiası korunur.
- Her madde için K34'teki gibi ön kayıt yazılır. **2026-12-12:** madde 1 ve 2 için K35 yazıldı (kullanıcı "başlayalım" dedi; koşu onayı ayrıca). A grubunun kuralında 1 puan eşiği yok; nedeni K35'te. Madde 3 (hedef temizliği) ayrı ön kayıtla donacak.

## 8. 2026-12-12 ekleri

Kullanıcı "başlayalım" dedi; K35 ön kaydı yazıldı. Koşudan önce yapılan okumalar ve yerel denemeler burada. Model eğitilmedi, test setlerine dokunulmadı.

### 8.1 Kopyalama eğilimi makalesi baştan sona okundu

Önceki bölümlerde yalnızca özeti doğrulanmıştı. Gövdeden çıkanlar (Staruch ve Graliński 2026):

- **Araç ve ayar:** vLLM 0.9.1; temperature 0 (açgözlü kod çözme), beam search yok. Ayar hem istemdeki hem o ana kadar üretilen tokenları kapsıyor; puan artıysa bölünüyor, değilse çarpılıyor. Bizim uygulamadaki hesap aynı.
- **Modeller:** Qwen3-4B, Gemma2-9B, EuroLLM-22B; her biri üç kurulumda (yalnızca talimat; ince ayar ve talimat; ince ayar, talimatsız). İnce ayar tam fine-tuning: learning rate 5e-6, grup 16, 1 epoch, A100 kartlar.
- **Denenen değerler:** 0,90 / 0,95 / 0,97 / 0,99 / 1,00 / 1,01 / 1,03 / 1,05 / 1,10.
- **Bulgu (Tablo 3):** üç ana setteki 27 hücrenin hepsinde en iyi F0.5 1'in altında. İnce ayarlı kurulumlarda en iyi değer 0,95–0,99 arasında (çoğunlukla 0,97–0,99) ve kazanç küçük: en çok +1,07. İnce ayarsız modellerde kazanç büyük: en çok +7,20.

  | Qwen3-4B, ince ayar ve talimat | En iyi değer | F0.5 farkı | precision farkı |
  | --- | --- | --- | --- |
  | BEA-test (İngilizce) | 0,97 | +1,04 | +2,23 |
  | Falko-MERLIN (Almanca) | 0,99 | +0,07 | +0,47 |
  | UA-GEC (Ukraynaca) | 0,95 | +0,74 | +5,70 |

- **Eğri düz:** en iyi değerin çevresinde F0.5 az değişiyor; asıl değişen precision ile recall'un payı. Makale değeri F0.5'e göre seçmiyor ve "her model ve set için ayrıca seçilmeli" diyor.
- **Uç değerler:** 0,97–1,03 aralığının dışında precision ve recall birlikte düşebiliyor.
- **Boyut:** makale aynı ailenin farklı boyutlarını karşılaştırmıyor.
- **Sonuç:** tarama değerleri 0,99 / 0,97 / 0,95 / 0,90 oldu. Bölüm 7'deki tabloda 0,90 / 0,95 / 0,97 yazıyordu; ince ayarlı modellerde en sık kazanan 0,99 eklendi.

### 8.2 Uygulama: hazır ayar yerine `trgec.decoding.CopyBias`

- Mecellem'de dolgu tokenı ile cevabı bitiren token aynı: `<|endoftext|>` (kimlik 151643; yerelde tokenizer'dan okundu).
- transformers'ın `repetition_penalty` ayarı dolgu tokenlarını da "görülmüş" sayıyor. Toplu çıkarımda kısa cümleler soldan dolguyla uzatıldığı için, dolgu alan satırlarda "cevabı bitir" kararı da kayırılırdı. Çıktı, cümlenin hangi grupla işlendiğine bağlı olurdu ve tek cümle işleyen demoyla aynı çıkmazdı. vLLM dolgu kullanmadığı için makalede bu etki yok.
- `CopyBias` aynı hesabı yapar; dolgu ve durma tokenlarına dokunmaz.
- 13 test (`tests/test_decoding.py`): hesap beş değerde hazır ayarla aynı; sonuç dolgudan bağımsız; küçük bir modelde `generate`'in döndürdüğü puanlar ayarlayıcının çıktısına eşit; ayar 1,0 iken hiçbir şey eklenmiyor.

### 8.3 Süre

- Aşama 1'de yedi setin tahmini koşu başına 1.470 ve 1.492 saniye sürdü (24,5–24,9 dakika). Dört değer yaklaşık 1,6 saat.
- K34 aşama 2'de 2 epoch'lu koşu bir kartı yaklaşık 8,7 saat tutuyor; seed 43'ün kartı yaklaşık 4,6 saatte boşalıyor. Tarama (1,6 saat) ve fp16 tabanla çıkarım (K25 madde 2; 0,4 saat) aradaki boşluğa sığıyor. Ek oturum süresi yok.

### 8.4 Yerel deneme: gerçek adaptör, sekiz cümle (ölçüm değil)

`oscar_dev`'den 6–18 kelimelik sekiz cümle: altısında NevAI-v1 altının dokunmadığı bir kelimeyi değiştirmişti, ikisinde altınla birebir düzeltmişti. CPU, fp32 taban, NevAI-v1 adaptörü.

- **Kod gerçek modelle çalışıyor:** sınıra takılan çıktı yok. 0,95 ile grup boyu 4 ve grup boyu 1 sekiz cümlede aynı çıktıyı verdi.
- **0,95:** bir cümlede çıktı değişti (sona nokta eklendi). Fazladan değişikliklerin hiçbiri geri alınmadı.
- **0,90:** iki doğru düzeltme kayboldu (`gittiğime` yerine kaynaktaki `gittigime`, `müracaatınızı` yerine `müracaatinizi`). Fazladan değişiklikler yine yerinde.
- **Neden zayıf:** bu cümlelerdeki fazladan değişikliklerin çoğu noktalama ve büyük harf (virgül, nokta, soru işareti; `nokia` → `Nokia`). Noktalama tokenları istemde zaten geçtiği için kopyalama eğilimi onları bastırmıyor.
- **Altın gürültüsü:** sekiz cümlenin ikisinde altının kendisi hatalı (`diyot`; `şınav sobuclari ile virlikte`). `oscar_dev`'deki düşük precision'ın bir bölümü buradan (rapor 04).
- **4-bit ve fp32:** ayar kapalıyken yerel fp32 çıktı, Kaggle'daki 4-bit çıktıyla sekiz cümlenin beşinde aynı, üçünde farklı. Cümleler modelin kararsız olduğu örneklerden seçildi; oran genellenemez. Kaggle'daki fp16 koşusu 4.914 cümlede ölçecek.
- **Okuma:** beklenti düştü. Tarama boş duran kartta koştuğu için yine yapılır; sonuç olumsuz çıkarsa precision ve recall eğrisi raporlanır.

Betik ve çıktısı depo dışında (karalama klasörü); bulgular bu bölümde.

### 8.5 Model boyutu (kullanıcının 2026-12-12 sorusu)

Soru: bütün ince ayar sürecinin sonunda 3B'lik bir model mi daha iyi olur, yoksa çok iyi ince ayarlanmış 0,5B'lik bir model onu geçebilir mi?

**Bizim ölçümümüz (pilot, rapor 03; her model aynı 2.000 örnekle, 1 epoch, aynı ayarlar; F0.5):**

| Model | Boyut (adındaki) | Ön eğitim | `gecturk_dev_2k` | `oscar_dev` |
| --- | --- | --- | --- | --- |
| Mecellem-Qwen3-1.7B-TR | 1,7B | Qwen3-1.7B + Türkçe sürekli ön eğitim | 79,5 | 74,2 |
| Kumru-2B | 2B | Türkçe | 72,7 | 72,9 |
| Cosmos GPT-2 large | 0,75B | Türkçe | 66,2 | 69,9 |
| EuroLLM-1.7B | 1,7B | çok dilli | 64,6 | 66,5 |
| Qwen3-1.7B | 1,7B | çok dilli | 61,2 | 61,5 |
| Qwen3-0.6B | 0,6B | çok dilli | 49,4 | 46,9 |
| ufakzeka-1 | 0,18B | Türkçe, sıfırdan | 19,5 | 39,2 |

Mecellem satırı düz istemle yapılan yeniden koşudan (rapor 03, bölüm 10.3).

- **Aynı aile, yalnızca boyut:** Qwen3-1.7B → Qwen3-0.6B 11,8 ve 14,6 puan kaybediyor. Kaybın çoğu recall'da (`oscar_dev`'de 43,0 → 23,2): küçük model aynı sayıda örnekten daha az şey öğreniyor.
- **Aynı boyut, yalnızca Türkçe ön eğitim:** Mecellem, Qwen3-1.7B'den 18 ve 13 puan önde.
- **Küçük ama Türkçe bilen, büyük ama az bilenin önünde:** 0,75B'lik Türkçe GPT-2, 1,7B'lik çok dilli Qwen3'ü 5 ve 8 puan geçiyor (çıktılarının beşte biri bozuk biçimdeydi; skor düzeltilmiş cümleden).
- **Alt sınır var:** 0,18B'lik model 2.000 örnekle kullanılabilir düzeye gelmedi.
- **Sınır:** 2.000 örnek, tek seed. Tam veriyle küçük modellerin açığının ne kadar kapandığını bilmiyoruz. Mecellem'de 2.000 → 6.000 örnek `gecturk_dev_2k`'yi 79,5'ten 88,7'ye çıkarmıştı; küçük modeller de veriyle yükselir.

**Yayınlar (Rothe vd. 2021, Tablo 4 ve 6; 2026-12-12'de makaleden okundu):** aynı veri, aynı yöntem, yalnızca boyut değişiyor.

| T5 (İngilizce) | Parametre | BEA-test F0.5 |
| --- | --- | --- |
| small | 60M | 65,01 |
| base | 220M | 69,38 |
| large | 770M | 72,06 |
| xl | 3B | 73,92 |
| xxl | 11B | 75,88 |

| mT5 | Parametre | Almanca F0.5 | Rusça F0.5 |
| --- | --- | --- | --- |
| small | 300M | 61,78 | 17,80 |
| base | 580M | 67,19 | 25,20 |
| large | 1,2B | 70,14 | 27,55 |
| xl | 3,7B | 72,59 | 39,44 |
| xxl | 13B | 74,83 | 43,52 |

- Model büyüdükçe skor hep artıyor, ama her basamakta daha az: İngilizcede 770M → 3B yalnızca 1,9 puan.
- Eğitim verisi azken boyut çok daha önemli: Rusçada 1,2B → 3,7B 11,9 puan.
- Kıyas için: aynı makalede eğitim hedeflerini temizlemek T5-base'e 2,3–4,5 puan kazandırıyor (bölüm 4.2). İyi veri, bir iki boyut basamağı kadar ediyor.

**Cevap:**

- Aynı veri ve aynı özenle, Türkçeyi aynı ölçüde bilen 3B'lik bir model 0,5B'lik olanı büyük olasılıkla geçer. Yayınlarda fark birkaç puan; az veriyle yapılan pilotumuzda 12–15 puan.
- Türkçe ön eğitimli, iyi ince ayarlanmış küçük bir model, Türkçeyi az bilen daha büyük bir modeli geçebilir. Pilotta bunu gördük.
- **Boyutun bu göreve etkisi:** düzeltmenin üç parçası var: çoğu kelimeyi aynen kopyalamak, hatayı fark etmek, doğrusunu yazmak. Kopyalamayı her boyut yapar. Fark etmek için modelin "olağan Türkçe"yi bilmesi gerekir: nadir kelimeler, özel adlar, ek dizilimleri ve bağlama bağlı kurallar (de/da, ki, mi; `yalnız` ile `yanlış`). Bu bilgi 74 bin örneklik ince ayardan değil, ön eğitimden gelir ve parametre sayısıyla büyür. Türkçe karakter, klavye hatası ve yaygın yanlışlar gibi kalıp işleri küçük model de öğrenir.
- **Bedeli:** Mecellem'den 3B'ye çıkmak T4'te bir epoch'u yaklaşık 4,2 saatten 7 saatin üstüne çıkarır (parametre oranından tahmin), demoyu yavaşlatır ve projenin "hafif model" hedefinin (0,2–2,4B) dışına çıkar. 3B civarında Türkçe ön eğitimli açık bir aday pilot listemizde yoktu (rapor 03a); yeniden taranmadı.
- **Bizim verideki cevap boyut merdiveninden gelecek (K25, madde 1):** küçük modeller tam veriyle eğitilip NevAI-v1 ile aynı setlerde ölçülecek. Hangi modeller ve hangi veri sorusu açık (K32 notu). Öneri: Qwen3-0.6B (ana modelin ailesi), Cosmos GPT-2 (Türkçe, 0,75B) ve ufakzeka-1 (0,18B); veri NevAI-v1'inki. Pilot hızlarından tahmin toplam 5–6 kart-saat. Kullanıcı kararı gerekir.

## 9. Düz LoRA koşusunun ayarları (2026-12-12, kullanıcı kararı)

Kullanıcı hyperparameter denemelerinin durmasını istedi ("gereksiz hyperparametrelerle uğraşmayalım"). İstek: ayarları eldeki ölçümlerden, veriden ve modelden asistan belirlesin; NevAI-v1 bu ayarlarla düz LoRA olarak eğitilsin.

**Sonuç: hiçbir hyperparameter değişmiyor. Tek fark tabanın 4-bit yerine fp16 yüklenmesi** (`configs/k35_duz_lora.yaml`).

| Ayar | Değer | Dayanak |
| --- | --- | --- |
| learning rate | 2e-4 | Ölçüldü (rapor 11): 1e-4 ve 4e-4 üç set ortalamasında 0,6–0,7 puan geride, iki sette anlamlı. Üç noktadan geçen eğrinin tepesi 2e-4'ün hemen yanında (yaklaşık 1,95e-4). learning rate adaptörün ağırlıklarına uygulanır; adaptör iki yöntemde aynı. |
| epoch | 1 (4.617 adım) | validation loss yaklaşık 1.200. adımdan sonra yatay, training loss son %40'ta düz (rapor 11). 1e-4'te recall düştüğü için eğitimi kısaltmak da doğru değil. 2 epoch ölçülmedi. |
| rank / alpha | 16 / 32 | Ölçülmedi. Eksik öğrenme işareti yok: eğitimdekine benzeyen setlerde F0.5 91–93; kalan hata precision'da ve görülmemiş metinde. Düşük rank tabandan daha az uzaklaşır (Biderman vd. 2024); hedefimiz genellenebilirlik. |
| dropout | 0,05 | Yaygın değer. Her örnek bir kez görüldüğü için etkisi küçük. |
| hedef katmanlar | bütün doğrusal katmanlar | QLoRA makalesinin tam fine-tuning'e yaklaşmak için gerekli bulduğu ayar. |
| etkin grup boyu | 16 (2 × 8) | learning rate bu değerde ölçüldü. Fiziksel grup 2, çünkü bellek: 4-bit tabanda 8,69 GB ölçüldü, fp16 tabanda tahmin yaklaşık 11 GB. |
| optimizer ve learning rate düzeni | AdamW; ilk %3 warmup, sonra doğrusal azalma | Değişmedi; learning rate bu düzenle ölçüldü. |
| weight decay / gradyan kırpma | 0 / 1,0 | Değişmedi. |
| `max_len` | 512 | Veriden: %99'luk dilim 262 token; 73.863 örneğin 6'sı eleniyor. |
| hesap duyarlığı | fp16 | T4 bf16 desteklemiyor. |
| seed | 42 | NevAI-v1 ile aynı: LoRA'nın başlangıcı ve örnek sırası aynı kalır. |

- **Veriden gelen gerekçe:** 73.863 örnek, 9,43 milyon token. Kayıp yalnızca hedefin 2,38 milyon tokenında hesaplanıyor ve hedef kelimelerin %85,5'i kaynağın kopyası. Örnek başına öğrenilecek sinyal küçük; bu yüzden tam bir epoch ve 16'lık etkin grup korunuyor.
- **Düz LoRA'da kalkan ayarlar:** 4-bit'e ait üçü (NF4, çift nicemleme, hesap türü). Bunlar zaten taranan ayarlar değildi.
- **Ayarları değiştirmemenin ikinci yararı:** NevAI-v1 ile fark yalnızca yönteme (QLoRA ya da düz LoRA) bağlanabilir.
- **Ölçülmeyenler:** rank ve epoch tahmindir; kullanıcı kararıyla ölçülmeyecek. Raporda böyle yazılmalı.

**Oturum (öneri; yeni oturumda kullanıcı onayıyla):**

- **Kart 1:** düz LoRA, tam veri (`configs/k35_duz_lora.yaml`); yaklaşık 4–4,6 saat.
- **Kart 2:** NevAI-v1'in ayarı seed 43 ile (`configs/k34_lr2e-4_seed43.yaml`). Hyperparameter denemesi değil, gürültü ölçüsü: onsuz düz LoRA ile QLoRA arasındaki 1 puanın altındaki fark yorumlanamaz. İkinci kart zaten boş, ek süre istemez.
- **Kart 2, ardından:** NevAI-v1'in hazır adaptörüyle fp16 tabanda çıkarım (`configs/k25_cikarim_fp16.yaml`; yaklaşık 0,4 saat). Farkın ne kadarının eğitimden, ne kadarının yalnızca çıkarımdaki tabandan geldiğini ayırır.
- Toplam yaklaşık 5 saat. Koşmayacaklar: 2 epoch, rank 64. Ertelenen: kopyalama eğilimi taraması (kod ve yapılandırmalar hazır).

**Düz LoRA'nın ana model olma kuralı (öneri; yeni oturumda onaylanacak):**

- K34'ün üç koşulunu geçerse ana model olur (anlamlı biçimde daha iyi).
- Geçmez ama geride de değilse yine ana model olabilir: üç set ortalaması NevAI-v1'den seed farkından fazla düşük değil ve beş setin hiçbirinde anlamlı kayıp yok. Gerekçe kalite değil uyum: demo tabanı nicemlemeden yüklüyor; düz LoRA eğitim ile kullanım arasındaki farkı kaldırır.
- Herhangi bir sette anlamlı kayıp varsa NevAI-v1 kalır.

## 10. Küçük model neden? (kullanıcının 2026-12-12 sorusu)

Soru: büyük LLM'ler bu işi zaten yapıyor; daha büyük açık modeller de iyi yapıyor olabilir. 2B'lik bir modeli iyileştirmek ne işe yarar?

**Ölçülmüş olanlar:**

- **Fine-tune edilmemiş büyük açık model, fine-tune edilmiş küçük modelin gerisinde.** İngilizce, BEA-test; ayar kapalı (Staruch ve Graliński 2026, Tablo 8–10; 2026-12-12'de makaleden okundu):

  | Model | Kurulum | precision | recall | F0.5 |
  | --- | --- | --- | --- | --- |
  | Qwen3-4B | yalnızca talimat | 50,85 | 64,41 | 53,09 |
  | Gemma2-9B | yalnızca talimat | 45,39 | 69,42 | 48,77 |
  | EuroLLM-22B | yalnızca talimat | 51,52 | 67,09 | 54,03 |
  | Qwen3-4B | fine-tuning | 69,57 | 65,00 | 68,61 |
  | Gemma2-9B | fine-tuning | 74,76 | 72,50 | 74,30 |

  Hazır modeller hatayı buluyor (recall benzer), ama gereğinden çok değiştiriyor (precision 20 puan kadar düşük). 22B'lik hazır model, fine-tune edilmiş 4B'lik modelin 14,6 puan gerisinde.
- **Türkçe:** Cetvel (Er vd. 2026) 33 açık LLM'i fine-tuning olmadan sınadı; düzeltme görevinde en iyisi 46,0 makro-F1 (ölçütü bizimkinden farklı; doğrudan kıyaslanamaz).
- **Bizim pilot (rapor 03):** eğitimsiz Kumru-2B `gecturk_dev_2k`'de 36,9 (biçim hatası ayıklanınca 61,6), 6.000 örnekle 80,2. Eğitimsiz Mecellem 7,7, 6.000 örnekle 88,7.
- **Ölçmediğimiz:** ticari büyük modeller ve 8B üstü açık modeller bizim setlerimizde. "Bizim model onlardan iyi" diyemeyiz.

**Küçük, göreve özel modelin değeri (kalitede birinci olmak değil):**

- **Maliyet ve ölçek:** milyonlarca cümle düzeltilecekse çağrı başına ücret yok. Ücretsiz tek T4'te yedi doğrulama setinin 4.914 cümlesi 1.470 saniyede işlendi (saniyede yaklaşık 3 cümle, model yüklemeleri dahil).
- **Gizlilik:** metin kurumun dışına çıkmaz (hukuk, sağlık, kamu).
- **Denetim ve tutarlılık:** en az değişiklik, TDK yazımı, aynı girdiye aynı çıktı. Hazır büyük modeller üslubu da değiştirir; yazım düzelticide bu kusurdur.
- **Sabitlik:** ağırlıklar değişmez; sonuç yeniden üretilebilir. Çağrıyla kullanılan modeller zamanla değişir.

**Haklı olunan yerler:**

- Tek bir kullanıcının metnini düzeltmek için büyük bir model yeter.
- Anlam ve bağlam gerektiren hatalarda büyük model üstündür.
- Fine-tune edilmiş 4–9B'lik açık bir model büyük olasılıkla bizimkini birkaç puan geçer (bölüm 8.5); donanım izin verirse.

**Projeye etkisi:**

- Hyperparameter'larla yarım puan aramak düşük değerli; kullanıcının kararı bununla uyumlu.
- Değer karşılaştırmada: üç gerçek test setinde yayımlanmış iki modelle kıyas (projenin ana iddiası: üç alanda da dengeli tek model), boyut merdiveni, verimlilik tablosu.
- **Öneri (karar gerekir):** soruyu ölçüme çevirmek. Doğrulama setlerinde fine-tuning'siz bir büyük model referansı: Kaggle'da 4-bit çalışan 8B civarında açık bir model ve istenirse ticari bir model. Sonuç tablosu "küçük fine-tuned model ile büyük hazır model: kalite, hız, maliyet" olur. Yeni bir karşılaştırma kolu; ticari model için hesap ve ücret kullanıcıya ait.

## Doğrulama düzeyi

- **Kendim açıp okuduklarım:** `bilge.gov.tr` sayfaları ve lisans metni; Hugging Face'in `BILGEM-AI` kayıtları; Kaggle kullanım koşulları ve not defteri belgeleri; PyPI'deki Unsloth kaydı; şu çalışmaların özetleri: Luhtaru vd. 2024, Tarnavskyi vd. 2022, Staruch ve Graliński 2026, Staruch vd. 2025, Islam 2026 (AQLoRA), O'Neill vd. 2026, Lee ve Kim 2026, Türker ve Eryiğit 2026.
- **İki kaynak taramasının makalelerin gövdesinden okuduğu, benim yeniden denetlemediğim sayılar:** yukarıdaki çalışmaların tablo değerleri ve listedeki öbür bütün çalışmalar. Savunmada kullanılacak her sayı önce kaynağından bir kez daha okunmalı.
- **Bulunamayanlar:** T4'te 4-bit ile fp16 hız karşılaştırması; ince ayarlı decoder-only LLM ile Türkçe düzeltme yayını; LLM düzelticiler için tek geçişli güven süzgeci; decoder-only modellerde aşamalı ve karışık eğitimin kontrollü karşılaştırması.
- **Yerel ölçümler** (bölüm 2) var olan çıktılardan bu oturumda hesaplandı: `run_meta.json`, `outputs/eval/*/*.json`, `data/processed/*.jsonl`.

## Kaynaklar

Eğitim yöntemleri:

- Dettmers vd. 2023, QLoRA: https://arxiv.org/abs/2305.14314
- Li vd. 2023, LoftQ: https://arxiv.org/abs/2310.08659
- Biderman vd. 2024, LoRA Learns Less and Forgets Less: https://arxiv.org/abs/2405.09673
- O'Neill vd. 2026, Post-Training Science for Supervised Fine-Tuning: https://arxiv.org/abs/2609.01244
- Islam 2026, AQLoRA: https://arxiv.org/abs/2608.23816
- Lee ve Kim 2026, Auditing PEFT Claims: https://aclanthology.org/2026.aacl-short.32/
- LoRA türevlerinin learning rate ayarıyla karşılaştırması: https://arxiv.org/abs/2602.04998
- Hugging Face PEFT yöntem kıyaslaması: https://github.com/huggingface/peft/tree/main/method_comparison/MetaMathQA/results
- Jain vd. 2023, NEFTune: https://arxiv.org/abs/2310.05914
- Micikevicius vd. 2018, Mixed Precision Training: https://arxiv.org/abs/1710.03740
- Küçük bütçeli LoRA ön eğitimi: https://arxiv.org/abs/2510.22747 ve https://arxiv.org/abs/2405.04685
- Unsloth sürüm kısıtları: https://pypi.org/pypi/unsloth/json

Düzeltme (GEC) teknikleri:

- Staruch ve Graliński 2026, Precision–Recall Trade-off on the Inference Level for LLMs in GEC: https://arxiv.org/abs/2610.41698
- Sun ve Wang 2022, Align-and-Predict Decoding: https://aclanthology.org/2022.acl-short.77/
- Staruch vd. 2025, Adapting LLMs for Minimal-edit GEC: https://arxiv.org/abs/2506.13148
- Rothe vd. 2021, A Simple Recipe for Multilingual GEC (cLang-8): https://arxiv.org/abs/2106.03830
- Mita vd. 2020, A Self-Refinement Strategy for Noise Reduction in GEC: https://arxiv.org/abs/2010.03155
- Luhtaru vd. 2024, To Err Is Human, but Llamas Can Learn It Too: https://arxiv.org/abs/2403.05493
- Stahlberg ve Kumar 2024, Synthetic Data Generation for Low-resource GEC: https://aclanthology.org/2024.bea-1.2/
- Tarnavskyi vd. 2022, Ensembling and Knowledge Distilling of Large Sequence Taggers: https://arxiv.org/abs/2203.13064
- Bout vd. 2023, Efficient GEC via Multi-Task Training and Optimized Training Schedule: https://arxiv.org/abs/2311.11813
- Omelianchuk vd. 2020, GECToR: https://arxiv.org/abs/2005.12592
- Kiyono vd. 2019, An Empirical Study of Incorporating Pseudo Data into GEC: https://arxiv.org/abs/1909.00502
- Junczys-Dowmunt vd. 2018, Approaching Neural GEC as a Low-Resource MT Task: https://arxiv.org/abs/1804.05940
- Liang vd. 2025, Edit-Wise Preference Optimization for GEC: https://aclanthology.org/2025.coling-main.229/
- Kaneko ve Okazaki 2023: https://arxiv.org/abs/2305.11862
- Omelianchuk vd. 2024, Pillars of GEC: https://arxiv.org/abs/2404.14914
- Masciolini vd. 2025, MultiGEC-2025: https://aclanthology.org/2025.nlp4call-1.1/ ; kazanan sistem (Staruch 2025): https://aclanthology.org/2025.nlp4call-1.3/
- Stankevičius vd. 2022, Correcting Diacritics and Typos with a ByT5 Transformer Model: https://arxiv.org/abs/2201.13242
- Er vd. 2026, Cetvel: https://aclanthology.org/2026.eacl-long.46/

Bilge ve Kaggle:

- https://www.bilge.gov.tr/ , https://www.bilge.gov.tr/acik-modellerimiz/ , https://www.bilge.gov.tr/lisans/ , https://www.bilge.gov.tr/ulusal-bilge-yarismalari-2027/
- https://huggingface.co/BILGEM-AI
- https://www.kaggle.com/terms , https://www.kaggle.com/docs/notebooks
