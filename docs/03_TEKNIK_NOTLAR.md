# Teknik notlar ve tuzaklar

Bu belge planın teknik incelemesinde bulunan sorunları, doğrulanmamış varsayımları ve bilinen tuzakları toplar. Her madde bir görevle eşleşir; görev tamamlanınca maddenin altına sonuç yazılır.

## Planın incelemesinde bulunan yedi sorun

| No | Sorun | Neden sorun | Çözüm | Görev | Karar |
| --- | --- | --- | --- | --- | --- |
| 1 | 128 token sınırı fazla kısa | Talimat, cümle, düzeltilmiş cümle ve düzeltme listesi sığmaz; hedefler kesilir | Uzunlukları ölç, %95'lik dilime göre sınır koy; JSON yerine kısa satır biçimi | 03 | K8, K11 |
| 2 | OSCAR örneklerinde kural etiketi yok | Hepsine `OTHER_SPELL` yazmak modelin etiketlemeyi yanlış öğrenmesine yol açar | İki talimat: GECTurk için "düzelt ve etiketle", OSCAR için "yalnızca düzelt" | 03 | K9 |
| 3 | Rastgele alt küme nadir kuralları siler | 25 kuralın sıklığı çok dengesiz | Kural başına alt sınırlı katmanlı örnekleme | 01 | K10 |
| 4 | Skorlayıcı tutarsızlığı | Farklı araçlar farklı skor verir; yayımlanmış sayılarla kıyas geçersiz olur | Her sette yayımlanmış skorun aracını kullan | 02 | K15 |
| 5 | Test setinde ayar yapma riski | Eşik ve model seçimi için gerçek alandan doğrulama seti yok | OSCAR eğitim verisinden 500 cümlelik doğrulama dilimi | 01 | K16 |
| 6 | Etiketleyici çalıştırılmazsa anlamlılık testi düşer | Eşleştirilmiş bootstrap cümle bazlı çıktı ister | Yarım günle sınırlı deneme; olmazsa sınırlılık olarak yaz | 02 | K17 |
| 7 | Sıfır-atışla model seçimi yanıltıcı | Eğitimsiz başarı, eğitim sonrasını öngörmez | 2 bin örnekle mini eğitim | 03 | K7 |

## Doğrulanmamış varsayımlar

Bunlar planda doğru kabul edildi ama kontrol edilmedi. İlgili görevde ilk iş olarak doğrulanır.

| Varsayım | Yanlışsa ne olur | Nasıl doğrulanır | Görev |
| --- | --- | --- | --- |
| ERRANT-TR kullanılabilir bir araç olarak yayımlanmış | OSCAR ve tweetlerde hata türü analizi yapılamaz | Makalenin ve yazarların depolarını ara. Yoksa tweet setinin kendi 13 etiketini kullan | 02 |
| OSCAR GEC ve tweet setinin lisansı akademik kullanıma izin veriyor | Veri kullanılamaz ya da paylaşılamaz | Depo ve veri kartlarındaki lisansı oku, `docs/raporlar/` altına yaz | 01 |
| OSCAR GEC eğitim ve test verisi, mT5 modeli Hugging Face'te erişilebilir | Veri ya da temel model elde edilemez | github.com/asimokby/Turkish-GEC README'sindeki bağlantıları aç | 01 |
| Ersoy ve Yıldız'ın skorları M2 scorer ile hesaplanmış | Yanlış araçla 79,0 yeniden üretilemez | Makalenin değerlendirme bölümünü ve depodaki betikleri oku | 02 |
| Aday modeller T4'te fp16 ile kararlı eğitilir | Kayıp NaN olur | Mini eğitimde kaybı izle | 03 |
| Kumru-2B ve Qwen küçük modelinin Hugging Face kimlikleri `configs/base.yaml` içindeki gibi | Model indirilemez | Model kartlarını aç, lisansı ve sohbet şablonunu kontrol et | 03 |

**Sonuç (2026-11-12, `raporlar/00_varsayim_dogrulama.md`):**

- ERRANT-TR yayımlanmış (MIT) ve kullanılabilir.
- OSCAR GEC verisinin lisansı MIT. Tweet seti ve mT5 ağırlıklarının lisansı yok.
- OSCAR GEC verisi ve mT5 modeli Hugging Face'te var.
- Ersoy ve Yıldız M2 scorer **değil**, ERRANT-TR kullanmış.
- fp16 kararlılığı pilotta ölçülecek.
- Kumru'nun kimliği `vngrs/Kumru-2B` olarak düzeltildi.
- Yeni tuzak: GECTurk'ün HF kopyasında düzeltilmiş cümle yok; M2 dosyaları Drive'da.

## Bilinen tuzaklar

### Türkçe büyük ve küçük harf

Python'da `"I".lower()` sonucu `"i"`, `"İ".lower()` sonucu ise `"i"` artı birleşen nokta olur. İkisi de Türkçe için yanlıştır. Karşılaştırma ve yineleme taramasında `trgec.text.tr_lower` kullanılmalı. Eğitim verisine küçük harfe çevirme uygulanmaz; büyük harf hataları GECTurk kurallarının parçasıdır.

Bu tuzak gerçek veride de karşımıza çıktı. #Turki$hTweets'in kaynak sütununda 47 birleşen nokta (U+0307) var (`yedi̇m`); veri seti `str.lower()` ile küçültülmüş. `normalize_for_match` bu noktayı noktalama sayıp kelimeyi bölüyordu (`yedi m`). 2026-11-13'te düzeltildi ve test eklendi. Ölçütün kaynak metni değiştirilmez.

### Film yorumlarında örtüşen düzenlemeler

Film yorumları M2 dosyasında üç cümlede (6, 75, 125) aynı kelimeye birden çok düzenleme yazılmış. Düzenlemeleri sırayla uygulamak bu cümlelerde hata verir ya da yanlış cümle üretir. `trgec.convert.resolve_overlapping_edits` örtüşenlerden en geniş olanı (eşitse sonra yazılanı) seçer. GECTurk'ün train, dev ve test dosyalarında örtüşme yok.

### mT5 temel modeli uzun cümleleri kesiyor

`asimokby/Turkish-OSCAR-GEC-v0`, 48 tokenı aşan girdilerin yaklaşık dörtte üçünde çıktıyı tam 48. tokenda bitiriyor (çıktı sınırına takılmadan, bitiş tokenıyla). Yayımlanmış OSCAR testi skoru (55,4) bu kesmeyi içeriyor. Kendi modellerimizi OSCAR testinde bu sayıyla kıyaslarken skoru kısa ve uzun cümleler için ayrı da vermek gerekir (`raporlar/02_skorlayici.md`).

### OSCAR hedefleri kısmen düzeltilmiş

OSCAR GEC eğitim verisinin hedef cümlelerinde düzeltilmemiş hatalar kalabiliyor (`ayni`, `yapiyordum`). Hedeflerin nasıl üretildiği (elle mi, otomatik mi) Ersoy ve Yıldız'ın makalesinden henüz doğrulanmadı; yalnızca veride gözlendi. Bu, OSCAR'dan üretilen hatasız örnekleri (K27) doğrudan etkiler; oranı elle kontrolde sayılacak.

### Noktalama ve boşluklar

M2 biçimi boşlukla ayrılmış token dizini kullanır. GECTurk cümlelerinde noktalamanın ayrı token olup olmadığı görev 01'de incelenmeli. Model noktalama çevresindeki boşlukları "düzeltirse" skorlayıcı bunu hata sayar. Eğitim hedefleri kaynakla aynı tokenizasyonu korumalı.

Görev 01 sonucu (`raporlar/01_tokenizasyon.md`):

- GECTurk'te noktalama kelimeye bitişik.
- OSCAR testinin `inp`/`ref` dosyaları doğal metin; M2 dosyasında noktalama ayrı, çünkü ERRANT-TR Zemberek ile kendisi tokenize ediyor.
- Tweetlerde `|` işareti boşluk anlamına geliyor.
- Ortak biçimde doğal metin saklanması 2026-11-21'de onaylandı (K24).

### Uzun OSCAR satırları

OSCAR GEC eğitim verisinde cümle yerine sayfa dökümü olan satırlar var: ilk 20.000 satırın en uzunu 15.475 kelime, binde biri 540 kelimeden uzun (`raporlar/03_model_adaylari.md`, bölüm 10). Token sınırını aşan örnek kırpılmaz, eğitimden çıkarılır; kırpılan hedef modele yarım cevap öğretir. Süzme tokenizer'a değil kelime sayısına göre yapılmalı ki bütün adaylar aynı veriyi görsün. OSCAR testinde de 453 kelimelik girdi var; çıkarımda uzun satırların cümlelere bölünmesi gerekecek.

### Sızıntı

OSCAR bir web taramasıdır. Film yorumları (Beyazperde) ve tweetler OSCAR eğitim verisinde bulunabilir. Yalnızca OSCAR eğitim ile OSCAR test değil, bütün eğitim ve test çiftleri taranır.

### M2 scorer yavaşlığı

M2 scorer, kaynak cümleden çok farklı hipotezlerde aşırı yavaşlayabilir. Cümle başına zaman aşımı konur. Emniyet kemeri bu durumu azaltır ama kemer kapalı ölçümde sorun çıkabilir.

### Kayıp yalnızca cevap tokenlarında

Eğitimde talimat ve kaynak cümle tokenları kayıptan çıkarılır (etiket -100). Yoksa model talimatı ezberlemeye çalışır.

### Üretim ayarları

Çıkarımda açgözlü kod çözme kullanılır (örnekleme kapalı). `max_new_tokens`, kaynak cümlenin uzunluğuna göre sınırlanır; model durmazsa çıktı kesilir ve bozuk sayılır.

### Sohbet şablonu

Her modelin sohbet şablonu farklıdır. Elle metin birleştirmek yerine tokenizer'ın `apply_chat_template` işlevi kullanılır. Eğitim ve çıkarım aynı şablonu kullanmalı.

### Kaggle oturumları

Etkileşimli oturum boştayken de kota harcar. Eğitim "Save Version" ile toplu modda çalıştırılır. Oturum en fazla 12 saat sürer; adaptör eğitim bitince hemen Hugging Face Hub'a yüklenir, çünkü oturum kapanınca disk silinir.

### Hatasız cümleler

GECTurk'ün yarısı hatasız cümledir. Alt kümede bu oran korunur. Hatasız örnekler olmadan model her cümlede hata arar ve aşırı düzeltme artar.

### Boş yüklenen çıktı katmanı (Mecellem)

`newmindai/Mecellem-Qwen3-1.7B-TR` ağırlık dosyasında `lm_head.weight` tamamen sıfır; yapılandırma ağırlık bağlama istiyor ama transformers 5.24 iki tabloyu farklı görünce bağlamıyor. Belirti: kayıp ln(sözlük boyutu) = 11,93'te kalır, gradyan normu 0, çıktı hep aynı token. `trgec.modeling.restore_tied_output_layer` bunu yüklemeden sonra onarır. Genel ders: eğitim betiğinin hatasız bitmesi modelin öğrendiğini göstermez; kaybın düştüğüne bak (`trgec.pilot.training_status`).

### fp16'da NaN (Kanarya)

`asafaya/kanarya-2b` (GPT-J) T4'te fp16 ile ilk 20 adım içinde NaN kayıp verdi. T4 bf16 desteklemez. Kayıp NaN olunca eğitim durdurulur (`train.py` içindeki izleyici).

### Grup boyutu ve bellek

T4'te `max_len` 512 ve 4-bit yükleme ile grup boyutu 16 hiçbir adayda sığmadı (pilot, 2026-11-24). 2B'lik adaylar grup 4'te yaklaşık 12 GB kullanıyor. Grup boyutu elle sabitlenmez; `run_pilot.py` taşmada yarıya indirir, etkin grup 16 kalır.

### Talimat veri kaynağına bağlanıyor (K9)

Eğitimde GECTurk örnekleri hep "düzelt ve etiketle", OSCAR örnekleri hep "yalnızca düzelt" talimatıyla gelir. İkinci aşama pilotta (2026-11-25) aynı adaptör iki talimatla denendi: birinci talimat GECTurk tipi hatalarda, ikincisi organik metinde daha iyi (Mecellem, GECTurk duyarlılığı 80,1'e karşı 59,8). Model talimatı "hangi tür hatayı ara" işareti olarak öğreniyor gibi görünüyor. Çıkarım talimatını değiştirmek skoru değiştirir; talimat değerlendirme protokolünün parçasıdır. Ayrıntı: `raporlar/03_pilot.md`, bölüm 10.5.

### OSCAR'ın "hatasız" cümleleri hatasız değil

`oscar_dev_clean` ve `oscar_train_12k` içindeki hatasız örnekler OSCAR hedeflerinden üretildi (K27); okunan 50 örneğin 35'inde hata var. Bu yüzden `oscar_dev_clean` üzerindeki değişiklik oranı "aşırı düzeltme" diye okunamaz: Mecellem'in 56 değişikliğinin yaklaşık 44'ü gerçek düzeltme. Ayrıntı: `raporlar/04_veri_kalitesi.md`. Genel ders: bir oranı yorumlamadan önce o oranı üreten satırları oku.

### Eğitimsiz modelin çıktısı biçime uymaz

Eğitimsiz Kumru cevabın başına sık sık `Cümle:` yazar; skorlayıcı bunu eklenmiş kelime sayar ve F0.5 yarı yarıya düşer (GECTurk'te 36,9; etiket atılınca 61,6). Eğitimsiz bir modeli ölçerken ham skorla birlikte biçim temizliği yapılmış skor da raporlanmalı ve hangi temizliğin yapıldığı yazılmalı.

### Uzun düzeltme listesi çıktı sınırına sığmaz

Çok hatalı uzun cümlelerde (OSCAR) "düzelt ve etiketle" çıktısındaki liste 256 tokenlık sınırı aşabilir (Mecellem, 500 cümlede 22). Düzeltilmiş cümle listeden önce yazıldığı için skor etkilenmez; liste yarım kalır ve çıktı bozuk biçimli sayılabilir.

### Validation loss ve PEFT (K34)

`Trainer` hangi girdinin etiket olduğunu modelin `forward` imzasından okur. PEFT modeli asıl modelin argümanlarını gizlediği için bu okunamaz; `label_names` verilmezse validation loss sessizce hiç hesaplanmaz. `train.py` bu yüzden `label_names=["labels"]` verir. İkinci tuzak: `prediction_loss_only=True` verilmezse `Trainer` her konum için sözlüğün tamamına ait çıktıları biriktirir (Qwen3'te 152 bin); bellek taşar.

Üçüncü tuzak (2026-12-11): transformers 5.24'te `train_sampling_strategy="group_by_length"` doğrulama örneklerini de seed'e bağlı gruplara ayırıyor; validation loss grupların ortalamasının ortalaması olduğu için aynı model farklı seed'le biraz farklı değer veriyor (duman testinde 0,7748 ve 0,8054). Aynı seed'li koşuların eğrileri karşılaştırılabilir; farklı seed'lilerin yalnızca şekli. Ayrıntı: rapor 11, bölüm 6.

### İki kart, tek kota

Kaggle'ın "GPU T4 x2" oturumunda iki kart var; `run_pilot.py` tek kartı kullanır (`CUDA_VISIBLE_DEVICES=0`), çünkü 4-bit model iki karta bölünürse eğitim bozulur. İki kartı kullanmanın yolu iki ayrı işi yan yana çalıştırmaktır (`scripts/run_parallel.py`). Kayıtlarımıza göre kota oturum süresiyle düşüyor, kart sayısıyla değil (GUNLUK 2026-12-11). İki süreç aynı dört çekirdeği ve işlemci belleğini paylaşır; model yükleme belleği aynı anda dolmasın diye ikinci kart birkaç dakika sonra başlar.

### Adaptör 4-bit tabanda eğitildi, yerel çıkarım fp32

`predict.py` GPU'da tabanı eğitimdeki gibi 4-bit yükler, CPU'da fp32. NevAI-v1'in adaptörü 4-bit tabanın üstünde öğrendi; yerel deneme ve demo bu yüzden eğitimde görülmeyen bir tabanla çalışır. Farkın büyüklüğü ölçülmedi (2026-12-11); nicemleme kıyası (K25) ölçecek. `training.load_in_4bit: false` tabanı fp16 yükler (düz LoRA); bu yol Kaggle'da hiç koşmadı, tepe bellek tahmini yaklaşık 11 GB (rapor 12, bölüm 3.2).

2026-12-12 gözlemi: ayar kapalıyken yerel fp32 çıkarım, Kaggle'daki 4-bit çıktıyla sekiz `oscar_dev` cümlesinin beşinde aynı, üçünde farklı çıktı verdi. Cümleler modelin kararsız olduğu örneklerden seçildi; oran genellenemez. Kaggle'da fp16 tabanla çıkarım (`configs/k25_cikarim_fp16.yaml`) farkı 4.914 cümlede ölçecek.

### Kopyalama eğilimi ve dolgu tokenı

K35'te çıkarıma `inference.repetition_penalty` ayarı eklendi (1,0 kapalı; 1'den küçük değer kaynak cümledeki tokenları kayırır).

- **Tuzak:** transformers'ın hazır `repetition_penalty` ayarı "görülen token" kümesine dolgu tokenlarını da katar. Toplu çıkarımda kısa cümleler soldan dolguyla uzatılır ve Mecellem'de dolgu tokenı ile cevabı bitiren token aynıdır (`<|endoftext|>`, kimlik 151643). Ayar 1'den küçükse dolgu alan satırlarda "cevabı bitir" kararı da kayırılır: çıktı cümlenin hangi grupla işlendiğine bağlı olur, tek cümle işleyen demoyla aynı çıkmaz.
- **Çözüm:** `trgec.decoding.CopyBias`. Hesap hazır ayarla aynı; dolgu ve durma tokenlarına dokunulmaz. Makaledeki vLLM dolgu kullanmadığı için oradaki davranışla örtüşür. `tests/test_decoding.py` hesabın hazır ayarla aynı, sonucun dolgudan bağımsız olduğunu ve `generate`'in ayarlayıcıyı uyguladığını sınar.
- **Yan etki:** istemde geçen noktalama tokenları da "görülmüş" sayılır; kopyalama eğilimi noktalama eklemelerini bastırmaz (yerel denemede 0,95 bir cümlenin sonuna nokta ekledi; rapor 12, bölüm 8.4).
- Ayar 1,0 iken üretim çağrısına hiçbir şey eklenmez; önceki koşularla aynı yoldan geçer.

### Unsloth sürüm kısıtı

Unsloth 2026.12.7 transformers ≤ 5.18.0 istiyor; Kaggle ortamı 5.24.0'a sabit (`requirements-kaggle.txt`). Eklenmedi (rapor 12, bölüm 3.5).
