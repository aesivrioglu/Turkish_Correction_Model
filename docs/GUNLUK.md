# Günlük

Her çalışma oturumunun sonunda en üste yeni bir kayıt eklenir. Amaç, bir sonraki oturumun (ve Claude Code'un) kaldığı yerden devam edebilmesidir.

Kayıt biçimi:

```
## YYYY-AA-GG, görev NN
- Yapılan:
- Ölçülen (sayılarla):
- Karar ya da değişiklik (varsa K numarası):
- Sorun ya da açık soru:
- Sıradaki adım:
```

## 2026-12-12 gece, görev 04 (hyperparameter denemeleri durdu; düz LoRA koşusu hazırlandı)

- Yapılan:
  - Kullanıcı kararı: "gereksiz hyperparametrelerle uğraşmayalım". İstek: düz LoRA için ayarları eldeki ölçümlerden ve veriden asistan belirlesin; NevAI-v1 bu ayarlarla düz LoRA olarak eğitilsin. Eğitim yeni bir oturumda başlayacak.
  - Ayarlar belirlendi (rapor 12, bölüm 9): hiçbir hyperparameter değişmiyor; tek fark tabanın 4-bit yerine fp16 yüklenmesi (`configs/k35_duz_lora.yaml`, bugün yazıldı ve yerelde denendi).
  - Kullanıcının "küçük model neden?" sorusu cevaplandı ve kanıtlarıyla rapor 12, bölüm 10'a yazıldı.
  - Not defteri yalın oturuma göre güncellendi (üç iş): kart 1'de düz LoRA; kart 2'de seed 43; boşalan kartta NevAI-v1 adaptörüyle fp16 tabanda çıkarım.
  - K34 ve K35'e gece notları: 2 epoch ve rank 64 koşmayacak (ön kayıttan sapma, kullanıcı kararı); kopyalama eğilimi taraması ertelendi.
  - Kota `kaggle quota` ile okundu; komut `04_ORTAM_VE_IS_AKISI.md`'ye yazıldı.
  - Commit yok, push yok, Kaggle yüklemesi ve koşusu yok.
- Ölçülen:
  - **Kota (02:02):** GPU 30 saatin 10,17'si kullanılmış, 19,83 saat kalmış; 03:00'te (Türkiye saati) 30 saate yenileniyor.
  - **Hesap:** Kaggle aracı kullanıcının hesabına `kaggle auth login` ile bağlı; e-posta araçtan görünmüyor. Yerleşik tarayıcıda Kaggle'a giriş yapılmamış.
  - **Hazır büyük model ile fine-tune edilmiş küçük model (Staruch ve Graliński 2026, Tablo 8–10; BEA-test F0.5):** EuroLLM-22B yalnızca talimatla 54,03; Qwen3-4B yalnızca talimatla 53,09, fine-tuning ile 68,61; Gemma2-9B 48,77 ve 74,30.
  - **learning rate eğrisi:** üç noktadan geçen eğrinin tepesi yaklaşık 1,95e-4; 2e-4 kalır.
  - **Testler:** 265 geçti. Yalın oturumun üç işi not defterindeki sırayla küçük modelle prova edildi: üçü de çalıştı, her biri 7/7 sette tahmin üretti.
- Karar ya da değişiklik:
  - K34 gece notu: aşama 2'nin 2 epoch'lu kolu ve aşama 3 koşmayacak; seed 43 kalır.
  - K35 gece notu: rank 64 koşmayacak; A grubu ertelendi; düz LoRA NevAI-v1'in ayarlarıyla koşacak.
  - Öneri, onaylanmadı: düz LoRA'nın ana model olma kuralı (K35 gece notu; sonuçlar görülmeden onaylanmalı).
- Sorun ya da açık soru:
  - **Yeni oturumda onay gerekenler:** (1) oturumun içeriği (üç iş, yaklaşık 5 saat); (2) düz LoRA'nın ana model olma kuralı; (3) commit, `main`'e push, `trgec-adaptorler` veri setine `d2_v4` adaptörünün yüklenmesi (klasör hazır: `outputs/kaggle_dataset/trgec-adaptorler/`), Kaggle koşusu.
  - Rank ve epoch ölçülmedi; raporda tahmin olarak yazılacak.
  - Arkadaşın Kaggle hesabı: asistana bağlanmaz; kendi hesabından kendisi çalıştırırsa olur. İstenirse onun için not defteri ve adım listesi hazırlanacak.
  - AGÜ HPC: kullanıcı erişim alabileceğini söyledi; şimdilik Kaggle. Erişim gelirse K22 ve "ücretsiz T4" çerçevesi için karar gerekir.
  - Öneri, karar gerekir: doğrulama setlerinde fine-tuning'siz büyük model referansı (rapor 12, bölüm 10); boyut merdiveninin modelleri ve verisi (bölüm 8.5).
  - K33'ün tek adaptörlü hali hâlâ yazılmadı.
- Sıradaki adım: Yeni oturumda önce `kaggle quota`, sonra yukarıdaki onaylar ve koşu. Koşu sürerken yerelde K33 taslağı ve M2 scorer. Sonuç gelince `scripts/compare_k34.py` ile düz LoRA, seed 43 ve fp16 çıkarımın NevAI-v1 ile karşılaştırması.

## 2026-12-12, görev 04 (boyut sorusu, K35 ön kaydı, oturum 1 hazırlığı)

- Yapılan:
  - Kullanıcı model boyutunun etkisini, ızgarada neyin denendiğini ve sıradaki adımı sordu; "hangi teknikleri denemek mantıklı, kısaca söyle ve başlayalım" dedi.
  - Boyut sorusu için pilot kayıtları (rapor 03) ve Rothe vd. 2021'in boyut tabloları okundu; cevap rapor 12, bölüm 8.5'te.
  - Staruch ve Graliński 2026 baştan sona okundu (rapor 12, bölüm 8.1); tarama değerleri buna göre 0,99 / 0,97 / 0,95 / 0,90 oldu.
  - Kod: `trgec.decoding.CopyBias`; `inference.repetition_penalty` ayarı (varsayılan 1,0 = kapalı); `predict.py`'de `--repetition-penalty`. Ayar 1,0 iken üretim çağrısı değişmiyor.
  - Yapılandırmalar: `k35_rp099.yaml`, `k35_rp097.yaml`, `k35_rp095.yaml`, `k35_rp090.yaml` (yalnızca çıkarım), `k25_cikarim_fp16.yaml` (nicemleme kıyasının ilk kolu), `k35_duz_lora.yaml`, `k35_rank64.yaml` (oturum 2).
  - Not defteri: oturum 1'in yedi işi; adaptör veri setinde `d2_v4` yoksa koşuyu baştan durduran denetim.
  - K35 ön kaydı; K20, K25 ve K34'e 2026-12-12 notları.
  - Yerel denemeler (CPU): gerçek NevAI-v1 adaptörüyle sekiz `oscar_dev` cümlesi; not defterindeki yedi işin küçük modelle provası; oturum 2'nin iki yapılandırmasının duman testi. Hepsi çalıştı.
  - NevAI-v1 adaptörü yükleme klasörüne kopyalandı (`outputs/kaggle_dataset/trgec-adaptorler/`). Kaggle'a yüklenmedi.
  - Commit yok, push yok, Kaggle koşusu yok. Model eğitilmedi, test setlerine dokunulmadı.
- Ölçülen:
  - **Izgarada denenen:** yalnızca learning rate, üç değer (1e-4, 2e-4, 4e-4); tam veri, 1 epoch, seed 42. Epoch (2) ve seed (43) kolu hazır ama koşmadı. Rank, alpha, dropout, grup boyu, warmup hiç denenmedi.
  - **Boyut, pilot (2.000 örnek; `gecturk_dev_2k` / `oscar_dev`):** Qwen3-1.7B → Qwen3-0.6B −11,8 / −14,6 puan. Mecellem, Qwen3-1.7B'den +18,3 / +12,7. Türkçe GPT-2 (0,75B), Qwen3-1.7B'den +5,0 / +8,4.
  - **Boyut, yayın (Rothe vd. 2021):** T5 770M → 3B BEA-test +1,9; mT5 1,2B → 3,7B Almanca +2,5, Rusça +11,9.
  - **Tahmin süresi:** aşama 1'de yedi set koşu başına 1.470 ve 1.492 sn. Dört değerlik tarama yaklaşık 1,6 saat; ikinci kartın boş süresine sığıyor.
  - **Kaggle'daki `trgec-adaptorler` veri seti:** yalnızca D1 ve D2 adaptörleri var; NevAI-v1 (`d2_v4`) yok.
  - **Mecellem tokenizer'ı:** dolgu tokenı = cevabı bitiren token (`<|endoftext|>`, 151643). Hazır `repetition_penalty` bu yüzden kullanılmadı (`03_TEKNIK_NOTLAR.md`).
  - **Yerel sekiz cümle (ölçüm değil):** 0,95 ile grup boyu 4 ve 1 aynı çıktı; 0,95 bir cümleyi değiştirdi (sona nokta); 0,90 iki doğru düzeltmeyi kaybettirdi; fazladan değişikliklerin hiçbiri geri alınmadı. Ayar kapalıyken yerel fp32 çıktı Kaggle'daki 4-bit çıktıyla beş cümlede aynı, üçünde farklı.
  - **Testler:** 265 geçti (237 + 13 `test_decoding.py` + 15 `test_k35_configs.py`).
- Karar ya da değişiklik: K35 (ön kayıt; içerik asistanın önerisi, kullanıcı "başlayalım" dedi, koşu onayı ayrı). K20, K25 ve K34'e tarihli notlar. A grubunun kuralında K34'teki 1 puan eşiği yok; nedeni K35'te yazılı.
- Sorun ya da açık soru:
  - Koşu onayı bekleniyor: commit, `main`'e push, `trgec-adaptorler` veri setinin yeni sürümü (NevAI-v1 adaptörü, yaklaşık 81 MB), Kaggle oturumu (yaklaşık 9 saat).
  - Kullanıcı hyperparameter analizinin bittiğini düşünüyordu; aşama 2 koşmadı. Öneri: aşama 2 oturum 1'de koşsun. Kullanıcı 2 epoch'lu koşuyu atlamak isterse K34'ten sapma olarak yazılır ve oturum yaklaşık 5 saate iner.
  - Kopyalama eğiliminden beklenti düşük: fazladan değişikliklerin çoğu noktalama ve büyük harf; ayar bunları bastırmıyor.
  - Boyut merdiveninin modelleri ve verisi kullanıcı kararı (K32 notu). Öneri: Qwen3-0.6B, Cosmos GPT-2 ve ufakzeka-1; NevAI-v1'in verisi; oturum 2'de.
  - Kaggle haftalık kotasında kalan süre bilinmiyor; kullanıcı denetleyecek.
  - K33'ün tek adaptörlü hali hâlâ yazılmadı (süzgeç doğrulamada üç set ortalamasını 81,9'dan 83,4'e çıkarıyor).
  - Kullanıcı iki T4'ün 32 GB sayılıp sayılmayacağını ve düz LoRA'ya geçişi sordu. Rapor 12, bölüm 3.3 düzeltildi: bellek DDP ile toplanmaz, model iki karta bölünürse toplanır; 8-bit Adam ile tam fine-tuning kâğıt üstünde sığıyor (denenmedi). Continued pretraining'in engeli bellek değil, metin miktarı. Düz LoRA için öneri: geçiş kararı ölçümden sonra; hyperparameter'lar aynı kalır. Kullanıcıya ilk oturumda 2 epoch yerine düz LoRA ve rank 64'ü koşturma seçeneği sunuldu; cevap bekleniyor.
  - **Kota (2026-12-12 02:02, `kaggle quota`):** GPU 30 saatin 10,17'si kullanıldı, 19,83 saat kaldı; 03:00'te (Türkiye saati) yenileniyor. "Kalan süre bilinmiyor" maddesi kapandı; komut `04_ORTAM_VE_IS_AKISI.md`'ye yazıldı.
  - Kullanıcı arkadaşının Kaggle hesabını asistana bağlamayı sordu. Cevap: bağlanmaz (hesap paylaşımı, Kaggle koşullarına aykırı); arkadaş kendi hesabından kendisi çalıştırırsa olur. Depo herkese açık; iki özel veri seti onunla paylaşılmalı. Arkadaş için not defteri ve adım listesi istenirse hazırlanacak.
  - Kullanıcı AGÜ'nün HPC altyapısını kullanabileceğini söyledi; şimdilik Kaggle ile devam. Erişim gelirse K22 ve "ücretsiz T4" çerçevesi (K3) için karar gerekir.
- Sıradaki adım: Onay gelirse oturum 1 (kart 1: 2 epoch; kart 2: seed 43, kopyalama eğilimi taraması, fp16 tabanla çıkarım). Sonra oturum 2 (düz LoRA, rank 64; karara göre boyut merdiveni), hedef temizliği ön kaydı, K33.

## 2026-12-11, görev 04 (teknik araştırması, Bilge modelleri, ekip hesapları; rapor 12)

- Yapılan:
  - Kullanıcı QLoRA dışındaki teknikleri (düz LoRA, tam fine-tuning, continued pretraining), bu görevde denenmemiş teknikleri, ekip arkadaşlarının Kaggle hesaplarını ve `bilge.gov.tr` modellerini sordu.
  - İki kaynak taraması yapıldı (düzeltme literatürü; eğitim yöntemlerinin T4'te uygunluğu). En kritik sekiz çalışmanın özeti ayrıca açılıp doğrulandı. Bilge sayfaları, lisansı ve Hugging Face kayıtları ile Kaggle kullanım koşulları okundu.
  - Var olan çıktılardan darboğaz ölçümleri çıkarıldı. Model eğitilmedi, test setlerine dokunulmadı, kod değişmedi.
  - Bulgular `docs/raporlar/12_teknik_arastirmasi.md`'ye yazıldı.
- Ölçülen:
  - **Kopyalama payı:** eğitim hedeflerindeki 884.466 kelimenin 128.347'si kaynaktan farklı (%14,5); kaybın %85,5'i kopyalama.
  - **NevAI-v1 precision / recall:** `gecturk_dev_2k` 90,8 / 94,7; `gpt_dev` 88,7 / 84,4; `oscar_dev` 62,8 / 84,4; `edge_dev` 87,7 / 91,1; `edge_dev_v4` 93,1 / 93,5. Darboğaz precision.
  - **Hız:** 9.431.453 token 14.935 saniyede; saatte 2,27 milyon token (tek T4). Haftalık kota iki kartla yaklaşık 136 milyon token; Mecellem'in ön eğitimi yaklaşık 225 milyar.
  - **Tam fine-tuning belleği (hesap):** Mecellem 31,0 GB (AdamW) ve 20,6 GB (8-bit Adam), T4'e sığmaz. Qwen3-0.6B 10,7 ve 7,2 GB, sığar.
  - **Bilge:** bugün indirilebilenler 9B base, embedding 1B ve 27B çeviri. Bilge-1B-base ve 27B-it yayımlanmadı. Lisans `bilge-community-1.0` (Apache 2.0 + ek hükümler).
  - **Unsloth** 2026.12.7 transformers ≤ 5.18.0 istiyor; Kaggle'da 5.24.0'a sabitliyiz.
- Karar ya da değişiklik: Yok. Rapor 12, bölüm 7'deki paket öneridir; K35 ön kaydı yazılmadı.
- Sorun ya da açık soru:
  - K34 aşama 2 hâlâ onay bekliyor. Yeni tekniklerin hepsi onun ölçeceği seed gürültüsüne göre yorumlanacak.
  - Rank bizde hiç ölçülmedi. K34'teki "rank etkisiz" gerekçesi Biderman vd. 2024 ile zayıfladı.
  - Yerel CPU çıkarımı fp32 taban kullanıyor, adaptör 4-bit tabanda eğitildi; farkın büyüklüğü ölçülmedi.
  - Ekip hesapları yalnızca hesap sahibi kendisi çalıştırırsa kullanılabilir. `CLAUDE.md` projeyi tek kişilik tanımlıyor; ekip varsa kullanıcı onayıyla güncellenir.
  - Kaynak taramalarının makale gövdelerinden okuduğu tablo değerleri yeniden denetlenmedi (rapor 12, "Doğrulama düzeyi").
- Sıradaki adım: Kullanıcının seçimi. Önerilen sıra: K34 aşama 2; `repetition_penalty` taraması (yalnızca çıkarım); düz LoRA ve rank 64 oturumu; hedef temizliğiyle NevAI-v2 verisi. Onay gelirse K35 ön kaydı yazılır.

## 2026-12-11, görev 04 (K34 aşama 1 sonuçları, rapor 11)

- Yapılan:
  - Kaggle çekirdeği sürüm 12 tamamlandı; çıktılar `outputs/kaggle/k34_asama1/` altına indirildi (1,1 GB; iki adaptör tam).
    - Bitişi izleyen yerel bekçi oturum sırasında kendiliğinden durmuştu (çıkış kodu 4, çıktısız); koşuyu etkilemedi.
  - Tahminler yedi doğrulama setinde ERRANT-TR ile skorlandı. Uç durum setlerinin kategori özeti çıkarıldı. K34 kuralı `scripts/compare_k34.py` ile çalıştırıldı. Test setlerine dokunulmadı.
  - Bulgular `docs/raporlar/11_hyperparameter_izgarasi.md`'ye yazıldı; K34'e aşama 1 sonucu notu eklendi.
  - Aşama 2 hazırlandı: `configs/k34_lr2e-4_ep2.yaml`, `configs/k34_lr2e-4_seed43.yaml`, yapılandırma testi, duman testleri, not defterinde `PARALLEL_RUNS`. Başlatılmadı.
- Ölçülen:
  - **Eğitim:** iki koşu da 4.617 adım; 3,19 ve 3,24 sn/adım (NevAI-v1 tek başına 3,24); tepe bellek 8,69 GB. Yan yana çalıştırma yavaşlatmadı.
  - **Üç set ortalaması:** NevAI-v1 (2e-4) 81,9; 1e-4 81,2 (fark −0,6, aralık −1,1 / −0,1); 4e-4 81,2 (−0,7, −1,2 / −0,1).
  - **Anlamlı kayıplar:** `oscar_dev` −1,2 ve −1,6; `edge_dev_v4` −2,3 ve −2,0. `gecturk_dev_2k`, `gpt_dev` ve `edge_dev`'de anlamlı fark yok.
  - **K34 kuralı:** iki koşu da üç koşulun hiçbirini sağlamadı. 2e-4 kalır ve aşama 2'nin en iyi learning rate'i.
  - **validation loss:** 1,50'den 400 adımda 0,09'a; yaklaşık 1.200. adımdan sonra 0,076–0,083 arasında yatay. Bitişte 0,0794 ve 0,0800. Overfitting yok, ama son üçte ikide ilerleme de yok.
  - **Ölçüm tuzağı:** transformers 5.24 doğrulama örneklerini seed'e bağlı gruplara ayırıyor. Aynı model seed 42 ile 0,7748, seed 43 ile 0,8054 validation loss veriyor; elle ölçülünce ikisi de 0,7748. Seçimi etkilemiyor (F0.5); seed 43'ün eğrisinin yalnızca şekli yorumlanacak (rapor 11, bölüm 6).
- Karar ya da değişiklik: Yok. K34 kuralının sonucu: NevAI-v1'in learning rate'i (2e-4) kalır.
- Sorun ya da açık soru:
  - Tek seed: farkın gürültüden büyük olup olmadığını aşama 2'nin seed tekrarı gösterecek.
  - Aşama 2 yaklaşık 9 saat Kaggle oturumu ister; kullanıcı onayı bekleniyor (commit, `main`'e push, Kaggle).
- Sıradaki adım: Onay gelirse aşama 2 (2e-4 ile 2 epoch; 2e-4 seed 43). Beklerken yerelde K33'ün tek adaptörlü hali ve M2 scorer.

## 2026-12-11, görev 04 (K34 hazırlığı: validation loss kaydı, iki kartlı çalıştırıcı)

- Yapılan:
  - Kullanıcı ızgarayı tam veriyle seçti ("Tam veriyle"). K34 ön kayıt olarak `01_KARARLAR.md`'ye yazıldı: aşamalar, seçim kuralı, bedel.
  - **Validation loss** (`scripts/train.py`, `trgec.mixture.load_validation_loss_records`): beş doğrulama setinden 200'er örnek, eğitimden önce, 400 adımda bir ve son adımda.
    - Örnek seçimi koşunun seed'inden bağımsız; seed tekrarı aynı örneklerde ölçülür. Test setleri reddedilir.
    - `label_names=["labels"]` ve `prediction_loss_only=True` verildi; ikisi olmadan PEFT ile validation loss ya hiç hesaplanmaz ya da belleği taşırır (`03_TEKNIK_NOTLAR.md`).
    - `run_meta.json`'a `eval_losses`, `epochs` ve `seed` eklendi.
  - **İki kart** (`scripts/run_parallel.py`): her iş tek bir karta bağlı ayrı süreç; ikinci kart 180 sn sonra başlar; özetler sonunda birleşir, zip bir kez kurulur.
    - `run_pilot.py`'ye `--summary` ve `--no-pack` eklendi.
    - `pack_outputs` ile `merge_summaries` `trgec.pilot`'a taşındı.
    - Duman testi klasör adı `smoke_<çalışma>__<model>` oldu: yan yana iki duman testi aynı klasöre yazmasın.
  - **Yapılandırmalar:** `configs/k34.yaml` (ortak taban), `k34_lr1e-4.yaml`, `k34_lr4e-4.yaml`. Grup doğrudan 2 × 8; NevAI-v1 de bellek yüzünden 2 × 8 ile eğitilmişti, etkin grup 16.
  - **Not defteri:** `kaggle/calistirici.ipynb` ve Kaggle'a gönderilecek kopya (`outputs/kaggle_kernel/`) `PARALLEL_RUNS` ile güncellendi. Kopyadaki adaptör hücresi depodaki şablona da geçti. Ek olarak `free -h` ve `nproc` çıktısı kaydedilir.
  - Belgeler: `03_TEKNIK_NOTLAR.md` (iki tuzak), `04_ORTAM_VE_IS_AKISI.md`, `kaggle/README.md`, görev 04.
- Ölçülen:
  - `pytest -q`: 236 test geçti (9 yeni). Yeni testlerden biri aşama 1 yapılandırmalarının NevAI-v1'den yalnızca learning rate'te ayrıldığını sınıyor.
  - **Yan yana duman testi** (`run_parallel.py`, CPU, iki iş): ikisi de çıkış kodu 0 ile bitti (14,0 ve 13,1 dk). Her biri 7/7 set tahmin etti; iki özet tek dosyada birleşti. İki işin ilk validation loss değeri aynı (0,7748): örnek seçimi yapılandırmadan bağımsız.
  - **Duman testi** (`train.py --smoke-test`, iki yapılandırma): validation loss başta, her 2 adımda ve son adımda ölçüldü; learning rate yapılandırmadan geldi (1e-4 ve 4e-4).
    - İlk sürüm son adımı iki kez ölçüyordu: transformers 5.24 son adımı zaten ölçüyor. Ek çağrı kaldırıldı.
  - **Veri:** Kaggle veri setindeki 15 dosya (D2-v4 kaynakları, `v4_haric`, yedi doğrulama seti) yereldekilerle birebir aynı (md5). Yükleme gerekmiyor.
- Karar ya da değişiklik: K34 (ön kayıt, kullanıcı kararı). Seçim kuralında beş setin hiçbirinde anlamlı kötüleşme olmaması koşulu uç durum setlerini de kapsıyor (`edge_dev`, `edge_dev_v4`).
- Sorun ya da açık soru:
  - Commit, push ve Kaggle koşusu kullanıcı onayı bekliyor. Kaggle not defteri depoyu `main`'den klonladığı için değişikliklerin `main`'e gitmesi gerekiyor.
  - Çalışma ağacında önceki oturumlardan commit edilmemiş işler de var (rapor 09–10, `trgec.postprocess`, `trgec.guard`). `guard.py`, `postprocess.py`'yi içe aktarıyor; ikisi birlikte commit edilmeli. Zemberek içe aktarması tembel olduğundan Kaggle'da ek kurulum gerekmiyor (denendi).
  - **Seçim kuralının kodu** sonuçlar gelmeden yazıldı:
    - `scripts/compare_k34.py`: üç koşul, aşama 2 için en iyi koşu, hatasız cümle oranları.
    - `trgec.bootstrap.paired_bootstrap_mean`: üç set ortalamasının eşleştirilmiş bootstrap'ı; 2 yeni test.
    - Sınama: D2-v4'ü D2 ile karşılaştırınca rapor 08'deki beş fark ve aralık birebir çıktı (ör. `edge_dev_v4` +8,1, +5,9 / +10,4). Üç set ortalaması farkı −0,1 (−0,6 / +0,4).
- Başlatıldı (kullanıcı onayı: "Evet, başlat"):
  - İki commit: `0112ad8` (rapor 09–10, çıkarım sonrası kod, toplantı özeti) ve `764a266` (K34 hazırlığı). İkisi de `main`'e gönderildi.
  - Kaggle çekirdeği sürüm 12, 2026-12-11 02:06'da başladı: aşama 1, iki kartta yan yana. Süre sınırı 10 saat; beklenen süre yaklaşık 5,5 saat.
  - Bitişi yerelde 10 dakikada bir kontrol eden bir bekçi çalışıyor.
- Sıradaki adım: Koşu bitince çıktıları indir (`outputs/kaggle/k34_asama1/`), ERRANT-TR ile skorla, `scripts/compare_k34.py` ile K34 kuralını çalıştır, rapor 11'i yaz. Aşama 2'nin yapılandırmaları kurala göre hazırlanır; Kaggle'da başlatmak için ayrıca onay istenir.

## 2026-12-11, görev 04 (ızgara: tam veri önerisi; Colab ve Lightning AI değerlendirmesi)

- Yapılan:
  - Kullanıcı ızgaranın neden hâlâ başlamadığını sordu ve Kaggle'a ek olarak Google Colab ile Lightning AI kullanmayı önerdi. Değerlendirme sohbette verildi.
  - Kotanın nasıl sayıldığına kendi kayıtlarımızdan, iki platformun ücretsiz koşullarına web'den bakıldı. Model çalıştırılmadı, test setlerine dokunulmadı.
- Ölçülen:
  - **Kota oturum süresiyle düşüyor (kayıtlarımızdan):** oturumlarımız iki T4'lüydü.
    - Deneme koşusu (yaklaşık 0,4 saat) ve sekiz adaylık pilot (2 saat 55 dakika) sonrasında kullanım yaklaşık 4,5 saat görünüyordu. Kart başına sayılsaydı bu ikisi tek başına en az 6,6 saat ederdi.
    - pilot2 oturumu (2,8 saat) kullanımı yaklaşık 7 saate çıkardı (rapor 03, bölüm 6 ve 10.8).
    - Sonuç: ikinci kartı kullanmak kotaya ek yük getirmiyor.
  - **Alt kümede epoch ölçülemez:** 15 bin örnekte 1 epoch 938 adım, tam veride 4.617. 15 binde ikinci epoch'un kazancı büyük olasılıkla eksik eğitimden gelir. Veri 6 binden 64 bine çıkınca (pilot7 → D2) skor setine göre 1,6–7,1 puan arttı. learning rate'te de kısa eğitim yüksek değeri kayırır.
  - **Süre (3,235 sn/adım):** tam veri 1 epoch yaklaşık 5 saat (tahmin ve validation loss dahil), 2 epoch yaklaşık 9,5 saat.
  - **Colab (resmî SSS):** ücretsiz kaynak garanti değil, sınırlar yayımlanmıyor ve zamanla değişiyor, boşta kalan oturum kapanıyor.
  - **Lightning AI:** ücretsiz koşullar 2026'da değişmiş. İkincil kaynaklar çelişiyor: bir kaynak tek seferlik 30 kredi (25'i kart ekleyince), öbürü aylık 50 GPU saati diyor. Resmî fiyat sayfası doğrulanamadı.
- Karar ya da değişiklik: Yok. Öneri değişti ve onay bekliyor:
  - Izgara tam veriyle, yalnızca Kaggle'da, iki kartta.
    - Oturum 1, yaklaşık 5,5 saat: learning rate 1e-4 ve 4e-4, 1 epoch, yan yana. 2e-4 hücresi NevAI-v1 olarak hazır.
    - Oturum 2, yaklaşık 10 saat: en iyi learning rate ile 2 epoch; yan kartta en iyi 1 epoch ayarının ikinci seed'i.
    - Toplam yaklaşık 15,5 saat. 15 binlik ızgara (yaklaşık 6 saat) artı son model için zorunlu tam veri koşusu (5–10 saat) aşağı yukarı aynı tutuyor.
  - 2 epoch işe yararsa komşu learning rate'te bir oturum daha (yaklaşık 10 saat). Tam 3 × 2 ızgara tam veriyle yaklaşık 25 saat eder.
  - Colab ve Lightning AI şimdilik kullanılmayacak, yedek kalacak. Bir ızgaranın koşuları aynı donanım ve yazılımda olmalı.
- Sorun ya da açık soru:
  - Kullanıcı daha önce 15 bin örneği seçmişti; seçim yeniden onun.
  - 2 epoch'lu oturum 12 saatlik sınıra yaklaşık 2 saat pay bırakıyor; iki süreç işlemciyi paylaşırsa yavaşlama olabilir.
- Sıradaki adım: Kullanıcı seçince K34, validation loss kaydı, iki kartı kullanan çalıştırıcı, `--smoke-test` ve `pytest`; sonra commit/push onayı ve Kaggle koşusu.

## 2026-12-11, görev 04 (ızgara tasarımı: 15 bin örnek, learning rate × epoch; ikinci T4)

- Yapılan:
  - Kullanıcı grid search istedi (15 bin örnek) ve gerekirse ikinci bir Kaggle hesabında paralel eğitim önerdi. Değerlendirme sohbette verildi.
  - Üç şey kontrol edildi. Model çalıştırılmadı, test setlerine dokunulmadı.
    - Önceki Kaggle oturumlarının `nvidia-smi` çıktısı (`outputs/kaggle/{deneme2,pilot,pilot2,pilot34,pilot5}/trgec-pilot.log`).
    - Kodun hangi ekran kartını kullandığı (`scripts/run_pilot.py`, `train.py`, `predict.py`).
    - Kaggle kullanım koşulları (web).
- Ölçülen:
  - **Her oturumda iki T4 var, biri boşta:** günlüklerde GPU 0 ve GPU 1 listeleniyor. Kod yalnızca birini kullanıyor (`run_pilot.py`: `CUDA_VISIBLE_DEVICES` varsayılanı `0`; `device_map={"": 0}`). `CUDA_VISIBLE_DEVICES` dışarıdan verilirse ikinci kart seçilebiliyor.
  - **İkinci hesap kurallara aykırı:** Kaggle kullanım koşulları birden fazla etkin hesabı yasaklıyor; yaptırımı hesabın kapatılması.
  - **Kotanın iki kartlı oturumda nasıl sayıldığı doğrulanamadı.** Oturumlarımız zaten iki kartlıydı; ikinci kartı kullanmak saat başına harcamayı değiştirmez, süreyi kısaltır.
  - **15.000 örnek, D2-v4 oranlarında:** `gecturk_train_v3` 4.858, `edge_train_v3` 2.256, `edge_train_v3_organik` 963, `gpt_train_v3` 3.644, `organic_clean_v3` 1.215, `gecturk_dada_v4` 890, `edge_train_v4_ek` 1.174. Epoch başına 938 adım (tam eğitimin %20'si).
- Karar ya da değişiklik: Yok. Öneri değişti ve onay bekliyor; onaylanırsa K34 olarak yazılır.
  - 3 × 2 ızgara, altı koşu: learning rate {1e-4, 2e-4, 4e-4} × epoch {1, 2}; 2e-4 ve 1 epoch hücresi bugünkü ayar (taban).
  - Üst değer 3e-4 yerine 4e-4: ızgarada değerler eşit oranla artıyor, aralık daha geniş.
  - İki T4'te paralel, tek oturumda. İkinci Kaggle hesabı açılmayacak.
  - Seçim kuralı aynı: bir hücre ancak tabana göre üç set ortalamasında en az 1 puan öndeyse, eşleştirilmiş bootstrap aralığı sıfırın üstündeyse ve hiçbir sette anlamlı biçimde kötü değilse seçilir.
- Sorun ya da açık soru:
  - **Süre (tahmin):** 1 epoch'lu koşu yaklaşık 75 dk, 2 epoch'lu yaklaşık 124 dk; altı koşu sırayla yaklaşık 10 saat, iki kartta yaklaşık 5,5–6 saat. İki süreç aynı 4 çekirdeği paylaşacağı için yavaşlama olabilir; ilk oturumda görülecek.
  - Tek seed: altı hücrenin en iyisi şans eseri iyi görünebilir. 1 puanın altındaki farklar ayar değiştirmek için yeterli sayılmayacak.
  - Alt küme sonuçları tam ölçeğe kısmen taşınır; kazanan hücre tam ölçekte bir kez doğrulanır. 2 epoch'lu bir hücre kazanırsa bu yaklaşık 9 saatlik bir koşu demek; o karar o zaman verilir.
  - Paralel çalıştırma için küçük kod gerekir: iki iş kuyruğu, taban modelin bir kez indirilmesi, özet dosyasına eşzamanlı yazımın önlenmesi.
- Sıradaki adım: Kullanıcı onaylarsa K34; alt küme seçimi (seed'li rastgele), `scripts/train.py`'ye validation loss kaydı, altı yapılandırma, paralel çalıştırıcı, `--smoke-test` ve `pytest`; sonra commit/push onayı ve Kaggle koşusu.

## 2026-12-11, görev 04 (hyperparameter denemesinin yeniden tasarımı: 20 bin örnek, üç kol)

- Yapılan:
  - Kullanıcı alt kümeyi en az 20 bine çıkarmayı ve altı kol yerine en verimli üç kolu önerdi. Ayrıca ayarların birlikte değiştirilmesini ve en iyi ayarların nasıl bulunduğunu sordu. Değerlendirme sohbette verildi.
  - İki varsayım kontrol edildi. Yalnızca eğitim dosyaları okundu; model çalıştırılmadı, test setlerine dokunulmadı.
    - Alt kümenin nasıl seçildiği: `trgec.mixture` her dosyanın ilk `limit` kaydını alıyor.
    - LoRA rank hakkındaki literatür bulgusu: QLoRA makalesi web'den okundu.
- Ölçülen:
  - **20.000 örnek, D2-v4 oranlarında:** `gecturk_train_v3` 6.478, `edge_train_v3` 3.007, `edge_train_v3_organik` 1.284, `gpt_train_v3` 4.858, `organic_clean_v3` 1.619, `gecturk_dada_v4` 1.187, `edge_train_v4_ek` 1.566. Toplam 19.999 (`v4_haric` düşülmeden); 1.250 adım, tam eğitimin %27'si.
  - **İlk N kayıt altı dosyada temsil edici:** sınıf payı ve hatasız oranı farkı en çok 1,3 puan.
  - **`gecturk_dada_v4` kural sırasına göre dizili:** ilk 1.187 kaydın %75,2'si `rule_1` (dosyada %33,9), `rule_6` %14,8 (dosyada %48,9). Bu dosyada ilk N kayıt temsil etmiyor.
  - **QLoRA (Dettmers vd. 2023), bölüm 4:** en kritik LoRA hyperparameter'ı adaptörün kaç katmana eklendiği; "projection dimension r" performansı etkilemiyor (LLaMA 7B, Alpaca; ek A.1'deki ızgara r 8–256). Bizim ayar zaten bütün doğrusal katmanlar. Başka model ve görev: kanıt değil, ön beklenti.
- Karar ya da değişiklik: Yok. Öneri değişti ve onay bekliyor; onaylanırsa K34 olarak yazılır.
  - Alt küme 20.000 örnek.
  - Dört koşu: taban (learning rate 2e-4, rank 16, 1 epoch), learning rate 1e-4, learning rate 3e-4, 2 epoch. Rank kolları ve ikinci seed çıkarıldı.
  - İkinci seed yerine önceden yazılan eşik: üç set ortalamasında en az 1 puan ve eşleştirilmiş bootstrap aralığı sıfırın üstünde; hiçbir sette anlamlı kötüleşme yok.
- Sorun ya da açık soru:
  - **Süre:** koşu başına yaklaşık 1,5 saat (eğitim 44–65 dk, tahmin yaklaşık 22 dk); 2 epoch'lu koşu yaklaşık 2,6 saat. Toplam yaklaşık 6–7 GPU saati; bir tam eğitimden (4,6 saat) pahalı.
  - Alt küme sonuçları learning rate ve epoch için tam ölçeğe kısmen taşınır (adım sayısı 3,7 kat az). Kazanan çıkarsa tam ölçekte tek koşuyla doğrulanır.
  - Tek tek deneme, yalnızca birlikte değişince işe yarayan ayar çiftlerini göremez. İki kol birden kazanırsa birleşimi ayrıca denenir.
  - Alt küme seçimi için `trgec.mixture`'a seed'li rastgele seçim eklenmeli (`gecturk_dada_v4` yüzünden).
- Sıradaki adım: Kullanıcı onaylarsa K34, alt küme seçimi, `scripts/train.py`'ye validation loss kaydı, kol yapılandırmaları, `--smoke-test` ve `pytest`; sonra commit/push onayı ve Kaggle koşusu.

## 2026-12-10, görev 04 (toplantı özeti PDF'i; hyperparameter denemesi ve veri temizliği planı)

- Yapılan:
  - 11 Aralık danışman toplantısı için 5 sayfalık özet hazırlandı: `docs/sunum/2026-12-11_ara_degerlendirme.pdf`; kaynağı aynı klasördeki `.html`.
    - İçerik: hedef ve yayımlanmış skorlar, yapılanlar, sekiz aday, veri karışımları, hyperparameter tablosu ve training loss eğrisi, validation sonuçları, hedefe uzaklık, denemeler, sıradaki adımlar, danışmanla netleştirilecekler.
    - Sayılar rapor 02–10, `01_KARARLAR.md` ve eğitim kayıtlarından aktarıldı. Yeni ölçüm yok; model çalıştırılmadı, test setlerine dokunulmadı.
    - PDF, HTML'den Edge'in başsız kipiyle basıldı (`msedge --headless --print-to-pdf`); grafikler satır içi SVG. Yeni bağımlılık eklenmedi. Üretici betik oturum karalama klasöründe (`ozet_pdf.py`); depoya girmedi.
  - Kullanıcı küçük hyperparameter denemesini, veri temizliği kararını da ondan sonra vermeyi istedi. Deneme planı ve temizlik seçenekleri sohbette sunuldu.
- Ölçülen: Yeni ölçüm yok. PDF'e giren NevAI-v1 validation değerleri (precision / recall / F0.5; `outputs/eval/d2_v4__Mecellem-Qwen3-1.7B-TR__correct/`):
  - `gecturk_dev_2k` 90,8 / 94,7 / 91,6; `gpt_dev` 88,7 / 84,4 / 87,8; `oscar_dev` 62,8 / 84,4 / 66,2;
  - `edge_dev` 87,7 / 91,1 / 88,4; `edge_dev_v4` 93,1 / 93,5 / 93,2.
- Karar ya da değişiklik: Yok. Önerilen deneme onay bekliyor; onaylanırsa ön kayıt olarak K34 yazılır.
  - 6.000 örnek, D2-v4 oranlarında; yalnızca validation setlerinde.
  - Altı kol: taban (rank 16, learning rate 2e-4, 1 epoch, seed 42), aynı ayar seed 43 (gürültü tabanı), rank 8 (alpha 16), rank 32 (alpha 64), learning rate 3e-4, 2 epoch.
  - Eğitim sırasında validation loss kaydı (`scripts/train.py`'ye ek).
- Sorun ya da açık soru:
  - **Süre düzeltmesi:** Önceki mesajdaki "kol başına 12–13 dakika" yalnızca eğitim süresiydi. Yedi validation setinde tahminle birlikte kol başına yaklaşık 40 dakika; altı kol yaklaşık 4–4,5 GPU saati.
  - 6.000 örnek tam eğitimin 1/12'si. Küçük veride hızlı öğrenen ayar iyi görünür; deneme yön verir, kesin cevabı tam ölçekte tek koşu verir.
  - Veri temizliğinin etkisi 6.000 örnekte ölçülemez (yaklaşık 100 çift değişir); etkisi ancak tam eğitimde görülür.
  - Hedefe uzaklık ölçülemiyor: test setleri açılmadı. PDF bunu açıkça söylüyor (bölüm 7).
  - Eğri çizimi için matplotlib yeni bağımlılık; kullanıcıya sorulacak. Kaggle koşusundan önce commit ve push için ayrıca onay gerekir.
  - PDF'te öğrenci adı, danışman ve üniversite yok; kullanıcı isterse eklenir.
- Sıradaki adım: Kullanıcı planı onaylarsa K34; `scripts/train.py`'ye validation loss kaydı, kol yapılandırmaları, `--smoke-test` ve `pytest`; sonra commit/push onayı ve Kaggle koşusu. Veri temizliği kararı denemenin sonucuna göre.

## 2026-12-10, görev 04 (uzun girdi ölçümü, hyperparameter özeti, eğitim eğrileri)

- Yapılan:
  - Kullanıcının üç sorusu cevaplandı: "uzun girdi" ile ne kastedildiği, kullanılan hyperparameter'lar ve birbirleriyle bağlantıları, eğitim eğrilerinin çizilip çizilemeyeceği.
  - "Uzun girdi" önerisi veriyle sınandı. Yalnızca doğrulama setleri ve eğitim dosyaları okundu; model çalıştırılmadı, test setlerine dokunulmadı. Sonuç rapor 09 bölüm 2.2'ye ek ölçüm olarak yazıldı.
  - NevAI-v1 eğitiminin kayıtlı üç eğrisi (training loss, learning rate, gradient norm) sohbet içinde çizildi. Depoya kod ya da şekil eklenmedi.
- Ölçülen:
  - **Uzun tek cümle sorun değil:** `gecturk_dev_2k`'de F0.5 1–10 kelimede 90,2; 21–40 kelimede 92,2; 41+ kelimede 92,5 (17 satır).
  - **`oscar_dev`'deki düşüş precision'dan:** 77,1 (1–10 kelime) → 60,2 (41+; 46 satır). Recall %84–89 arasında sabit; precision 74,6 → 56,2.
  - **Düşüşün kaynağı altının kapsamı:** Türkçe karakter düzeltmelerinin altında bulunma oranı her uzunlukta %83–86. Modelin eklediği 158 noktalamanın hiçbiri altında yok; büyük harf düzeltmelerinde oran %69 → %18.
  - **Uzun satırların içeriği** (46 satır, asistan okudu): yaklaşık 34'ü noktasız art arda yazılmış birkaç cümle, 9'u tek uzun resmi cümle, 3'ü liste ya da ilan.
  - **Çok cümleli satırlar:** eğitimde 4.527 (%6,1). `edge_dev_v4`'te fark yok (92,9 ve 93,2). `gpt_dev`'de çok cümleli 28 satır 80,6, tek cümleliler 88,4; kaçanlar cümle başı büyük harf ve noktalama.
  - **Eğitim kayıtları:** D1, D2 ve D2-v4 için her 20 adımda loss, learning rate ve gradient norm kayıtlı (`trainer_state.json`). D2-v4'te gradient norm ortalaması 0,26; kayıtlı 230 noktanın 3'ü 1,0 eşiğinin üstünde, üçü de ilk 200 adımda.
  - **Loss tek başına kalite ölçüsü değil:** son %10'un ortalaması D1 0,012; D2 0,032; D2-v4 0,030. En düşük loss D1'de, ama D1 organik doğrulama setlerinde geride.
- Karar ya da değişiklik: Karar yok. Asistanın önerisi değişti: önerilen NevAI-v2 turundan "uzun girdi" parçası çıkarıldı (kanıtı zayıf).
- Sorun ya da açık soru:
  - validation loss eğrisi yok: `scripts/train.py` eğitim sırasında değerlendirme yapmıyor, yalnızca son iki kayıt noktası saklanıyor. Eğri ancak yeni bir koşuda, eğitim betiğine küçük bir ekle alınabilir.
  - Yerel ortamda grafik kitaplığı kurulu değil (matplotlib, plotly yok). Şekilleri dosyaya kaydetmek yeni bağımlılık ister; kullanıcıya soruldu.
  - Ölçüm betikleri oturum karalama klasöründe (`uzunluk_olcumu.py`, `uzunluk_ek.py`); depoya girmedi.
- Sıradaki adım: Kullanıcı kararı bekleniyor: uzun girdi parçası olmadan sade tur (önce küçük hyperparameter duyarlılık denemesi, tam eğitim onun sonucuna göre) ya da doğrudan test hazırlığı. Tur seçilirse önce ön kayıt (K34) yazılıp gösterilir.

## 2026-12-10, görev 04 (ana model NevAI-v1; eğitim verisi denetimi)

- Yapılan:
  - Kullanıcı kararı: ana model D2-v4, adı NevAI-v1 (K32, 2026-12-10 notu). D2 ∩ D2-v4 uzlaşması reddedildi: iki kat çıkarım ve uç durum kaybı. K33 taslağı tek adaptörlü olarak yeniden yazılacak.
  - Ad kontrolü: Hugging Face model aramasında "nevai" 0 sonuç. Web aramasında aynı adla ürün bulunmadı (benzer ad: neevai.io).
  - Kullanıcının "daha temiz veri ve hyperparameter analizi" önerisi için iki ölçüm yapıldı. Yalnızca CPU; model çalıştırılmadı, test setlerine dokunulmadı.
    - D2-v4 eğitiminin loss eğrisi (`trainer_state.json`).
    - Eğitim hedeflerinin denetimi: çıkarım sonrası süzgeçlerin sınıflandırıcıları (`trgec.postprocess`) D2-v4'ün 73.863 eğitim çiftine uygulandı. Betik oturum karalama klasöründe (`veri_denetimi.py`); depoya girmedi.
- Ölçülen:
  - **Loss:** onda birlik dilimlerde 0,096 → 0,042 → 0,038 → 0,036 → 0,036 → 0,033 → 0,031 → 0,031 → 0,031 → 0,030. Son %40 düz. Her örnek bir kez görüldüğü için bu, görülmemiş örnekteki loss'un tahmini; darboğaz optimizasyon değil.
  - **GPT GEC çiftleri (17.889):**
    - 754'ünde (%4,2) hedef bir kelimeyi başka kelimeyle değiştiriyor, ekliyor ya da siliyor ("uzak değişim").
    - 518'inde (%2,9) düzeltmenin yeni metninde Zemberek'in çözümleyemediği sözcük var.
  - **Okuma** (asistan, 30'ar örnek; kullanıcı doğrulamadı):
    - Uzak değişimlerin yaklaşık 21'i gerçekten yanlış: `biletsiz → ücretsiz`, `adasim → arkadaşım`, `kilçiklarindan → küçüklerinden`, `egitmenden → eğitimden`.
    - Geçersiz sözcük işaretlerinin yaklaşık 10'u gerçek sorun: `Irkcilik → Irkçilik`, `Aişe → Aise`, `o**tu**rtulur`. Gerisi özel ad ve yabancı sözcük.
  - **Öbür dosyalar:** uç durum dosyalarında uzak değişim %0,3–0,6. GECTurk dosyalarındaki işaretler (111 ve 77 satır) hizalama kayması; kirlilik değil.
  - **Hatasız organik (5.973):** 3.000'lik örneklemde 244 cümlede çözümlenemeyen sözcük var; temiz sayılan GECTurk'te 220. Gerçek artıklar az ama var: `bi` (10), `gore`, `albumlerde`, `ınsanlar`.
  - **Model veriyi taklit ediyor:** D2-v4'ün `gpt_dev` çıktısında düzeltmelerin %1,3'ü uzak değişim (23 / 1.754); GPT GEC eğitim çiftlerinde %1,2 (788 / 63.453). Geçersiz sözcük üreten düzeltme modelde %1,7, eğitimde %0,9.
- Karar ya da değişiklik: K32'ye 2026-12-10 notu eklendi (ana model, ad). Başka karar yok.
- Sorun ya da açık soru:
  - Otomatik bulunabilen kirlilik karışımın en fazla %2'si ve çıkarım sonrası süzgeçlerin zaten geri aldığı türler. Temizliğin skora etkisi küçük beklenir (süzgecin `gpt_dev` kazancı +1,2).
  - Geçerli ama yanlış kelime (`metro polisine → metropolise`) ve eşiğin altındaki yeniden yazmalar otomatik bulunamıyor.
  - Önerilen tek sınırlı tur (NevAI-v2 adayı; Kapı B'yi açar, ön kayıt ister): GPT GEC'te işaretli en fazla 1.272 çiftin çıkarılması, birleştirilmiş uzun girdi örnekleri, 6.000 örnekle küçük hyperparameter duyarlılık denemesi. Kullanıcı kararı bekleniyor.
- Sıradaki adım: Kullanıcı turu isterse ön kayıt (K34) ve rapor 11. İstemezse K33'ün tek adaptörlü hali ve test hazırlığı (M2 scorer).

## 2026-12-10, görev 04 (durum özeti ve yön sorusu: veri turu ve hyperparameter optimization)

- Yapılan:
  - Kullanıcının iki sorusu cevaplandı: proje hangi aşamada, ve bundan sonra veri iyileştirme ile hyperparameter optimization yapılmalı mı.
  - Yalnızca mevcut belgeler ve sonuçlar okundu. Bu kayıt dışında dosya, kod ya da karar değişmedi; hiçbir model çalıştırılmadı, test setlerine dokunulmadı.
- Ölçülen: Yeni ölçüm yok. Değerlendirmede kullanılan mevcut sayılar:
  - D2 → D2-v4 (yaklaşık 10 bin hedefli ek örnek): üç set ortalaması 82,00 → 81,87; hedef kategorilerde +8,1 (rapor 08).
  - Learning rate 2e-4 ile 1e-4 arasındaki fark 0,7–1,6 puan, aralıklar örtüşüyor (rapor 05, bölüm 12.2). Denenmiş başka hyperparameter yok.
  - Çıkarım sonrası işlem yeni eğitim olmadan +2,8 (82,1 → 84,9; rapor 10).
- Karar ya da değişiklik: Yok. Öneri: şimdi yeni veri turu ya da hyperparameter optimization yapılmasın. Önerilen sıra: K33 → iki geçişli çıkarım ve boyut merdiveni eğitimleri → M2 scorer → test setleri → quantization, verimlilik tablosu, görülmemiş alan → analiz, demo, rapor.
- Sorun ya da açık soru:
  - Yeni bir veri turu ancak test setleri açılmadan önce temiz olur; karar anı şimdi. Kullanıcı isterse dar sürüm: tek ön kayıtlı tur, yalnızca uzun ve çok cümleli girdi, hyperparameter taraması yok. Bu yol Kapı B'yi açar.
  - M2 scorer hâlâ bağlı değil (`scripts/evaluate.py`, film yorumlarında `NotImplementedError`). Etiketleyicinin 84,2'siyle kıyas için test değerlendirmesinden önce gerekli (K15).
  - Hedef sayıları: film yorumları 84,2; OSCAR testi 55,4 (ikinci referans 62,8); tweetler 79,0; hatasız cümlede değişiklik %5'in altı.
- Sıradaki adım: Kullanıcı yolu seçecek. Önerilen yol seçilirse ilk iş K33'ün onayı.

## 2026-12-10, görev 04 (çıkarım sonrası işlem ve emniyet kemeri, rapor 10)

- Yapılan:
  - Kullanıcı yönü seçti: "Önce çıkarım tarafı". Rapor 09'daki süzgeçler ve iki adaptör uzlaşması koda döküldü:
    - `src/trgec/postprocess.py`: düzeltmeleri kelime düzeyinde ayırma, uzak değişim ve Zemberek süzgeçleri, uzlaşma;
    - `src/trgec/guard.py`: harf düzeyinde emniyet kemeri (`char_change_ratio`, `apply_char_guard`);
    - `scripts/postprocess.py`: var olan tahmin dosyalarına uygular (`--b`, `--guard`).
  - 11 son işlem ve 3 kemer testi eklendi; 227 testin hepsi geçiyor.
  - Doğrulama setleri ERRANT-TR ile kesin olarak skorlandı. Hiçbir model çalıştırılmadı; test setlerine dokunulmadı.
  - Kesin skorlamada bir hata bulundu ve düzeltildi.
    - Eşit uzunluktaki yeniden bölme blokları ("yada her hangi → ya da herhangi") kelime kelime bölünüyordu.
    - Kaymış eşleşmeler uzak sayılıyor, doğru düzeltmeler geri alınıyordu: `gecturk_dev_2k`'da geri alınan 57 düzeltmenin 48'i altında vardı.
  - Kısaltma istisnası katlanmış biçimde karşılaştırılıyor ("tsk" = "tşk"); 16.038 düzeltmeden 3'ünün kararı değişti.
  - Bulgular `docs/raporlar/10_cikarim_sonrasi.md` içinde; K33 taslağı bölüm 5'te.
- Ölçülen (F0.5, üç set ortalaması: `gecturk_dev_2k`, `gpt_dev`, `oscar_dev`):
  - **Token oranlı kemer (K14) zararlı:** hiçbir eşikte F0.5'i artırmıyor; 0,40'ta `gpt_dev` 88,5 → 64,1.
  - **Harf düzeyinde kemer:** Doğrulama altınlarında yanlış alarm %0. Yapay bozuk çıktılarda alakasız cümlenin %100'ünü, eklemenin %76–89'unu, yarıda kesilmenin %64–73'ünü yakalıyor. Model çıktılarında yalnızca üretim sınırına dayanan cümlelerde devreye giriyor.
  - D2 + kemer 82,1; D2 + süzgeç 83,5; D2 ∩ D2-v4 84,0; **D2 ∩ D2-v4 + süzgeç 84,9.** Birincil adayın setleri: `gecturk_dev_2k` 92,8, `gpt_dev` 90,0, `oscar_dev` 72,0, `edge_dev` 91,2.
  - Birincil adayın D2 + kemer'e göre farkı beş sette de anlamlı: +1,5, +1,5, +5,6, +2,0 ve `edge_dev_v4`'te +4,4. Kazanç iki yarıda da var.
  - Bedeli: `edge_dev_v4`'te D2-v4 + kemer 93,2, birincil aday 89,5; recall 93,5 → 71,1.
  - Rapor 09'daki benzetim kesin sonuçtan setlerde en fazla 0,7 puan sapıyor.
- Karar ya da değişiklik: K33 taslağı hazırlandı. Kapsamı: yeni kemer tanımı, süzgeçler, uzlaşma, test için altı yapılandırma, birincil sistem D2 ∩ D2-v4 + süzgeç. Kullanıcı onayı bekliyor; `01_KARARLAR.md`'ye eklenmedi.
- Sorun ya da açık soru:
  - `oscar_dev` kazancı iyimser olabilir; altın sözlükle üretilmiş.
  - Uzlaşma, D2-v4'ün yeni kategorilerdeki kazancını kısmen siliyor. Alternatif birincil sistem D2-v4 + süzgeç: ortalama 83,4, `edge_dev_v4` 93,8.
  - Süzgeçler doğrulama hatalarına bakılarak tasarlandı; doğrulama kazancı iyimser bir tahmin.
  - Bölme sorununun bir türü kaldı: SequenceMatcher'ın kaymalı "de" eşleşmeleri, `gecturk_dev_2k`'da yaklaşık 5 düzeltme.
- Sıradaki adım:
  - Kullanıcı K33'ü onaylarsa `01_KARARLAR.md` ve görev 04 güncellenir; commit ayrıca onaylanır.
  - İki geçişli çıkarım (K25, madde 3) test setleri açılmadan doğrulamada denenir.
  - Sonra Kaggle'da test tahminleri (D1, D2, D2-v4) ve tek seferlik değerlendirme.

## 2026-12-10, görev 04 (dört kategorili eğitim önerisinin değerlendirilmesi)

- Yapılan:
  - Kullanıcının önerisi değerlendirildi: dört kategoride (uç durum, film yorumu, OSCAR, tweet) geliştirilmiş veriyle ince ayar ve daha çok veri.
  - Dosya, kod ya da karar değişmedi.
- Ölçülen (mevcut sonuçlardan, F0.5):
  - **Aynı karışım, 10,6 kat veri (pilot7 6.000 → D2 63.901):** GECTurk +7,1, `gpt_dev` +1,6, `oscar_dev` +2,0, `edge_dev` +6,7.
    - Kabaca, veriyi her ikiye katlamak sentetik setlerde yaklaşık +2, organik setlerde yaklaşık +0,5 getiriyor.
  - **Yeni tür veri, 1,8 kat (D1 → D2, organik veri):** `gpt_dev` +4,7. Aynı türden veriyle bu artışta yalnızca yaklaşık +0,4 beklenirdi.
  - **Aynı türden hedefli ek (D2 → D2-v4):** genel setlerde fark yok, hedef kategorilerde +8,1.
  - **Literatürde de aynı tablo:** Ersoy ve Yıldız'da 1,74 milyon satırlık OSCAR GEC ile 55,4, 79 bin satırlık daha temiz GPT GEC ile 62,8. Veri kalitesi miktardan önemli.
- Karar ya da değişiklik: Yok.
- Sorun ya da açık soru:
  - Dört ayrı model ya da kipsiz bir karışım, test setlerinin çelişen altın kapsamını (rapor 09, bölüm 3) çözmüyor.
  - Test alanlarına benzeyen veri, o alanları "görülmüş" yapar; AS2'nin genelleme iddiası değişir.
  - Film yorumu ve tweet kaynaklarında sızıntı riski yüksek.
  - Önerilen dar sürüm: tek model, iki kip ("yalnızca kural hataları" ve "tam düzeltme"), uzun ve çok cümleli girdi. Bu yol Kapı B'yi açar ve ön kayıt (K33) ister.
- Sıradaki adım: Kullanıcı seçecek: önce çıkarım tarafı (rapor 09) mı, yoksa kipli veri turunun planı mı.

## 2026-12-09, görev 04 (sızıntı denetimi ve yön analizi, rapor 09)

- Yapılan:
  - Kullanıcının isteğiyle bağımsız bir sızıntı denetimi yapıldı. D2-v4'ün yedi eğitim dosyası, yedi doğrulama seti ve üç test seti karşılaştırıldı.
    - Projedeki taramaya iki katman eklendi: Türkçe karakteri ASCII'ye katlayan tam eşleşme ve iki yönlü ortak kelime dizisi.
  - D2'nin doğrulama hataları düzeltme sınıfına ve uzunluğa göre ayrıldı.
  - Eğitim dosyalarının düzeltme profili çıkarıldı. Test altınlarının nasıl üretildiği makalelerden okundu.
  - Doğrulamada, yeniden eğitim gerektirmeyen seçenekler denendi: Zemberek geçerlilik süzgeci, uzak değişim süzgeci, D2 ∩ D2-v4 uzlaşması ve üçlü oylama.
  - Bulgular `docs/raporlar/09_sizinti_ve_yon_analizi.md` içinde.
  - Kısa literatür taraması yapıldı. 05_KAYNAKLAR'a şunlar eklendi:
    - Cetvel;
    - Ersoy ve Yıldız'ın Tablo 4'ünden kalan sayılar;
    - Kara vd.'nin Tablo 3'ündeki mGPT ve NMT sonuçları.

    Bulabildiğimiz kadarıyla yaklaşık 2B'lik bir Türkçe decoder LLM'i QLoRA ile cümle düzeyinde GEC için eğitip üç test setinde ölçen yayımlanmış bir çalışma yok.
  - Hiçbir model test setinde çalıştırılmadı; hiçbir karar değişmedi.
- Ölçülen:
  - **Sızıntı:** Eğitim ile test arasında tam, katlanmış ya da ortak dizi düzeyinde çakışma yok. Tek eşleşme, bir tweette de geçen 5 kelimelik genel bir kalıp.
    - Doğrulama setlerinde 3 cümle (`oscar_dev_clean` 2, `edge_dev` 1) Türkçe karakter farkıyla GPT GEC eğitiminde var.
    - `oscar_dev_clean`'deki bir satır bir OSCAR test satırıyla 8 kelime paylaşıyor.
  - **D2'nin düşük precision'lı sınıfları:**
    - Uzak sözcük değişimi: P 0,01–0,73, her sette zararlı.
    - `oscar_dev`'de yakın yazım (P 0,22) ve noktalama ekleme (0 / 96). Altın bu türleri düzeltmediği için.
  - **Uzunluk:** `oscar_dev` F0.5 0–10 tokende 76,1, 40 tokendan uzun satırda 62,3. Eğitimde 40 kelimeyi aşan örnek %0,7.
  - **Altın kapsamı:**
    - Film yorumlarını uzman yalnızca GECTurk hata türleri için etiketledi.
    - OSCAR testi elle düzeltildi.
    - `oscar_dev`, OSCAR GEC eğitim verisinden geliyor ve altını sözlükle otomatik üretilmiş, "kısmen doğru". OSCAR testi için yanlı bir vekil.
  - **Benzetim, üç set ortalaması:**
    - D2: 81,99.
    - D2 + iki süzgeç: 83,59.
    - D2 ∩ D2-v4 + iki süzgeç: 84,98. Dört sette de D2'den iyi; temiz altınlı setlerde +1,5 ile +2,6.
    - Üçlü oybirliği + süzgeçler: 85,80, ama `gpt_dev` recall'u 85 → 73.
  - **Tokenizer:** Mecellem, Qwen3 tokenizer'ını kullanıyor. Kelime başına 2,59 token; Türkçe karaktersiz yazımda 2,78.
- Karar ya da değişiklik: Yok. Öneriler kullanıcının kararını bekliyor:
  - K14 notu: süzgeçler emniyet kemerine girer.
  - K25 notu: D2 ∩ D2-v4 uzlaşması.
  - Kapı B'yi yeniden açmak: uzun girdi verisi ya da kapsam talimatı.
- Sorun ya da açık soru:
  - Ana model kararı (D2 ya da D2-v4) hâlâ kullanıcıda. D2 ∩ D2-v4 uzlaşması üçüncü bir seçenek.
  - Emniyet kemeri ayarında `oscar_dev` tek başına kullanılmamalı.
  - Benzetim sayıları yaklaşık; uygulanınca ERRANT-TR ile yeniden skorlanmalı.
- Sıradaki adım: Kullanıcının seçtiği yön için ön kayıt yazmak. Ardından emniyet kemeri ve iki geçişli çıkarım; en son test setlerinde tek seferlik ölçüm.

## 2026-12-07, görev 04 (D2-v4 koşusu ve K32 seçimi, rapor 08 bölüm 6)

- Yapılan:
  - Kullanıcı onayıyla iki commit (`f834281`, `efc7894`) ve push.
  - Kaggle'a yüklemeler:
    - `trgec-pilot-veri` veri setinin yeni sürümü;
    - özel adaptör veri seti `trgec-adaptorler` (D1, D2).
  - Kaggle çekirdeği sürüm 11. Önce D2-v4 eğitildi, sonra D2 ve D1 512 sınırıyla tahmin üretti. Toplam yaklaşık 5,5 saat.
  - Çıktılar `outputs/kaggle/v4_kosu/` altına indirildi. D2-v4 adaptörü `repo/outputs/adapters/d2_v4__Mecellem-Qwen3-1.7B-TR` altında.
  - Üç model ERRANT-TR ile skorlandı. Ayrıca:
    - eşleştirilmiş bootstrap;
    - GECTurk kural tablosu;
    - `edge_dev` ve `edge_dev_v4` kategori tabloları;
    - kayıpların okunması;
    - altın hatalarına duyarlılık analizi.
  - Kullanıcının elle denediği cümleler yerelde D2 ve D2-v4 ile çalıştırıldı.
- Ölçülen (F0.5, D2 → D2-v4):
  - `gecturk_dev_2k` 91,3 → 91,6.
  - `gpt_dev` 88,5 → 87,8 (−0,7; −1,5 / +0,2).
  - `oscar_dev` 66,2 → 66,2.
  - `edge_dev` 89,2 → 88,4 (anlamlı değil).
  - `edge_dev_v4` 85,1 → 93,2 (+8,1; +5,9 / +10,4).
  - `rule_1` tam doğru %70,5 → %80,1 (3'e 17, p ≈ 0,003).
  - Üç setin ortalaması: D2 82,00, D2-v4 81,87.
  - Yerel denemede D2-v4, D2'nin kaçırdığı `Moğolistandadır`, `Oda beni seviyor` ve `oda bizimle geldi` cümlelerini düzeltti.
- Karar ya da değişiklik:
  - K32 kuralı uygulandı. Koşul 1 sağlandı, koşul 2 sağlanmadı (−0,13). **D2 ana model olarak kalıyor.**
  - Kurala dokunulmadı.
- Sorun ya da açık soru:
  - Fark çok küçük ve yönü altın hatalarına bağlı. Eğitim hedef temizliği denetiminin işaretlediği 43 altın çıkarılınca D2-v4 +0,03 önde.
  - Yalnızca D2-v4'ün değiştirdiği dokunulmaz ve hatasız cümlelerin çoğu aslında doğru düzeltme (`Putin'de → Putin de`, `Tabi → Tabii`).
  - Kuralın sonucunu kabul etmek ya da sonuç sonrası bir notla değiştirmek kullanıcının kararı. Soruldu.
- Sıradaki adım:
  - Kullanıcının seçim kararı.
  - Sonra emniyet kemeri eşiği ve iki geçişli çıkarım (ana model üzerinde, doğrulama setlerinde).
  - Ardından test setlerinde tek seferlik değerlendirme: D1, D2 ve D2-v4.

## 2026-12-06 (akşam), görev 04 (ek uç durum kategorileri, K32 ek notu, rapor 08 bölüm 7)

- Yapılan:
  - Kullanıcının isteği: Türkçede sık yapılan hatalar araştırılsın, veride olmayanlar D2-v4 koşmadan eklensin; özellikle bağlama bağlı olanlar.
  - Hata dağılımı analizi (`scripts/error_profile.py`):
    - gerçek web metninin (OSCAR GEC eğitim havuzu, 14.000 cümle; eğitimde yok) hata türleri ile eğitimdeki karşılıkları kıyaslandı;
    - aday kalıplar sayıldı.
  - Yedi kategori eklendi: `zamir_dada`, `kesme_cok_ek`, `sosyal_kisaltma`, `konusma_gelecek`, `konusma_kalip`, `bitisik_kalip`, `tabii`. Bağlama bağlı olanlarda hata yalnızca Zemberek'in kişi eki ve fiil kökü bilgisiyle bağlam kesinse üretiliyor (`trgec.quality.zemberek_verb_info`). Ek olarak eş biçim dokunulmazları kondu (`bende de var`, `bu oda`, `tabi tutuldu`).
  - Temizlik genişledi: `şuan`, `nekadar`, `tabi ki`, kişi eki uyan `bende geliyorum`.
  - Organik taşıyıcı havuzu 45.000'e çıktı; kotalar taşıyıcı sayısına göre ayarlandı.
  - Üretilen örnekler okundu. İlk sürümde eş biçim dokunulmazlarının bir kısmının yanlış olduğu görüldü (`bende yapmak istiyorum`, `hata tabi.`). Seçim sıkılaştırıldı; kalan 61 cümle tek tek okundu, hepsi doğru.
  - `pytest -q`: 212 geçti.
- Ölçülen:
  - Gerçek metinde hataların %81'i Türkçe karakter; eğitimde de en büyük tür (48.892 düzenleme).
  - Eğitimdeki düzeltme sayıları, önce → sonra:
    - sosyal medya kısaltması: 8 → 511;
    - `tabii`: 82 → 339;
    - bitişik kalıp: 44 → 539;
    - zamir + de/da: 306 → 606.
  - Temizlik 117 → 239. 96'sı `bende geliyorum` türü; 94'ü D2'nin organik dosyalarından.
  - Sonuç dosyaları:
    - `edge_train_v4_ek` 5.802;
    - `edge_dev_v4` 724;
    - `gecturk_dada_v4` 4.399 (değişmedi);
    - D2-v4 73.863 örnek.
  - D1 35.143 ve D2 63.901 değişmedi. Sızıntı taraması temiz.
- Karar ya da değişiklik: K32 ek notu (seçim kuralı aynı).
- Sorun ya da açık soru:
  - Bağlama bağlı üç kategoride kesin bağlamlı taşıyıcı az (311–353). Eş biçim dokunulmazları da az (42 + 19).
  - Sosyal medya kısaltmaları film yorumları altınında karşılık bulmayabilir (sınırlılık).
- Sıradaki adım: Kullanıcı onayıyla commit, push, Kaggle yüklemeleri (veri seti yeni sürümü, `trgec-adaptorler`) ve koşu (yaklaşık 5,3 saat).

## 2026-12-06 (devam), görev 04 (push ve D2'nin yerel denemesi)

- Yapılan:
  - Kullanıcı onayıyla iki commit (`14ddc15` rapor 07 ve 512 sınırı, `70b878e` D2-v4) ve push yapıldı.
  - D2 (`d2_v3`) adaptörü yerelde CPU'da `scripts/correct.py` ile denendi. Mecellem'in ağırlıkları pilotta önbellekten silindiği için kullanıcı onayıyla yeniden indirildi (4,06 GB, revizyon `107c316`, Kaggle'dakiyle aynı).
  - `correct.py`'nin varsayılan talimatı `correct` (yalnızca düzelt) yapıldı (K29). Etiketli eski pilot adaptörleri için `--mode label` verilir. `docs/04_ORTAM_VE_IS_AKISI.md` güncellendi.
- Ölçülen (elle seçilmiş 8 cümle; skor değil, gözlem):
  - Hız: CPU'da fp32, cümle başına yaklaşık 7 sn; model 5 sn'de yükleniyor.
  - Doğru düzeltilenler: `Bende → Ben de`, `kalıcam → kalacağım`, `kayıp ettim → kaybettim`, `Yarın ki → Yarınki`, `herkez → herkes`, `beyendim → beğendim`, `sizede → size de`.
  - Doğru cümlelere dokunmadı (`Çanakkale'de ... deniz de`).
  - Kaçırdı: `farkettim` (doğrusu `fark ettim`); D2-v4'ün yardımcı fiil kategorisi tam olarak bunu hedefliyor.
  - `buluştukda → buluştuk da`: dilbilgisi açısından geçerli bir cümle, ama asıl kastedilen büyük olasılıkla `buluştuğumuzda`.
- Kullanıcının elle denemesi (6 cümle) ve kapsam ölçümü:
  - Kaçırılanlar:
    - `oda bizimle geldi` ve `Oda beni seviyor` (doğrusu `o da`);
    - `Moğolistandadır` (doğrusu `Moğolistan'dadır`);
    - `Dünya'nın` (genel anlamda `dünyanın`).

    `Kül Tigin` hata sayılmadı: akademik yazımın çoğu böyle, TDK hükmü bulunamadı.
  - Doğru olanlar:
    - `eren → Eren`;
    - `Üniversitesi'ne → Üniversitesine` (kurum adına gelen ek kesmeyle ayrılmaz).
  - Zamir + de/da (`oda → o da`):
    - D2'nin eğitim verisinde yalnızca yaklaşık 27 `oda → o da` düzeltmesi var. Hedefte doğru `oda` yaklaşık 66 kez geçiyor. D2-v4'ün de/da ek seti 29 `o da` örneği daha ekliyor.
    - Doğrulamada zamir + de/da ayırma: D1 11/11, D2 7/11.
  - Eksik kesme:
    - Eğitimde 1.165 kesme ekleme örneği var, ama bulunma + ek-fiil türünden (`'dadır`) yalnızca 1 tane.
    - Hedeflerde kesmesi eksik kalan özel ad çok az (D2'de yaklaşık 44 kayıt); sorun kirlilik değil, kapsam.
    - `edge_dev`'de kesme ekleme: D1 19/24, D2 16/24.
  - Taşıyıcı bulunurluğu (yeni kategori kurulursa):
    - GECTurk havuzunda çok ekli kesmeli özel ad 885 cümlede, doğru yazılmış `o/bu/şu da` 475 cümlede.
    - GPT GEC'te sırasıyla 113 ve 72.
- Sorun ya da açık soru: Yerelde temel model fp32, Kaggle'da 4-bit yükleniyor; yerel çıktı, skorlanan tahminlerden yer yer farklı olabilir.
- Sıradaki adım: Kullanıcı kararı. İki seçenek var:
  - İki küçük hedefli ekleme (zamir + de/da gerçek kelime hataları, çok ekli eksik kesme) K32'ye ek notla D2-v4'e katılır;
  - ya da D2-v4 olduğu gibi koşar.

  Sonra Kaggle yüklemeleri ve koşu.

## 2026-12-06, görev 04 (hedefli veri turu D2-v4, rapor 08)

- Yapılan:
  - Kullanıcı kararıyla hedefli veri turu eklendi. Kapsam ve seçim kuralı test setleri açılmadan K32'de donduruldu; K25'e not düşüldü. D1 ve D2 değişmedi.
  - Doğrulama verisine dayanarak kapsam daraltıldı:
    - Harf uzatma dışarıda kaldı: `oscar_dev` uzatmayı 19'un 17'sinde koruyor, GPT GEC 88'in 58'inde kısaltıyor.
    - Hedef kirliliğinin %0,18 olduğu ölçüldü.
    - GECTurk'te `rule_1` için 4.244, `rule_6` için 11.632 serbest cümle bulundu.
  - Kod:
    - yardımcı fiil üreticisi (`find_yardimci_fiil`), hedef denetimi (`target_errors`), Zemberek ile yardımcı fiil ve bulunma eki denetimi;
    - `prepare_data.py --step sample_v4 / leakage_v4`;
    - karışımda hariç listesi (`mix.exclude`);
    - `run_pilot.py --adapter-from / --run-suffix` (hazır adaptörle yalnızca tahmin);
    - `edge_dev_v4` skorlama ve özet desteği.

    v3 üretiminin kategori listesi sabitlendi (`V3_CATEGORIES`); yeni bulucu v3'ü değiştirmiyor.
  - Veri üretildi:
    - `v4_haric` 117;
    - `gecturk_dada_v4` 4.399;
    - `edge_train_v4_ek` 2.800;
    - `edge_dev_v4` 180.

    D2-v4 70.983 örnek. Sızıntı taraması temiz. Kaggle'daki v3 kopyalarının yereldekilerle birebir aynı olduğu doğrulandı.
  - Yerel duman testi: D2-v4 eğitimi ve hazır adaptörle tahmin, 7 setin hepsinde geçti.
  - Kaggle not defteri hazırlandı (D2-v4 eğitimi, ardından D2 ve D1 için `__n512` tahminleri). Adaptör veri seti klasörü yerelde hazır (155 MB); yüklenmedi.
- Ölçülen: Yalnızca veri istatistikleri; model koşusu yok. Yardımcı fiil hataları 472 bitiştirme, 192 ayırma, 136 ünsüz tekleşmesi.
- Karar ya da değişiklik: K32 (yeni), K25 notu.
- Sorun ya da açık soru: Kaggle'a yükleme için kullanıcı onayı gerekiyor: veri seti yeni sürümü ve yeni özel adaptör veri seti. Commit ve push için de onay gerekiyor.
- Sıradaki adım:
  - Onayla commit, push, yüklemeler ve Kaggle koşusu (yaklaşık 5 saat).
  - Sonra K32'deki seçim kuralıyla D2 ile D2-v4'ün karşılaştırılması.
  - Ardından emniyet kemeri eşiği ve iki geçişli çıkarım.

## 2026-12-04 (gece), görev 04 (D1 ve D2 ana eğitimleri, rapor 07)

- Yapılan:
  - Kullanıcı onayıyla commit `8e59cf0` ve push yapıldı.
  - D2 ve D1, Kaggle çekirdeğinin 10. sürümünde aynı oturumda eğitildi. Eğitim 204 + 112 dk sürdü, tahmin 2 × 20 dk.
  - Çıktılar ve adaptörler `outputs/kaggle/ana_egitim/` altına indirildi.
  - Doğrulama setlerinde skorlandı. D2–D1 farkı eşleştirilmiş bootstrap ile ölçüldü. GECTurk kuralları, uç durum kategorileri ve dokunulmaz bozmalar incelendi. Rapor 07.
- Ölçülen (F0.5, pilot7 → D1 / D2):
  - `gecturk_dev_2k` 84,2 → 91,6 / 91,3.
  - `gpt_dev` 86,9 → 83,8 / 88,5.
  - `oscar_dev` 64,2 → 65,9 / 66,2.
  - `edge_dev` 82,3 → 86,6 / 89,0.
  - D2 − D1: `gpt_dev` +4,7 (+3,3 / +6,2), `edge_dev` +2,4 (+0,2 / +4,7). GECTurk ve OSCAR'da fark anlamlı değil.
  - Hatasız cümlede değişiklik (D1 / D2): `gecturk_dev_2k` %4,4 / %4,1; `gpt_dev_clean` %10,4 / %5,2.
  - Cümle sınırı 26,6 → 76,1; gereksiz kesme 64,0 → 92,5 (pilot7 → D2).
- Karar ya da değişiklik:
  - Kullanıcı kararıyla üretim sınırı 256'dan 512'ye çıktı (K20, 2026-12-04 gece notu; `configs/base.yaml`). Karar test setleri açılmadan verildi.
  - Batch bellek yüzünden 2×8'e düştü; etkin batch 16 olduğu için ayar değişmiş sayılmaz.
- Sorun ya da açık soru:
  - D2 de/da kurallarında D1'in gerisinde (`rule_1` 18'e 4 cümle). Bitişik bağlacı bulunma ekine çeviriyor: `kavanozuda → kavanozda`.
  - Gürültülü OSCAR'da tekrar döngüsü var (D2'de 1 cümle). Emniyet kemeri bu durum için.
- Sıradaki adım:
  - Emniyet kemeri eşiğini doğrulama setlerinde seç (yerelde, CPU).
  - Doğrulama tahminlerini 512 sınırıyla ve iki geçişli çıkarımla yeniden üret (Kaggle).
  - Kullanıcı `okuma_edge_dev.csv`'yi okur.
  - Ardından test setlerinde tek seferlik değerlendirme.

## 2026-12-04 (akşam), görev 03b (pilot7 ve Kapı B)

- Yapılan:
  - Kullanıcı onayıyla commit `611049e` ve push yapıldı; Kaggle veri setine yeni sürüm yüklendi.
  - pilot7 Kaggle'da koştu (sürüm 9, 36 dakika). Tahminler skorlandı. Rapor 06, bölüm 5.
  - Kapı B parametreleri kullanıcı kararıyla seçildi: `max_len` 512, 1 epoch, keşif listesi (boyut merdiveni, nicemleme, iki geçişli çıkarım). pilot7 gerileme göstermediği için Kapı B kapandı (K11, K20, K25 notları).
  - D1 ve D2 yapılandırmalarına doğrulama setleri eklendi; duman testleri geçti.
- Ölçülen, pilot6 → pilot7 (F0.5):
  - `gecturk_dev_2k` 84,3 → 84,2.
  - `gpt_dev` 85,2 → 86,9.
  - `oscar_dev` 62,2 → 64,2.
  - Hatasız cümlede değişiklik: `gecturk_dev_2k` %5,5 → %4,6; `gpt_dev_clean` %10,4 → %8,4.
  - `edge_dev` (yeni set) 82,3: noktalama 100, özel ad eki 91,8, cümle sınırı 26,6, gereksiz kesme R %36,7.
  - Dokunulmaz bozma %7,2; yaklaşık yarısı organik taşıyıcıdaki gerçek hatalar.
- Sorun ya da açık soru:
  - Organik taşıyıcılarda Zemberek'in kabul ettiği yazım hataları (`üstüste`) ve 3 `Correct:` artığı var.
  - Cümle sınırı kategorisi pilotta zayıf; tam eğitimde izlenecek.
- Sıradaki adım:
  - Kullanıcı onayıyla commit, push ve D2 + D1 tam eğitimi (yaklaşık 4,5 saat).
  - Kullanıcı `okuma_edge_dev.csv`'yi okur.

## 2026-12-04 (öğleden sonra), görev 03b (veri boşlukları, rapor 06)

- Yapılan:
  - Kullanıcı, veri setindeki eksiklerin bulunup kapatılmasını istedi; pilotu asistana bıraktı.
  - Gap analizi yapıldı:
    - organik hata dağılımı ile sentetik kapsamın karşılaştırması;
    - pilot6'nın doğrulama kaçırmaları;
    - girdi biçimi (uzunluk, emoji, URL).
  - Dört yeni kategori: özel ad eki uyumu, noktalama, cümle sınırı, boşluk.
  - Genişletilen üç kategori: kesme eksik (küçük harf ve ASCII aynı sözcükte), Türkçe karakter (bütün cümle, i yerine ı), büyük harf (unvan, yer ve kurum adı ikinci öğesi). TDK Büyük Harfler ve Noktalama sayfaları yeniden okundu.
  - Organik taşıyıcılar ayrı dosyada, yalnızca D2'de (K30 korunuyor).
  - İki cümlelik taşıyıcı, gürültü belirteçleri, kesme hatası taşıyan taşıyıcı süzgeci, hatadan sonra ikinci sızıntı süzmesi.
  - Örnekler okunarak beş sorun bulundu ve düzeltildi (rapor 06, bölüm 4).
  - Okuma tablosu yenilendi: 690 satır.
  - `configs/pilot7.yaml` hazır; duman testi geçti.
- Ölçülen:
  - Organik düzenlemelerin %65'i Türkçe karakter.
  - pilot6'nın `gpt_dev`'de kaçırdıkları: noktalamanın %49'u, birleştirmenin %55'i, kesmenin %29'u.
  - Organik veride kesmesi unutulan özel adların %44'ü küçük harfle de yazılmış.
  - Uç durum seti 15.901 örnek: 11.143'ü haber, 4.758'i organik; 12.300 hatalı cümle.
  - D1 35.143, D2 63.901 örnek.
  - D2 token uzunluğu: %95'lik dilim 194, %99'luk dilim 262; K11'in önerdiği 224'te örneklerin %2,4'ü çıkıyor.
  - `pytest -q`: 197 geçti. Sızıntı taraması temiz.
- Karar ya da değişiklik: K30, 2026-12-04 notu.
- Sorun ya da açık soru:
  - Commit izin denetimine takıldı. Commit, push ve pilot7 kullanıcı onayı bekliyor.
  - Kapı B kararları bekliyor: `max_len`, epoch sayısı, keşif listesi.
- Sıradaki adım:
  - Onaydan sonra commit, push, Kaggle veri seti ve pilot7.
  - Sonuçlar gelince Kapı B'nin kapanması, ardından D1 ve D2 tam eğitimleri.

## 2026-12-04 (devam), görev 03b (pilot6)

- Yapılan:
  - Commit `2984dfd` ve push. Kaggle veri setine yeni sürüm yüklendi (değişen dosyalar: `gecturk_train_v3`, `edge_train_12k`, `edge_dev`).
  - pilot6 Kaggle'da koştu (not defteri sürüm 8, 34 dakika). Tahminler indirildi, ERRANT-TR ile skorlandı, `summarize_edge.py` çalıştı. Rapor 05, 13.5.
- Ölçülen:
  - F0.5, pilot5 → pilot6:
    - `gecturk_dev_2k` 82,4 → 84,3; recall 81,3 → 84,6.
    - `gpt_dev` 85,5 → 85,2.
    - `oscar_dev` 62,8 → 62,2.
    - `edge_dev` 89,3 (yeni set, pilot5 ile kıyaslanamaz).
  - Kural başına tam doğru, pilot5 → pilot6: `rule_1` %43,2 → %49,3, `rule_5` %68,6 → %78,5, `rule_6` %67,6 → %73,1. Nadir kurallar korundu. Toplam tam doğru 1.633 → 1.667 (pilot3: 1.672).
  - `gpt_dev_clean`'de değişiklik oranı %8,8 → %10,4 (4 cümle). Değişikliklerin çoğu gerçek düzeltme, çünkü bu setin altınları kirli.
  - Eğitim: loss 0,334 → 0,048, 375 adım, 721 sn, 4×4 grup.
- Karar ya da değişiklik: Yeni örnekleme kalır. pilot6 son pilot; kullanıcıyla 2026-12-04'te konuşuldu, bundan sonra yeni pilot ancak bir şey açıkça bozulursa yapılır.
- Sorun ya da açık soru: Rapor ve günlükteki pilot6 sonuçları henüz commit edilmedi.
- Sıradaki adım:
  - Kullanıcı yeni `okuma_edge_dev.csv`'yi okur.
  - Kapı B maddeleri: OSCAR'ın karışımdan çıkması, `max_len`, epoch sayısı, keşif listesi (en fazla üç teknik).
  - Ardından D1 ve D2 tam eğitimleri.

## 2026-12-04, görev 03b (GECTurk örneklemesi: alt sınır)

- Yapılan:
  - Kullanıcı "alt 500, üst 3.500" önerisini onayladı (K10, 2026-12-04 notu).
  - `sampling.capped_sample`'a `min_per_rule` eklendi. Fonksiyon üç aşamalı: önce alt sınır (nadir önce), sonra rastgele doldurma (üst sınırla), en son tamamlama. Alt sınır verilmezse pilot5'teki sonucu birebir veriyor (gerçek havuzda denendi). Üç yeni test eklendi.
  - `configs/base.yaml`: `gecturk_min_per_rule: 500`, `gecturk_max_per_rule: 3500`. `prepare_data.py --step edge_v3` ile GECTurk alt kümesi ve uç durum setleri yeniden üretildi; GPT GEC dosyaları değişmedi.
  - Sızıntı taraması v3, uç durum eğitiminde bir cümlenin `edge_dev` ile 8 kelimelik ortak dizi paylaştığını buldu (aynı haberden iki cümle). `_build_edge_sets` artık önce doğrulama setini kuruyor, sonra onunla ortak dizi paylaşan üretim taşıyıcılarını atıyor. Tarama temiz.
  - `outputs/okuma_edge_dev.csv` yeni setle yeniden üretildi (540 satır, yeri bulunamayan dokunulmaz yok).
  - `configs/pilot6.yaml` (pilot5 ile aynı, yeni veri). pilot5 verisinin yedeği: `data/processed/yedek_pilot5/`.
- Ölçülen:
  - GECTurk alt kümesi, kural başına cümle (v2 / pilot5 / yeni): `rule_1` 2.094 / 1.056 / 2.068; `rule_5` 1.769 / 906 / 1.862; `rule_6` 5.429 / 2.500 / 3.500; `rule_11` 904 / 2.234 / 1.017; `rule_22` 610 / 2.057 / 768. 500'ün altındaki kuralların hepsi alındı. `rule_6` dışında her kural v2'deki sayısını koruyor ya da artırıyor.
  - Yeni `edge_dev`'in yalnızca 74 cümlesi pilot5'teki setle ortak.
  - `pytest -q`: 191 geçti.
- Sorun ya da açık soru: Değişiklikler commit edilmedi. pilot6 için commit, push ve Kaggle veri setinin yeni sürümü kullanıcı onayı bekliyor.
- Sıradaki adım:
  - Onay gelirse pilot6 (tek kol, yaklaşık 45 dakika).
  - Bakılacak: `gecturk_dev_2k`'de de/da kuralları geri geliyor mu, nadir kuralların kazancı korunuyor mu?
  - Kullanıcı yeni `okuma_edge_dev.csv`'yi okur.
  - Ardından Kapı B maddeleri.

## 2026-12-03 (akşam), görev 03b (pilot5 sonuçları ve okuma tablosu)

- Yapılan:
  - `scripts/edge_reading_sheet.py`: `edge_dev`'i okumak için `outputs/okuma_edge_dev.csv` (540 satır, kategoriye göre sıralı, değişen yer köşeli ayraçla işaretli, iki e/h sütunu).
  - Özel ad gövdesi çıkarımı `prepare_data.py`'den `trgec.edgecases.collect_proper_stems`'e taşındı; `candidate_spans` eklendi. `pytest -q`: 188 geçti.
  - pilot5 (Kaggle v7, iki kol) bitti; tahminler indirildi, ERRANT-TR ile skorlandı, `summarize_edge.py` çalıştı. Rapor 05, bölüm 12.
  - TDK "Kesme İşareti" sayfası yeniden okundu: `Anayasa'nın` ve kişi adından sonraki unvan (`Dışişleri Bakanı'nın`) altınları doğru.
- Ölçülen:
  - F0.5, pilot5 2e-4: `gecturk_dev_2k` 82,4 (pilot3 89,7, pilot4 84,8); `gpt_dev` 85,5; `oscar_dev` 62,8; `edge_dev` 88,8 (altın doğrulanmadı). 1e-4 her sette 0,7–1,6 puan geride; aralıklar örtüşüyor.
  - Hatasız cümlede değişiklik: `gecturk_dev_2k` %5,8; `gpt_dev_clean` %8,8; `edge_dev` dokunulmaz %2,0.
  - GECTurk: nadir kurallar arttı (`rule_10` %24 → %64, `rule_21` %14 → %57), de/da düştü (`rule_1` %56 → %43). v3 örneklemesi de/da'yı yarıya indiriyor; üst sınırı yükseltmek bunu düzeltmiyor (sıralamadan).
  - Uç durumda zayıf: gereksiz kesme (R %50; kurum adında kesmeyi kaldırmıyor), -ki eki (tam %63), kesme eksik (R %67).
- Karar ya da değişiklik:
  - learning rate 2e-4 kalır (yön tutarlı, fark aralık içinde).
  - Öneri, onay bekliyor: GECTurk örneklemesi "alt 500, üst 3.500".
- Sorun ya da açık soru:
  - Örnekleme değişirse `edge_dev` de değişir; kullanıcı okumayı yeni setle yapmalı.
  - Şüpheli altınlar: tek başına `Başbakan'ın` (eğitimde 21), `Kongre'de` (1).
  - Az sayıda anlam değiştiren düzeltme görüldü (`Olması → Olmaması`).
  - Bu oturumun değişiklikleri commit edilmedi.
- Sıradaki adım: Kullanıcı örnekleme kararını verir. Onaylanırsa `capped_sample`'a alt sınır eklenir, veri yeniden üretilir, okuma tablosu yenilenir ve pilot6 ile doğrulanır. Ardından Kapı B maddeleri (OSCAR'ın çıkması, `max_len`, epoch, keşif listesi).

## 2026-12-03, görev 03b (uç durum verisi ve üçüncü karışım)

- Yapılan:
  - Kullanıcı uç durumların güncel TDK kılavuzuna göre denetimini asistana bıraktı; ardından eğitime geçilmesini istedi.
  - TDK'nin "Yazım Kuralları" sayfaları okundu (kesme işareti, büyük harf, ki, mi, sayılar, kısaltmalar, ünlü uyumu, ek-fiil, ile, birleşik kelimeler). Kelime listeleri sozluk.gov.tr ile doğrulandı.
  - Yeni kod:
    - `src/trgec/edgecases.py`: TDK normalleştirme ve 13 kategorili hata üretimi;
    - `quality.align_words`, `word_rewrites`, `changed_word_ratio`, `edit_profile`: sözcük düzeyinde süzgeç;
    - `sampling.capped_sample`;
    - `modeling.count_parameters`: 4-bit katmanlar gerçek boyutuyla sayılıyor;
    - `prepare_data --step sample_v3 | edge_v3 | leakage_v3`;
    - `scripts/summarize_edge.py`.
  - Yapılandırmalar: `pilot5.yaml`, `pilot5_lr.yaml` (learning rate 1e-4), `d1_v3.yaml`, `d2_v3.yaml`.
  - Üretilen örnekler okundu; 7 sorun bulunup düzeltildi (rapor 05, 11.2).
  - Duman testi: `train.py --config configs/pilot5.yaml --smoke-test` geçti; `edge_dev` üzerinde tahmin çalıştı. `pytest -q`: 186 geçti.
- Ölçülen:
  - Hedeflerin TDK'ye uyumu: kurum adında kesme GECTurk'te 833'e 43, dil adında 50'ye 51 (rapor 05, 10.3).
  - Setler: GECTurk v3 24.000 (534 hedef normalleştirildi), uç durum 11.998 (9.000 hatalı + 2.998 dokunulmaz), GPT GEC v3 18.000 (19.759 incelendi, 1.759 elendi), organik hatasız 6.000, `edge_dev` 540. Sızıntı yok.
  - GECTurk'te `rule_6` 5.429'dan 2.500'e indi; `rule_11`, `rule_22`, `rule_23` 1.800–2.200'e çıktı. de/da kuralları yarıya indi, pilot5'te izlenecek.
- Karar ya da değişiklik:
  - **K31:** eğitim hedefleri TDK'ye göre normalleştirilir.
  - K30'da D1 maddesi kapandı: uç durum verisi D1'e de girer.
  - K10 notu: v3'te kural başına üst sınır.
- Sorun ya da açık soru:
  - `edge_dev`'i kullanıcı okumadı; altın doğrulanmadı.
  - Normalleştirme `gecturk_dev_2k` altınından 36 cümlede ayrılıyor; TDK'ye uyan düzeltme orada yanlış pozitif sayılır.
  - Kod GitHub'a gönderilmeden Kaggle koşusu başlayamaz (not defteri depoyu klonluyor); commit ve push kullanıcı onayı bekliyor.
- Sıradaki adım: Onaydan sonra commit, push, Kaggle veri setinin yeni sürümü ve pilot5 (iki kol). Sonuçlar gelince skorlama, `summarize_edge.py` ve Kapı B maddeleri.

## 2026-12-02, görev 03 (talimat ve veri denemesi)

- Yapılan:
  - Kaggle koşusu (`trgec-pilot` v6) hatasız bitti (01:35). `pilot3` ve `pilot4`'ün tahminleri indirildi, ERRANT-TR ile skorlandı, pilot2 ile karşılaştırıldı.
  - İki koşunun ayrıştığı cümlelerden 125'i, hangi çıktının hangi koşuya ait olduğu gizlenerek okundu (asistan). Rapor: `raporlar/04_veri_kalitesi.md`, bölüm 8.
- Ölçülen:
  - Talimat denemesi tuttu: GECTurk, "yalnızca düzelt" F0.5 83,1 → 89,7; "düzelt ve etiketle" 88,7 → 89,7. Bedel: eşleşenlerde doğru kural %62,8 → %46,6.
  - Veri denemesi: GPT GEC'li `pilot4` `gpt_dev`'de önde (R 68,5 → 81,4), `gecturk_dev_2k` ve `oscar_dev`'de geride. Gizli okumada `pilot4` organik setlerde daha iyi ama zararı üç kat; GECTurk'te zarar 23'e karşı 3 (45 cümle). OSCAR'ın altını kirli, tam eşleşme sayısı yanıltıcı.
  - GPT GEC hatalı cümlede sözcüklerin %39'unu değiştiriyor (OSCAR %16, GECTurk %12); sözcük düzeyindeki süzgeç `gpt_train_24k`'nin %4,3'ünü reddediyor.
  - Etiketin eğitim maliyeti (GECTurk 24.000, Mecellem tokenizer'ı): örnek başına ortalama toplam 170 → 116 token; 512'yi aşan örnek 10 → 3. Ana karışımda kabaca %10 eğitim süresi.
  - Çok cümleli girdi: eğitim verisinin %99'u tek cümle (2+ cümle: GECTurk %0,8, GPT GEC %1,1, OSCAR %3,0). `oscar_dev`'de 19 çok cümleli kayıtta skor tek cümleyle benzer (pilot3: 80,8 / 81,0 / 83,9), ama örnek az. Çıktı sınırı 256 token, OSCAR metninde yaklaşık 98 kelime.
  - `run_meta.json` toplam parametreyi 1,03 milyar yazıyor; 4-bit katmanlar yarım sayılıyor, gerçek 1,72 milyar. Eğitilen 17.432.576 (%1) doğru. K26 tablosu için düzeltilmeli.
- Karar ya da değişiklik:
  - K9 notundaki koşul (deneme tutarsa oran korunur) sağlandı.
  - **K29:** kural etiketi modelden çıkarıldı; model yalnızca düzeltir (kullanıcı kararı).
  - **K30:** Türkçe uç durumlar için kurala dayalı sentetik hata verisi, doğru uç durum cümleleri ve uç durum doğrulama seti eğitimden önce ana karışıma girer; K25'in ilk tekniği buraya taşındı (kullanıcı kararı).
  - `00_PROJE_OZETI.md` ve `CLAUDE.md` proje tanımı bu iki karara göre güncellendi.
- Sorun ya da açık soru:
  - Okuma yalnızca asistanın; kullanıcı doğrulamadı. Kullanıcı `outputs/okuma_gpt_dev_100.csv` ile 100 cümleyi okuyacak.
  - D1'in rolü: kullanıcı kararı asistana bıraktı; uç durum verisi D1'e de girer (K30'a işlendi).
  - Uç durum planı: rapor 05 ve görev 03b yazıldı. Ölçümler: GECTurk'ün 25 kuralı örneklerle çıkarıldı; 11 uç durum kategorisinin hepsinde kullanılmayan GECTurk havuzunda yüzlerce taşıyıcı cümle var. Düzeltme işareti kaynaklarda tutarsız (GECTurk `milli` 379 / `millî` 18; organik doğrulama altınlarında hiç yok). Zemberek ek uyumu ve klavye hatasını ayırt ediyor (`saata`, `herkez`, `kitapda` geçersiz), ama `yanlız`, `orjinal`, `şöför` gibi yaygın yanlışları geçerli sayıyor. Öneriler (karışım, düzeltme işareti, damıtmanın şimdilik kullanılmaması) onay bekliyor.
  - Paragraf girdisi: öneri, eğitime dokunmadan inference'ta Zemberek'in cümle bölücüsüyle (`TurkishSentenceExtractor`, kurulu, `Dr.`, `3.`, `10.30` örneklerini doğru böldü) cümle cümle düzeltmek. Kullanıcı onaylamadı.
  - Demoda kural açıklaması (K29, açık).
  - OSCAR'ın karışımdan çıkması, epoch sayısı (öneri 2) ve `max_len` (öneri 512) Kapı B'de kesinleşecek.
- Sıradaki adım: Rapor 05'teki önerinin onayı; ardından görev 03b, adım 1–2 (taşıyıcı havuzu ve `trgec.edgecases`).

## 2026-12-01, görev 03 (Kapı B hazırlığı: veri denetimi ve talimat denemesi)

- Yapılan:
  - Kullanıcı ana modeli seçti (Mecellem), talimat denemesini onayladı ve ağırlığın teste değil veriye ve eğitime verilmesini istedi.
  - Kararlar baştan sona okundu. `trgec.quality` ve `scripts/audit_data.py` yazıldı: hedef cümlelerin temizliğini ölçer, test setlerini kabul etmez. `trgec.quality.rewrites` yeniden yazma gibi görünen değişiklikleri bulur.
  - `trgec.examples.record_mode` artık `mix.gecturk_label_ratio` alıyor; `configs/pilot3_talimat.yaml` eklendi. Yerelde duman testi geçti.
  - Rapor: `raporlar/04_veri_kalitesi.md`.
- Ölçülen:
  - Hedefte en az bir işaret: GECTurk %2–4, OSCAR %42–50 (kurallı denetim, gerçek oranın altında). Okunan 50 "hatasız" OSCAR cümlesinin 35'i hatalı.
  - `oscar_dev_clean` üzerindeki 56 değişikliğin yaklaşık 44'ü gerçek düzeltme; %22–41'lik "aşırı düzeltme" yorumu geçersiz (rapor 03'e not düşüldü).
  - GPT GEC (MIT, 79.164 satır), 600 satırlık örnek: hedefte işaret %14,7; süzgeçten geçen %79.
  - 12 bin GECTurk kaydında 0,5 oranı: 6.054 etiketli, 5.946 yalnızca düzelt. Testler: 111 geçti (veri karışımından sonra 120).
  - Kullanıcı veri karışımının hazırlanmasını onayladı. GPT GEC indirildi (17,2 MB), `sample_v2` ve `leakage_v2` adımları yazıldı. Süzgeçten geçen: GPT GEC train 60.806 / 79.164, OSCAR havuzu 7.185 / 13.499. Bağımsız taramada 0 çakışma. Mecellem ile 60.000 örnekte 512 tokenı 10 örnek aşıyor.
  - Okuma (asistan): `gpt_train_24k` 40'ta yaklaşık 4 sorunlu, `oscar_train_6k` 25'te yaklaşık 10 (5'i yanlış düzeltme).
  - Düzeltilen hata: `measure_lengths.py` içinde aynı gün eklenen tanımsız değişken.
- Karar ya da değişiklik: K7 notu (ana model), K9 notu (talimat denemesi), K28 (ikinci veri karışımı). Yeni modül `trgec.mixture`; `configs/pilot4_veri.yaml`, `d1_v2.yaml`, `d2_v2.yaml`.
- Sorun ya da açık soru:
  - OSCAR karışımda kalsın mı? Süzülmüş hali bile bulunma ekini bağlaç gibi ayırıyor (rapor 04, 7.1).
  - Commit ve gönderim yapılmadı; kullanıcı onayı bekleniyor. Kaggle veri setine yeni dosyalar eklenmedi.
  - Kullanıcı `outputs/okuma_gpt_dev_100.csv` içindeki 100 cümleyi okuyacak.
  - Kanarya, M2 scorer ve kullanıcının elle kontrolü hâlâ bekliyor.
- Sıradaki adım: Commit ve gönderim onayı, Kaggle veri setinin güncellenmesi, talimat (`pilot3`) ve veri (`pilot4`) denemeleri; sonra Kapı B.

## 2026-11-25, görev 03 (ikinci aşama pilot)

- Yapılan:
  - Kullanıcı son iki commit'i GitHub'a gönderdi ve ikinci aşama pilotu onayladı.
  - `predict.py`: `--mode correct` ("yalnızca düzelt" talimatı; tahminler `<çalışma>__correct` klasörüne). `run_pilot.py`: `--modes`, `--zero-shot` (eğitimsiz koşu), `--append`. `summarize_pilot.py` tahmin koşusu türlerini ayırıyor. `configs/pilot2.yaml` (3.000 + 3.000 örnek). Not defterinde `CONFIG` ve `MODELS` yerine `RUNS` listesi.
  - Yerelde duman testi geçti; Kaggle koşusu (sürüm 5) yaklaşık 2,8 saat sürdü ve hatasız bitti. Çıktılar indirildi, ERRANT-TR ile skorlandı, `raporlar/03_pilot.md` bölüm 10 yazıldı.
- Ölçülen (ERRANT-TR `cs`, F0.5; yalnızca doğrulama setleri):
  - Mecellem'in durma düzeltmesi çalışıyor: aynı 2.000 örnekte sınıra takılan çıktı 2.750'den 2'ye indi; `gecturk_dev_2k` 79,5, `oscar_dev` 74,2; bozuk çıktı %0,2 ve %5,4.
  - 6.000 örnek, "düzelt ve etiketle": Mecellem `gecturk_dev_2k` 88,7 (86,9–90,3), `oscar_dev` 79,1; Kumru 80,2 (78,2–82,1) ve 77,1.
  - 6.000 örnek, "yalnızca düzelt": Mecellem 83,1 ve 81,8; Kumru 72,6 ve 79,2. Hatasız OSCAR cümlelerinde değişiklik bu talimatla %41,2'den %22,4'e (Mecellem) ve %38,4'ten %28,8'e (Kumru) iniyor.
  - Eğitimsiz: Kumru "yalnızca düzelt" ile 36,9 ve 44,5; baştaki `Cümle:` etiketi atılınca 61,6 ve 50,4. Mecellem 7,7 ve 21,5 (her çıktıda sınıra takılıyor). K21 (c) tetiklenmedi.
  - İç analiz, 6.000 örnek: değiştirdiği hatalı cümlelerde liste yazma Mecellem %99,7, Kumru %75,2; liste duyarlılığı %72,2 ve %26,2.
  - D2 tahmini: Mecellem yaklaşık 87 dakika, Kumru yaklaşık 49 dakika. Testler: 101 geçti. Haftalık Kaggle GPU kotasının yaklaşık 7 saati kullanıldı.
- Karar ya da değişiklik:
  - Karar değişmedi; Kapı B kapatılmadı. Kullanıcının notu: düzeltme listesi şimdilik kalsın; tek bir model tutarlı biçimde iyi sonuç verirse liste bırakılıp model yalnızca düzeltici olarak kullanılabilir.
- Sorun ya da açık soru:
  - Çıkarım talimatı sonucu değiştiriyor ve iki sette aynı talimat kazanmıyor (rapor bölüm 10.5). Kapı B'de seçilmeli: K9 aynen kalsın ve "düzelt ve etiketle" ile çıkarım yapılsın; çıkarım "yalnızca düzelt" ile yapılsın; ya da K9 değiştirilip talimat ile veri kaynağı arasındaki bağ koparılsın (ölçülmedi).
  - Kanarya: listeden çıkarılsın mı, fp32 ile denensin mi? Karar kullanıcıda.
  - Kullanıcının elle kontrolü ve M2 scorer hâlâ bekliyor.
- Sıradaki adım: Kapı B. Kullanıcı ana modeli ve çıkarım talimatını seçer; `model.chosen`, `training.max_len` (512), örnekleme boyutları ve keşif fazının teknik listesi yapılandırmaya ve günlüğe işlenir. Sonra D1 ve D2 ana eğitimleri.

## 2026-11-24, görev 03 (adım 6–7: sekiz adayın pilotu)

- Yapılan:
  - Kullanıcı onayıyla sekiz adayın pilotu Kaggle'da koşturuldu (2 saat 55 dakika). Çıktılar indirildi, yerelde ERRANT-TR ile skorlandı (`scripts/summarize_pilot.py`), `raporlar/03_pilot.md` yazıldı.
  - Mecellem ilk koşuda öğrenmedi (kayıp 11,93'te kaldı). Neden: ağırlık dosyasında `lm_head` tamamen sıfır, transformers 5.24 gömme katmanına bağlamıyor. `trgec.modeling.restore_tied_output_layer` yazıldı; Mecellem tek başına yeniden koşturuldu ve öğrendi.
  - Mecellem ikinci koşuda cevabı bitirip duramadı. Neden: `<|im_start|>` ve `<|im_end|>` gömme satırları birebir aynı (eğitilmemiş). `model.plain_prompt` ve `trgec.examples.use_plain_prompt` yazıldı: bu adayda düz istem, cevap `<|endoftext|>` ile biter. Yerelde tokenizer ile doğrulandı; Kaggle'da henüz denenmedi.
  - `summarize_pilot.py` kaybı düşmeyen ya da NaN olan adayı skorlamıyor (`trgec.pilot.training_status`).
  - `requirements-kaggle.txt`: `bitsandbytes==0.50.2` (pilotta çalışan sürüm). `03_TEKNIK_NOTLAR.md` içine üç tuzak eklendi.
- Ölçülen (2.000 örnek, 1 tur, T4; ERRANT-TR `cs`, F0.5):
  - `gecturk_dev_2k`: Mecellem 80,4 (duramayan çıktılarla), Kumru 72,7, Cosmos GPT-2 66,2, EuroLLM 64,6, Qwen3-1.7B 61,2, Qwen3-0.6B 49,4, ufakzeka 19,5.
  - `oscar_dev`: Kumru 72,9, Mecellem 71,7, Cosmos GPT-2 69,9, EuroLLM 66,5, Qwen3-1.7B 61,5, Qwen3-0.6B 46,9, ufakzeka 39,2.
  - Grup boyutu 16 hiçbir adayda sığmadı (çalışan: ufakzeka 8, Qwen3-1.7B ve Mecellem 2, diğerleri 4). D2 tahmini en yavaş adayda yaklaşık 1,5 saat.
  - İç analiz: Kumru değiştirdiği hatalı cümlelerin yalnızca %4'ünde düzeltme listesi yazıyor; Qwen3-1.7B %95,5, Mecellem %79,5.
  - Kanarya: fp16'da 20. adımda NaN, eğitim durdu. Testler: 100 geçti.
- Karar ya da değişiklik:
  - `model.plain_prompt` eklendi (yalnızca Mecellem). Başka karar değişmedi; Kapı B kapatılmadı.
- Sorun ya da açık soru:
  - Mecellem'in düz istem düzeltmesi Kaggle'da sınanmadı (son commit GitHub'a gönderilemedi: kimlik doğrulama penceresi bekliyor).
  - Kumru listeyi daha çok veriyle öğreniyor mu? Pilottan bilinemiyor.
  - Kanarya: listeden çıkarılsın mı, fp32 ile denensin mi? Karar kullanıcıda.
  - K21 (c) doğrudan ölçülmedi (eğitimsiz çıkarım yapılmadı).
  - Kullanıcının elle kontrolü ve M2 scorer hâlâ bekliyor.
- Sıradaki adım: Kullanıcı onayıyla ikinci aşama pilot (Mecellem düz istemle; Mecellem ve Kumru 3.000 + 3.000 örnekle; seçilecek adayın eğitimsiz hali). Sonra Kapı B.

## 2026-11-24, görev 03 (adım 6: Kaggle deneme koşusu)

- Yapılan:
  - Kullanıcı Kaggle adımlarını mümkünse benim yapmamı istedi. Bilgisayarda Kaggle komut satırı aracı kurulu ve hesaba bağlıydı; yeni bağımlılık eklenmedi.
  - Özel Kaggle veri seti oluşturuldu (`trgec-pilot-veri`: beş eğitim ve doğrulama dosyası, 11 MB; test setleri konmadı). Not defteri özel olarak gönderildi (`trgec-pilot`).
  - Deneme koşusu iki kez çalıştı. İlki ilk adımda bellek taşmasıyla durdu (73 sn). `trgec.pilot` ve `run_pilot.py` içine grup boyutunu yarıya indirip yeniden deneyen mekanizma eklendi; ikinci koşu tamamlandı.
  - Çıkarımda çıktı sınırı cümleye bağlandı (`output_budget`: 2 x kaynak token + 64, en fazla 256).
  - `raporlar/03_model_adaylari.md` bölüm 12 ve `04_ORTAM_VE_IS_AKISI.md` içine Kaggle adımları yazıldı.
- Ölçülen (ufakzeka-1, 2.000 örnek, T4; yalnızca zincirin çalıştığını gösterir):
  - Grup 16: bellek taşması (12,6 GB). Grup 8 x 2: 125 adım, 83 sn, tepe bellek 7,3 GB; kayıp 1,53 → 0,41, NaN yok.
  - Çıkarım 2.750 cümlede 954 sn (eğitimin 11 katı).
  - ERRANT-TR (`cs`): `gecturk_dev_2k` F0.5 19,5 (P 18,0 / R 28,6); `oscar_dev` F0.5 39,2 (P 38,6 / R 41,4). Bozuk çıktı %7,5 / %32,6 / %27,6. Hatasız cümlede aşırı düzeltme: GECTurk %45, OSCAR %93.
  - Koşunun tamamı 19 dakika. Testler: 96 geçti.
- Karar ya da değişiklik:
  - Grup boyutu sabit değil: 16'dan başlar, bellek taşarsa yarıya iner; etkin grup 16 kalır.
  - `inference.max_new_tokens_per_source_token: 2.0`, `inference.max_new_tokens_margin: 64`.
- Sorun ya da açık soru:
  - Model OSCAR tarzı metinde çoğu zaman düzeltme listesi yazmıyor (`###` yok); K9'un çıkarım talimatı büyük adaylarda da böyle davranırsa yeniden değerlendirilmeli.
  - Kaggle'da kurulan `bitsandbytes` sürümü günlükte görünmüyor (sessiz kurulum); pilotta `pip freeze` çıktısı alınacak.
  - Kullanıcının elle kontrolü ve M2 scorer hâlâ bekliyor.
- Sıradaki adım: Kullanıcı onayıyla sekiz adayın pilotu (`MODELS = ""`; tahmini 3–4 saat GPU). Sonra `raporlar/03_pilot.md` ve Kapı B.

## 2026-11-24, görev 03 (adım 6 hazırlığı: Kaggle pilotu)

- Yapılan:
  - Kullanıcı onayıyla `gorev-01-03-veri-kapi-a-egitim` dalı `main`'e birleştirildi (ileri sarma).
  - `gecturk_dev_2k` üretildi: GECTurk dev'den katmanlı 2.000 cümle (1.000 hatalı + 1.000 hatasız, kural başına en az 20). `prepare_data.py` ve sızıntı taramasına eklendi; `evaluate.py` bu seti ERRANT-TR ile skorluyor.
  - `scripts/run_pilot.py` yazıldı: adayları sırayla ayrı süreçlerde eğitir, doğrulama setlerinde tahmin üretir, hata veren adayı atlayıp devam eder, sonuçları `pilot_outputs.zip` içine koyar. Tek GPU görünür kılınıyor (`CUDA_VISIBLE_DEVICES=0`).
  - `kaggle/calistirici.ipynb` pilot için yeniden yazıldı: depo klonu, kurulum, veriyi Kaggle veri setinden kopyalama, `run_pilot.py`, zip. `HF_TOKEN` artık şart değil.
  - Kaggle'a yüklenecek paket hazırlandı: `outputs/kaggle_dataset/trgec-pilot-veri.zip` (2,4 MB; yalnızca eğitim ve doğrulama dosyaları).
- Ölçülen:
  - `run_pilot.py` yerelde duman modunda çalıştı (ufakzeka-1: eğitim 43 sn, üç sette tahmin 3/3).
  - `gecturk_dev_2k` ile `gecturk_train_12k`, film yorumları, OSCAR testi ve tweetler arasında çakışma 0.
  - GitHub deposu herkese açık (anonim istek 200 döndü); Kaggle klonu için anahtar gerekmiyor.
  - Testler: 93 geçti.
- Karar ya da değişiklik:
  - Pilotta GECTurk doğrulaması 2.000 cümlelik sabit alt kümeyle yapılır (tamamı 20.768 cümle; sekiz adayda çıkarım çok uzun sürer). `sampling.gecturk_dev_n: 2000`.
  - Pilot doğrulama skorları ERRANT-TR ile hesaplanır (yayımlanmış bir skorla kıyas yok; K15 test setleri içindir).
  - Veri Kaggle'a özel Kaggle veri seti olarak taşınır; test setleri pakete konmaz.
- Sorun ya da açık soru:
  - 4-bit ve fp16 yolu ilk kez Kaggle'da çalışacak; önce tek adayla (ufakzeka-1) deneme koşusu yapılacak.
  - Kaggle'daki `bitsandbytes` sürümü sabitlenmedi; deneme koşusunda çalışan sürüm yazılacak.
  - Kullanıcının elle kontrolü ve M2 scorer hâlâ bekliyor.
- Sıradaki adım: Veri setini Kaggle'a yükle, not defterini çalıştır (deneme koşusu), `pilot_outputs.zip` dosyasını indir; yerelde skorla. Deneme temizse `MODELS = ""` ile sekiz adayın pilotu.

## 2026-11-24, görev 03 (adım 4 ve 5: `train.py`, `predict.py`, duman testi)

- Yapılan:
  - Kullanıcı `peft` ve `accelerate` bağımlılıklarını onayladı; kuruldu (`peft` 0.22.0, `accelerate` 1.16.0). `requirements.txt` güncellendi; `requirements-kaggle.txt` içinde `transformers`, `peft` ve `accelerate` yerelde sınanan sürümlere sabitlendi.
  - `trgec.examples`: `encode` (istem konumları kayıptan çıkarılır, yalnızca cevap tokenları kayba girer) ve `pad_batch`. 2 yeni test.
  - `scripts/train.py` yazıldı: karışımı okur, örnekleri kurar, tavanı aşanı eler, modeli yükler (Kaggle'da 4-bit NF4 + fp16; duman testinde fp32 CPU), LoRA ekler, `transformers.Trainer` ile eğitir (uzunluğa göre gruplama, NaN kayıpta durma, kayıt noktası ve `--resume`), adaptörü ve `run_meta.json` özetini yazar.
  - `scripts/predict.py` yazıldı: temel model + adaptör, eğitimdekiyle aynı istem, açgözlü üretim, bitiş işaretinde durma, sol dolgu, `parse_output` ile ayrıştırma, isteğe bağlı emniyet kemeri. Çıktı doğrudan `evaluate.py`'ye verilebilir.
  - `configs/pilot.yaml` (her kaynaktan 1.000 örnek) eklendi; `base.yaml` içine eğitim ve çıkarım ayarları eklendi.
- Ölçülen (yalnızca kodun çalıştığını gösterir, başarı ölçüsü değildir):
  - Duman testi (`ufakai/ufakzeka-1`, 8 örnek, CPU): 2 adım hatasız; adaptör kaydedildi. Öğrenen parametre 5,2 milyon / 187,7 milyon (%2,78).
  - Aynı 8 örnekte 30 adım: kayıp 3,19'dan 0,17'ye düştü (maske, gradyan ve adaptörler çalışıyor).
  - Bu adaptörle `predict.py`: 8 cümlenin 4'ünde çıktı hedefle birebir aynı, 6'sında biçim düzgün, hiçbiri çıktı sınırına takılmadı (üretim bitiş işaretinde duruyor).
  - Testler: 92 geçti.
- Karar ya da değişiklik: `base.yaml` içine pilot için başlangıç ayarları eklendi: `batch_size` 16, `grad_accum` 1, `warmup_ratio` 0,03, `max_grad_norm` 1,0, `lora_target_modules` `all-linear`, `save_steps` 200, `inference.max_new_tokens` 256. Bunlar pilotta ölçülüp gerekirse değişir; Kapı B'de dondurulur.
- Sorun ya da açık soru:
  - **Veri Kaggle'a nasıl gidecek?** `data/processed` depoya girmiyor; `docs/04_ORTAM_VE_IS_AKISI.md` bunu söylemiyor. Kullanıcı kararı gerekiyor (özel Kaggle veri seti öneriliyor).
  - Kaggle not defteri hâlâ yalnızca `train.py` çağırıyor; pilot için `--model` ve `predict.py` adımları eklenecek.
  - 4-bit yükleme ve fp16 yolu yerelde sınanamıyor (GPU ister); ilk Kaggle koşusunda tek adayla denenmeli.
  - Uzun test satırlarının çıkarımda cümlelere bölünmesi henüz yok.
  - Kullanıcının elle kontrolü, M2 scorer ve commit hâlâ bekliyor.
- Sıradaki adım: Verinin Kaggle'a taşınma yolu kararlaştırılınca not defterini pilot için güncelle; tek adayla (en küçüğü) Kaggle'da 4-bit yolunu dene; ardından sekiz adayın mini eğitimleri.

## 2026-11-24, görev 03 (adım 2 ve 3: eğitim örnekleri ve token uzunluğu)

- Yapılan:
  - `src/trgec/examples.py`: kayıttan mesajlara (`training_messages`, `inference_messages`), mesajlardan modelin sohbet şablonuyla istem ve cevaba (`render`), bitiş işareti (`stop_text`), D1/D2/mini karışımı (`mix_records`), tavanı aşanları eleme (`drop_over_length`). 11 test.
  - `scripts/measure_lengths.py`: sekiz adayın tokenizer'ıyla gerçek eğitim örneklerinin uzunluğunu ölçer; sonuç `outputs/lengths/` altında.
  - `raporlar/03_model_adaylari.md` içine bölüm 11 eklendi.
- Ölçülen (D2, 24.000 örnek):
  - 512'yi aşan örnek: Kumru 0, ufakzeka 0, Cosmos GPT-2 1, Kanarya 3, EuroLLM 5, Qwen3 ailesi 10.
  - Ortalama / %95: Kumru 123 / 204; Qwen3 182 / 301; EuroLLM 175 / 281; Kanarya 126 / 204; Cosmos 120 / 196; ufakzeka 120 / 201.
  - Kelime başına token: Cosmos 1,64; Kanarya 1,69; ufakzeka 1,75; Kumru 1,78; EuroLLM 2,28; Qwen3 2,60.
  - K11 yöntemiyle önerilen `max_len`: 224 (Kumru, Kanarya, Cosmos, ufakzeka), 288 (EuroLLM), 320 (Qwen3); bu sınırlarda örneklerin %2–4'ü elenir.
  - Testler: 90 geçti.
- Karar ya da değişiklik:
  - Kural etiketi model çıktısında veri setindeki haliyle (`rule_6`) yazılıyor.
  - Kanarya için yedek sohbet şablonu tanımlandı; Cosmos GPT-2'de cevabın sonuna EOS ekleniyor.
- Sorun ya da açık soru:
  - Bitiş işareti üç adayda (Kumru, Mecellem, ufakzeka) tokenizer'ın EOS'undan farklı; eğitim ve çıkarım `stop_text` üzerinden yürümeli.
  - `train.py` için yeni bağımlılıklar gerekiyor (`peft`, `accelerate`; Kaggle'da ayrıca `bitsandbytes`); kullanıcı onayı bekleniyor.
  - Kullanıcının elle kontrolü, M2 scorer ve commit hâlâ bekliyor.
- Sıradaki adım: Bağımlılık onayı gelince `scripts/train.py` (QLoRA, kayıp yalnızca cevapta, `--smoke-test`) ve `scripts/predict.py`; yerelde duman testi.

## 2026-11-24, görev 01 (GECTurk dönüştürme, alt küme, sızıntı) ve görev 02 (film yorumları)

- Yapılan:
  - `trgec.convert`: `parse_m2`, `apply_m2_edits`, `resolve_overlapping_edits`, `convert_gecturk`. 5 yeni test.
  - `scripts/prepare_data.py`: `convert` adımı GECTurk'ün dört dosyasını da çeviriyor; `sample` adımına GECTurk katmanlı alt kümesi (`sample_gecturk`) eklendi; `leakage` adımı yazıldı (üretilmiş dosyaları bağımsız tarar, çakışma varsa hata verir). Betik tek komutla baştan sona çalışıyor.
  - `scripts/show_examples.py`: elle kontrol için rastgele örnekleri, değişen kelimelerle birlikte yazdırır.
  - `scripts/evaluate.py`: film yorumları ERRANT-TR ile bağlandı. mT5 film yorumlarında çalıştırıldı.
  - `raporlar/01_veri_raporu.md` tamamlandı (GECTurk bölümü, kural tablosu, bütün çiftlerin sızıntı taraması, lisans özeti); `03_TEKNIK_NOTLAR.md` içine üç yeni tuzak eklendi.
- Ölçülen:
  - Dönüştürme doğrulaması: M2 düzenlemeleri uygulanınca hedef dosyasıyla birebir aynı cümle: train 96.919 / 96.919, dev 20.769 / 20.769, test 20.769 / 20.769.
  - GECTurk train havuzu: 96.919 satırdan 2 (değişmeyen düzenleme), 293 (yineleme), 100 (dev ile çakışan), 84 (test ile çakışan) atıldı; film yorumları, OSCAR testi ve tweetlerle çakışma 0. Havuz 96.440.
  - `gecturk_train_12k`: 6.000 hatalı + 6.000 hatasız, 9.513 düzenleme. Her kuraldan en az 50 cümle; istisnalar `rule_19` (3, hepsi) ve `rule_21` (38, hepsi).
  - Sızıntı taraması: 21 çiftin hepsinde 0. GECTurk dev'den tweetlerle aynı olan 1 cümle çıkarıldı (dev 20.768).
  - Film yorumlarında 3 cümlede örtüşen düzenleme var (6, 75, 125).
  - **mT5, film yorumları (ERRANT-TR):** P 30,6, R 23,3, F0.5 28,8 (güven aralığı 22,6–35,3); TP 53, FP 120, FN 174. Yayımlanan 30,0 / 22,5 / 28,1. Fark 0,7 puan. Üç yayımlanmış mT5 skoru da 1 puanın içinde yeniden üretildi.
  - Testler: 79 geçti.
- Karar ya da değişiklik:
  - Film yorumlarında örtüşen düzenlemeler için kural: en geniş olan, eşitse sonra yazılan uygulanır (yalnızca ERRANT-TR için üretilen hedef cümleyi etkiler; kullanıcıya bildirildi).
  - GECTurk dev'den test setiyle çakışan 1 cümle çıkarıldı.
- Sorun ya da açık soru:
  - **OSCAR hedefleri kısmen düzeltilmiş.** Bakılan üç örneğin üçünde hedefte hata kalmış (`ayni`, `yapiyordum`). OSCAR'dan üretilen hatasız örnekleri (K27) etkiler; kullanıcının elle kontrolünde sayılmalı.
  - GECTurk dev 20.768 cümle; pilotta tamamı mı, bir alt kümesi mi kullanılacak, görev 03'te kararlaştırılacak.
  - M2 scorer henüz bağlanmadı (etiketleyicinin 84,2'si ve GECTurk dev için gerekli).
  - Dünkü ve bugünkü değişiklikler commit edilmedi.
- Sıradaki adım: Kullanıcının elle kontrolü (`show_examples.py`). Görev 03'ün yerel kısmı: eğitim örneklerinin biçimi (`build_messages`, GECTurk için `extra.edits`), gerçek hedeflerle token uzunluğu ölçümü, `train.py` ve `predict.py`, yerel duman testi. Görev 02'den kalan: M2 scorer ve etiketleyici denemesi.

## 2026-11-24, görev 01 (GECTurk M2 dosyaları indirildi)

- Yapılan: Drive klasörü tarayıcıda açılıp içeriği doğrulandı (herkese açık). Kullanıcı onayıyla yedi dosya `data/raw/gecturk/` altına indirildi ve biçimleri incelendi; bulgular `raporlar/01_veri_kaynaklari.md` içinde ("İndirilen M2 dosyaları").
- Ölçülen:
  - Toplam 31,6 MB. Cümle sayıları HF kopyasıyla aynı: train 96.919, val 20.769, test 20.769, film yorumları 300.
  - Düzenleme sayısı: train 72.997, val 15.520, test 15.585, film yorumları 227. Hatasız cümle oranı dört dosyada da yaklaşık %50.
  - En seyrek kurallar (train): `rule_19` 3, `rule_21` 38, `rule_3` 66, `rule_2` 72.
- Karar ya da değişiklik: Yok. Düzeltme: "Drive komut satırından indirilemiyor" notu denenmeden yazılmıştı; raporda düzeltildi.
- Sorun ya da açık soru:
  - Dosya uzantısı `.txt`; `prepare_data.py` şu an `*.m2` arıyor, dönüştürücü yazılırken düzeltilecek.
  - Film yorumlarının hedef dosyası yok; hedefler düzenlemelerden üretilecek.
  - `min_per_rule: 50` iki kuralda (`rule_19`, `rule_21`) karşılanamıyor.
- Sıradaki adım: GECTurk dönüştürücüsü (M2 → ortak JSONL; düzenlemeleri uygulayıp hedef dosyasıyla karşılaştırarak doğrulama), 12 binlik katmanlı alt küme, GECTurk tarafının sızıntı taraması, film yorumlarının `evaluate.py`'ye bağlanması.

## 2026-11-24, görev 02 (karşılaştırma modu)

- Yapılan: Kullanıcı karşılaştırma modunun seçimini bana bıraktı. Ana skor `cs` olarak sabitlendi; `evaluate.py` sonuç dosyasına `primary_mode` yazıyor ve çıktıda ana modu `*` ile işaretliyor. `cse` hesaplanmaya devam ediyor.
- Ölçülen: Yeni ölçüm yok. Gerekçedeki sayılar: iki mod arasında tweetlerde 1, OSCAR testinde 2 düzenleme fark var.
- Karar ya da değişiklik: K15'e 2026-11-24 notu; `base.yaml` içinde `eval.errant_tr_mode: cs`.
- Sorun ya da açık soru: GECTurk M2 dosyaları hâlâ yok; D1 ve D2'nin GECTurk yarısı, GECTurk doğrulama seti ve film yorumları bunu bekliyor. Dünkü ve bugünkü değişiklikler commit edilmedi.
- Sıradaki adım: Görev 03'ün M2 dosyası gerektirmeyen yerel kısmı: eğitim örneklerinin biçimi (OSCAR tarafı), `train.py` ve `predict.py`, yerel duman testi. M2 dosyaları gelince görev 01'in kalanı (GECTurk dönüştürücüsü, 12 binlik alt küme, sızıntı taraması, elle kontrol).

## 2026-11-23, görev 02 (adım 2: mT5 çıkarımı ve Kapı A)

- Yapılan:
  - Kullanıcı `torch`, `transformers` ve `sentencepiece` bağımlılıklarını onayladı. Kuruldu: `torch` 2.15.0 (yalnızca CPU), `transformers` 5.24.0, `sentencepiece` 0.2.3. `requirements.txt` ve `KURULUM.md` güncellendi.
  - `src/trgec/seq2seq.py` (modelden bağımsız yardımcılar: uzunluğa göre gruplama, çıktıyı tek satıra indirme, sınıra takılma denetimi, koşu özeti) ve `scripts/predict_seq2seq.py` yazıldı. 5 yeni test.
  - `scripts/evaluate.py` içine `--hypothesis-field` eklendi (tahmin dosyasındaki başka bir alanı skorlamak için).
  - mT5 (`asimokby/Turkish-OSCAR-GEC-v0` @ `3467f87`) yerelde CPU ile çalıştırıldı: önce `oscar_dev` diliminden 5 cümle, sonra `oscar_dev` (500), tweetler (2.000) ve OSCAR testi (2.408). Kaggle gerekmedi.
- Ölçülen:
  - **Kapı A, tweetler:** P 84,6, R 61,1, F0.5 78,5 (güven aralığı 77,4–79,6); TP 3.836, FP 701, FN 2.441. Yayımlanan: 85,1 / 61,3 / 79,0. Fark 0,5 puan, ±2 ölçütü sağlandı. Ayar: açgözlü kod çözme, 256 token sınırı, `capitalize: turkish`, `keep_punct: "'’#"`.
  - `cs` ve `cse` modları tweetlerde 1 düzenleme farkla aynı (78,53 ve 78,51).
  - **İkincil kontrol, OSCAR testi:** P 68,5, R 30,8, F0.5 55,1 (güven aralığı 53,7–56,5); TP 6.890, FP 3.164, FN 15.476. Yayımlanan: 68,7 / 31,2 / 55,4. Fark 0,3 puan.
  - OSCAR testi, kaynak uzunluğuna göre: 48 token ve altı (1.441 cümle) F0.5 71,0; üstü (967 cümle) F0.5 43,6. Uzun cümlelerin 698'inde çıktı tam 48 tokenda bitti.
  - `oscar_dev` (hat denemesi; mT5 bu veriyi eğitimde gördü, skor şişkin): P 87,2, R 80,5, F0.5 85,8.
  - mT5, girdisi 48 tokenı aşan 186 `oscar_dev` cümlesinin 137'sinde çıktıyı tam 48 tokenda bitirdi. 48 tokenı aşan kaynak cümle: tweetlerde 3 (%0,1), OSCAR testinde 967 (%40,2).
  - Tokenizer'ın temizleme adımı tweet çıktılarının hiçbirini, `oscar_dev` çıktılarının 23'ünü değiştiriyor.
  - Hız (CPU): tweetlerde 1,25 cümle/sn, `oscar_dev` diliminde 0,45 cümle/sn.
  - Testler: 74 geçti.
- Karar ya da değişiklik: `base.yaml` içine `baselines.oscar_mt5` eklendi (`num_beams: 1`, `max_new_tokens: 256`). **Kapı A geçildi.** `eval.errant_tr_mode` hâlâ `null`; seçim kullanıcıya soruldu.
- Sorun ya da açık soru:
  - Karşılaştırma modu (`cs` ya da `cse`) kullanıcı kararını bekliyor.
  - Uzun satırlar: mT5 çıktıyı kesiyor ve yayımlanmış 55,4 bunu içeriyor. Bizim modellerimizin uzun satırları çıkarımda nasıl işleyeceği (cümlelere bölme) ve skorun uzunluk dilimlerine göre ayrı raporlanması görev 03'te kararlaştırılacak.
  - GECTurk M2 dosyaları hâlâ yok (film yorumları, M2 scorer, GECTurk alt kümesi bunu bekliyor).
  - Bugünkü değişiklikler commit edilmedi.
- Sıradaki adım: Karşılaştırma modunu sabitle; GECTurk M2 dosyaları gelince görev 01'in kalanı ve film yorumları; ardından görev 03 (eğitim örneklerinin biçimi, `train.py` ve `predict.py`, yerel duman testi).

## 2026-11-23, görev 02 (adım 7: `evaluate.py` ve Kapı A hazırlığı)

- Yapılan:
  - `src/trgec/evaluation.py` yazıldı: tweet dönüşümleri (`capitalize_first`, `strip_punctuation`, `tweet_protocol`), `align_predictions`, `summarize` (bootstrap ile), `clean_sentence_stats`. 6 test.
  - `scripts/evaluate.py` yazıldı: tahmin dosyası + set adı → `cs` ve `cse` modlarında P, R, F0.5, %95 güven aralığı, aşırı düzeltme oranı, cümle bazlı sayılar. `--baseline source|gold` ile akıl sağlığı koşusu yapıyor.
  - mT5 temel modelinin yapılandırması ve yazarların README'si incelendi; bulgular `raporlar/02_skorlayici.md` içinde.
- Ölçülen:
  - Tweetler: altın cümle hipotez olunca TP 6.277, FP 0, FN 0 (F0.5 = 1,0); kaynak cümle hipotez olunca TP 0, FN 6.277 (recall 0).
  - OSCAR test: kaynak cümle hipotez olunca TP 0, FN 22.366 (recall 0). Altın koşusu `check_errant_tr.py` ile daha önce yapıldı (F0.5 = 1,0).
  - `oscar_dev_clean`: kaynak cümle hipotez olunca hiçbir düzenleme yok; aşırı düzeltme oranı 0.
  - Tweet referansında 1.717 cümlede ilk kelimede düzenleme var; 55 altın cümle küçük `i` ya da `ı` ile başlıyor.
  - Yayımlanmış P ve R (OSCAR GEC mT5): tweetler 85,1 / 61,3; OSCAR test 68,7 / 31,2; film yorumları 30,0 / 22,5.
  - Testler: 69 geçti.
- Karar ya da değişiklik: `base.yaml` içine `eval.tweets` (`capitalize: turkish`, `keep_punct: "'’#"`) eklendi; bunlar varsayılan, Kapı A'da sabitlenecek.
- Sorun ya da açık soru:
  - mT5'in `generation_config.json` dosyasında üretim ayarı yok; ışın sayısı ve çıktı uzunluğu bilinmiyor. Kapı A'nın en büyük belirsizliği bu.
  - mT5'i çalıştırmak için `transformers`, `torch` ve `sentencepiece` gerekiyor; yerel deneme için kullanıcı onayı bekleniyor.
  - GECTurk M2 dosyaları hâlâ yok.
- Sıradaki adım: Bağımlılık onayı gelince mT5 çıkarım betiği (`scripts/predict_seq2seq.py`), yerelde 5 cümleyle deneme, ardından Kaggle'da üç test setinde çıkarım ve tweetlerde 79,0'ın yeniden üretilmesi.

## 2026-11-23, görev 02 (adım 6: ERRANT-TR kurulumu)

- Yapılan:
  - Kullanıcı `rapidfuzz` ve `zemberek-python` bağımlılıklarını onayladı. İkisi kuruldu; `zemberek-python`'ın çalışması için `setuptools<81` de gerekti ve eklendi.
  - ERRANT-TR `external/erranttr` altına `56cf0a3` sürümüyle klonlandı; iki kaynak dosya sürüm sayfasından indirildi. `external/` `.gitignore`'a eklendi; kurulum adımları `KURULUM.md` içinde.
  - `src/trgec/errant_tr.py` yazıldı: `load_annotator`, `parallel_to_m2`, `map_labels`, `sentence_counts`, `total_counts`. 9 test.
  - `scripts/check_errant_tr.py` yazıldı: resmi OSCAR M2 dosyasını yeniden üretip karşılaştırır.
  - Skorlayıcı raporu yazıldı (`raporlar/02_skorlayici.md`).
- Ölçülen:
  - Resmi OSCAR M2 dosyası altın kaynak ve altın düzeltmeden yeniden üretildi: 2.408 bloğun 2.408'i birebir aynı; `cs` ve `cse` modlarında TP 22.366, FP 0, FN 0.
  - Süre: 2.408 satır için 817 saniye. Zemberek'in yüklenmesi yaklaşık 7 saniye.
  - Testler: 63 geçti (yaklaşık 8 saniye; ERRANT-TR testleri Zemberek'i yüklüyor).
- Karar ya da değişiklik: Yeni bağımlılıklar: `rapidfuzz`, `zemberek-python`, `setuptools<81`. `base.yaml` içine `eval.errant_tr_dir` ve `eval.errant_tr_mode` (şimdilik `null`) eklendi.
- Sorun ya da açık soru:
  - Python 3.13'te `typing.io` kaldırıldığı için `antlr4` 4.8 doğrudan çalışmıyor; `trgec.errant_tr` içinde küçük bir yamayla çözüldü.
  - `map_labels.py` cümle metnini de değiştiriyor (`DAMACANA` → `SPELLMACANA`); resmi referans böyle üretildiği için davranış aynen korundu.
  - Karşılaştırma modu (`cs` ya da `cse`) bilinmiyor; Kapı A'da 79,0 ile sabitlenecek.
  - Tweetler için resmi M2 yok; referans bu araçla üretilecek.
  - GECTurk M2 dosyaları hâlâ yok (görev 01'in GECTurk kısmı ve film yorumları bunu bekliyor).
- Sıradaki adım: Kapı A hazırlığı: mT5 (`asimokby/Turkish-OSCAR-GEC-v0`) için çıkarım betiği, yerelde 5 cümleyle deneme, tweet dönüşümleri ve `scripts/evaluate.py`. Tam çıkarım Kaggle'da (eğitim değil, yalnızca temel modelin çalıştırılması).

## 2026-11-23, görev 01 (K27 oranı: %25)

- Yapılan: Kullanıcı hatasız örnek oranını %25 olarak seçti (önerilen %50 idi). `sampling.oscar_clean_ratio: 0.25` yapıldı; alt küme havuzlardan yeniden üretildi (veri yeniden okunmadı). K27, veri raporu, proje özeti ve iş planı güncellendi.
- Ölçülen:
  - `oscar_train_12k`: 9.000 hatalı + 3.000 hatasız; kaynak ve hedefi aynı olan 3.007. 9.000 hatalı satır, ilk seçilen 12.000'in ilk 9.000'i. `oscar_dev` (500) ve `oscar_dev_clean` (250) değişmedi.
  - 9.000 hatalı satırda 27.835 düzeltme. D2'nin hatasız oranı %37,5 (D1 %50).
  - 512 tokenı aşan örnek (12.750 örnekte): Qwen3 3, EuroLLM 2, Kanarya 1, diğerleri 0.
  - Dosyalar arasında ortak satır ve ortak cümle yok. Testler: 54 geçti.
- Karar ya da değişiklik: K27'de oran %25 olarak kesinleşti.
- Sorun ya da açık soru: D1 ve D2'nin hatasız oranı farklı (%50 ve %37,5); raporda sınırlılık. Diğer açık noktalar bir alttaki kayıtta.
- Sıradaki adım: M2 dosyaları gelince GECTurk dönüştürücüsü, katmanlı alt küme ve GECTurk tarafının sızıntı taraması. M2 gelmeden: görev 02'nin ilk adımı (ERRANT-TR kurulumu; iki yeni bağımlılık için onay gerekir).

## 2026-11-23, görev 01 (adım 5: OSCAR alt kümesine hatasız örnek, K27)

- Yapılan:
  - Kullanıcı OSCAR alt kümesine hatasız örnek eklenmesine karar verdi; K27 yazıldı.
  - `trgec.sampling` içine `Reservoir` sınıfı ve `mix_with_clean`, `trgec.convert` içine `oscar_clean_record` eklendi; 5 yeni test.
  - `prepare_data.py --step sample` iki havuzla çalışıyor: hatalı havuz (tohum 42) ve aynı akıştan bağımsız hatasız havuz (tohum 43). Havuzlar `data/processed/pools/` altında saklanıyor; oran değişince veri yeniden okunmuyor (`--refresh-pools` yeniden okutur).
  - Veri raporu güncellendi (`raporlar/01_veri_raporu.md`).
- Ölçülen:
  - Hatalı havuz 13.999, hatasız havuz 7.438 satır (60 satır iki havuzda da çıktığı için, 1 yineleme ve 1 aynı metin atıldı). Test setleriyle çakışma 0.
  - `oscar_train_12k`: 6.000 hatalı + 6.000 hatasız (kaynak ve hedefi aynı olan 6.003). `oscar_dev` 500 (önceki seçimle birebir aynı), `oscar_dev_clean` 250.
  - Eğitimdeki 6.000 hatalı satır, önceki 12.000'in ilk 6.000'i. Dosyalar arasında ortak satır ve ortak cümle yok.
  - Hata yoğunluğu: satır başına ortalama 3,1 düzeltme; 6.000 hatalı satırda 18.618 düzeltme.
  - 512 tokenı aşan örnek (12.750 örnekte): Qwen3 4, EuroLLM 2, Kanarya 1, diğerleri 0.
  - Testler: 54 geçti.
- Karar ya da değişiklik:
  - **K27 eklendi:** OSCAR alt kümesine hedef -> hedef hatasız örnek eklenir; toplam 12.000 kalır; doğrulama için `oscar_dev_clean` (250) ayrılır.
  - **Onay bekleyen:** oran. Uygulanan ve önerilen %50 (`sampling.oscar_clean_ratio: 0.5`).
- Sorun ya da açık soru:
  - OSCAR hedeflerinin nasıl üretildiği ve temizliği doğrulanmadı; hatasız örneklere elle kontrolde bakılmalı.
  - Organik hatalı satır 12.000'den 6.000'e indi; etkisi pilotta doğrulama setinde görülecek.
  - GECTurk M2 dosyaları hâlâ yok.
- Sıradaki adım: M2 dosyaları gelince GECTurk dönüştürücüsü, katmanlı alt küme ve GECTurk tarafının sızıntı taraması. M2 gelmeden: görev 02'nin ilk adımı (ERRANT-TR kurulumu; iki yeni bağımlılık için onay gerekir).

## 2026-11-23, görev 01 (adım 4–5, OSCAR kısmı)

- Yapılan:
  - Kullanıcı 70 kelime süzgecini ve 512 token tavanını onayladı; K11'e not düşüldü, `base.yaml` güncellendi (`oscar_max_words`, `oscar_reserve`, `max_len_ceiling`, `train_revision`).
  - `trgec.sampling.reservoir_sample`, `trgec.leakage` içinde `match_keys`, `split_by_overlap`, `dedupe_records`, `trgec.convert` içinde `oscar_row_problem` ve `oscar_train_record` yazıldı; 7 yeni test.
  - `scripts/prepare_data.py --step sample` yazıldı ve gerçek veride çalıştırıldı: `oscar_dev.jsonl` (500), `oscar_train_12k.jsonl` (12.000), kimlik listeleri ve istatistik dosyası üretildi.
  - Veri raporu taslağı yazıldı (`raporlar/01_veri_raporu.md`).
- Ölçülen:
  - `train.csv`: 1.737.696 satır; 79.929'u (%4,6) 70 kelimeden uzun; uygun 1.657.767.
  - Uygun satırlarda kaynak ve hedefi aynı olan 1.257 (%0,08). Alt kümede 9, `oscar_dev` içinde 0.
  - Seçilen 14.000 satırda 1 yineleme; OSCAR testi, tweetler ve film yorumlarıyla çakışma 0.
  - Alt kümede kaynak cümle ortalaması 21 kelime. 512 tokenı aşan örnek: Qwen3'te 4, EuroLLM'de 2, diğer tokenizer'larda 0 (12.500 örnek).
  - Testler: 49 geçti.
- Karar ya da değişiklik: K11'e 2026-11-23 notu (70 kelime, 512 tavan, kırpma yerine eleme).
- Sorun ya da açık soru:
  - **OSCAR'da hatasız cümle neredeyse yok (%0,08).** Olduğu gibi bırakmak mı, hatasız örnek eklemek mi; kullanıcıya soruldu.
  - Sızıntı taraması satırın tamamı üzerinden; bir test cümlesinin uzun bir eğitim satırının içinde geçmesi yakalanmaz.
  - "2,3 milyon çift" bütün veri setinin boyutu; `train.csv` 1,74 milyon satır.
  - GECTurk M2 dosyaları hâlâ yok.
- Sıradaki adım: M2 dosyaları gelince GECTurk dönüştürücüsü, katmanlı alt küme ve GECTurk tarafının sızıntı taraması. M2 gelmeden yapılabilecek iş: görev 02'nin ilk adımı (ERRANT-TR kurulumu; `rapidfuzz` ve `zemberek-python` bağımlılıkları için onay gerekir).

## 2026-11-23, görev 01 (adım 3: OSCAR testi ve tweet dönüştürücüleri) ve kapsam kararı

- Yapılan:
  - Kullanıcı yeni çerçeveyi ve sekiz adaylık listeyi onayladı. Kararlara işlendi: K1, K3, K5, K6, K7 ve K20'ye tarihli not; yeni K25 (sınırlı keşif fazı) ve K26 (verimlilik ve görülmemiş alan ölçümleri).
  - `00_PROJE_OZETI.md`, `02_IS_PLANI.md`, `CLAUDE.md` ve `configs/base.yaml` (`model.candidates`, sekiz kimlik) yeni çerçeveye uyduruldu.
  - "512 token yeter mi?" sorusu ölçüldü (`raporlar/03_model_adaylari.md`, bölüm 10).
  - `src/trgec/convert.py` yazıldı: `convert_oscar_test`, `convert_tweets`, `m2_edit_types`, `split_lines`, `write_jsonl`, `read_jsonl`. `scripts/prepare_data.py --step convert` bunları çağırıyor.
  - `tests/test_convert.py`: sahte veriyle 11 test.
- Ölçülen:
  - Dönüştürme: `oscar_test.jsonl` 2.408 örnek (26'sında kaynak ve hedef aynı), `tweets.jsonl` 2.000 örnek (89'unda aynı). İkisi de adım 2'deki sayılarla tutuyor.
  - OSCAR M2: `noop` dışında 22.366 düzenleme (22.392 − 26 `noop`). 4 satırda M2'de düzenleme yok ama `inp` ile `ref` metni farklı.
  - Tweetler: `|` işareti kaynak sütunda 85, hedef sütunda 425 satırda; ikisinden birinde 489 satırda. (13 Kasım kaydındaki 425 yalnızca hedef sütunuydu.) Dosyada 127 alanda baş ya da sonda boşluk, 11 alanda çift boşluk vardı; temizlendi. 47 birleşen nokta yerinde.
  - Token uzunluğu: 512 sınırını GECTurk örneklerinin %0,03–0,10'u, OSCAR örneklerinin %1,1–3,0'ı aşıyor. OSCAR'ın ilk 20.000 satırının en uzunu 15.475 kelime. Kaynak cümle 70 kelimeyle sınırlanınca satırların %95,5'i kalıyor ve 512'yi aşan en fazla %0,05.
  - Çıkarım: OSCAR test girdilerinde en uzun satır 453 kelime, 33 satır 100 kelimeden uzun.
  - Temel modeller: etiketleyici yaklaşık 110M (BERT-base), mT5-base 582M parametre.
  - Testler: 42 geçti.
- Karar ya da değişiklik:
  - K1, K3, K5, K6, K7, K20 notları; K25 ve K26 eklendi (kullanıcı onayıyla).
  - Tweetlerde boşluk temizliği (baş, son, çift boşluk) dönüştürücüde yapılıyor; harf ve işaretlere dokunulmuyor. OSCAR metni olduğu gibi bırakıldı.
  - **Onay bekleyen öneri:** OSCAR alt kümesinde kaynak cümle en fazla 70 kelime; pilotta bütün adaylar için 512 token tavanı; aşan örnek kırpılmaz, elenir. Nihai `max_len` Kapı B'de K11'e göre.
- Sorun ya da açık soru:
  - GECTurk M2 dosyaları hâlâ `data/raw/gecturk/` altında değil; GECTurk dönüştürücüsü ve adım 4–5'in GECTurk kısmı bunu bekliyor.
  - Uzun test satırlarının çıkarımda cümlelere bölünmesi tasarlanmadı (görev 02 ve 03).
  - 512 tokenda tepe GPU belleği ölçülmedi (pilot).
  - Hatasız metin için kaynak (K26) seçilmedi.
  - Proje haritası (kullanıcının `Downloads` klasöründeki HTML) 16 Kasım durumunu gösteriyor; yeni çerçeveyle güncellenmedi.
- Sıradaki adım: Görev 01, adım 4–5'in OSCAR kısmı: `oscar_dev` (500) ve OSCAR 12 bin alt kümesi (70 kelime süzgeci onaylanırsa onunla), ardından sızıntı taraması. M2 dosyaları gelince GECTurk dönüştürücüsü.

## 2026-11-21, görev 03 (adım 1, genişletildi: model adayları)

- Yapılan:
  - Danışman projeyi uygun gördü ve denenecek model sayısının artırılabileceğini söyledi. Bunun üzerine aday listesi genişletildi (`raporlar/03_model_adaylari.md`).
  - Türkçeye özel ve çok dilli 0,2B–9B açık modeller araştırıldı. Kimlik, parametre ve lisanslar HF API ile doğrulandı.
  - Yaklaşık 20 tokenizer, GECTurk ve OSCAR eğitim örneklerinde ölçüldü. Ölçüm, proje bağımlılıklarına dokunmadan geçici bir ortamda yapıldı.
  - T4 hız ölçümlerinden bir süre modeli kuruldu; her aday için mini, D1 ve D2 süreleri tahmin edildi.
- Ölçülen:
  - Kelime başına token: Kumru 1,81, Qwen3 2,74, EuroLLM 2,37, Türkçe GPT-2 1,68.
  - Eğitim örneği ortalaması (GECTurk / OSCAR): Kumru 136 / 140, Qwen3 186 / 212.
  - Dolgu: rastgele batch'te %95–243, uzunluğa göre gruplu batch'te %16–29.
  - Tahmini süre, tek T4: Kumru D1 1,8 sa, D2 3,7 sa; Qwen3-1.7B D1 2,2 sa, D2 4,7 sa. İki T4 DDP ile D2 2,0 ve 2,6 sa.
- Karar ya da değişiklik:
  - **K24 eklendi:** ortak biçimde doğal metin saklanır (kullanıcı onayladı).
  - Kullanıcı pilot aday listesinin genişletilmesini istedi. Sekiz adaylık son liste raporun 9. bölümünde; kullanıcının kesinleştirmesi bekleniyor. Kesinleşince K7 ve K6'ya not düşülecek, `base.yaml` içindeki `model.candidates` güncellenecek.
  - Ana deney (D1 ve D2) tek modelle kalıyor; ikinci modelle tam deney pilot sonucuna göre konuşulacak.
- Sorun ya da açık soru:
  - Süre tahmini 0,6–1,5 kat belirsiz; pilotta ölçülecek.
  - İlk taslakta hız çapası yanlış bağlanmıştı (süreler yaklaşık 1,5 kat kısa çıkıyordu); raporda düzeltildi ve not düşüldü.
  - Kaggle kotasının oturum başına mı GPU başına mı düştüğü doğrulanmadı.
  - GECTurk M2 dosyaları hâlâ `data/raw/gecturk/` altında değil.
  - **Çerçeve sorusu açık:** kullanıcı projeyi danışmana "daha hafif modeller ve nicemlemeyle eski sonuçlara yaklaşmak" olarak anlatmış. Ölçülen boyutlar: etiketleyici yaklaşık 110M (BERT-base), mT5-base 582M; ana adaylarımız 1,7–2,4B. Yani parametre sayısıyla temel modellerden hafif değiliz. Seçenekler kullanıcıya sunuldu (verimlilik tablosu, boyut merdiveni, nicemleme kıyası); karar bekleniyor.
  - **Kapsam sorusu açık:** kullanıcı hedefi "hafif modellerle, üç test setinin ötesinde genellenebilir bir düzeltici" olarak genişletmek ve tekniklerde serbest kalmak istiyor. Önerilen yapı: çekirdek (D1 ve D2, üç test seti) korunur; yalnızca doğrulama setlerinde çalışan, süresi ve teknik sayısı sınırlı bir keşif fazı ve görülmemiş alanlarda ek ölçümler eklenir. Bu K1, K3, K5 ve K20'yi (Kapı B) etkiler; kullanıcı kararı bekleniyor, hiçbir karar değiştirilmedi.
- Sıradaki adım: Liste kesinleşince görev 01, adım 3: OSCAR testi ve tweet dönüştürücüleri, sahte veriyle testleri.

## 2026-11-13, görev 01 (adım 2: tokenizasyon)

- Yapılan:
  - OSCAR testi (`04cd0c3`) ve tweet seti (`06e9476`) sabit sürümle `data/raw/` altına indirildi.
  - İki setin ve ERRANT-TR'nin tokenizasyonu incelendi (`raporlar/01_tokenizasyon.md`).
  - `normalize_for_match` içindeki birleşen nokta hatası düzeltildi ve testi eklendi.
- Ölçülen:
  - OSCAR testi: 2.408 satır; `inp` ile M2 `S` satırı yalnızca 291 satırda aynı; hatasız satır 26 (%1,1); ortalama 25 token.
  - Tweetler: 2.000 satır; hatasız 89 (%4,5); `|` işaretli 425 satır; 47 birleşen nokta.
  - Testler: 31 geçti.
- Karar ya da değişiklik: Yok. "Ortak biçimde doğal metin" önerisi kullanıcı onayı bekliyor.
- Sorun ya da açık soru:
  - GECTurk M2 dosyaları hâlâ yok; M2 `S` satırı ile parquet tokenlarının birebir aynı olduğu doğrulanamadı.
  - Ersoy ve Yıldız'ın tweet çıktılarından hangi noktalamayı sildiği belirsiz (Kapı A riski).
- Sıradaki adım: Onay gelince adım 3: OSCAR testi ve tweet dönüştürücüleri, sahte veriyle testleri.

## 2026-11-13, görev 01 (karar güncellemesi)

- Yapılan:
  - K15'e tarihli not eklendi.
  - `00_PROJE_OZETI.md` içindeki temel tablo ve başarı ölçütü düzeltildi.
  - Görev 02, iş planı ve `base.yaml` (`eval.scorers`) yeni karara uyduruldu.
  - Koddaki yanlış karar atıfları düzeltildi (K12 → K15, K13 → K14/K16).
- Ölçülen: Yok.
- Karar ya da değişiklik:
  - K15 güncellendi: OSCAR ve tweetlerde ERRANT-TR; film yorumlarında M2 scorer ve ERRANT-TR birlikte.
  - OSCAR testinde hedef 55,4 (OSCAR GEC mT5). 62,8 (GPT GEC mT5) ikinci referans.
- Sorun ya da açık soru: GECTurk M2 dosyaları henüz `data/raw/gecturk/` altında değil.
- Sıradaki adım: Görev 01, adım 2 (tokenizasyon) ve adım 3 (dönüştürücüler).

## 2026-11-12, görev 01 (adım 1)

- Yapılan:
  - Depo GitHub'a gönderildi (`aesivrioglu/Turkish_Correction_Model`, herkese açık) ve `.venv` kuruldu.
  - Üç belgedeki bozuk UTF-8 baytı düzeltildi.
  - Doğrulanmamış varsayımlar araştırıldı (`raporlar/00_varsayim_dogrulama.md`).
  - Veri kaynakları incelendi (`raporlar/01_veri_kaynaklari.md`).
  - `base.yaml` içindeki Kumru kimliği `vngrs/Kumru-2B` olarak düzeltildi ve OSCAR kimlikleri eklendi.
  - `05_KAYNAKLAR.md` içindeki yayımlanmış sayılar düzeltildi.
- Ölçülen:
  - GECTurk ayrımları: train 96.919, dev 20.769, test 20.769, movie_reviews 300. Hepsinde hatasız cümle oranı yaklaşık %50.
  - GECTurk'te tek başına noktalama tokenı oranı %0,16; noktalama kelimeye bitişik.
  - Train'de 19 numaralı kuraldan 3, 21 numaralı kuraldan 38 cümle var.
  - Tweet seti 2.000 satır.
- Karar ya da değişiklik: Yok. Önerilen değişiklikler kullanıcı onayı bekliyor (K15 skorlayıcı, OSCAR testinde 55,4 ile 62,8).
- Sorun ya da açık soru:
  - GECTurk'ün HF kopyasında hedef cümle yok; M2 dosyaları Google Drive'da ve kullanıcının indirmesi gerekiyor.
  - Tweet seti ve mT5 ağırlıklarının lisansı yok; danışmana sorulacak.
  - Kumru 2,38B parametreyle K6'daki aralığın biraz üstünde.
- Sıradaki adım: M2 dosyaları `data/raw/gecturk/` altına gelince görev 01, adım 2 (tokenizasyon) ve adım 3 (dönüştürücüler).

## 2026-11-12, başlangıç

- Yapılan: Depo iskeleti, yardımcı modüller (`src/trgec`) ve testler hazırlandı. Kararlar, plan ve teknik notlar `docs/` altına yazıldı.
- Ölçülen: 30 test geçiyor. GECTurk veri klasörü 12 MB.
- Karar ya da değişiklik: K1 ile K23 arası kararlar kaydedildi.
- Sorun ya da açık soru: Danışman onayı ve teslim tarihleri bekleniyor.
- Sıradaki adım: `gorevler/01_veri_hazirligi.md`
