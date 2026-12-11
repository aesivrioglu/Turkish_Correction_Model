# CLAUDE.md

Bu dosya Claude Code'un her oturumda okuduğu proje belleğidir. Kısa tutulur; ayrıntılar `docs/` altındadır.

## Proje

Türkçe metindeki yazım ve dilbilgisi hatalarını, uç durumlar dahil, bulup düzelten bir model ile demo. Kural etiketi 2026-12-02'de modelden çıkarıldı (K29); model yalnızca düzeltilmiş cümleyi üretir. Üniversite bitirme (capstone) projesi; tek kişi yürütüyor.

Hedef: Türkçe yazım hatalarını düzelten, hafif (yaklaşık 0,2–2,4B parametre) ve iyi genellenen bir model. Üç gerçek test seti hedef değil, genellenebilirliğin ölçüsüdür.

Araştırma soruları (K3, 2026-11-23 notu): (1) Ücretsiz bir T4'te QLoRA ile ince ayarlanan hafif modeller üç gerçek test setinde 2023 etiketleyicisine ve 2024 mT5 modeline ne kadar yaklaşıyor ya da onları geçiyor; model küçüldükçe ne kaybediliyor? (2) Sentetik veriye (GECTurk) organik yazım hataları (OSCAR GEC) ve keşif fazındaki teknikleri eklemek görülmemiş alanlara geçişi nasıl etkiliyor?

## Önce bunları oku

1. `docs/00_PROJE_OZETI.md`: ne yapıyoruz
2. `docs/01_KARARLAR.md`: alınan kararlar ve nedenleri. Bir kararı değiştirmeden önce kullanıcıya sor.
3. `docs/03_TEKNIK_NOTLAR.md`: bilinen tuzaklar
4. `docs/gorevler/`: sıradaki görev. `docs/GUNLUK.md` hangi görevde olduğumuzu söyler.

## Değişmez kurallar

- **Kapı A:** Yayımlanmış temel skorlar yeniden üretilmeden model eğitimi kodu Kaggle'da çalıştırılmaz.
- **Kapı B:** Ana model, veri boyutu, `max_len`, değerlendirme protokolü ve keşif fazının teknik listesi seçildikten sonra değişmez (K20 notu).
- **Keşif fazı sınırlıdır (K25):** en fazla üç teknik, yalnızca doğrulama setlerinde. Her yapılandırma test setlerinde bir kez ölçülür.
- **Test setlerine dokunma:** Film yorumları, OSCAR test ve tweet setleri yalnızca nihai değerlendirmede kullanılır. Eşik, model ve hiperparametre seçimi doğrulama setlerinde yapılır.
- **Skorlayıcı tutarlılığı:** Her test setinde, o setin yayımlanmış skorunda kullanılan araç kullanılır. Kendi yazdığımız fark hesapları (`trgec.edits`) yalnızca iç kullanım içindir.
- **Türkçe harfler:** Karşılaştırmalarda `str.lower()` değil `trgec.text.tr_lower` kullan.
- **Varsayma, doğrula:** Veri sütun adlarını, Hugging Face kimliklerini ve lisansları tahmin etme. Önce incele, bulduğunu `docs/raporlar/` altına yaz.
- **Gizli bilgi ve veri depoya girmez:** `.env`, `kaggle.json`, `data/raw`, `data/processed`, `outputs`.
- **GPU yalnızca Kaggle'da:** Yerelde her şey CPU ile çalışmalı. Eğitim betiği `--smoke-test` ile yerelde denenmeden Kaggle'a gönderilmez.

## Çalışma biçimi

- Kullanıcı bu kodu jüri önünde savunacak. Yazdığın her önemli parçayı kısaca açıkla; kullanıcının anlamadan onayladığı kod bırakma.
- Küçük adımlarla ilerle, her adımda `pytest -q` geçsin, anlamlı commit mesajı yaz.
- Yeni bir bağımlılık eklemeden ya da bir kararı değiştirmeden önce sor.
- Her oturumun sonunda `docs/GUNLUK.md` dosyasına ne yapıldığını, ne ölçüldüğünü ve sıradaki adımı yaz.
- Belirsizlik varsa tahmin yürütme; seçenekleri kullanıcıya sun.

## Komutlar

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt && pip install -e .
pytest -q                                            # tüm testler
python scripts/prepare_data.py --config configs/base.yaml
python scripts/train.py --config configs/d1_gecturk.yaml --smoke-test
```

## Yapı

```
src/trgec/     ortak kod (biçimler, örnekleme, emniyet kemeri, bootstrap, sızıntı taraması)
scripts/       prepare_data, train, predict, evaluate (komut satırı betikleri)
configs/       base.yaml + deney yapılandırmaları (D1, D2)
kaggle/        ince çalıştırıcı not defteri
docs/          kararlar, plan, teknik notlar, görevler, günlük
tests/         pytest testleri
```

## Durum

Güncel durum ve sıradaki adım için `docs/GUNLUK.md` dosyasının en üstündeki kayda bak. Görev 01'de yalnızca kullanıcının elle kontrolü kaldı; Kapı A geçildi (2026-11-23). Görev 03'te sekiz adayın pilotu yapıldı (`docs/raporlar/03_pilot.md`, 2026-11-24); öne çıkan iki aday Mecellem ve Kumru-2B. İkinci aşama pilot yapıldı (aynı rapor, bölüm 10, 2026-11-25): 6.000 örnekle Mecellem önde, Mecellem'in durma düzeltmesi çalışıyor, K21 (c) tetiklenmedi. Ana model Mecellem seçildi (2026-12-01). OSCAR hedeflerinin kirli olduğu ölçüldü, ikinci veri karışımı hazırlandı (K28, `docs/raporlar/04_veri_kalitesi.md`). Talimat ve veri denemeleri yapıldı (pilot3, pilot4; rapor 04, bölüm 8). 2026-12-02: kural etiketi çıkarıldı (K29), Türkçe uç durumlar için sentetik hata verisi eğitimden önce ana karışıma girecek (K30). 2026-12-03: uç durumlar TDK kılavuzuyla denetlendi, hedefler TDK'ye göre normalleştirildi (K31), üçüncü karışım üretildi (rapor 05, bölüm 11). 2026-12-03 akşam: pilot5 yapıldı (rapor 05, bölüm 12); learning rate 2e-4 kalıyor. 2026-12-04: GECTurk örneklemesi alt 500 / üst 3.500 oldu (K10 notu), veri ve `edge_dev` yeniden üretildi; pilot6 bunu doğruladı (`gecturk_dev_2k` 82,4 → 84,3, de/da geri geldi; rapor 05, 13.5). Aynı gün kullanıcı isteğiyle veri boşlukları kapatıldı (rapor 06; K30 notu): yeni uç durum kategorileri, organik taşıyıcılar yalnızca D2'de (`edge_train_v3_organik`), gürültü belirteçleri; D1 35.143, D2 63.901 örnek. pilot7 gerileme göstermedi (`gpt_dev` 85,2 → 86,9; rapor 06, bölüm 5). **Kapı B kapandı (2026-12-04):** Mecellem, D1 35.143 / D2 63.901 örnek, `max_len` 512, 1 epoch, keşif listesi boyut merdiveni + nicemleme + iki geçişli çıkarım. 2026-12-04 gece: D2 ve D1 eğitildi (rapor 07; adaptörler `outputs/kaggle/ana_egitim/`). Doğrulamada D2: `gecturk_dev_2k` 91,3, `gpt_dev` 88,5, `oscar_dev` 66,2, `edge_dev` 89,0. D2, organik ve uç durum setlerinde D1'den anlamlı biçimde iyi; GECTurk'te fark yok. Üretim sınırı 512'ye çıktı (K20 gece notu). 2026-12-06: kullanıcı kararıyla hedefli veri turu D2-v4 eklendi (K32, ön kayıt; rapor 08): de/da ek seti, yardımcı fiil kategorisi, ek klavye, de/da dokunulmaz, hedef temizliği. Aynı gün koşudan önce K32 ek notuyla yedi kategori daha (zamir + de/da, çok ekli kesme, sosyal medya kısaltması, gelecek zaman ve kalıpların konuşma dili yazımı, bitiştirilen kalıplar, tabii; rapor 08 bölüm 7, `scripts/error_profile.py`); D2-v4 73.863 örnek, D1 ve D2 değişmedi. 2026-12-07: D2-v4 eğitildi (Kaggle sürüm 11; adaptör `outputs/kaggle/v4_kosu/repo/outputs/adapters/`), rapor 08 bölüm 6. K32 kuralı: koşul 1 sağlandı, koşul 2 sağlanmadı (üç set ortalaması D2 82,00, D2-v4 81,87), **D2 ana model kalıyor**. D2-v4 `edge_dev_v4`'te +8,1, `rule_1`'de %70,5 → %80,1; `gpt_dev`'de −0,7 (anlamlı değil), kayıpların bir kısmı altın hatası. Kullanıcının seçim kararı bekleniyor. 2026-12-09/10: sızıntı denetimi temiz (rapor 09). Çıkarım sonrası işlem koda döküldü (`trgec.postprocess`, `trgec.guard`, `scripts/postprocess.py`; rapor 10). Token oranlı kemer (K14) her eşikte zararlı; yerine harf düzeyinde kemer önerildi. Doğrulamada D2 + kemer 82,1, D2 ∩ D2-v4 + süzgeç 84,9 (üç set ortalaması; beş sette de anlamlı), ama `edge_dev_v4`'te D2-v4'ün 93,2'sine karşı 89,5. K33 taslağı (rapor 10, bölüm 5) onaylanmadı. **2026-12-10: kullanıcı kararıyla ana model D2-v4 oldu, adı NevAI-v1 (K32, 2026-12-10 notu; iç kimlik `d2_v4` kalır).** D2 ∩ D2-v4 uzlaşması reddedildi (iki kat çıkarım, uç durum kaybı); K33 tek adaptörlü olarak yeniden yazılacak. Eğitim verisi denetlendi (GUNLUK 2026-12-10): GPT GEC çiftlerinin %4,2'sinde hedef bir kelimeyi başka kelimeyle değiştiriyor; loss eğrisi son %40'ta düz. "Uzun girdi açığı" ölçümle zayıfladı (rapor 09, bölüm 2.2 ek ölçümü): `oscar_dev`'deki düşüş altının kapsamından geliyor, GECTurk'te uzunlukla düşüş yok; tur önerisinden çıkarıldı. 2026-12-10 akşam: danışman toplantısı için özet `docs/sunum/2026-12-11_ara_degerlendirme.pdf` (kaynağı aynı klasördeki `.html`; Edge'in başsız kipiyle basıldı). Kullanıcı küçük hyperparameter duyarlılık denemesini istedi. 2026-12-11: kullanıcı önerisiyle tasarım küçük bir ızgaraya döndü: 15.000 örnek, learning rate {1e-4, 2e-4, 4e-4} × epoch {1, 2} = altı koşu; Kaggle oturumundaki iki T4'te paralel (ikinci kart şimdiye kadar boştaydı; sırayla yaklaşık 10, paralel yaklaşık 5,5–6 saat). Rank kolları yok; ikinci Kaggle hesabı açılmayacak (kullanım koşullarına aykırı). Aynı gün öneri değişti: alt kümede epoch ölçülemediği için ızgara tam veriyle (oturum 1: learning rate 1e-4 ve 4e-4, 1 epoch, yan yana; oturum 2: en iyi learning rate ile 2 epoch ve ikinci seed; toplam yaklaşık 15,5 saat). Kayıtlarımıza göre kota oturum süresiyle düşüyor; ikinci kart ek kota harcamıyor. Colab ve Lightning AI şimdilik yedek. **K34 (2026-12-11, kullanıcı kararı "Tam veriyle"):** ızgara ön kaydı `01_KARARLAR.md`'de. Hazırlık bitti: validation loss kaydı (`train.py`, `trgec.mixture.load_validation_loss_records`), iki kartlı çalıştırıcı (`scripts/run_parallel.py`), `configs/k34*.yaml`, not defterinde `PARALLEL_RUNS`; duman testleri ve 236 test geçti. Kullanıcı onayıyla `main`'e gönderildi (`764a266`); aşama 1 Kaggle'da sürüm 12 olarak koştu. **Aşama 1 sonucu (rapor 11):** üç set ortalaması NevAI-v1 81,9; learning rate 1e-4 81,2, 4e-4 81,2; ikisi de `oscar_dev` ve `edge_dev_v4`'te anlamlı biçimde geride, K34 kuralını geçen yok, 2e-4 kalır. Aşama 2 hazır, başlatılmadı (2e-4 ile 2 epoch; 2e-4 seed 43; yaklaşık 9 saat); kullanıcı onayı bekleniyor. Veri temizliği ve NevAI-v2 kararı denemenin sonucuna göre. Aynı gün kullanıcı QLoRA dışındaki teknikleri, Bilge modellerini ve ekip hesaplarını sordu (rapor 12): darboğaz precision; continued pretraining ve 1,7B'de tam fine-tuning T4'te yapılamaz; Bilge-1B-base henüz yayımlanmadı, 9B fazla büyük; ekip arkadaşlarının Kaggle hesapları yalnızca sahibi çalıştırırsa kullanılabilir. Öneri: çıkarımda `repetition_penalty` taraması, düz LoRA ve rank 64 oturumu, hedef temizliği. **2026-12-12: K35 ön kaydı yazıldı** (A: NevAI-v1 adaptörüyle çıkarımda kopyalama eğilimi, `trgec.decoding.CopyBias`; B: düz LoRA ve rank 64). **Aynı gece kullanıcı hyperparameter denemelerini durdurdu:** 2 epoch ve rank 64 koşmayacak, kopyalama eğilimi taraması ertelendi (K34 ve K35 gece notları). Düz LoRA koşusunun ayarları eldeki ölçümlerden belirlendi: NevAI-v1 ile aynı, tek fark taban fp16 (`configs/k35_duz_lora.yaml`; gerekçe rapor 12, bölüm 9). **Eğitim yeni oturumda başlayacak.** Not defteri hazır (yaklaşık 5 saat): kart 1'de düz LoRA; kart 2'de seed 43, ardından NevAI-v1 adaptörüyle fp16 tabanda çıkarım. Başlamadan önce kullanıcıdan alınacak onaylar: oturumun içeriği; düz LoRA'nın ana model olma kuralı (öneri K35 gece notunda); commit, `main`'e push, `trgec-adaptorler` veri setine `d2_v4` adaptörünün yüklenmesi (klasör `outputs/kaggle_dataset/trgec-adaptorler/` hazır) ve Kaggle koşusu. Kota `kaggle quota` ile okunur (30 saat; cumartesi 03:00'te yenilenir). Arkadaşın Kaggle hesabı asistana bağlanmaz; kendi hesabından kendisi çalıştırır. AGÜ HPC olasılığı var, şimdilik Kaggle. Boyut sorusu rapor 12 bölüm 8.5'te, "küçük model neden?" sorusu bölüm 10'da; öneriler (karar gerekir): fine-tuning'siz büyük model referansı, boyut merdiveninin modelleri ve verisi. Sıradaki: düz LoRA oturumu, sonuçların NevAI-v1 ile karşılaştırması, hedef temizliği ön kaydı, K33, iki geçişli çıkarım (doğrulamada), M2 scorer, en son test setlerinde tek seferlik değerlendirme. Kullanıcı `outputs/okuma_edge_dev.csv`'yi (690 satır) okuyacak.
