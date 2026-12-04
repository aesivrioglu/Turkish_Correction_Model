# Görev 03b: Uç durum verisi ve ana karışım

**Tahmini süre:** 3–4 gün. **GPU:** yalnızca son adımdaki `pilot5` (yaklaşık 1,5 saat).

## Amaç

Türkçe yazım kurallarının uç durumları için kurala dayalı sentetik hata verisi üretmek, D1 ve D2'nin son karışımını hazırlamak ve ana eğitimden önce kısa bir koşuyla sınamak. Gerekçe ve ölçümler: `raporlar/05_uc_durum_verisi.md`. Kararlar: K29, K30.

## Başlamadan önce

- `docs/01_KARARLAR.md`: K10, K28, K29, K30.
- `docs/raporlar/05_uc_durum_verisi.md`, bölüm 6–8.
- Test setlerine (film yorumları, OSCAR test, tweetler) bakılmaz. Kategori ve örnek seçimi genel Türkçe bilgisi, TDK Yazım Kılavuzu ve doğrulama setleriyle yapılır.

## Adımlar

### 1. Taşıyıcı havuzu

- [x] Kullanılmayan GECTurk hedeflerinden (72.919) taşıyıcı havuzu kur. `trgec.quality` denetiminden geçmeyenleri at.
- [x] Havuzu kimliğe göre sabit biçimde böl: %85 üretim, %15 doğrulama seti yedeği.
- [x] Sızıntı taraması (`trgec.leakage`, tam eşleşme ve ortak kelime dizisi): test setleri, doğrulama setleri ve mevcut eğitim dosyaları.

### 2. Hata fonksiyonları (`src/trgec/edgecases.py`)

- [x] Kategori başına bir fonksiyon (rapor 05, bölüm 7). Her fonksiyon:
  - taşıyıcıda uygun yeri bulur, yanlış türevi üretir;
  - düzenlemenin konumunu ve kategorisini döndürür;
  - uygun yer yoksa `None` döner.
- [x] Ek uyumu ve klavye hatalarında yanlış türev Zemberek'e göre geçersiz bir kelime olmalı.
- [x] Sayılara gelen ekte taşıyıcı okunuşa göre denetlenir.
- [x] Sık yanlış yazılan kelime listesi elle derlendi ve sozluk.gov.tr ile doğrulandı (liste `trgec.edgecases.COMMON_MISSPELLINGS` içinde; ayrı dosya yerine kodda, test edilebilir olsun diye).
- [x] `tests/test_edgecases.py`: her kategoriden doğru ve yanlış örnekler, `None` durumları ve yeniden üretilebilirlik (aynı tohum, aynı çıktı).

### 3. Uç durum eğitim seti

- [x] `scripts/build_edgecases.py --config configs/base.yaml`: 9.000 hatalı cümle (cümle başına 1–3 hata) ve 3.000 dokunulmaz cümle.
- [x] Otomatik denetimler:
  - hedef taşıyıcıyla birebir aynı;
  - kaynak hedeften farklı;
  - ERRANT-TR'nin bulduğu düzenleme sayısı eklenen hatayla uyumlu;
  - sızıntı yok.
- [ ] Kategori başına 20 örnek elle kontrol (kullanıcı): `python scripts/show_examples.py --set edge_train_v3` (ve `edge_train_v3_organik`).

### 4. Uç durum doğrulama seti

- [x] Yedek havuzdan her kategori için 30 hatalı ve 15 dokunulmaz cümle (yaklaşık 500).
- [ ] Kullanıcı hepsini okur; yanlış altın düzeltilir ya da atılır. Okuma tablosu: `python scripts/edge_reading_sheet.py` → `outputs/okuma_edge_dev.csv` (kategoriye göre sıralı, değişen yer köşeli ayraçla işaretli, iki e/h sütunu).
- [x] `scripts/summarize_edge.py` kategori başına tam düzeltme, P, R, F0.5 ve dokunulmaz cümlede bozma oranını raporlar (önce `scripts/evaluate.py`).

### 5. GECTurk'ü yeniden dengele

- [x] Etiket kalktığı için (K29) 24.000'lik GECTurk alt kümesi kural başına üst sınırla yeniden seçilir: nadir kuralların hepsi alınır, `rule_6`'nın payı düşer. %50 hatasız oranı korunur (K10'un güncellenmesi).

### 6. Karışım yapılandırmaları

- [x] `configs/d1.yaml`: GECTurk 24.000 + uç durum 12.000.
- [x] `configs/d2.yaml`: D1 + GPT GEC 18.000 (kelime düzeyi süzgeç, az değişiklik) + organik hatasız 6.000.
- [x] `gecturk_label_ratio: 0`, inference "yalnızca düzelt" (K29).
- [x] `run_meta.json` parametre sayımı düzeltilir: 4-bit katmanlar gerçek parametre sayısıyla sayılmalı (gerçek 1,72 milyar; şu an 1,03 yazıyor).
- [x] `pytest -q` ve `python scripts/train.py --config configs/d2.yaml --smoke-test`.

### 7. pilot5 (Kaggle)

- [x] D2 karışımının 6.000 örneklik küçültülmüş hali, pilot3 ile aynı ayarlar (`configs/pilot5.yaml`).
- [x] Değerlendirme: `gecturk_dev_2k`, `gpt_dev`, `gpt_dev_clean`, `oscar_dev`, `oscar_dev_clean` ve uç durum doğrulama seti (ayrıca `*_tdk` kopyaları).
- [x] İsteğe bağlı ikinci kol: learning rate 1e-4 (`configs/pilot5_lr.yaml`). Sonuç: 2e-4 kalır.
- [x] Sonuç rapor 05'e eklendi (bölüm 12).
- [x] GECTurk örneklemesi kararı: alt 500, üst 3.500 (kullanıcı onayı 2026-12-04; K10). Veri ve `edge_dev` yeniden üretildi, okuma tablosu yenilendi (rapor 05, bölüm 13).
- [x] pilot6 (`configs/pilot6.yaml`): pilot5 ile aynı ayarlar, yeni veri. de/da kuralları geri geldi; `gecturk_dev_2k` 82,4 → 84,3 (rapor 05, 13.5). Son pilot.
- [x] Kapı B kapandı (2026-12-04): `max_len` 512, 1 epoch, keşif listesi (K11, K20, K25 notları).

### 8. Veri boşlukları (rapor 06, 2026-12-04)

- [x] Organik hata dağılımı, pilot6 kaçırmaları ve girdi biçimiyle boşluk analizi.
- [x] Yeni ve genişletilen kategoriler, organik taşıyıcı (yalnızca D2), iki cümlelik taşıyıcı, gürültü belirteçleri.
- [x] Veri yeniden üretildi, sızıntı taraması temiz, okuma tablosu 690 satır.
- [x] pilot7 (`configs/pilot7.yaml`): gerileme yok; `gpt_dev` 85,2 → 86,9 (rapor 06, bölüm 5).
- [ ] Kullanıcı yeni `outputs/okuma_edge_dev.csv`'yi okur (yeni kategoriler dahil).

## Bitti sayılması için

- Uç durum eğitim ve doğrulama setleri kullanıcı tarafından kontrol edilmiş.
- D1 ve D2 yapılandırmaları duman testinden geçmiş.
- pilot5 sonucu raporlanmış ve Kapı B maddeleri (veri, `max_len`, epoch sayısı, keşif listesi) kullanıcıya sunulmuş.

## Uygulama notu (2026-12-03)

- Üretim `scripts/build_edgecases.py` yerine `prepare_data.py --step sample_v3` (ve yalnızca uç durum için `edge_v3`) içinde; diğer veri adımlarıyla aynı yerde.
- Yapılandırma adları `configs/d1_v3.yaml`, `configs/d2_v3.yaml`, `configs/pilot5.yaml`, `configs/pilot5_lr.yaml`.
- Kategori sayısı 13: kesme işareti iki kategoriye ayrıldı (eksik ve fazla), sayı ve kısaltma eki de ayrı.
- Duman testi `train.py` ve `predict.py` ile ayrı ayrı yapıldı; `run_pilot.py --smoke-test` bu oturumda izin denetimine takıldı.
- Kalan kullanıcı işleri: adım 3'teki 20'şer örnek ve adım 4'teki 540 cümlelik okuma.
