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

Güncel durum ve sıradaki adım için `docs/GUNLUK.md` dosyasının en üstündeki kayda bak. Görev 01'de yalnızca kullanıcının elle kontrolü kaldı; Kapı A geçildi (2026-11-23). Görev 03'te sekiz adayın pilotu yapıldı (`docs/raporlar/03_pilot.md`, 2026-11-24); öne çıkan iki aday Mecellem ve Kumru-2B. İkinci aşama pilot yapıldı (aynı rapor, bölüm 10, 2026-11-25): 6.000 örnekle Mecellem önde, Mecellem'in durma düzeltmesi çalışıyor, K21 (c) tetiklenmedi. Ana model Mecellem seçildi (2026-12-01). OSCAR hedeflerinin kirli olduğu ölçüldü, ikinci veri karışımı hazırlandı (K28, `docs/raporlar/04_veri_kalitesi.md`). Talimat ve veri denemeleri yapıldı (pilot3, pilot4; rapor 04, bölüm 8). 2026-12-02: kural etiketi çıkarıldı (K29), Türkçe uç durumlar için sentetik hata verisi eğitimden önce ana karışıma girecek (K30). 2026-12-03: uç durumlar TDK kılavuzuyla denetlendi, hedefler TDK'ye göre normalleştirildi (K31), üçüncü karışım üretildi (rapor 05, bölüm 11). 2026-12-03 akşam: pilot5 yapıldı (rapor 05, bölüm 12); learning rate 2e-4 kalıyor. 2026-12-04: GECTurk örneklemesi alt 500 / üst 3.500 oldu (K10 notu), veri ve `edge_dev` yeniden üretildi; pilot6 bunu doğruladı (`gecturk_dev_2k` 82,4 → 84,3, de/da geri geldi; rapor 05, 13.5). Aynı gün kullanıcı isteğiyle veri boşlukları kapatıldı (rapor 06; K30 notu): yeni uç durum kategorileri, organik taşıyıcılar yalnızca D2'de (`edge_train_v3_organik`), gürültü belirteçleri; D1 35.143, D2 63.901 örnek. pilot7 gerileme göstermedi (`gpt_dev` 85,2 → 86,9; rapor 06, bölüm 5). **Kapı B kapandı (2026-12-04):** Mecellem, D1 35.143 / D2 63.901 örnek, `max_len` 512, 1 epoch, keşif listesi boyut merdiveni + nicemleme + iki geçişli çıkarım. 2026-12-04 gece: D2 ve D1 eğitildi (rapor 07; adaptörler `outputs/kaggle/ana_egitim/`). Doğrulamada D2: `gecturk_dev_2k` 91,3, `gpt_dev` 88,5, `oscar_dev` 66,2, `edge_dev` 89,0. D2, organik ve uç durum setlerinde D1'den anlamlı biçimde iyi; GECTurk'te fark yok. Üretim sınırı 512'ye çıktı (K20 gece notu). 2026-12-06: kullanıcı kararıyla hedefli veri turu D2-v4 eklendi (K32, ön kayıt; rapor 08): de/da ek seti, yardımcı fiil kategorisi, ek klavye, de/da dokunulmaz, hedef temizliği. Aynı gün koşudan önce K32 ek notuyla yedi kategori daha (zamir + de/da, çok ekli kesme, sosyal medya kısaltması, gelecek zaman ve kalıpların konuşma dili yazımı, bitiştirilen kalıplar, tabii; rapor 08 bölüm 7, `scripts/error_profile.py`); D2-v4 73.863 örnek, D1 ve D2 değişmedi. Sıradaki: onayla Kaggle koşusu (D2-v4 eğitimi + D2 ve D1'in 512 sınırlı tahminleri), K32'deki seçim kuralı, sonra emniyet kemeri ve iki geçişli çıkarım, en son test setlerinde tek seferlik değerlendirme. Kullanıcı `outputs/okuma_edge_dev.csv`'yi (690 satır) okuyacak.
