# Ortam ve iş akışı

Kod yerelde Claude Code ile yazılır ve test edilir. Kaggle yalnızca GPU gereken işleri çalıştırır. Depo tek doğruluk kaynağıdır.

## Nerede ne yapılır?

| İş | Nerede | Neden |
| --- | --- | --- |
| Veri dönüştürme, sızıntı taraması, örnekleme | Yerel | CPU yeter; veri küçük |
| Değerlendirme, bootstrap, analiz | Yerel | CPU yeter |
| Eğitim ve çıkarım kodunun yazımı, duman testi | Yerel | Hatalar GPU kotası harcanmadan yakalanır |
| mT5 ve etiketleyici çıkarımı | Kaggle | GPU ile dakikalar sürer |
| Mini eğitimler, D1 ve D2, model çıkarımı | Kaggle | GPU gerekir |
| Kural kartları, demo, rapor | Yerel | GPU gerekmez |
| Plan, kararlar, sonuçların yorumu | Claude sohbet projesi | Plan belgesi orada |

## Neden her şey Kaggle'da değil?

- Claude Code Kaggle'ın tarayıcı editöründe çalışmaz.
- Not defterlerinde gizli durum vardır: hücreler sırasız çalışır, eski değişkenler kalır. Sonuçlar yeniden üretilemez hale gelir.
- İşin büyük kısmı GPU istemez; kota boşa harcanır.

## Bir deneyin yolculuğu

1. Yerelde kodu yaz ya da değiştir. `pytest -q` geçsin.
2. Eğitim kodu değiştiyse `python scripts/train.py --config ... --smoke-test` yerelde geçsin.
3. Commit at, GitHub'a gönder.
4. Kaggle'da `kaggle/calistirici.ipynb` not defterinde `RUNS` listesini ayarla, "Save Version" ile toplu çalıştır.
5. Betik bitince tahminleri, özetleri ve günlükleri tek bir zip'e koyar (pilotta `pilot_outputs.zip`; not defterinin Output bölümünden indirilir). Ana eğitimlerde adaptör ayrıca Hugging Face Hub'daki özel depoya yüklenir (`train.py --push-to-hub`).
6. Zip'i yerelde `outputs/kaggle/` altına aç, `python scripts/evaluate.py ...` ile değerlendir.
7. Sonucu ve gözlemleri `docs/GUNLUK.md` dosyasına yaz.

## Kaggle kurulumu (bir kez)

1. Kaggle hesabını telefonla doğrula. İnternet erişimi ve GPU için gereklidir.
2. Hugging Face'te yazma yetkili bir erişim anahtarı oluştur.
3. Kaggle not defterinde Add-ons > Secrets altına `HF_TOKEN` ekle (pilotta şart değil; adaptör Hub'a yüklenecekse gerekir). Depo herkese açık olduğu için `GITHUB_TOKEN` gerekmez.
4. `kaggle/calistirici.ipynb` dosyasını Kaggle'a yükle (File > Import Notebook).
5. Sağ panelde Accelerator = GPU T4 x2, Internet = On yap.
6. Not defterindeki `GITHUB_USER` (`aesivrioglu`) ve `REPO` (`Turkish_Correction_Model`) değerlerinin GitHub'daki depoyla aynı olduğunu kontrol et.
7. **Veri seti (2026-11-24):** `data/processed` depoya girmediği için eğitim ve doğrulama dosyaları özel bir Kaggle veri seti olarak yüklenir. `outputs/kaggle_dataset/trgec-pilot-veri.zip` (2,4 MB) dosyasını kaggle.com > Datasets > New Dataset ile yükle, görünürlüğü **Private** bırak, adını `trgec-pilot-veri` koy. Sonra not defterinde Input > Add Input ile ekle. Pakette yalnızca eğitim ve doğrulama dosyaları var (`gecturk_train_12k`, `oscar_train_12k`, `gecturk_dev_2k`, `oscar_dev`, `oscar_dev_clean`); test setleri bilerek konmadı.

## İki kartta yan yana (K34)

Kaggle'ın "GPU T4 x2" oturumunda iki kart var. Not defterindeki `PARALLEL_RUNS` listesi doluysa bu işler `scripts/run_parallel.py` ile iki kartta yan yana çalışır. Her satır bir `run_pilot.py` çağrısıdır ve tek bir karta bağlanır. İşler önce ayrı özet dosyalarına yazar; sonunda özetler `outputs/pilot_summary.json`'da birleşir ve `pilot_outputs.zip` bir kez kurulur. Bir işin hatası öbürünü durdurmaz.

Yerelde akışı sınamak için (CPU; kart numarası etkisizdir):

```
python scripts/run_parallel.py --stagger 0 --summary <geçici klasör>/ozet.json --no-pack --jobs "--config configs/k34_lr1e-4.yaml --models ufakai/ufakzeka-1 --modes correct --smoke-test" "--config configs/k34_lr4e-4.yaml --models ufakai/ufakzeka-1 --modes correct --smoke-test"
```

## Duman testi nedir?

Eğitim betiğinin 8 örnek ve 2 adımla, 4-bit nicemleme kapalı olarak CPU'da çalıştırılmasıdır. Amaç modeli eğitmek değil; veri yükleme, biçimlendirme, kayıp hesabı ve kaydetme adımlarının hatasız çalıştığını görmektir. 4-bit nicemleme CUDA ister, bu yüzden yerelde kapatılır.

## Modeli yerelde denemek

`scripts/correct.py` eğitilmiş bir adaptörü yerelde CPU'da çalıştırır. Cümleyi komut satırından, bir dosyadan ya da etkileşimli olarak alır; düzeltilmiş cümleyi ekrana yazar. Dosyaya bir şey yazmaz, skor hesaplamaz. Varsayılan talimat "yalnızca düzelt"tir (K29); etiketli eski pilot adaptörleri için `--mode label` verilir.

```
python scripts/correct.py --adapter outputs/kaggle/ana_egitim/repo/outputs/adapters/d2_v3__Mecellem-Qwen3-1.7B-TR "Bende geliyorum."
python scripts/correct.py --adapter outputs/kaggle/ana_egitim/repo/outputs/adapters/d2_v3__Mecellem-Qwen3-1.7B-TR    # etkileşimli
python scripts/correct.py --adapter outputs/adapters/pilot2__Mecellem-Qwen3-1.7B-TR --mode label "Bende geliyorum."
```

- Adaptör klasörü yerelde olmalı (`adapter_config.json`, `adapter_model.safetensors`, tokenizer dosyaları). Pilot zip'i ağırlıkları içermez; Kaggle çıktısından ayrıca indirilir.
- Temel model ilk çalıştırmada Hugging Face'ten indirilir (Mecellem 3,8 GB, Kumru 4,4 GB) ve önbellekte kalır.
- CPU'da temel model fp32 yüklenir (yaklaşık 8–10 GB bellek). Kaggle'da 4-bit yüklendiği için çıktı, skorlanan tahminlerden yer yer farklı olabilir. Skor için her zaman `predict.py` ve `evaluate.py` kullanılır.

## Gizli bilgiler

- `HF_TOKEN` yerelde `.env` dosyasında, Kaggle'da Secrets altında durur.
- `.env` ve `kaggle.json` depoya girmez (`.gitignore` içinde).
- Anahtar yanlışlıkla commit edilirse hemen iptal edilip yenisi oluşturulur.

## İsteğe bağlı: Kaggle komut satırı aracı

`kaggle kernels push` ile not defteri yerelden başlatılabilir, `kaggle kernels output` ile çıktılar geri çekilebilir. Böylece Claude Code GPU'daki hatayı da görebilir. İlk haftalarda şart değildir; eğitim aşamasında zaman kazandırır.

**2026-11-24:** Araç kullanıcının bilgisayarında kurulu ve hesabına bağlı; pilot bu yolla yürütülüyor. Adımlar:

1. Veri seti: `outputs/kaggle_dataset/trgec-pilot-veri/` klasöründen `kaggle datasets create -p . -t` (özel; `-t` JSONL dosyalarının CSV'ye çevrilmesini önler). Klasörün içinden çalıştırılır; Windows'ta göreli yol hata veriyor.
2. Not defteri: `outputs/kaggle_kernel/` klasöründe `calistirici.ipynb` kopyası ve `kernel-metadata.json` (özel, GPU ve internet açık, veri seti bağlı). `kaggle kernels push -p . --accelerator NvidiaTeslaT4 -t <saniye>` koşuyu başlatır; `-t` süre sınırıdır.
3. `kaggle kernels status <kullanıcı>/trgec-pilot` ile durum, `kaggle kernels output <kullanıcı>/trgec-pilot -p <klasör>` ile çıktı ve günlük.
4. `kaggle quota` kalan haftalık GPU saatini ve yenilenme zamanını verir (2026-12-12: 30 saatlik kota cumartesi 00:00 UTC'de, yani 03:00 Türkiye saatinde yenileniyor). Oturum planlanmadan önce buradan okunur.

`kernel-metadata.json` ve `dataset-metadata.json` Kaggle kullanıcı adını içerdiği için depoya konmadı (`outputs/` altında).

## İki Claude, iki rol

- **Claude sohbet projesi:** Plan, kararlar, sonuçların yorumu, rapor taslağı. Kodu görmez.
- **Claude Code:** Depodaki kodu yazar, çalıştırır, test eder. `CLAUDE.md` ve `docs/` üzerinden projeyi bilir.

Bir karar sohbet projesinde değişirse `docs/01_KARARLAR.md` dosyasına işlenir; Claude Code oradan öğrenir.
