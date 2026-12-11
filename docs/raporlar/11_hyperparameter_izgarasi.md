# Rapor 11: Hyperparameter ızgarası (K34)

Tarih: 2026-12-11. Karar: K34 (ön kayıt; seçim kuralı sonuçlardan önce yazıldı ve `scripts/compare_k34.py`'de koda döküldü). Bu rapordaki her sayı doğrulama setlerinden; test setleri açılmadı.

## 1. Aşama 1: ne yapıldı

NevAI-v1 (D2-v4) ile aynı veri (73.863 örnek) ve aynı ayarlar; tek fark learning rate. İki koşu Kaggle'ın iki T4'ünde yan yana çalıştı (çekirdek sürüm 12, `scripts/run_parallel.py`). 2e-4 hücresi NevAI-v1'dir, yeniden eğitilmedi.

| | learning rate 1e-4 | 2e-4 (NevAI-v1) | learning rate 4e-4 |
| --- | --- | --- | --- |
| Adım | 4.617 | 4.617 | 4.617 |
| Eğitim süresi | 4,09 saat | 4,15 saat | 4,16 saat |
| sn/adım | 3,19 | 3,24 | 3,24 |
| Tepe GPU belleği | 8,69 GB | 8,69 GB | 8,69 GB |
| training loss, son %10 ortalaması | 0,0317 | 0,0297 | 0,0310 |
| validation loss, başta → sonda | 1,496 → 0,079 | ölçülmedi | 1,496 → 0,080 |

- **Yan yana çalıştırma işe yaradı:** iki koşunun adım süresi tek başına çalışan NevAI-v1 ile aynı (3,19 ve 3,24 sn; NevAI-v1 3,24). Eğitim ve tahmin sürelerinden hesapla oturum yaklaşık 4,8 saat sürdü; sırayla çalışsaydı yaklaşık 9,3 saat sürerdi.
- Bozuk ya da boş çıktı yok; yedi setin hepsinde tahmin üretildi.

## 2. Eğriler

- **training loss** üç learning rate'te de son %10'da 0,030–0,032 arasında; fark küçük.
- **validation loss** iki koşuda da ilk 400 adımda 1,50'den 0,09'a iniyor, yaklaşık 1.200. adımdan sonra 0,076–0,083 arasında yatay gidiyor. Bitişte 0,0794 (1e-4) ve 0,0800 (4e-4).
- **Overfitting işareti yok:** validation loss epoch boyunca yükselmiyor. Ama son üçte ikide düşmüyor da: model verinin ilk üçte birinden sonra validation loss'ta ilerlemiyor.
- validation loss training loss'un yaklaşık 2,5 katı. Bunun nedeni ezber değil (her örnek bir kez görüldü): doğrulama karışımında altını gürültülü `oscar_dev` ve eğitimdeki oranlardan farklı setler var.

## 3. Skorlar

ERRANT-TR `cs`, F0.5; parantez içinde precision / recall. Üç koşu da aynı seed'le (42) eğitildi: LoRA'nın başlangıcı ve örneklerin sırası aynı, tek fark learning rate.

| Set | learning rate 1e-4 | 2e-4 (NevAI-v1) | learning rate 4e-4 |
| --- | --- | --- | --- |
| `gecturk_dev_2k` | 90,8 (90,2 / 92,9) | **91,6** (90,8 / 94,7) | 91,5 (90,8 / 94,3) |
| `gpt_dev` | **88,0** (88,9 / 84,5) | 87,8 (88,7 / 84,4) | 87,5 (88,4 / 84,2) |
| `oscar_dev` | 65,0 (61,5 / 83,6) | **66,2** (62,8 / 84,4) | 64,6 (61,2 / 83,3) |
| **Üç set ortalaması** | 81,2 | **81,9** | 81,2 |
| `edge_dev` | **89,3** (89,2 / 89,6) | 88,4 (87,7 / 91,1) | 88,8 (88,3 / 90,9) |
| `edge_dev_v4` | 90,9 (90,8 / 91,3) | **93,2** (93,1 / 93,5) | 91,2 (91,1 / 91,5) |

Hatasız cümlede değişiklik oranı (1e-4 / 2e-4 / 4e-4): `gecturk_dev_2k` %4,0 / %4,3 / %4,2; `gpt_dev_clean` %6,0 / %6,4 / %7,2; `edge_dev` dokunulmaz %5,6 / %6,7 / %7,2; `edge_dev_v4` dokunulmaz %4,3 / %3,3 / %3,8.

## 4. Seçim kuralı

`scripts/compare_k34.py`, 2.000 yineleme. Fark = koşu − NevAI-v1, F0.5 puanı; parantez içinde %95 aralık.

| Koşu | Üç set ort. | `gecturk_dev_2k` | `gpt_dev` | `oscar_dev` | `edge_dev` | `edge_dev_v4` | Koşul 1 / 2 / 3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1e-4 | −0,6 (−1,1 / −0,1) | −0,8 (−1,7 / +0,1) | +0,2 (−0,6 / +0,9) | **−1,2** (−2,1 / −0,4) | +0,9 (−0,9 / +2,7) | **−2,3** (−4,0 / −0,7) | hayır / hayır / hayır |
| 4e-4 | −0,7 (−1,2 / −0,1) | −0,1 (−1,1 / +0,9) | −0,3 (−1,4 / +0,7) | **−1,6** (−2,7 / −0,5) | +0,5 (−1,3 / +2,3) | **−2,0** (−3,9 / −0,1) | hayır / hayır / hayır |

**Sonuç: iki koşu da kuralı geçmedi; NevAI-v1'in learning rate'i (2e-4) kalır.** Aşama 2 için en iyi learning rate de 2e-4.

## 5. Yorum

- **2e-4 tepe noktasında:** iki komşusu da (yarısı ve iki katı) üç set ortalamasında 0,6–0,7 puan geride; iki farkın da aralığı sıfırın altında. Fark küçük, ama yön iki tarafta da aynı.
- **Kayıp iki sette toplanıyor:** `oscar_dev` (precision 1,3–1,6 puan düşük) ve `edge_dev_v4` (precision ve recall 2 puan kadar düşük). `gecturk_dev_2k` ve `gpt_dev`'de anlamlı fark yok; `edge_dev`'de iki koşu da biraz önde, anlamlı değil.
- **1e-4 kural hatalarını biraz eksik öğreniyor:** `gecturk_dev_2k` recall'u 92,9 (NevAI-v1 94,7). Tek epoch'ta küçük adım yetmiyor.
- **`edge_dev_v4` kategorileri:** kayıp tek bir kategoride değil. Tam doğru cümle 540'tan 476 → 464 (1e-4) ve 469 (4e-4). En çok klavye (44 → 41 / 40), çok ekli kesme (42 → 38 / 40) ve yardımcı fiil (56 → 55 / 53) düşüyor; 4e-4 bitiştirilen kalıp (55 → 58) ve zamir + de/da'da (56 → 58) önde.
- **validation loss bu farkı göstermiyor:** bitişte 0,0794 ve 0,0800, F0.5'te ise 0,6–0,7 puan fark var. Seçim F0.5 ile yapılmalı; loss kalite ölçüsü değil.
- **Sınırlılık, tek seed:** üç koşu aynı seed'le eğitildiği için farklar learning rate'ten geliyor; ama başka bir seed'le farkın ne kadar oynadığını bilmiyoruz. Aşama 2'deki seed tekrarı bunu ölçecek. Seed farkı 0,7 puan civarındaysa doğru okuma "learning rate 1e-4 ile 4e-4 arasında sonuç değişmiyor" olur. İki okumada da NevAI-v1'in ayarı kalır.

## 6. Ölçüm notu: validation loss ve seed

transformers 5.24, `train_sampling_strategy="group_by_length"` ile doğrulama örneklerini de uzunluğa göre ve seed'e bağlı gruplara ayırıyor; validation loss ise grupların ortalamasının ortalaması. Bu yüzden aynı model, aynı örneklerde, farklı seed'le biraz farklı validation loss verir. Duman testinde eğitimden önceki kayıp seed 42 ile 0,7748, seed 43 ile 0,8054 çıktı; model elle ölçülünce iki seed'de de 0,7748. Etkisi:

- Aynı seed'li koşuların eğrileri birbirleriyle birebir karşılaştırılabilir (aşama 1'in iki koşusu ve aşama 2'nin 2 epoch'lu koşusu, hepsi seed 42).
- Seed 43'ün eğrisi öbürlerinden küçük bir ölçüm farkıyla kayık olabilir; şekli yorumlanır, düzeyi değil.
- Seçim F0.5 ile yapıldığı için K34'ün kuralını etkilemez.

## 7. Aşama 2 (önceden kayıtlı; kullanıcı onayı bekliyor)

- **Kart 1:** learning rate 2e-4, 2 epoch, seed 42 (`configs/k34_lr2e-4_ep2.yaml`); 9.234 adım, yaklaşık 8,3 saat eğitim.
- **Kart 2:** learning rate 2e-4, 1 epoch, seed 43 (`configs/k34_lr2e-4_seed43.yaml`); yaklaşık 4,6 saat.
- Oturum yaklaşık 9 saat. Duman testleri geçti; test `tests/test_k34_configs.py` iki yapılandırmanın NevAI-v1'den yalnızca epoch ya da seed'de ayrıldığını sınıyor.
- **Beklenti (ölçüm değil):** validation loss ilk epoch'un üçte birinden sonra düzleştiği için ikinci epoch'tan büyük kazanç beklenmiyor; hatasız cümlelerde değişiklik artabilir. Seed tekrarı, bu rapordaki farkların gürültüden büyük olup olmadığını gösterecek.

## Dosyalar

- Kaggle çıktısı: `outputs/kaggle/k34_asama1/` (adaptörler `repo/outputs/adapters/`, özet ve tahminler `acilan/`).
- Skorlar: `outputs/eval/k34_lr1e-4__Mecellem-Qwen3-1.7B-TR__correct/`, `outputs/eval/k34_lr4e-4__Mecellem-Qwen3-1.7B-TR__correct/`; karşılaştırma `outputs/eval/k34_asama1_karsilastirma.json`.
