# Rapor 07: Ana eğitim (D1 ve D2)

Tarih: 2026-12-04. Kapı B'de dondurulan ayarlarla iki tam eğitim yapıldı (K20 notu). Bu rapordaki bütün sayılar **doğrulama setlerinden** gelir. Test setlerine (film yorumları, OSCAR test, tweetler) dokunulmadı.

## 1. Koşu

Kaggle çekirdeğinin 10. sürümü olarak tek oturumda, T4 üzerinde koştu: önce D2, sonra D1. Ayarlar Kapı B'deki gibi: Mecellem-Qwen3-1.7B-TR, QLoRA (r 16, alpha 32), learning rate 2e-4, 1 epoch, `max_len` 512.

| | D2 | D1 |
| --- | --- | --- |
| Örnek (atılan, 512 tokenı aşan) | 63.901 (5) | 35.143 (5) |
| Adım | 3.994 | 2.197 |
| Eğitim süresi | 204 dk | 112 dk |
| Tahmin süresi (6 set) | 20 dk | 20 dk |
| loss ilk → son | 0,761 → 0,041 | 0,590 → 0,012 |
| En yüksek GPU belleği | 8,7 GB | 8,7 GB |

- **Batch:** 16×1, 8×2 ve 4×4 denemeleri bellek yetmediği için düştü, eğitim 2×8 ile yapıldı. Pilotlarda 4×4 yetiyordu; `max_len` 512'ye çıkınca en uzun örnekler (484 token) sığmadı. Etkin batch yine 16, yani optimizasyon pilotlarla aynı. Yalnızca adım süresi 2,1 sn'den 3,0 sn'ye çıktı.
- **loss:** Son loss değerleri karşılaştırılamaz. D2'nin organik verisi daha gürültülü olduğu için D2'nin loss'u doğal olarak yüksek kalır.
- **Saklama:** Adaptörler yerelde `outputs/kaggle/ana_egitim/repo/outputs/adapters/` altında (her biri 478 MB). Kaggle çekirdek çıktısı bir sonraki koşuda silinir.

## 2. Skorlar

ERRANT-TR `cs`, F0.5. Parantez içinde %95 güven aralığı. pilot7, D2 oranlarında 6.000 örnekle yapılan kısa denemedir (rapor 06, bölüm 5).

| Set | pilot7 | D1 | D2 |
| --- | --- | --- | --- |
| `gecturk_dev_2k` | 84,2 (82,3–86,0) | **91,6** (90,1–92,9) | 91,3 (89,8–92,6) |
| `gecturk_dev_2k_tdk` | 84,3 | **93,0** | 92,8 |
| `gpt_dev` | 86,9 (85,3–88,5) | 83,8 (81,8–85,6) | **88,5** (87,0–90,1) |
| `oscar_dev` | 64,2 (61,6–66,8) | 65,9 (63,4–68,3) | **66,2** (63,5–68,8) |
| `edge_dev` | 82,3 (78,6–85,8) | 86,6 (83,5–89,5) | **89,0** (86,2–91,7) |

Kesinlik ve duyarlılık (P / R):

| Set | D1 | D2 |
| --- | --- | --- |
| `gecturk_dev_2k` | 91,0 / 94,5 | 90,8 / 93,1 |
| `gpt_dev` | 85,6 / 77,0 | 89,5 / 84,5 |
| `oscar_dev` | 63,4 / 78,0 | 62,9 / 83,7 |
| `edge_dev` | 85,6 / 91,1 | 88,8 / 90,2 |

Hatasız cümlede değişiklik oranı (düşük iyi):

| Set | pilot7 | D1 | D2 |
| --- | --- | --- | --- |
| `gecturk_dev_2k` (1.000 hatasız) | %4,6 | %4,4 | **%4,1** |
| `gpt_dev_clean` (250) | %8,4 | %10,4 | **%5,2** |
| `oscar_dev_clean` (250) | %63,2 | %62,4 | **%59,2** |
| `edge_dev` dokunulmaz (180) | %7,2 | %7,2 | **%5,0** |

`oscar_dev_clean`'deki yüksek oran büyük ölçüde referans kirliliğinden gelir. OSCAR "hatasız" hedeflerinin kendisi hatalı (rapor 04, K28). Bu yüzden bu set yalnızca kıyas için okunur.

## 3. D2 ile D1 farkı (eşleştirilmiş bootstrap)

Aynı cümleler iki model için birlikte yeniden örneklendi (2.000 tekrar, `trgec.bootstrap.paired_bootstrap`). Fark D2 − D1, F0.5 puanı.

| Set | Fark | %95 aralık | Yorum |
| --- | --- | --- | --- |
| `gecturk_dev_2k` | −0,4 | −1,4 / +0,7 | anlamlı değil |
| `gpt_dev` | **+4,7** | +3,3 / +6,2 | D2 daha iyi |
| `oscar_dev` | +0,3 | −1,1 / +1,8 | anlamlı değil |
| `edge_dev` | **+2,4** | +0,2 / +4,7 | D2 daha iyi |

Her iki model de bütün setlerde pilot7'nin üstünde. Tek istisna D1'in `gpt_dev` skoru (−3,1). Bunun nedeni pilot7'nin D2 karışımıyla, yani organik veriyle eğitilmiş olması.

Bu sonuçlar AS2'nin ilk cevabı sayılabilir, ama kesin cevap test setlerinden gelecek. Organik veri, sentetik alandaki skoru düşürmeden organik alanda belirgin kazanç sağlıyor:
- `gpt_dev`'de +4,7;
- hatasız organik cümlede bozma oranı %10,4'ten %5,2'ye iniyor.

OSCAR'da fark yok. D2 orada daha çok düzeltiyor (R +5,7), ama kesinlik aynı kalıyor.

## 4. GECTurk kuralları

Kural başına tam doğru cümle oranı (%). Toplam tam doğru: pilot7 1.656, D1 1.820, D2 1.800 (2.000 cümleden).

| Kural | n | pilot7 | D1 | D2 |
| --- | --- | --- | --- | --- |
| hatasız | 1.000 | 95,4 | 95,6 | 95,9 |
| `rule_6` (bulunma eki ayrı) | 417 | 70,3 | 86,3 | 82,5 |
| `rule_12` (ünlü daralması) | 158 | 70,3 | 83,5 | 86,1 |
| `rule_1` (bağlaç de/da) | 146 | 46,6 | **80,1** | 70,5 |
| `rule_5` | 121 | 72,7 | 85,1 | 85,1 |
| `rule_20` (yeterlilik fiili) | 94 | 74,5 | 87,2 | 91,5 |
| `rule_22` (birçok, hiçbir) | 51 | 74,5 | **94,1** | 80,4 |
| `rule_3` | 17 | 17,6 | 76,5 | 64,7 |
| `rule_24` | 22 | 31,8 | 59,1 | 59,1 |

- **Tam eğitimin kazancı:** pilot7'ye göre en büyük sıçrama de/da kurallarında oldu (`rule_1` %47 → %70–80). Kısa pilotlar bu kuralları öğrenmeye yetmiyordu.
- **D2'nin de/da zayıflığı:** Cümle bazında sayıldığında D1 de/da kurallarında D2'den iyi. Toplam F0.5'te fark anlamlı değil.

  | Kural | Yalnız D1 doğru | Yalnız D2 doğru | İşaret testi |
  | --- | --- | --- | --- |
  | `rule_1` | 18 | 4 | p ≈ 0,004 |
  | `rule_6` | 29 | 13 | p ≈ 0,02 |
  | `rule_22` | 7 | 0 | p ≈ 0,016 |

  D2'nin hatası tek bir kalıpta toplanıyor. Bitişik yazılmış bağlacı ayırmak yerine kelimeyi bulunma ekine çeviriyor:
  - `kavanozuda → kavanozda` (altın: `kavanozu da`)
  - `2010'uda → 2010'da` (altın: `2010'u da`)
  - `sitemizede → sitemizde` (altın: `sitemize de`)
  - `afişleride → afişlerde` (altın: `afişleri de`)

  Bu kalıp GECTurk'ün sentetik bir hata türü. İki model de aynı 24.000 GECTurk cümlesini gördü. Ama D2'de bu cümlelerin karışımdaki payı %38, D1'de %68. D2'nin eklenen organik verisinde de bu hata türü yok. Ayrıca işaret testleri kurallar arasında tek tek yapıldı, çoklu karşılaştırma düzeltmesi uygulanmadı. Sonuç bir eğilim olarak okunmalı.
- **D2'nin önde olduğu kurallar:** `rule_12`, `rule_20`, `rule_23` ve `rule_15`.

## 5. Uç durum kategorileri (`edge_dev`, 690 cümle)

Her kategoride 30 hatalı cümle var. Çoğunda ayrıca 15 dokunulmaz cümle bulunuyor.

| Kategori | F0.5 pilot7 | F0.5 D1 | F0.5 D2 | Tam doğru D2 |
| --- | --- | --- | --- | --- |
| cümle sınırı | 26,6 | 70,6 | **76,1** | 17/30 |
| gereksiz kesme | 64,0 | 87,7 | **92,5** | 25/30 |
| eksik kesme | 72,5 | **88,5** | 79,4 | 20/30 |
| klavye | 74,7 | 65,2 | 73,9 | 20/30 |
| boşluk | 78,3 | 86,4 | 85,4 | 25/30 |
| büyük harf | 80,8 | 89,0 | 87,0 | 23/30 |
| bitişik/ayrı | 84,4 | 88,2 | 87,7 | 24/30 |
| alıntı uyumu | 89,0 | 90,0 | 90,0 | 25/30 |
| özel ad eki | 91,8 | 93,3 | 93,3 | 26/30 |
| kısaltma eki | 89,0 | 88,2 | 92,6 | 26/30 |
| Türkçe karakter | 94,3 | 95,2 | 96,9 | 27/30 |
| sayı eki | 90,9 | 96,7 | 97,4 | 28/30 |
| yaygın yanlış | 92,5 | 94,9 | 97,4 | 29/30 |
| konuşma dili | 91,2 | 95,2 | 97,5 | 29/30 |
| ki eki | 97,8 | 97,4 | 100 | 30/30 |
| soru eki | 100 | 92,6 | 94,2 | 29/30 |
| noktalama | 100 | 100 | 100 | 29/30 |

- **Cümle sınırı:** Pilotta 26,6 olan skor tam eğitimde 76,1'e çıktı. Kalan 13 hatanın çoğunda model hiçbir şeyi değiştirmiyor (`oldu biz → oldu. Biz` kaçıyor). Yani hatalar temkinli tarafta.
- **Eksik kesme:** D2'nin kaçırdığı 10 cümlenin çoğu iki hatanın birleştiği türden: kesme eksik, büyük harf de yok (`savasin → Savaş'ın`, `kuran → Kur'an`). Bunların bir kısmı bağlamdan bağımsız okunduğunda belirsiz. `savaşın`, `kuran` ve `mescide` cins isim olarak da doğru olabilir. Okuma tablosunda (`outputs/okuma_edge_dev.csv`) bu altınlara ayrıca bakılmalı. Belirgin bir kaçırma da var: `Fenerbahçeyi` değiştirilmedi.
- **Klavye:** En zayıf kategori. Model bazen başka bir geçerli kelime seçiyor (`olsz → olmalı`, altın `olsa`), bazen hiç dokunmuyor (`faalan.`, `evvvel`).
- **Dokunulmaz cümlede bozma (D2, 9/180):**
  - 4 cümlede model haklı, çünkü organik taşıyıcıda gerçek hata var: `üstüste`, `haketmediği`, `oldum arkadaşlar → oldum. Arkadaşlar`, `olacağız sizce → olacağız. Sizce`.
  - 5'i gerçek model hatası:
    - üçü de/da'yı gereksiz ayırma: `Çanakkale'de → Çanakkale de`, `gelişmelerde → gelişmeler de`, `seferde → sefer de`;
    - biri ki: `Bakanlığındaki → Bakanlığında ki`;
    - biri özel ad: `Abdünnasir → Abdünnasır`.

  Taşıyıcı kaynaklı olanlar düşülünce gerçek bozma oranı yaklaşık %2,8.

## 6. Çıktı uzunluğu

Bozuk ya da boş çıktı yok. 256 tokenlık üretim sınırına D1'de 3, D2'de 2 cümle takıldı. Bunların iki farklı nedeni var:

- **Kesilme (iki modelde de 1 cümle):** `edge_dev-00030` iki cümlelik bir taşıyıcı (604 karakter). Doğru çıktı 256 tokendan uzun olduğu için son kelimeler kesildi. Üretim sınırı `min(256, 2 × kaynak + 64)` (`configs/base.yaml`, `inference`). Eğitimde `max_len` 512'ye çıktı, ama bu sınır 256'da kaldı.
- **Tekrar döngüsü:** Gürültülü OSCAR cümlelerinde model kaynakta tekrar eden bir karakteri sonsuza kadar sürdürüyor (`istiyoruzzzz…`, `:):):)…`) ya da metni uzatarak sürdürüyor (388 karakterlik kaynaktan 730 karakterlik çıktı). D1'de 2, D2'de 1 cümle. Emniyet kemeri (`guard.max_change_ratio`) tam bu durum için var. Kaynaktan çok uzaklaşan çıktıyı geri alır.

## 7. Sonuç ve sıradaki adımlar

- **D2 ana model olarak kalıyor.** Organik ve uç durum setlerinde D1'den anlamlı biçimde iyi. Sentetik sette eşit, ama kural bazında de/da'da gerisinde.
- **Emniyet kemeri eşiği (görev 04):** Eşik doğrulama setlerinde seçilir. Tahmin dosyaları kemersiz çıktıyı (`hypothesis_no_guard`) sakladığı için eşik taraması yerelde, CPU ile, yeniden eğitim ya da GPU olmadan yapılabilir.
- **Üretim sınırı:** Kullanıcı kararıyla 256'dan 512'ye çıktı (K20, 2026-12-04 gece notu). Karar test setleri açılmadan verildi. Doğrulama tahminleri bir sonraki Kaggle koşusunda bu ayarla yeniden üretilecek.
- **Okuma tablosu:** Kullanıcı `okuma_edge_dev.csv`'yi okuyunca yanlış altınlar düzeltilir ve tahminler yeniden skorlanır. Eğitim gerekmez.
- **Sonrası:**
  - Test setlerinde tek seferlik değerlendirme: 4 sistem × 3 set, kemerli ve kemersiz.
  - Keşif fazı (K25): boyut merdiveni, nicemleme, iki geçişli çıkarım.
