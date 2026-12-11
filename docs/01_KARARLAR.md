# Kararlar ve nedenleri

Bu belge projede alınan kararları, her birinin nedenini ve neye mal olduğunu kaydeder. Bir karar değişirse eski madde silinmez; altına tarihli bir not düşülür.

Her madde üç bölümden oluşur: **Karar**, **Neden**, **Bedel** (bu kararla vazgeçtiğimiz şey).

## Kapsam kararları

### K1. Kapsam çekirdeğe indirildi

- **Karar:** İlk plandaki dört model ailesi, beş deney grubu ve açıklama damıtma yerine tek model, iki eğitim ve üç test seti.
- **Neden:** İlk plan yaklaşık 26 hafta ve 85 GPU saati tutuyordu. Aynı dönemde iki proje daha yürüyor. Her şeye biraz dokunup hiçbirini bitirememek en büyük riskti.
- **Bedel:** Bulgunun başka modellerde de geçerli olup olmadığını göstermiyoruz. Çıkarılan işler `02_IS_PLANI.md` içindeki yedek listede duruyor.

**2026-11-23 notu (kullanıcı onayıyla):** Danışman projeyi uygun gördü ve model sayısının artırılabileceğini söyledi; kullanıcı da hedefi "hafif modellerle, iyi genellenen bir düzeltici" olarak netleştirdi. Çekirdek korunur: seçilen model, D1 ve D2, üç test seti. Eklenenler:

- Pilotta iki yerine sekiz aday (K7 notu).
- Yalnızca doğrulama setlerinde çalışan, en fazla üç teknikle sınırlı bir keşif fazı (K25).
- Verimlilik ölçümleri ve görülmemiş alanlarda ek ölçümler (K26).

Yeni bedel: aktif çalışma tahmini 72 saatten 90–100 saate, GPU 10 saatten 20–25 saate çıkar (kaba tahmin). 8 haftaya sığması için demo cilası ya da kural kartı sayısı küçülebilir; bu, Kapı B'de ölçülen hıza göre kararlaştırılır.

### K2. Genişlik kesildi, değerlendirme derinliği korundu

- **Karar:** Model ve varyant sayısı azaltıldı; üç gerçek test seti, kural bazında analiz ve güven aralıkları kaldı.
- **Neden:** Projeyi "küçük bir modeli QLoRA ile eğittim, demo yaptım" seviyesine indirmek Text Mining projesinden farkını yok ederdi. Ayırt edici olan titiz değerlendirme.
- **Bedel:** Değerlendirme hattı projenin teknik olarak en zor kısmı olarak kalıyor.

### K3. Araştırma soruları ikiye indirildi

- **Karar:** Yalnızca AS1 (performans) ve AS2 (veri karışımı). Açıklama damıtma sorusu çıkarıldı, aşırı düzeltme bir metrik oldu.
- **Neden:** Bir soruyu temiz cevaplamak, dört soruyu yarım cevaplamaktan daha güçlü bir capstone çıkarır.
- **Bedel:** "Açıklama üretmek düzeltme başarısını etkiler mi?" sorusu cevapsız kalıyor.

**2026-11-23 notu (kullanıcı onayıyla):** Soru sayısı iki olarak kalır, kapsamları genişler:

- **AS1, performans ve verimlilik:** Ücretsiz bir T4'te 4-bit nicemleme ve LoRA ile ince ayarlanan düşük parametreli açık modeller (yaklaşık 0,2–2,4B) üç gerçek test setinde yayımlanmış sonuçlara ne kadar yaklaşıyor ya da onları geçiyor; model küçüldükçe ne kaybediliyor?
- **AS2, veri ve genellenebilirlik:** Sentetik veriye organik yazım hataları ve keşif fazındaki teknikleri eklemek, eğitimde görülmemiş alanlara geçişi nasıl etkiliyor; hangi kurallarda yine de yetmiyor?

"Hafif" sözü büyük LLM'lere göredir. Yayımlanmış iki temel model bizim ana adaylardan küçüktür (etiketleyici yaklaşık 110M, mT5 582M); "önceki modellerden hafif" iddiası yoktur. Üç test seti hedef değil, genellenebilirliğin ölçüsüdür.

### K4. Üç gerçek test seti kullanılacak

- **Karar:** GECTurk film yorumları (300 cümle), OSCAR GEC test (2.400 cümle), #Turki$hTweets (2.000 tweet).
- **Neden:** GECTurk'ün kendi sentetik testi doymuş durumda (etiketleyici F0.5 = 0,98), modelleri ayırt edemiyor. Tek gerçek set olan film yorumları 300 cümle ve istatistiksel gücü düşük.
- **Bedel:** Üç farklı biçim ve etiket şemasını tek hatta toplamak gerekiyor.

## Model ve eğitim kararları

### K5. Tek model, iki eğitim (D1 ve D2)

- **Karar:** D1 yalnızca GECTurk alt kümesiyle, D2 aynı GECTurk alt kümesi artı OSCAR GEC alt kümesiyle eğitilir.
- **Neden:** AS2'nin cevabı bu iki eğitimin farkından çıkar. GECTurk kısmı iki eğitimde birebir aynı olduğu için fark OSCAR verisine bağlanabilir.
- **Bedel:** D2 iki kat veri görür; "organik veri mi yardım etti, yoksa daha fazla veri mi?" sorusu tam ayrışmaz. Raporda sınırlılık olarak yazılır. Eşit boyutlu kontrol deneyi yedek listede.

**2026-11-23 notu (kullanıcı onayıyla):** D1 ve D2 ana kontrollü karşılaştırma olarak aynen kalır. Bunlara ek eğitimler yalnızca keşif fazı (K25) kapsamında yapılır.

### K6. Eğitim küçültüldü

- **Karar:** 1 ile 2 milyar parametre arası model, GECTurk'ten 12 bin ve OSCAR'dan 12 bin cümle, 1 epok.
- **Neden:** Uzun eğitimler riskli: oturum 12 saatte kesilir, bir hata saatlerce emeği siler. GECTurk makalesinde eğitim verisinin dörtte biriyle bile yüksek skor alınıyor, yani tüm veri şart değil.
- **Bedel:** Daha büyük model ya da daha çok veriyle alınabilecek birkaç puan. Sayılar pilotta ölçülen hıza göre güncellenir.

**2026-11-23 notu (kullanıcı onayıyla):** Boyut aralığı "1 ile 2 milyar" yerine "yaklaşık 0,2 ile 2,4 milyar" oldu (sekiz adayın en küçüğü 0,18B, en büyüğü 2,38B). Veri boyutu ve epok sayısı değişmedi. Tahmini süreler `raporlar/03_model_adaylari.md` içinde.

### K7. Model seçimi mini eğitimle yapılır, sıfır-atışla değil

- **Karar:** İki aday model 2 bin örnekle kısa birer eğitimden geçirilir ve doğrulama setinde kıyaslanır.
- **Neden:** Küçük modellerin eğitimsiz başarısı eğitim sonrasını iyi öngörmez. Sıfır-atışta kötü görünen model ince ayardan sonra daha iyi olabilir.
- **Bedel:** Yaklaşık 1 GPU saati ek maliyet.

**2026-11-23 notu (kullanıcı onayıyla):** Mini eğitimden iki yerine sekiz aday geçer (`raporlar/03_model_adaylari.md`, bölüm 9): `vngrs/Kumru-2B`, `newmindai/Mecellem-Qwen3-1.7B-TR`, `Qwen/Qwen3-1.7B`, `utter-project/EuroLLM-1.7B-Instruct`, `asafaya/kanarya-2b`, `Qwen/Qwen3-0.6B`, `ytu-ce-cosmos/turkish-gpt2-large-750m-instruct-v0.1`, `ufakai/ufakzeka-1`. Ana deney yine tek modelle yapılır; pilot ayrıca boyut merdiveninin küçük basamaklarını seçer (K25). Yeni bedel: yaklaşık 1 yerine 3–3,5 GPU saati (tahmin).

**2026-12-01 notu (kullanıcı kararı):** Ana model `newmindai/Mecellem-Qwen3-1.7B-TR` (`model.chosen`). Kapı B'nin kalan maddeleri (veri boyutu, `max_len`, teknik listesi) `raporlar/04_veri_kalitesi.md` içindeki veri önerisi karara bağlanınca kapanır.

### K8. Çıktı JSON değil, kısa satır biçimi

- **Karar:** Düzeltilmiş cümle, `###` satırı, ardından her satırda `yanlış => doğru | KURAL`.
- **Neden:** JSON aynı bilgiyi daha çok token ile taşır ve küçük modeller geçersiz JSON üretebilir. Kısa biçim hem eğitimi hızlandırır hem bozuk çıktı oranını düşürür.
- **Bedel:** Kendi ayrıştırıcımızı yazdık (`trgec.formats.parse_output`); bozuk çıktı oranı ayrıca raporlanmalı.

### K9. İki ayrı talimat

- **Karar:** GECTurk örnekleri "düzelt ve etiketle", OSCAR örnekleri "yalnızca düzelt" talimatıyla eğitilir. Çıkarımda "düzelt ve etiketle" kullanılır.
- **Neden:** OSCAR verisinde kural etiketi yok. Hepsine `OTHER_SPELL` yazsaydık, OSCAR'daki de/da gibi hatalar da bu etiketi alır ve model etiketlemeyi yanlış öğrenirdi.
- **Bedel:** Model iki görevi birlikte öğrenmek zorunda. GECTurk dışı hataların etiketi çıkarımda belirsiz kalabilir; bunlar demoda "genel yazım hatası" olarak gösterilir.

**2026-12-01 notu (kullanıcı onayıyla):** Talimat ile veri kaynağı arasındaki bağın koparılması kısa bir koşuyla denenir: GECTurk kayıtlarının yarısı "düzelt ve etiketle", yarısı "yalnızca düzelt" alır (`mix.gecturk_label_ratio: 0.5`, `configs/pilot3_talimat.yaml`; seçim kimliğe göre sabittir). Neden: model talimatı "hangi tür hatayı ara" işareti sanıyor gibi görünüyor (`raporlar/03_pilot.md`, 10.5) ve D1 "yalnızca düzelt" talimatını hiç görmediği için o talimatla yapılacak D1–D2 kıyası adil olmazdı. Deneme tutarsa D1 ve D2 bu oranla eğitilir, skorlar "yalnızca düzelt" ile alınır; kural listesi "düzelt ve etiketle" ile istenebilir kalır. Tutmazsa K9'un ilk hali geçerlidir. Bedel: kural etiketli GECTurk örneği yarıya iner; nadir kurallar listede zayıflar.

### K10. Katmanlı örnekleme

- **Karar:** GECTurk alt kümesi rastgele değil, kural başına en az 50 örnek garantisiyle seçilir (`trgec.sampling.stratified_sample`).
- **Neden:** 25 kuralın sıklığı çok dengesiz. Rastgele 12 bin cümlelik örneklemde nadir kurallardan birkaç örnek kalır ve model o kuralları öğrenemez.
- **Bedel:** Alt kümedeki kural dağılımı gerçek dağılımdan biraz sapar.

**2026-12-03 notu (rapor 05, onaylanan plan):** Üçüncü karışımda kural etiketi olmadığı için GECTurk alt kümesi `sampling.capped_sample` ile seçilir: hatalı cümleler en nadir kurallarına göre sıralanır, her kural en çok 2.500 cümleyle sınırlanır, nadir kuralların hepsi alınır. Hatasız oran %50 kalır.

**2026-12-04 notu (kullanıcı onayıyla, rapor 05, 12.4):** pilot5'te de/da kuralları GECTurk doğrulamada geriledi (`rule_1` tam doğru cümle %56 → %43). Nedeni üst sınır değil, sıralama: kota en nadir kuraldan başlayarak dolduğu için sık kurallar sona kaldı ve alt kümedeki payları yarıya indi (`rule_1` 2.014 → 1.053). `capped_sample`'a alt sınır eklendi: önce her kurala 500 cümleye kadar yer açılır (nadir önce), kalan kota rastgele dolar, hiçbir kural 3.500'ü geçmez (`sampling.v3.gecturk_min_per_rule`, `gecturk_max_per_rule`). Nadir kuralların hepsi yine alınır; de/da v2 düzeyine döner (`rule_1` yaklaşık 2.100). Bedel: v3'te 2.000'i aşan `rule_11`, `rule_22`, `rule_23` yaklaşık 750–1.050'ye iner. Taşıyıcı havuzu seçilmeyen GECTurk cümlelerinden oluştuğu için uç durum eğitim ve doğrulama setleri de yeniden üretildi.

### K11. Token sınırı ölçülerek konur

- **Karar:** `max_len` tahminle değil, seçilen modelin tokenizer'ıyla ölçülen uzunlukların %95'lik dilimine göre belirlenir (`trgec.lengths.suggest_max_len`).
- **Neden:** Daha önce önerilen 128 token; talimat, cümle, düzeltilmiş cümle ve düzeltme listesi için büyük olasılıkla yetmez. Kesilen hedefler modele yarım cevap vermeyi öğretir.
- **Bedel:** Sınır büyüdükçe eğitim yavaşlar.

**2026-11-23 notu (kullanıcı onayıyla):** Ölçüm yapıldı (`raporlar/03_model_adaylari.md`, bölüm 10) ve üç kural eklendi:

- OSCAR alt kümesi ve doğrulama dilimi, kaynak cümlesi en fazla 70 kelime olan satırlardan seçilir. Süzme kelime sayısıyla yapılır ki bütün adaylar aynı veriyi görsün.
- Pilotta bütün adaylar için token tavanı 512'dir. Tavanı aşan örnek kırpılmaz, o model için eğitimden çıkarılır.
- Nihai `max_len` yine Kapı B'de, seçilen modelin tokenizer'ı ve gerçek alt kümelerle bu kararın yöntemiyle (%95'lik dilim) ölçülür; 512'yi geçemez.

Yeni bedel: model eğitimde 70 kelimeden uzun OSCAR satırı görmez; çıkarımda uzun girdilerin cümlelere bölünmesi gerekir.

**2026-12-04 notu (kullanıcı kararı, Kapı B):** `max_len` 512.

- **Ölçüm (D2 v3, Mecellem tokenizer'ı, 63.901 örnek):** %95'lik dilim 194, %99'luk dilim 262, en uzun örnek 718 token (`outputs/lengths/d2_v3.json`).
- **K11 yönteminden sapma:** K11'in %95 yöntemi 224 öneriyordu. Bu sınırda örneklerin %2,4'ü eğitimden çıkardı; çıkanlar da rapor 06'da bilerek eklenen uzun ve çok cümleli örneklerdi. 512'de yalnızca 5 örnek çıkıyor.
- **Neden:** Bütün pilotlar 512 ile koştu; tepe bellek 13,3 GB'de kaldı. Pilot ile ana eğitim arasında bir şey değişmiyor.

### K12. Text Mining projesinden farklı model ailesi

- **Karar:** Ana model Gemma ailesinden seçilmez. Adaylar Kumru-2B ve Qwen ailesinden küçük bir model.
- **Neden:** Text Mining projesinde Gemma 4 E2B ile QLoRA kullanılıyor. Farklı aile, iki projenin ayrışmasını görünür kılar. Ayrıca fp16 kararsızlığı riski olan modellerden kaçınılır.
- **Bedel:** Text Mining'deki model deneyimi doğrudan taşınmaz; eğitim kodu taşınır.

## Açıklama ve güvenlik kararları

### K13. Açıklama kural kartından gelir

- **Karar:** Model yalnızca kural etiketini üretir. Kullanıcıya gösterilen açıklama, TDK yazım kurallarına dayanan 25 sabit kural kartından alınır.
- **Neden:** Model açıklama metni üretirse kural uydurabilir. Sabit kart hem güvenilir hem ucuz; damıtma ve insan değerlendirmesi gerektirmez.
- **Bedel:** Açıklamalar cümleye özel değil, kurala özeldir.

### K14. Emniyet kemeri

- **Karar:** Model çıktısı kaynak cümleyi belirli bir orandan fazla değiştirdiyse orijinal cümle korunur (`trgec.guard.apply_guard`).
- **Neden:** LLM'ler düzeltmek yerine yeniden yazmaya eğilimlidir. GEC'te yanlış düzeltme, kaçırılan hatadan daha zararlıdır; F0.5 de bu yüzden precision ağırlıklıdır.
- **Bedel:** Çok hatalı cümlelerde doğru düzeltmeler de geri alınabilir. Kemer açık ve kapalıyken skorlar ayrı raporlanır.

## Değerlendirme kararları

### K15. Her sette yayımlanmış skorun aracı kullanılır

- **Karar:** Film yorumlarında M2 scorer. OSCAR ve tweet setlerinde, Ersoy ve Yıldız'ın skorlarını ürettiği değerlendirme betiği.
- **Neden:** Farklı skorlayıcılar aynı çıktıya farklı skor verir. Yayımlanmış sayılarla kıyas ancak aynı araçla anlamlıdır.
- **Bedel:** İki ayrı değerlendirme yolu kurmak gerekebilir. Hangi aracın kullanıldığı görev 02'de doğrulanacak.

**2026-11-13 notu (kullanıcı onayıyla):** Araştırma, Ersoy ve Yıldız'ın üç test setinin hepsini ERRANT-TR ile skorladığını gösterdi (makale, bölüm 4.2; ayrıntı `raporlar/00_varsayim_dogrulama.md`). Film yorumlarındaki iki yayımlanmış sayı farklı araçlardan geliyor: etiketleyicinin 84,2'si GECTurk'ün M2 scorer'ıyla, mT5'in 28,1'i ERRANT-TR ile hesaplanmış. Karar şöyle güncellendi:

- OSCAR GEC test ve tweetler: ERRANT-TR (`github.com/harunuz/erranttr`, `commands/compare_m2.py`, F0.5).
- Film yorumları: iki araç birlikte çalıştırılır. M2 scorer sonucu 84,2 ile, ERRANT-TR sonucu 28,1 ile kıyaslanır. Raporda her sayının yanına aracı yazılır.
- Yeni bedel: ERRANT-TR iki yeni bağımlılık ister (`rapidfuzz`, `zemberek-python`); eklenmeden önce onay alınır. Yazarlar tam komutu yayımlamadığı için bayraklar Kapı A'da 79,0 yeniden üretilerek sabitlenir.

**2026-11-24 notu (kullanıcı seçimi bana bıraktı):** Kapı A geçildi (tweetlerde 78,5; OSCAR testinde 55,1). ERRANT-TR'nin iki karşılaştırma modu (`cs`: konum ve metin; `cse`: ayrıca hata türü) yayımlanmış skorları aynı ölçüde üretiyor; aralarındaki fark tweetlerde 1, OSCAR testinde 2 düzenleme. **Ana skor `cs`** (`eval.errant_tr_mode`): ERRANT'ın varsayılanı ve yazındaki standart ölçü; ana skoru etiket eşlemesinin ayrıntısına bağlamıyor. `cse` her koşuda hesaplanıp yanında raporlanır. Ayrıntı `raporlar/02_skorlayici.md`.

### K16. Test setlerine yalnızca en sonda bakılır

- **Karar:** Model seçimi, emniyet kemeri eşiği ve diğer ayarlar doğrulama setlerinde yapılır: GECTurk dev ve OSCAR eğitim verisinden ayrılan 500 cümlelik dilim.
- **Neden:** Test setinde ayar yapmak skoru şişirir ve sonucu geçersiz kılar. Gerçek alandan hazır bir doğrulama seti olmadığı için OSCAR'dan dilim ayrılır.
- **Bedel:** Film yorumu ve tweet alanı için doğrulama verisi yok; eşik bu alanlara tam uymayabilir.

### K17. Etiketleyici zaman sınırlı olarak yeniden çalıştırılır

- **Karar:** GECTurk etiketleyicisini çalıştırmak için en fazla yarım gün harcanır. Çalışmazsa yayımlanmış 84,2 skoru referans alınır.
- **Neden:** Eşleştirilmiş bootstrap için etiketleyicinin cümle bazlı çıktıları gerekir; yalnızca yayımlanmış skorla anlamlılık testi yapılamaz. Öte yandan 2023 deposunun bağımlılıkları sorun çıkarabilir ve bu iş projeyi kilitlememeli.
- **Bedel:** Çalışmazsa yalnızca kendi skorumuzun güven aralığı verilir ve bu, raporda sınırlılık olarak yazılır.

### K18. Güven aralıkları zorunlu

- **Karar:** Her F0.5 skoru bootstrap güven aralığıyla raporlanır; iki sistem arasındaki fark yalnızca aralık sıfırı içermiyorsa anlamlı sayılır.
- **Neden:** 300 cümlelik sette birkaç puanlık fark tesadüf olabilir.
- **Bedel:** Skorlayıcıdan cümle bazlı sayıları çıkarmak gerekiyor.

## Süreç kararları

### K19. Kapı A: skorlar tutmadan eğitim yok

- **Karar:** Yayımlanmış en az bir temel skor (mT5'in tweetlerdeki 79,0'ı) ±2 puan içinde yeniden üretilmeden model eğitilmez.
- **Neden:** Değerlendirme hattındaki bir hata (tokenizasyon, biçim) sonraki bütün sonuçları geçersiz kılar. Bunu eğitimden önce yakalamak en ucuz yoldur.
- **Bedel:** İkinci hafta yalnızca altyapıya gider.

### K20. Kapı B: model ve veri boyutu donar

- **Karar:** Üçüncü haftanın sonunda seçilen model, veri boyutu ve `max_len` sonraki deneylerde değişmez.
- **Neden:** Deneyler arasında birden çok şey değişirse farkın nedeni söylenemez.
- **Bedel:** Sonradan daha iyi bir ayar bulunsa bile kullanılmaz; yedek listeye yazılır.

**2026-11-23 notu (kullanıcı onayıyla):** Kapı B'nin kapsamı keşif fazına (K25) göre yeniden tanımlandı. Kapı B'de donanlar:

- ana model, D1 ve D2 alt kümeleri, `max_len`;
- değerlendirme protokolü (skorlayıcılar, dönüşümler, emniyet kemeri ayar yöntemi);
- keşif fazında denenecek tekniklerin listesi (en fazla üç).

Keşif fazı yalnızca doğrulama setlerinde yürür. Nihai yapılandırma test setleri açılmadan önce donar ve günlüğe yazılır. Her yapılandırma test setlerinde bir kez ölçülür; test sonucuna bakıp ayar değiştirilmez.

**2026-12-04 notu (kullanıcı kararı):** Kapı B'nin parametreleri seçildi:

- **Ana model:** Mecellem-Qwen3-1.7B-TR.
- **Karışımlar:** D1 35.143 örnek (GECTurk 24.000, uç durum haber 11.143); D2 63.901 örnek (D1'e ek olarak uç durum organik 4.758, GPT GEC 18.000, organik hatasız 6.000).
- **Eğitim:** `max_len` 512 (K11 notu), 1 epoch, learning rate 2e-4.
- **Keşif listesi:** K25 notunda.

Veri, pilot7 bir gerilemeyi göstermezse donar; Kapı B o zaman kapanır.

**Kapı B kapandı (2026-12-04, pilot7 sonrası):** pilot7 hiçbir doğrulama setinde gerileme göstermedi. `gecturk_dev_2k` 84,2 (pilot6: 84,3), `gpt_dev` 86,9 (85,2), `oscar_dev` 64,2 (62,2); ayrıntı rapor 06, bölüm 5. Yukarıdaki model, veri, `max_len`, epoch ve keşif listesi bundan sonra değişmez.

**2026-12-04 gece notu (kullanıcı kararı, test setleri açılmadan önce):** Çıkarımdaki üretim sınırı (`inference.max_new_tokens`) 256'dan 512'ye çıktı. Asıl sınır yine cümle başına `2 × kaynak token + 64`; 512 yalnızca tavan.
- **Neden:** D1 ve D2'nin doğrulama tahminlerinde iki cümlelik uzun bir girdinin (`edge_dev-00030`) çıktısı 256 tokenda kesildi (rapor 07, bölüm 6). Eğitimde `max_len` 512 olduğu için tavan da 512 olmalı.
- **Kapsam dışı:** Kapı A'da yeniden üretilen mT5 temel modelinin ayarı (`baselines.oscar_mt5.max_new_tokens`) değişmedi.
- **Bedel:** Doğrulama tahminleri bir sonraki Kaggle koşusunda bu ayarla yeniden üretilir. Etkilenen yalnızca sınıra takılan cümlelerdir: D1'de 3, D2'de 2.

**2026-12-12 notu (K35):** `training.load_in_4bit`, `training.lora_r`, `training.lora_alpha` ve çıkarımdaki `inference.repetition_penalty` Kapı B'de donan ayarlardandı. K35 onları yalnızca oradaki denemeler için açar; veri, `max_len`, epoch ve learning rate donmuş kalır. Bir deneme K35'teki kuralı geçmezse ayar NevAI-v1'deki değerinde kalır.

**2026-12-12 gece notu (K36):** Kullanıcı Kumru-2B'nin de aynı veriyle eğitilip sonuçlarına bakılmasını istedi. Bu koşu ana modeli değiştirmez; ana model Mecellem (NevAI-v1) kalır. Kumru'nun ana model olması ayrı bir kullanıcı kararı ister (K36).

### K21. B planı: eğitimsiz değerlendirme çalışması

- **Karar:** Üçüncü haftanın sonunda şunlardan biri geçerliyse proje eğitimsiz bir değerlendirme çalışmasına çevrilir: (a) D2 eğitimi tek oturuma sığmıyor ve veri küçültülünce doğrulama skoru çöküyor, (b) fp16 kararsızlığı iki adayda da çözülemiyor, (c) mini eğitimli model doğrulama setinde eğitimsiz halinden iyi değil.
- **Neden:** İlk üç haftanın işi (veri, değerlendirme hattı, pilot) iki planda da aynıdır; geçiş kayıpsızdır. Eğitim riski projeyi batırmamalı.
- **Bedel:** B planında "kendi modelini eğittim" katkısı kaybolur ve soru Text Mining projesine yaklaşır. Bu yüzden B planı ilk tercih değildir.

### K22. Hibrit ortam: yerelde Claude Code, GPU için Kaggle

- **Karar:** Kod yerelde yazılır ve test edilir; Kaggle not defteri yalnızca depoyu klonlayıp betik çalıştırır.
- **Neden:** Claude Code Kaggle'ın tarayıcı editöründe çalışmaz. Not defterlerindeki gizli durum (hücre sırası, eski değişkenler) hataya açıktır. İşin büyük kısmı zaten GPU istemez.
- **Bedel:** GPU'daki hatalar doğrudan görünmez; günlükleri geri taşımak gerekir. Ayrıntı `04_ORTAM_VE_IS_AKISI.md` içinde.

### K23. QLoRA katkı değil, araçtır

- **Karar:** Raporda ve sunumda QLoRA, karşılaştırılan üç sistemden birini eğitmenin aracı olarak anlatılır.
- **Neden:** Text Mining projesiyle örtüşme yalnızca araç düzeyinde. Görev, veri, değerlendirme ve araştırma sorusu farklı.
- **Bedel:** Yok.

## Veri biçimi kararları

### K24. Ortak biçimde doğal metin saklanır

Tarih: 2026-11-21 (kullanıcı onayıyla). Ayrıntı: `raporlar/01_tokenizasyon.md`.

- **Karar:** `data/processed/*.jsonl` dosyalarında `source` ve `target` doğal metindir; hiçbir sete tokenizasyon uygulanmaz. Her skorlayıcı kendi tokenizasyonunu yapar. Ölçüte özgü dönüşümler (tweetlerde altın cümlenin ilk harfini büyütme, model çıktısından noktalama silme) JSONL'de değil, değerlendirme katmanında uygulanır. Tweetlerdeki `|` işareti boşluğa çevrilir. Özgün etiketler `extra` alanında saklanır.
- **Neden:** Model gerçek kullanımda ve demoda doğal metin görecek. GECTurk'ün doğal metni zaten M2 scorer'ın beklediği biçimde (boşlukla bölünür); ERRANT-TR de girdiyi Zemberek ile kendisi tokenize ediyor. Dönüşümler tek yerde durunca hangi sayının hangi dönüşümle üretildiği açık kalır.
- **Bedel:** Model noktalama çevresindeki boşlukları değiştirirse M2 scorer bunu hata sayar; eğitim hedefleri kaynağın boşluk düzenini korumalı. GECTurk M2 dosyalarının `S` satırının parquet tokenlarıyla birebir aynı olduğu, M2 dosyaları gelince doğrulanacak.

## Kapsam genişletme kararları

### K25. Sınırlı keşif fazı

Tarih: 2026-11-23 (kullanıcı onayıyla).

- **Karar:** D1 ve D2'den sonra, genellenebilirliği artırmak için en fazla üç teknik denenir. Bütün denemeler doğrulama setlerinde (GECTurk dev, `oscar_dev`) değerlendirilir. Öncelik sırası:
  1. Sentetik gürültü ekleme: Türkçe karaktersiz yazım, klavye hatası, bitişik ve ayrı yazım.
  2. Boyut merdiveni: pilotta seçilen iki küçük model (yaklaşık 0,2B ve 0,75B) D2 ile eğitilir.
  3. Nicemleme kıyası (çıkarımda fp16, 8-bit, 4-bit) ya da GPT GEC verisiyle üçüncü karışım.

  Hangi üçünün deneneceği Kapı B'de kesinleşir. Doğrulama setinde en iyi çıkan yapılandırma bir kez eğitilir ve test setlerinde bir kez ölçülür. Boyut merdiveni ve nicemleme kıyası seçim değil raporlama amaçlıdır; onların test sonuçlarına göre ayar yapılmaz.
- **Neden:** İlk plandaki teknikler dürüst ölçmek ve güvenli eğitmek içindi; modeli daha genellenebilir yapan tek kaldıraç D2'deki organik veriydi. Hedef "hafif ve iyi genellenen düzeltici" olunca bu boşluk doldurulmalı. Sınır (üç teknik, yalnızca doğrulama seti) kapsamın yeniden dağılmasını ve test setine göre ayar yapmayı önler.
- **Bedel:** Tahminen 7–12 GPU saati ve 10–15 saat ek çalışma. Film yorumu ve tweet alanı için doğrulama verisi olmadığından (K16) keşif yalnızca iki doğrulama setiyle yönlendirilir.

**2026-12-02 notu (kullanıcı kararı):** Birinci teknik (sentetik gürültü) K30 ile ana karışıma taşındı; GPT GEC maddesi K28 ile düşmüştü. Kalan liste Kapı B'de yeniden yazılır.

**2026-12-04 notu (kullanıcı kararı, Kapı B):** Keşif listesi üç tekniktir. Hepsi yalnızca doğrulama setlerinde ölçülür.

1. **Boyut merdiveni:** Pilottaki iki küçük model (yaklaşık 0,2B ve 0,75B) D2 ile eğitilir. Raporlama amaçlıdır; araştırma sorusu 1'e cevap verir.
2. **Nicemleme kıyası:** Çıkarımda fp16, 8-bit ve 4-bit karşılaştırılır. Raporlama amaçlıdır.
3. **İki geçişli çıkarım:** Modelin çıktısı bir kez daha modele verilir. Seçim amaçlıdır; doğrulamada daha iyiyse nihai yapılandırmaya girer.

**2026-12-06 notu (kullanıcı kararı):** Listeye dördüncü madde olarak hedefli veri turu (D2-v4) eklendi. Kapsamı ve seçim kuralı test setleri açılmadan K32'de donduruldu.

**2026-12-12 notu (K35):** Listeye altıncı ve yedinci madde eklendi: çıkarımda kopyalama eğilimi (`repetition_penalty` < 1) ve adaptör yöntemi (düz LoRA, rank 64). Kapsam ve seçim kuralı test setleri açılmadan K35'te donduruldu. Liste Kapı B'de üç maddeydi; her ek karşılaştırma doğrulama setlerine fazla uyum riskini büyütür. Koruma: önceden yazılmış kural ve test setlerinde tek ölçüm.

Madde 2'nin (nicemleme kıyası) ilk kolu aynı oturumda ölçülür: NevAI-v1'in adaptörü, taban 4-bit yerine fp16 yüklenerek (`configs/k25_cikarim_fp16.yaml`). 8-bit kolu sonraya kaldı. Raporlama amaçlıdır; seçimde kullanılmaz.

**2026-12-12 gece notu (K36):** Listeye sekizinci madde eklendi (kullanıcı kararı): ikinci taban model. Kumru-2B, Mecellem'in düz LoRA koşusuyla aynı veri ve ayarlarla eğitilir; yalnızca doğrulama setleri. Kapsam K36'da koşudan önce yazıldı.

### K26. Verimlilik ve genellenebilirlik ölçümleri

Tarih: 2026-11-23 (kullanıcı onayıyla).

- **Karar:** Sonuç tablosuna iki ek ölçüm grubu girer:
  - **Verimlilik:** bizim modeller ve iki temel model için parametre sayısı, eğitilen parametre sayısı, disk boyutu, tepe GPU belleği, eğitim süresi ve saniyede cümle.
  - **Görülmemiş alan:** eğitim kaynaklarının dışındaki bir alandan hatasız metinde yanlış düzeltme oranı ve BOUN de/da testi. Kendi etiketleyeceğimiz 200–300 cümlelik set isteğe bağlıdır ve yedek listede kalır.
- **Neden:** Kullanıcı projeyi danışmana "hafif modeller ve nicemlemeyle eski sonuçlara yaklaşmak" olarak anlattı; bu ancak verimlilik sayılarıyla savunulabilir. "Genellenebilir" iddiası da üç test setinin ötesinde en az bir ölçüm ister.
- **Bedel:** Yaklaşık 6–8 saat ek çalışma. Hatasız metnin kaynağı ve lisansı görev 02'de doğrulanarak seçilecek.

### K27. OSCAR alt kümesine hatasız örnek eklenir

Tarih: 2026-11-23 (kullanıcı kararı). Önerilen oran %50 idi; kullanıcı %25'i seçti.

- **Karar:** OSCAR alt kümesinin bir bölümü hatasız örnektir: başka OSCAR satırlarının düzeltilmiş hali hem kaynak hem hedef olarak kullanılır. Toplam 12.000 olarak kalır. Oran `sampling.oscar_clean_ratio` ile belirlenir; değeri 0,25 (9.000 hatalı + 3.000 hatasız). Hatalı ve hatasız örnekler farklı satırlardan gelir. Ayrıca doğrulama için 250 hatasız örnek ayrılır (`oscar_dev_clean`); 500 cümlelik `oscar_dev` değişmez.
- **Neden:** OSCAR eğitim verisinde kaynağı ve hedefi aynı olan satır %0,08. Hatasız örnek eklenmezse D2'nin hatasız oranı %25'e düşer (D1'de %50) ve model doğru yazılmış organik metne dokunmamayı hiç görmez; hedef ise yanlış düzeltme yapmayan, iyi genellenen bir modeldir. %25 ile organik hata sinyalinin dörtte üçü korunur: OSCAR satırlarında ortalama 3,1 düzeltme var, 9.000 satır 27.835 düzeltme taşır. D2'nin hatasız oranı %25 yerine %37,5 olur.
- **Bedel:** Organik hatalı satır 12.000'den 9.000'e iner; bu, OSCAR testi ve tweetlerde recall'u bir miktar düşürebilir. D1'in hatasız oranı %50, D2'ninki %37,5'tir; iki eğitim arasındaki farkın bir kısmı bu orandan gelebilir ve raporda sınırlılık olarak yazılır. OSCAR hedeflerinin nasıl üretildiği ve ne kadar temiz olduğu doğrulanmadı; hedefte kalmış bir hata "doğru" diye öğretilmiş olur (adım 7'deki elle kontrolde bakılacak). D2 artık "OSCAR'ın hatalı ve hatasız örnekleri eklendi" anlamına gelir. Oran test setlerine bakılarak ayarlanmaz; değiştirilecekse Kapı B'den önce ve doğrulama setleriyle.

### K28. İkinci veri karışımı

Tarih: 2026-12-01 (kullanıcı, önerilen karışımın hazırlanmasını onayladı). Ayrıntı: `raporlar/04_veri_kalitesi.md`.

- **Karar:** Yeni eğitim dosyaları hazırlanır: GECTurk 24.000, süzülmüş GPT GEC 24.000, süzülmüş OSCAR 6.000, organik hatasız 6.000 (GPT GEC hedeflerinden). Yeni doğrulama seti GPT GEC'in validation dosyasından gelir (`gpt_dev` 500, `gpt_dev_clean` 250); `oscar_dev` geçmişle kıyas için kalır. D1 yalnızca GECTurk, D2 hepsi (K5'in mantığı aynı). Eski dosyalar ve sonuçlar silinmez.
- **Neden:** OSCAR hedeflerinin %42–50'sinde hata izi var ve K27'nin "hatasız" örneklerinin çoğu hatalı. Kirli hedef modele yanlışı doğru diye öğretir; kirli doğrulama seti de yanlış karar verdirir.
- **Etkilenen kararlar:** K5 (D2'nin içeriği), K6 (24.000 yerine 60.000 örnek), K10 (GECTurk 24.000), K16 (organik doğrulama seti), K25 (GPT GEC keşif maddesi olmaktan çıkar), K27 (hatasız örneğin kaynağı).
- **Kapı B'de kesinleşecekler:** OSCAR'ın karışımda kalıp kalmayacağı, tur sayısı (öneri 2), `max_len` (öneri 512). Araştırma sorusu 2'deki "OSCAR GEC" ifadesi ve danışmana bildirim de o zaman güncellenir.
- **Bedel:** Organik cümleler kısa (en uzun 15 kelime). GPT GEC hedefleri bir dil modelinin çıktısıdır: bazıları cümleyi yeniden yazıyor ve süzgeç hepsini yakalamıyor. D2'nin hatasız oranı %37,5'ten %30'a iner. İlk pilotların OSCAR skorlarıyla doğrudan kıyas yalnızca `oscar_dev` üzerinden yapılabilir.

### K29. Kural etiketi modelden çıkarılır

Tarih: 2026-12-02 (kullanıcı kararı).

- **Karar:** Model yalnızca düzeltilmiş cümleyi üretir. D1 ve D2 "yalnızca düzelt" talimatıyla eğitilir (`mix.gecturk_label_ratio: 0`); skorlar ve demo aynı talimatla alınır. "Düzelt ve etiketle" kodu silinmez, pilot sonuçlarının yeniden üretilebilmesi için kalır.
- **Neden:**
  - pilot3'te etiketli eğitim düzeltmeye katkı yapmadı: GECTurk F0.5 iki talimatta da 89,7; `oscar_dev` 80,5 ve 80,9 (`raporlar/04_veri_kalitesi.md`, 8.2).
  - Modelin kural etiketi zayıf: eşleşen düzeltmelerde doğru kural %46,6. Kullanıcıya yanlış kural göstermek K13'ün "model uydurmasın" gerekçesine ters.
  - Organik verinin (GPT GEC, OSCAR) kural etiketi yok.
  - Etiket eğitimde örnek başına yaklaşık 54 token ekliyordu (GECTurk 24.000, Mecellem tokenizer'ı: ortalama 170 → 116 token). Ana karışımda bu kabaca %10 eğitim süresidir. Uzun cümleler için sınır değildi: 512 tokenı aşan örnek etiketle 10, etiketsiz 3.
- **Etkilenen kararlar:** K8 (çıktı biçimi artık yalnızca cümle), K9 (iki talimat), K13 (kural kartı), proje tanımı (`00_PROJE_OZETI.md`, `CLAUDE.md`).
- **Sürenler:** Kural bazında analiz sürer: GECTurk'ün altın düzenlemelerinin kuralı belli olduğu için modelin her kuraldaki recall'u etiket olmadan ölçülür.
- **Açık:** Demoda kural açıklaması gösterilecekse modelden sonra çalışan kurala dayalı ayrı bir adım önerildi (fark çıkarma, ERRANT-TR türü ya da desen kuralı, sabit açıklama kartı; doğruluğu GECTurk dev'in altın kurallarıyla ölçülür). Kullanıcı henüz seçmedi.
- **Bedel:** "İhlal edilen kuralı gösterme" özelliği modelden çıkar; danışmana bildirilmeli. Etiketsiz yapılandırma (oran 0) henüz koşturulmadı; ilk ölçüm `pilot5`'te.

### K30. Uç durum verisi ana karışıma girer

Tarih: 2026-12-02 (kullanıcı kararı).

- **Karar:** Türkçe yazım kurallarının uç durumları için kurala dayalı sentetik hata üretimi eğitimden önce hazırlanır ve ana karışıma girer. Üç parça:
  1. Temiz cümleye kurala göre hata eklenmiş örnekler (hedef kesin temiz).
  2. Dokunulmaması gereken doğru uç durum cümleleri (hatasız örnek; ör. `evdeki`, `Ankara'da da`, `isminde`).
  3. Eğitim üretiminden ayrı cümlelerden bir uç durum doğrulama seti; sonuç kural bazında raporlanır.

  K25'in ilk tekniği (sentetik gürültü) böylece keşif fazından çıkar. Keşif listesi Kapı B'de yeniden yazılır.
- **Neden:** Kullanıcının hedefi uç durumlarda bile kuralı doğru uygulayan bir model. Organik hedefler kirli ve bazen kurala aykırı (OSCAR'da bulunma ekini ayıran yanlış düzeltmeler: `isiminde → isimin de`; `raporlar/04_veri_kalitesi.md`, 7.1). GECTurk'ün kural dağılımı çok dengesiz (`rule_6` 21.875 cümle, `rule_19` 3). Hatayı kendimiz eklediğimizde doğru cevap kesindir.
- **D1 (2026-12-02, kullanıcı kararı asistana bıraktı):** Uç durum verisi D1'e de girer ve taşıyıcılar yalnızca GECTurk'ten alınır. İkisi de sentetik olduğu için D1 ile D2 arasındaki tek fark organik veri kalır; AS2'nin kıyası temiz olur.
- **Öneri, onay bekliyor:** Kategoriler, sayılar, karışım (D1 36.000, D2 60.000), düzeltme işaretinin dışarıda bırakılması ve damıtmanın şimdilik kullanılmaması: `raporlar/05_uc_durum_verisi.md`; adımlar `gorevler/03b_uc_durum_verisi.md`.
- **Bedel:** Yaklaşık 3–4 günlük ek iş; Kapı B ve H3 takvimi kayar. Sentetik hatalar gerçek hata dağılımını temsil etmeyebilir: oran sınırlı tutulur ve bütün doğrulama setlerinde yanlış düzeltme izlenir. Uç durum cümleleri test setlerine bakılarak seçilmez ve sızıntı taramasından geçer.

**2026-12-04 notu (kullanıcı isteği: "genellenebilirliği düşürecek her nüansı veri setine ekleyelim"; rapor 06):**

- **Yeni kategoriler:** organik hata dağılımı ve pilot6'nın doğrulama kaçırmalarına göre dört yeni kategori eklendi: özel ad eki uyumu, noktalama çevresinde boşluk ve soru işareti, cümle sınırı, boşluk hatası.
- **Genişletilen kategoriler:**
  - kesme eksik: aynı sözcükte küçük harf ve ASCII de var (`ankaraya`);
  - Türkçe karakter: bütün cümle ASCII ve i yerine ı;
  - büyük harf: unvan, yer, yapı ve kurum adlarının ikinci öğesi.
- **Girdi biçimi:** iki cümlelik taşıyıcılar (%15) ve gürültü belirteçleri (eğitim örneklerinin %8'i: @kullanıcı, #etiket, adres, emoji).
- **Organik taşıyıcılar:** kullanılmayan GPT GEC hedefleri de taşıyıcı oldu. Bu örnekler ayrı dosyada (`edge_train_v3_organik`) ve yalnızca D2'de. D1'in taşıyıcıları yukarıdaki notta olduğu gibi yalnızca GECTurk'ten; böylece D1 ile D2 arasındaki tek fark organik veri kalıyor.
- **Taşıyıcı süzgeci:** bilinen bir özel adı kesmesiz ek almış cümleler (`Erdoğana`) taşıyıcı olmaz.
- **Uç durum doğrulama seti:** iki alandan cümle içerir.

### K31. Eğitim hedefleri TDK'ye göre normalleştirilir

Tarih: 2026-12-03. Kullanıcı uç durumların güncel TDK kılavuzuna göre denetimini asistana bıraktı ("Sana bıraktım o kısmı"). Ayrıntı: `raporlar/05_uc_durum_verisi.md`, bölüm 10.

- **Karar:** Bütün eğitim hedefleri (GECTurk, GPT GEC, organik hatasız, uç durum taşıyıcıları) `trgec.edgecases.tdk_normalize` ile normalleştirilir. Yalnızca bağlama bakmadan kesin söylenebilen aykırılıklar düzeltilir:
  - kurum adına, dil adına ve özel ada gelen yapım ya da çokluk ekinde kesme (`Bakanlığı'nın`, `Türkçe'de`, `Ankara'lı`);
  - ayrı yazılması gerekenlerin bitişik yazılması (`herşey`, `yurtdışı`);
  - sayı ve ünlüsüz kısaltmaya gelen ekin okunuşa uymaması (`2023'de`, `TDK'nın`);
  - sıra sayısında nokta ile ekin birlikte kullanılması (`2.'nci`);
  - `dünki`, `tabi ki` ve sözlükle doğrulanmış sık yanlışlar.

  Resmî doğrulama altınları değişmez; normalleştirilmiş kopyaları (`*_tdk`) yalnızca ikincil ölçümdür.
- **Neden:** Hedefler TDK'ye uymazsa uç durum verisiyle çelişir. Örneğin kurum adındaki kesme GECTurk hedeflerinde TDK'ye uygun biçimden 20 kat sık (833'e 43); model aynı yapıyı bir yerde doğru, bir yerde yanlış diye görür.
- **Bilinçli dışarıda:**
  - Düzeltme işareti: kılavuzda zorunlu, ama organik altınlar hiç kullanmıyor (rapor 05, bölüm 3).
  - Bağlama bağlı de/da.
  - Ayrı da bitişik de yazılabilen `ile`, `idi`, `imiş`, `ise`, `iken`.
- **Bedel:** `gecturk_dev_2k` altınında bu kurallara aykırı yaklaşık 18 yer var; TDK'ye uyan model orada yanlış pozitif alır (precision'da yaklaşık 1 puan). Test setlerindeki etkisi bilinmiyor; sınırlılık olarak raporlanır.

### K32. Hedefli veri turu: D2-v4 (ön kayıt)

Tarih: 2026-12-06. Kullanıcı kararı ("Evet, v4'ü ekle"). Test setleri bu tarihte hiç açılmadı. Ayrıntı: `raporlar/08_v4_veri_turu.md`.

- **Karar:** D1 ve D2 değişmez. D2'nin bütün verisine hedefli eklemeler yapılarak üçüncü bir yapılandırma (D2-v4, `configs/d2_v4.yaml`) bir kez eğitilir. Kapsam aşağıdaki listeyle sınırlıdır ve bu notla dondurulur. Ayarlar Kapı B'deki gibi: Mecellem, `max_len` 512, 1 epoch, learning rate 2e-4.
  1. **Hedef temizliği:** D2'nin v3 dosyalarında hedefinde bilinen yazım yanlışı kalmış 117 örnek eğitimde atlanır (`v4_haric`). Bulunanlar: `farketti`, `kayıt oldu`, `üstüste`, `hoşgeldiniz` ve dil modeli artığı `Correct:`.
  2. **de/da ek seti:** GECTurk'ün v3'te ve uç durum taşıyıcısı olarak kullanılmayan cümlelerinden 2.000 `rule_1`, 2.000 `rule_6` ve 400 `rule_22` (`gecturk_dada_v4`).
  3. **Yeni uç durum kategorisi, yardımcı fiil:** etmek ve olmak birleşikleri, iki yönde: `fark etti → farketti`, `kaybetti → kayıp etti`, `hissetti → hisetti`. 800 hatalı ve 400 dokunulmaz cümle. GECTurk'te bu kuralların (`rule_17`, `rule_18`) bütün örnekleri v3'te kullanılmıştı.
  4. **Ek örnekler:** 1.000 klavye hatası. Ayrıca bağlaç de/da ile bulunma ekinin aynı cümlede doğru yazıldığı 600 dokunulmaz cümle.

  Yeni kategoriler için ayrı bir doğrulama seti üretilir (`edge_dev_v4`, 180 cümle). Eski doğrulama setleri değişmez.
- **Neden:** D1 ve D2'nin doğrulama sonuçlarından üç zayıflık çıktı (rapor 07):
  - D2 bağlaç de/da'da D1'in gerisinde (`rule_1` cümle bazında 18'e 4) ve doğru yazılmış bulunma ekini ayırıyor (`Çanakkale'de → Çanakkale de`);
  - klavye hatası en zayıf uç durum kategorisi (F0.5 73,9);
  - eğitim hedeflerinde, Zemberek'in kelime saydığı için süzgeçten geçen yanlışlar var (`farketmek`, `haketmek`).

  Test setleri açılmadan yapılan son veri değişikliği budur.
- **Bilinçli dışarıda:** Harf uzatmalı sözcükler (`istiyoruzzzz`). Doğrulama setleri çelişiyor: `oscar_dev` altınları uzatmayı 19 sözcüğün 17'sinde koruyor, GPT GEC eğitim hedefleri 88 sözcüğün 58'inde kısaltıyor. Bu girdilerdeki tekrar döngüsü emniyet kemerine bırakılır.
- **Seçim kuralı (önceden):** D2-v4 iki koşulla ana model olur:
  - `gecturk_dev_2k`, `gpt_dev` ve `oscar_dev` setlerinin hiçbirinde D2'den anlamlı biçimde kötü değil (eşleştirilmiş bootstrap, %95 aralığın tamamı sıfırın altında değil);
  - bu üç setin ortalama F0.5'i D2'ninkinden yüksek.

  Bu koşullar sağlanmazsa D2 ana model kalır. Her iki durumda da D1, D2 ve D2-v4 test setlerinde birer kez ölçülür ve üçü de raporlanır. Karşılaştırmada D2'nin tahminleri de aynı üretim sınırıyla (512) yeniden üretilir.
- **Etkilenen kararlar:**
  - K25: keşif listesine dördüncü bir madde eklenmiş olur. Diğer üç madde aynı kalır.
  - K20: Kapı B'de donan D1 ve D2 değişmez; D2-v4 ayrı bir yapılandırmadır.
- **Bedel:**
  - Yaklaşık 3,7 GPU saati.
  - D2-v4 D2'den birden çok şeyle ayrıldığı için hangi eklemenin ne kadar etki ettiği ayrıştırılamaz. Sonuç "hedefli veri turunun toplam etkisi" olarak raporlanır.

**2026-12-06 ek notu (kullanıcı kararı, D2-v4 koşmadan ve test setleri açılmadan önce):** Kapsama yedi uç durum kategorisi eklendi. Ayrıntı: `raporlar/08_v4_veri_turu.md`, bölüm 7.
- **Neden:**
  - Kullanıcı D2'yi elle denedi. Bağlama bağlı hatalar (`oda bizimle geldi` → `o da`) ve çok ekli kesme (`Moğolistandadır`) kaçtı.
  - Kullanıcının isteği: Türkçede sık yapılan hatalar araştırılsın, veride olmayanlar eklensin.
  - Ölçüm iki yoldan yapıldı:
    - gerçek web metnindeki hata dağılımı (OSCAR GEC eğitim havuzu; eğitimde yok, test setiyle çakışması taranmış);
    - aday kalıpların eğitimdeki düzeltme sayısı.
- **Eklenenler** (hatalı + dokunulmaz). Kotalar taşıyıcı sayısına göre; bağlama bağlı üç kategoride uygun taşıyıcı 311–353 ile sınırlı:
  1. `zamir_dada` (300 + 40): `ben de geliyorum → bende`, `o da geldi → oda`. Bağlama bağlı. Hata yalnızca bağlamın bağlaç okumasını kesinleştirdiği yerde üretilir: yüklemin kişi eki zamirle uyuyor ya da yüklem canlı bir özne istiyor (Zemberek).
  2. `kesme_cok_ek` (280 + 30): `Moğolistan'dadır → Moğolistandadır`, `Türkiye'deki → Türkiyedeki`. D2'nin 1.165 kesme örneğinden yalnızca biri bu türdendi.
  3. `sosyal_kisaltma` (500): `slm`, `tşk`, `nbr`, `tmm`. OSCAR havuzunda 140 cümlede var, eğitimde yalnızca 8 düzeltme örneği.
  4. `konusma_gelecek` (500): `yapıcam`, `olucak`, `gelicez`.
  5. `konusma_kalip` (400): `deil`, `diyip`, `heralde`, `noldu`.
  6. `bitisik_kalip` (500 + 100): `hoşgeldin`, `şuan`, `nekadar`, `hergün`.
  7. `tabii` (260 + 50): `tabii → tabi`. Bağlama bağlı, çünkü "tabi" de bir kelime.

  Bunlara ek olarak:
  - **Eş biçim dokunulmazları:** bağlamda kesin doğru olan `bende`, `oda`, `bizde` (28) ve `tabi` (bağlı, 14) değişmeden kalır. Model bitişik biçimi her yerde ayırmayı öğrenmesin diye. Sayı az, çünkü yalnızca açık bağlamlar seçiliyor (`bende de var`, `bu oda`, `tabi tutuldu`). Gevşek seçim, hedefte kalmış yanlışları da dokunulmaz diye eğitime sokuyordu.
  - **Doğrulama:** `edge_dev_v4` her yeni kategori için 60 hatalı ve en çok 30 dokunulmaz cümle alır (toplam 724).
  - **Organik taşıyıcı havuzu:** 15.000'den 45.000'e çıktı. Kullanılmayan GPT GEC hedeflerinin hepsi (32.719) taşıyıcı oldu.
  - **Temizlik:** bağlam gerektirmeyen yeni yanlışlar eklendi. Hariç tutulan örnek 117'den 239'a çıktı.
    - Eklenen yanlışlar: `şuan`, `nekadar`, `tabi ki`, cümle başında `Tabi`, kişi eki uyan yüklemle `bende/sende/bizde/sizde`.
    - En büyük grup `bende geliyorum` türü (96 hedef). Bunların 94'ü organik dosyalardan (GPT GEC ve organik taşıyıcılar), yani yalnızca D2'nin gördüğü veriden geliyor. D2'nin `Oda beni seviyor` cümlesine dokunmamasının bir nedeni bu olabilir.
- **Sonuç:** D2-v4 73.863 örnek (63.901 + 4.399 de/da + 5.802 uç durum − 239 temizlik). D1 ve D2 değişmedi.
- **Bilinçli dışarıda:**
  - Ünsüz benzeşmesi (`sokakdan`): eğitimde zaten 613 düzeltme var.
  - `Dünya`/`dünya` ve düzeltme işareti (`hâlâ`): bağlama ya da kaynağa göre değişiyor, altınlar tutarsız (K31).
  - `Kül Tigin`/`Kültigin`: iki yazım da kullanılıyor.
- **Seçim kuralı değişmedi.** K32'deki koşullar aynı. Yeni kategoriler yalnızca `edge_dev_v4`'te ölçülür ve seçimde kullanılmaz.
- **Bedel:**
  - D2-v4 70.983'ten 73.863 örneğe çıkar; eğitim yaklaşık 10 dakika uzar (toplam yaklaşık 3,9 saat).
  - Sosyal medya kısaltmaları yazım düzeltmesinden çok normalleştirmeye yakın. OSCAR altınları onları açıyor. Ama GECTurk kurallarıyla işaretlenmiş film yorumları altınında karşılığı yoksa orada yanlış pozitif sayılabilir. Bu, sınırlılık olarak raporlanır.

**2026-12-10 notu (kullanıcı kararı, test setleri açılmadan önce):** Ana model D2-v4 oldu ve adı NevAI-v1 kondu.

- **Karar:** Geliştirme D2-v4 üzerinden sürer. Yukarıdaki seçim kuralı D2'yi seçmişti (koşul 2 sağlanmadı, fark −0,13). Bu not o kuraldan bilinçli bir sapmadır; kural ve sonucu raporda olduğu gibi yazılır.
- **Neden (kullanıcının gerekçesi):** Genel doğrulukta fark yok, D2-v4 uç durumlarda daha iyi.
  - Üç seçim setinde iki model ayırt edilemiyor: 82,00 ve 81,87. Denetimin işaretlediği 43 altın çıkarılınca D2-v4 +0,03 önde (rapor 08, bölüm 6.5).
  - D2-v4, D2'nin de/da zayıflığını gideriyor: `rule_1` tam doğru %70,5 → %80,1 (p ≈ 0,003).
  - Yeni kategorilerde +8,1 (`edge_dev_v4`). Kullanıcının elle denediği cümleleri yalnızca D2-v4 düzeltiyor.
  - Tek adaptör: D2 ∩ D2-v4 uzlaşmasının iki kat çıkarım süresi ve yeni kategorilerdeki recall kaybı (93,5 → 71,1) kabul edilmedi (rapor 10, bölüm 4).
- **Ad:** NevAI-v1, Ali Şir Nevai'den esinle. Tanım: Mecellem-Qwen3-1.7B-TR tabanı ve `d2_v4` adaptörü.
  - Yapılandırma, dosya ve klasör adlarında `d2_v4` kalır; rapor 08–10 ve Kaggle çıktıları bu adla üretildi.
  - Rapor, demo ve Hugging Face'te NevAI-v1 kullanılır.
  - Hugging Face model aramasında "nevai" adlı model çıkmadı (2026-12-10).
- **Değişmeyen:** D1 ve D2 test setlerinde yine birer kez ölçülür; AS2'nin cevabı D1 ile D2'nin karşılaştırmasıdır.
- **Bedel:**
  - Önceden yazılmış kuraldan sapma jüride açıklanmalı. Karar test setleri açılmadan verildi; test sayılarını etkilemez.
  - "D2-v4 daha iyi genelliyor" denemez. Büyük fark, eğitim ekleriyle aynı üreticiden çıkan `edge_dev_v4`'te; genel setlerde fark yok.
  - D2-v4'ün hatasız cümlede değişiklik oranı `gpt_dev_clean`'de %6,4 (D2 %5,2). Fazladan değişen 5 cümlenin 3'ü doğru düzeltme.
- **Etkilenen kararlar:**
  - K33 taslağı: birincil sistem tek adaptörlü olur; taslak yeniden yazılacak.
  - K25: boyut merdiveninin hangi veriyle eğitileceği ayrıca kararlaştırılacak.

### K34. Hyperparameter ızgarası: learning rate ve epoch (ön kayıt)

Tarih: 2026-12-11. Kullanıcı kararı ("Tam veriyle"). Test setleri bu tarihte hiç açılmadı. Ayrıntı: `GUNLUK.md`, 2026-12-11 kayıtları.

- **Karar:** NevAI-v1'in (D2-v4) verisi ve öbür bütün ayarları sabit kalır; yalnızca learning rate ve epoch denenir. Bütün koşular tam veriyle (73.863 örnek) ve Kaggle'da, aynı donanım ve yazılımla yapılır.
  - **Aşama 1** (bir oturum, iki T4'te yan yana): learning rate 1e-4 ve 4e-4; 1 epoch; seed 42 (`configs/k34_lr1e-4.yaml`, `configs/k34_lr4e-4.yaml`). 2e-4 hücresi NevAI-v1'dir, yeniden eğitilmez.
  - **Aşama 2** (bir oturum): aşama 1'in en iyi learning rate'iyle 2 epoch (seed 42). Yan kartta en iyi 1 epoch ayarı seed 43 ile tekrarlanır. "En iyi": üç seçim setinin ortalama F0.5'i en yüksek olan.
  - **Aşama 3** (isteğe bağlı, ayrıca kullanıcı onayıyla): 2 epoch, kendi 1 epoch karşılığını üç set ortalamasında geçerse, 2 epoch bir kez daha denenir. Bu kez learning rate en iyi değerin yarısıdır, çünkü uzun eğitimde daha düşük değer beklenir.
  - Her koşu eğitim sırasında validation loss kaydeder: beş doğrulama setinden sabit tohumla 200'er örnek, eğitimden önce bir kez ve sonra 400 adımda bir. Seçimde kullanılmaz; overfitting'i görmek için raporlanır.
  - Karşılaştırma ham çıktılarla yapılır: süzgeç ve emniyet kemeri yok, üretim sınırı 512, ERRANT-TR `cs`.
- **Seçim kuralı (önceden):** Bir yapılandırma NevAI-v1'in yerini ancak üç koşulun hepsi sağlanırsa alır.
  1. Üç seçim setinin (`gecturk_dev_2k`, `gpt_dev`, `oscar_dev`) ortalama F0.5'i NevAI-v1'den (81,87) en az 1 puan yüksek. Fark, aynı ayarın iki seed'i arasındaki ortalama farkından da büyük.
  2. Ortalama farkın eşleştirilmiş bootstrap %95 aralığı sıfırın üstünde.
  3. Beş setin hiçbirinde (`gecturk_dev_2k`, `gpt_dev`, `oscar_dev`, `edge_dev`, `edge_dev_v4`) NevAI-v1'den anlamlı biçimde kötü değil: eşleştirilmiş bootstrap aralığının tamamı sıfırın altında değil.

  Birden çok yapılandırma geçerse ortalaması en yüksek olan seçilir. Hiçbiri geçmezse NevAI-v1 ve ayarları kalır; "mevcut ayarlar düzlükte" bulgusu raporlanır. Hatasız cümlede değişiklik oranları raporlanır, seçimde kullanılmaz.

  Kural sonuçlar görülmeden `scripts/compare_k34.py`'de koda döküldü (2.000 yineleme). Betik D2-v4'ü D2 ile karşılaştırınca rapor 08'deki beş farkı ve aralıklarını birebir üretiyor.

  **Aşama 1 sonucu (2026-12-11, rapor 11):** iki koşu da kuralı geçmedi. Üç set ortalaması NevAI-v1'de 81,9; 1e-4'te 81,2 (fark −0,6, aralık −1,1 / −0,1), 4e-4'te 81,2 (−0,7, −1,2 / −0,1). İkisi de `oscar_dev` ve `edge_dev_v4`'te anlamlı biçimde geride. Learning rate 2e-4 kalır; aşama 2'nin "en iyi learning rate"i 2e-4 (`configs/k34_lr2e-4_ep2.yaml`, `configs/k34_lr2e-4_seed43.yaml`).
- **Neden:**
  - Kullanıcı ayarların ölçümle kesinleşmesini istedi. Şimdiye kadar yalnızca learning rate 2e-4 ile 1e-4, 6.000 örnekte denendi (rapor 05, bölüm 12.2).
  - **Alt küme yerine tam veri:** 15 bin örnekte 1 epoch 938 adım, tam veride 4.617. Alt kümede ikinci epoch'un kazancı büyük olasılıkla eksik eğitimden gelir ve tam veriye taşınmaz. Kısa eğitim yüksek learning rate'i de kayırır. Son model zaten tam veriyle eğitileceği için toplam maliyet aşağı yukarı aynı.
  - **İki kart:** Kaggle oturumunda iki T4 var ve kota oturum süresiyle düşüyor. İki tam koşu bir oturumda yan yana çalışır (`scripts/run_parallel.py`).
  - **Rank ızgarada yok:** QLoRA makalesine göre adaptör bütün katmanlara eklendiğinde rank sonucu etkilemiyor (Dettmers vd. 2023, bölüm 4). Bizim ayar zaten bütün doğrusal katmanlar.
- **Etkilenen kararlar:**
  - K20 (Kapı B): learning rate ve epoch donmuştu; bu not onları yalnızca bu ızgara için açar. Veri, `max_len` ve öbür ayarlar donmuş kalır.
  - K25: keşif listesine beşinci madde.
  - K32 (2026-12-10 notu): NevAI-v1 tabandır. Seçim kuralını geçen yapılandırma NevAI-v2 adayı olur.
- **Bedel:**
  - Yaklaşık 15,5 saat Kaggle oturum süresi; aşama 3 ile yaklaşık 25.
  - Seed tekrarı yalnızca bir ayarda; gürültü tahmini kabadır.
  - Aşamalı tasarım learning rate ile epoch'un etkileşimini yalnızca en iyi learning rate çevresinde ölçer.
  - Veri temizliği kararı ızgaradan sonra verilir. Temizlik yapılırsa kazanan ayarla bir tam koşu daha gerekir.

**2026-12-12 notu (rank gerekçesi):** Yukarıdaki "rank ızgarada yok" maddesi tek kaynağa (Dettmers vd. 2023) dayanıyordu. Biderman vd. 2024 kod görevinde rank 16 ile 0,358, rank 64 ile 0,417, rank 256 ile 0,498 ölçtü; tam fine-tuning 0,497 (rapor 12, bölüm 3.3). Rank bizde hiç ölçülmedi; K35 ile ölçülecek. K34'ün ızgarası, aşama 2'si ve seçim kuralı değişmedi.

**2026-12-12 gece notu (kullanıcı kararı, ön kayıttan sapma):** Kullanıcı hyperparameter denemelerini durdurdu ("gereksiz hyperparametrelerle uğraşmayalım"). Aşama 2'nin 2 epoch'lu koşusu ve aşama 3 koşmayacak; epoch sayısı ölçülmemiş kalır (1 epoch'un dayanağı: validation loss eğrisi, rapor 11). Seed 43 koşusu kalır: hyperparameter denemesi değil, gürültü ölçüsüdür ve K35'teki karşılaştırma ona dayanır. Yapılandırma dosyası (`configs/k34_lr2e-4_ep2.yaml`) depoda durur, koşmadı.

### K35. Çıkarımda kopyalama eğilimi; düz LoRA ve rank 64 (ön kayıt)

Tarih: 2026-12-12. Test setleri bu tarihte hiç açılmadı. Kullanıcı 2026-12-11'de QLoRA dışındaki teknikleri sordu (rapor 12); 2026-12-12'de "hangi teknikleri denemek mantıklı, kısaca söyle ve başlayalım" dedi. Paketin içeriği ve kuralları asistanın önerisidir (rapor 12, bölüm 7 ve 8). Kaggle koşusu için kullanıcı onayı ayrıca alınır; onay gelmeden hiçbir şey gönderilmez.

- **Karar:** NevAI-v1'in verisi sabit kalır. İki grup deneme yapılır; hepsi yalnızca doğrulama setlerinde.
  - **A. Çıkarımda kopyalama eğilimi (eğitim yok).** NevAI-v1'in adaptörü aynen kullanılır. Üretimde `inference.repetition_penalty` 0,99 / 0,97 / 0,95 / 0,90 denenir (`configs/k35_rp099.yaml`, `k35_rp097.yaml`, `k35_rp095.yaml`, `k35_rp090.yaml`). 1,00 hücresi NevAI-v1'in var olan çıktısıdır, yeniden üretilmez.
    - Ne yapar: modelin her adımda tokenlara verdiği puanlardan, girdide ya da o ana kadarki çıktıda geçenler biraz yükseltilir. Model kaynak cümledeki yazımı korumaya yatkınlaşır; emin olmadığı düzeltmeyi yapmaz. Beklenen: precision artar, recall düşer.
    - Uygulama `trgec.decoding.CopyBias`. Hesap transformers ve vLLM'deki `repetition_penalty` ile aynı; tek fark dolgu ve durma tokenlarına dokunulmaması (`03_TEKNIK_NOTLAR.md`, "Kopyalama eğilimi ve dolgu tokenı").
    - Hız ve bellek değişmez; tek adaptör.
  - **B. Adaptör yöntemi (oturum 2; iki kartta yan yana).** İkisi de tam veri, 1 epoch, seed 42, learning rate 2e-4; NevAI-v1'den yalnızca yazılan ayarda ayrılır (`tests/test_k35_configs.py`).
    - Düz LoRA: taban 4-bit nicemlenmeden, fp16 yüklenir (`configs/k35_duz_lora.yaml`). Tahmin de fp16 tabanla alınır.
    - Rank 64, alpha 128 (`configs/k35_rank64.yaml`); alpha / rank oranı 2 kalır. Eğitilen parametre yaklaşık 17,4 milyondan 69,7 milyona çıkar.
  - Karşılaştırma K34'teki gibi ham çıktılarla yapılır: süzgeç ve emniyet kemeri yok, üretim sınırı 512, ERRANT-TR `cs`, `scripts/compare_k34.py` (2.000 yineleme).
- **Seçim kuralı (önceden):**
  - **B için K34'ün üç koşulu aynen.** Seed farkı K34 aşama 2'nin seed 43 koşusundan alınır. Düz LoRA ya da rank 64 kuralı geçerse NevAI-v2 adayı olur.
  - **A için** (aynı adaptör, yalnızca çıkarım ayarı):
    1. Üç seçim setinin (`gecturk_dev_2k`, `gpt_dev`, `oscar_dev`) ortalama F0.5'i NevAI-v1'in ham çıktısından yüksek ve farkın eşleştirilmiş bootstrap %95 aralığı sıfırın üstünde.
    2. Beş setin hiçbirinde (`gecturk_dev_2k`, `gpt_dev`, `oscar_dev`, `edge_dev`, `edge_dev_v4`) NevAI-v1'den anlamlı biçimde kötü değil (K34, koşul 3).
    3. Birden çok değer geçerse ortalaması en yüksek olan seçilir. İki değerin ortalaması birbirine 0,2 puandan yakınsa 1'e yakın olan (daha az müdahale eden) seçilir.

    Hiçbir değer geçmezse ayar 1,00 kalır; precision ve recall eğrisi raporlanır.
  - **A'da K34'teki 1 puan eşiği neden yok:** o eşik iki ayrı eğitimin gürültüsüne karşı konmuştu. Burada model aynı; fark aynı cümlelerde eşleştirilerek ölçülür ve ayarın bedeli yok (hız, bellek, adaptör aynı). Kalan risk, dört değer arasından doğrulama setine göre seçmek; koşul 1'deki aralık ve koşul 2 buna karşıdır.
  - Seçilen değer NevAI-v1'in çıkarım ayarı olur; adaptör değişmez. Süzgeçle (rapor 10) birlikte etkisi ayrıca ölçülür, çünkü ikisi de aynı yönde (daha az değişiklik) çalışır.
- **Neden:**
  - Darboğaz precision (rapor 12, bölüm 2). Kopyalama eğilimi eğitim gerektirmeyen kaldıraç: ince ayarlı Qwen3-4B'de BEA-test'te 0,97 ile F0.5 +1,04 ve precision +2,23; Ukraynacada 0,95 ile +0,74 ve +5,70 (Staruch ve Graliński 2026, Tablo 3). Makalede ince ayarlı modellerin en iyi değeri üç ana sette 0,95–0,99 arasında; tarama o aralığı ve makalenin alt sınırını (0,90) kapsıyor.
  - Kullanıcı düz LoRA'yı ve tam fine-tuning'i sordu. Tam fine-tuning Mecellem'de T4'e sığmıyor; ona en yakın, sığan seçenek daha yüksek rank. Rank bizde hiç ölçülmedi.
  - Düz LoRA eğitim ile demo arasındaki taban farkını kaldırır. Adaptör 4-bit tabanda eğitildi, demo tabanı nicemlemeden yüklüyor; yerel denemede sekiz cümlenin üçünde iki çıktı farklıydı (rapor 12, bölüm 8.4; ölçüm değil).
- **Beklenti (ölçüm değil):** A'da 0–1 puan; yerel sekiz cümlelik denemede 0,95 fazladan değişikliklerin hiçbirini geri almadı, 0,90 iki doğru düzeltmeyi kaybettirdi. B'de büyük olasılıkla anlamlı fark yok; değeri, iki soruya ölçümle cevap vermesi.
- **Etkilenen kararlar:**
  - K20 (Kapı B): 2026-12-12 notu. Donmuş dört ayar yalnızca bu denemeler için açılır.
  - K25: keşif listesine altıncı ve yedinci madde (2026-12-12 notu).
  - K34: aşama 2 değişmedi; A ile aynı oturumda koşar. Rank gerekçesi güncellendi (yukarıdaki not).
  - K14 ve K33 (emniyet kemeri, süzgeç): değişmez.
- **Bedel:**
  - A ek oturum süresi istemez: K34 aşama 2'nin 2 epoch'lu koşusu bir kartı yaklaşık 8,7 saat tutar; öbür kart seed 43'ten sonra boş kalır. Dört değerin tahmini yaklaşık 1,6 saat (aşama 1'de yedi setin tahmini koşu başına 24,5–24,9 dakika sürdü).
  - B yaklaşık 5 saatlik ayrı bir oturum.
  - Kopyalama eğilimi recall'u düşürür; uç durumlarda kayıp riski koşul 2 ile sınırlanır.
  - Hedef temizliği (NevAI-v2 verisi) bu kararın dışında; veri adımı tasarlanınca ayrı ön kayıtla donar.

**2026-12-12 gece notu (kullanıcı kararı):**

- Hyperparameter denemeleri durduruldu. B grubunun rank 64 kolu koşmayacak (`configs/k35_rank64.yaml` depoda durur). A grubu (kopyalama eğilimi taraması) ertelendi; kod ve yapılandırmalar hazır.
- Kullanıcı düz LoRA koşusunun ayarlarını eldeki ölçümlerden asistanın belirlemesini istedi. Sonuç: hiçbir hyperparameter değişmiyor; tek fark tabanın fp16 yüklenmesi (`configs/k35_duz_lora.yaml`). Ayar ayar gerekçe: rapor 12, bölüm 9. Rank ve epoch ölçülmedi, tahmindir.
- Oturum önerisi (yeni oturumda onaylanacak): kart 1'de düz LoRA; kart 2'de seed 43, ardından NevAI-v1 adaptörüyle fp16 tabanda çıkarım (K25 madde 2). Yaklaşık 5 saat.
- **Düz LoRA'nın ana model olma kuralı (öneri; yeni oturumda, sonuçlar görülmeden onaylanacak):** K34'ün üç koşulunu geçerse ana model olur. Geçmez ama geride de değilse (üç set ortalaması NevAI-v1'den seed farkından fazla düşük değil ve beş setin hiçbirinde anlamlı kayıp yok) yine ana model olabilir; gerekçe demo ile aynı tabanda çalışması. Herhangi bir sette anlamlı kayıp varsa NevAI-v1 kalır.

### K36. Kumru-2B'nin NevAI-v1 verisi ve düz LoRA ayarlarıyla eğitimi (ön kayıt)

Tarih: 2026-12-12 gece, koşudan önce. Test setleri bu tarihte hiç açılmadı. Kullanıcı kararı: düz LoRA eğitimi Kaggle'da başlasın, iki T4 kullanılsın, "zaman kalırsa Kumru'nun 2B'lik modeline de aynı şekilde, aynı veri setimizle eğitim yapıp sonuçlarına bakalım". Kapsam ve karşılaştırma biçimi asistanın önerisidir.

- **Karar:** `vngrs/Kumru-2B`, Mecellem'in düz LoRA koşusuyla (K35) aynı yapılandırmayla eğitilir: `configs/k35_duz_lora.yaml`; veri D2-v4 (73.863 örnek), 1 epoch, learning rate 2e-4, rank 16, etkin grup 16 (2 × 8), seed 42, taban fp16. Tek fark taban model (`--models vngrs/Kumru-2B`). Ayrı yapılandırma dosyası yok; iki satırın yalnızca modelde ayrıldığını `tests/test_k35_configs.py` denetler. Yalnızca doğrulama setleri.
  - Modelden gelen, ayar olmayan iki fark. (1) İstem: Kumru pilottaki gibi kendi sohbet şablonuyla eğitilir ve cevabı `<|eot_id|>` ile bitirir; Mecellem düz istem kullanır (`model.plain_prompt`). (2) Tokenizer: Kumru'da hiçbir örnek 512 tokenı aşmıyor, toplam 6,02 milyon token; Mecellem'de 6 örnek eleniyor, toplam 9,43 milyon token (yerelde ölçüldü, 2026-12-12).
  - Oturum (dört iş, iki kart): önce yan yana düz LoRA (Mecellem) ve Kumru-2B; boşalan kartlarda seed 43 (K34) ve NevAI-v1 adaptörüyle fp16 tabanda çıkarım (K25 madde 2).
- **Karşılaştırma:** birincil karşılaştırma aynı oturumdaki Mecellem düz LoRA koşusuyladır: yöntem, veri ve ayarlar aynı, fark taban model. NevAI-v1 (QLoRA) ile fark da raporlanır. K34'teki gibi ham çıktılar (süzgeç ve emniyet kemeri yok), üretim sınırı 512, ERRANT-TR `cs`, `scripts/compare_k34.py`, beş set.
- **Bu koşu ana modeli değiştirmez.** Ana model Kapı B'de ve K32'de seçildi (Mecellem, NevAI-v1). Kumru'nun ana model olması ayrı bir kullanıcı kararı ister.
  - **Kural önerisi (onaylanmadı; sonuçlar görülmeden onaylanmalı):** Kumru ancak K34'ün üç koşulunu Mecellem'in düz LoRA koşusuna karşı sağlarsa ana model adayı olur: üç set ortalaması en az 1 puan ve seed farkından fazla yüksek; farkın aralığı sıfırın üstünde; beş setin hiçbirinde anlamlı kayıp yok. Sağlamazsa sonuç yalnızca model karşılaştırması olarak raporlanır.
- **Neden:**
  - Kullanıcı isteği. Pilotta iki aday öne çıkmıştı; ikisi tam veriyle hiç karşılaştırılmadı.
  - Pilot (6.000 örnek, rapor 03 bölüm 10): `gecturk_dev_2k`'de Mecellem 88,7, Kumru 80,2; `oscar_dev`'de 79,1 ve 77,1 (aralıklar örtüşüyor). Kumru çıkarımda 2–4 kat hızlı.
- **Çekince:** Kumru'nun pretraining ya da talimat verisinde GECTurk benzeri veri bulunmuş olabilir (rapor `03_model_adaylari.md`, bölüm 8); sınanamıyor. `gecturk_dev_2k` skoru bu notla okunur.
- **Etkilenen kararlar:** K7 ve K20 (ana model değişmedi; 2026-12-12 gece notu). K25: keşif listesine sekizinci madde. K35: oturuma bir iş eklendi; düz LoRA'nın kuralı değişmedi.
- **Bedel:**
  - Tahmini 3–4 saat kart süresi; oturum yaklaşık 5 saatten yaklaşık 8 saate çıkar.
  - Doğrulama setlerinde bir karşılaştırma daha: fazla uyum riski büyür. Koruma: koşudan önce yazılmış kapsam, test setlerinde tek ölçüm.
  - fp16 tabanla düz LoRA eğitimi GPU'da ilk kez çalışacak; yerelde yalnızca CPU duman testiyle ve LoRA ağırlıklarının float32 kaldığı denetlenerek sınandı. Kumru'nun ağırlıkları yerelde yok; yerelde yalnızca tokenizer'ı ve eğitim biçimi denetlendi.
