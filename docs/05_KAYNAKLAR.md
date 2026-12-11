# Kaynaklar

## Veri ve modeller

| Kaynak | Ne için | Bağlantı | Durum |
| --- | --- | --- | --- |
| GECTurk veri seti | Eğitim, film yorumları testi | https://huggingface.co/datasets/GGLab/GECTurk | Doğrulandı: train, dev, test, movie_reviews; parquet; Apache-2.0; toplam 12 MB |
| GECTurk deposu | M2 dosyaları, M2 scorer, etiketleyici kodu, BOUN de/da verisi | https://github.com/GGLAB-KU/gecturk | İncelendi |
| GECTurk etiketleyicisi | 2023 temel modeli | Hugging Face: GGLab/gec-tr-seq-tagger | Görev 02'de çalıştırılacak |
| Turkish-GEC deposu | OSCAR GEC eğitim ve test verisi, mT5 modelleri, yazım sözlüğü | https://github.com/asimokby/Turkish-GEC | Hugging Face kimlikleri görev 01'de README'den alınacak |
| #Turki$hTweets | Tweet test seti | https://github.com/atubakoksal/annotated_tweets | Görev 01'de doğrulanacak |
| Bilge model ailesi (TÜBİTAK BİLGEM) | Aday model incelemesi | https://www.bilge.gov.tr/acik-modellerimiz/ | İncelendi (rapor 12, 2026-12-11): Bilge-1B-base yayımlanmadı; 9B base ve embedding 1B koşul onayıyla iniyor; lisans `bilge-community-1.0` |
| TDK yazım kuralları | Kural kartları | https://www.tdk.gov.tr/kategori/icerik/yazim-kurallari/ | Görev 05'te kullanılacak |

## Makaleler

- Kara, A., Marouf Sofian, F., Bond, A., Şahin, G. G. (2023). GECTurk: Grammatical Error Correction and Detection Dataset for Turkish. Findings of IJCNLP-AACL 2023. https://arxiv.org/pdf/2309.11346
- Ersoy, A., Yıldız, O. T. (2024). Organic Data-Driven Approach for Turkish Grammatical Error Correction and LLMs. https://arxiv.org/abs/2405.15320v1
- GECTurk WEB: An Explainable Online Platform for Turkish Grammatical Error Detection and Correction (2024). https://arxiv.org/html/2410.12350v1
- Uz, H., Eryiğit, G. (2023). Towards Automatic Grammatical Error Type Classification for Turkish (ERRANT-TR). EACL SRW. https://aclanthology.org/2023.eacl-srw.14
- Koksal, A. T. vd. (2020). #Turki$hTweets: A Benchmark Dataset for Turkish Text Correction. Findings of EMNLP. https://preview.aclanthology.org/new-sigs/2020.findings-emnlp.374/
- Güzel Turhan, C. (2025). Leveraging large language models for spelling correction in Turkish. PeerJ Computer Science. https://peerj.com/articles/cs-2889/
- Türker, T., Eryiğit, G. (2026). Instruction-Following LLMs for Grammatical Error Correction. BEA 2026. https://aclanthology.org/2026.bea-1.17/
- Er, Y. A. vd. (2026). Cetvel: A Unified Benchmark for Evaluating Language Understanding, Generation and Cultural Capacity of LLMs for Turkish. EACL 2026. https://aclanthology.org/2026.eacl-long.46 (33 açık LLM'i ince ayarsız kıyaslıyor; GEC görevi GECTurk verisiyle)
- Dettmers, T. vd. (2023). QLoRA: Efficient Finetuning of Quantized LLMs. arXiv:2305.14314
- Staruch, R., Graliński, F. (2026). Precision–Recall Trade-off on the Inference Level for LLMs in Grammatical Error Correction. Ön baskı. https://arxiv.org/abs/2610.41698 (2026-12-12'de baştan sona okundu; rapor 12, bölüm 8.1)
- Keskar, N. S. vd. (2019). CTRL: A Conditional Transformer Language Model for Controllable Generation. https://arxiv.org/abs/1909.05858 (`repetition_penalty` hesabının kaynağı; `trgec.decoding`)
- Staruch, R., Graliński, F., Dzienisiewicz, D. (2025). Adapting LLMs for Minimal-edit Grammatical Error Correction. BEA 2025. https://arxiv.org/abs/2506.13148
- Rothe, S. vd. (2021). A Simple Recipe for Multilingual Grammatical Error Correction. ACL 2021. https://arxiv.org/abs/2106.03830 (boyut tabloları 4 ve 6, 2026-12-12'de okundu; rapor 12, bölüm 8.5)
- Luhtaru, A. vd. (2024). To Err Is Human, but Llamas Can Learn It Too. Findings of EMNLP 2024. https://arxiv.org/abs/2403.05493
- Biderman, D. vd. (2024). LoRA Learns Less and Forgets Less. https://arxiv.org/abs/2405.09673
- Teknik araştırmasının tam kaynak listesi ve doğrulama düzeyi: `raporlar/12_teknik_arastirmasi.md`.

## Yayımlanmış temel sayılar

Bu sayılar yukarıdaki makalelerden ve depolardan alınmıştır. Görev 02'de yeniden üretilir.

| Model | Test seti | F0.5 | Kaynak |
| --- | --- | --- | --- |
| GECTurk etiketleyicisi | GECTurk sentetik test | 0,98 | Kara vd. |
| GECTurk etiketleyicisi | Film yorumları | 0,84 (84,2) | Kara vd.; Turkish-GEC deposu |
| GECTurk etiketleyicisi | OSCAR GEC test | 14,7 | Turkish-GEC deposu |
| mT5, OSCAR GEC | Film yorumları | 28,1 | Ersoy ve Yıldız, Tablo 4 |
| mT5, OSCAR GEC | OSCAR GEC test | 55,4 | Ersoy ve Yıldız, Tablo 4 |
| mT5, OSCAR GEC | Tweetler | 79,0 | Ersoy ve Yıldız, Tablo 4 |
| mT5, GPT GEC | OSCAR GEC test | 62,8 | Ersoy ve Yıldız, Tablo 4 |
| mT5, GPT GEC | Tweetler | 75,8 | Ersoy ve Yıldız, Tablo 4 |
| mT5, GPT GEC | Film yorumları | 37,6 | Ersoy ve Yıldız, Tablo 4 |
| mT5, GECTurk | Film yorumları | 72,8 | Ersoy ve Yıldız, Tablo 4 |
| mT5, GECTurk | OSCAR GEC test | 18,2 | Ersoy ve Yıldız, Tablo 4 |
| mT5, GECTurk | Tweetler | 42,3 | Ersoy ve Yıldız, Tablo 4 |
| GECTurk etiketleyicisi | Tweetler | 44,5 | Ersoy ve Yıldız, Tablo 4 |
| mGPT, prefix tuning | GECTurk sentetik test / film yorumları | 0,94 / 0,72 | Kara vd., Tablo 3 |
| NMT (transformer) | GECTurk sentetik test / film yorumları | 0,55 / 0,35 | Kara vd., Tablo 3 |

2026-12-09 notu: Son sekiz satır makale metinlerinden okundu (rapor 09, bölüm 3). Kara vd.'nin sayıları M2 scorer ile, Ersoy ve Yıldız'ınkiler ERRANT-TR ile hesaplanmıştır.

2026-11-12 notu: Bu tabloda daha önce OSCAR GEC (mT5) için OSCAR testinde 62,8 yazıyordu; o sayı GPT GEC (mT5) modeline ait. Ersoy ve Yıldız'ın bütün sayıları ERRANT-TR ile hesaplanmıştır; etiketleyicinin film yorumlarındaki 84,2'si GECTurk makalesinden (M2 scorer). Ayrıntı: `raporlar/00_varsayim_dogrulama.md`.

## Araçlar

- Claude Code belgeleri: https://code.claude.com/docs/en/quickstart
- Kaggle kotası hakkında: https://aimultiple.com/free-cloud-gpu (haftada yaklaşık 30 GPU saati, oturum başına 12 saat; resmi olarak sabit değil)
