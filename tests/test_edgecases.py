import random

import pytest

from trgec.edgecases import (
    Context,
    corrupt,
    features,
    fix_suffix,
    number_last_word,
    reharmonize,
    tdk_normalize,
)

KNOWN = {"evde", "gelir", "çocuk", "saate", "kontrolü", "herkes", "halı", "dün", "yasa", "saat", "kontrol"}
CTX = Context(is_word=lambda w: w in KNOWN, proper_stems=frozenset({"Ankara", "Türk"}))


def one(sentence: str, category: str, seed: int = 0, ctx: Context = CTX) -> str | None:
    draft = corrupt(sentence, [category], ctx, random.Random(seed))
    return None if draft is None else draft.text()


def all_outputs(sentence: str, category: str, ctx: Context = CTX) -> set[str]:
    return {out for seed in range(40) if (out := one(sentence, category, seed, ctx))}


# --- Ses bilgisi ve sayılar --------------------------------------------------------------------


@pytest.mark.parametrize(
    "number, word",
    [("1990", "doksan"), ("2023", "üç"), ("100", "yüz"), ("2000", "bin"), ("1.500", "yüz"),
     ("1.500.000", "bin"), ("17.30", "otuz"), ("7,65", "beş"), ("10", "on"), ("0", "sıfır")],
)
def test_number_last_word(number, word):
    assert number_last_word(number) == word


@pytest.mark.parametrize(
    "reading, suffix, fixed",
    [("üç", "de", "te"), ("doksan", "da", "da"), ("doksan", "daki", "daki"), ("bin", "de", "de"),
     ("iki", "nci", "nci"), ("üç", "üncü", "üncü"), ("ke", "nın", "nin"), ("ke", "da", "de"),
     ("iki", "i", None), ("beş", "nci", None), ("üç", "nün", None)],
)
def test_fix_suffix(reading, suffix, fixed):
    assert fix_suffix(reading, suffix) == fixed


def test_reharmonize_follows_both_vowel_harmonies():
    assert reharmonize("sın", "u") == "sun"
    assert reharmonize("sınız", "ü") == "sünüz"
    assert reharmonize("ydı", "e") == "ydi"


# --- TDK normalleştirme ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "before, after, rule",
    [
        ("Milli Eğitim Bakanlığı'nın kararı.", "Milli Eğitim Bakanlığının kararı.", "kurum_kesme"),
        ("İstanbul Üniversitesi'ndeki toplantı.", "İstanbul Üniversitesindeki toplantı.", "kurum_kesme"),
        ("Türkçe'de bu yok.", "Türkçede bu yok.", "dil_kesme"),
        ("Ankara'lılar geldi.", "Ankaralılar geldi.", "yapim_eki_kesme"),
        ("Herşey yolunda, yurtdışında da.", "Her şey yolunda, yurt dışında da.", "ayri_yazim"),
        ("2023'de geldi.", "2023'te geldi.", "sayi_eki"),
        ("TDK'nın kararı.", "TDK'nin kararı.", "kisaltma_eki"),
        ("2.'nci kat.", "2'nci kat.", "sira_sayisi_nokta"),
        ("Tabi ki gel.", "Tabii ki gel.", "tabii"),
        ("Dünki maç.", "Dünkü maç.", "ki_uyumu"),
        ("Herkez geldi.", "Herkes geldi.", "yaygin_yanlis"),
    ],
)
def test_tdk_normalize_fixes(before, after, rule):
    text, applied = tdk_normalize(before)
    assert text == after
    assert rule in applied


@pytest.mark.parametrize(
    "sentence",
    ["Avrupa Birliği'ne üye.", "Ahmet'le konuştum.", "1990'da doğdu.", "Ankara'ya gittim.", "NATO'ya katıldı.", "Her şey yolunda."],
)
def test_tdk_normalize_leaves_correct_text(sentence):
    assert tdk_normalize(sentence) == (sentence, [])


def test_tdk_normalize_is_idempotent():
    once, _ = tdk_normalize("Herşey Türk Dil Kurumu'nun 2023'de Türkçe'ye kattığı Ankara'lı sözler.")
    assert tdk_normalize(once) == (once, [])


# --- Hata üreticiler ----------------------------------------------------------------------------


def test_kesme_eksik():
    assert all_outputs("Dün Ankara'ya gittim.", "kesme_eksik") == {"Dün Ankaraya gittim.", "Dün ankaraya gittim."}


def test_kesme_eksik_also_makes_two_errors_in_one_word():
    # Organik metinde kesmesi unutulan özel adların yarıya yakını küçük harfle, çoğu zaman ASCII yazılmış.
    outputs = all_outputs("Dün Çanakkale'ye gittim.", "kesme_eksik")
    assert outputs == {"Dün Çanakkaleye gittim.", "Dün çanakkaleye gittim.", "Dün canakkaleye gittim."}


def test_kesme_fazla():
    assert one("Türk Dil Kurumuna yazdı.", "kesme_fazla") == "Türk Dil Kurumu'na yazdı."
    assert one("Türkçede çok var.", "kesme_fazla") == "Türkçe'de çok var."
    assert one("Bu Ankaralı bir yazar.", "kesme_fazla") == "Bu Ankara'lı bir yazar."
    assert one("Bu Türkler için.", "kesme_fazla") == "Bu Türk'ler için."


def test_sayi_eki():
    assert all_outputs("1990'da doğdu.", "sayi_eki") <= {"1990'de doğdu.", "1990'ta doğdu.", "1990da doğdu."}
    assert one("Onlar 2'nci kattaydı.", "sayi_eki", seed=1) in {"Onlar 2'nci kattaydı.".replace("2'nci", v) for v in ("2'ncı", "2.'nci", "2nci")}
    assert one("Kitapları ikişer aldık.", "sayi_eki") == "Kitapları 2'şer aldık."
    # Taşıyıcının kendisi okunuşa uymuyorsa (2023'de) aday sayılmaz.
    assert one("2023'de geldi.", "sayi_eki") is None


def test_kisaltma_eki():
    assert one("TDK'nin sözlüğü.", "kisaltma_eki") == "TDK'nın sözlüğü."
    assert one("NATO'ya katıldı.", "kisaltma_eki") is None  # kelime gibi okunan kısaltma kullanılmaz


def test_ki_eki():
    assert one("Evdeki kedi uyudu.", "ki_eki") == "Evde ki kedi uyudu."
    assert one("Ankara'daki ev.", "ki_eki") == "Ankara'da ki ev."
    assert one("Dünkü maç güzeldi.", "ki_eki") == "Dünki maç güzeldi."
    assert one("Belki gelir.", "ki_eki") is None


def test_soru_eki():
    outputs = all_outputs("Yarın gelecek misin?", "soru_eki")
    assert outputs <= {"Yarın gelecek mısın?", "Yarın gelecek musun?", "Yarın gelecek müsün?", "Yarın gelecekmisin?"}
    assert "Yarın gelecekmisin?" in outputs
    # Taşıyıcıdaki ek yanlış uyumluysa kullanılmaz.
    assert one("Geliyor misin?", "soru_eki") is None


def test_buyuk_harf():
    assert one("Dün Ankara'ya gittik.", "buyuk_harf") == "Dün ankara'ya gittik."
    # Çok sözcüklü adın ikinci öğesi (TDK, Büyük Harfler C.2, C.14, C.18)
    assert one("Bunu Zeynep Hanım söyledi.", "buyuk_harf") == "Bunu Zeynep hanım söyledi."
    assert one("Yazın Van Gölü çok güzel.", "buyuk_harf") == "Yazın Van gölü çok güzel."
    assert one("Kardeşim Ankara Üniversitesinde okuyor.", "buyuk_harf") == "Kardeşim Ankara üniversitesinde okuyor."
    assert one("Ayşe teyzemin keki güzel.", "buyuk_harf") is None  # akrabalık adı küçük yazılır
    assert one("O Meclisin kararı.", "buyuk_harf") is None  # önceki sözcüğün büyük harfi cümle başından
    assert one("Yeni Sivil Toplum Kuruluşları geldi.", "buyuk_harf") is None  # Kurulu + şları bir ek değil
    assert one("Dün Beyoğlu çok kalabalıktı.", "buyuk_harf") is None
    assert one("Bunu Kamuran Bey'e sordum.", "buyuk_harf") == "Bunu Kamuran bey'e sordum."
    assert one("O gün 29 Ekim 1923 idi.", "buyuk_harf") == "O gün 29 ekim 1923 idi."
    assert one("Ankara'ya gittik.", "buyuk_harf") is None  # cümle başı başka kural


def test_alinti_uyum_skips_valid_words():
    assert one("Bir saate bak.", "alinti_uyum") == "Bir saata bak."
    assert one("Onun kontrolü bende.", "alinti_uyum") == "Onun kontrolu bende."


def test_yaygin_yanlis():
    assert one("Herkes geldi.", "yaygin_yanlis") == "Herkez geldi."
    assert one("Tabii ki gel.", "yaygin_yanlis") == "Tabi ki gel."


def test_turkce_karakter_and_klavye():
    single = {"Cok güzel bir gün.", "Çok guzel bir gün.", "Çok güzel bir gun."}
    whole = {"Cok guzel bir gun.", "Cok guzel bır gun."}  # bütün cümle ASCII; bazen i'ler de ı
    outputs = all_outputs("Çok güzel bir gün.", "turkce_karakter")
    assert outputs <= single | whole and outputs & single and outputs & whole
    dotless = all_outputs("Onu dinledik.", "turkce_karakter")
    assert "Onu dınledık." in dotless  # i yerine ı, sonuç geçersiz kelime
    typo = one("Bugün okula gittim.", "klavye")
    assert typo is not None and typo != "Bugün okula gittim."


def test_konusma_dili():
    assert one("Ben geliyorum.", "konusma_dili") == "Ben geliyom."
    assert all_outputs("Ne yapıyorsun?", "konusma_dili") == {"Napıyorsun?", "Ne yapıyon?"}


def test_bitisik_ayri():
    assert one("Her şey yolunda.", "bitisik_ayri") == "Herşey yolunda."
    assert one("Sadece on beş gün.", "bitisik_ayri") == "Sadece onbeş gün."
    assert one("Ben çocukken burada.", "bitisik_ayri") == "Ben çocuk ken burada."


# --- Birleşik davranış --------------------------------------------------------------------------


def test_two_errors_do_not_overlap_and_are_recorded():
    draft = corrupt("Dün Ankara'ya gittim ve herkes geldi.", ["kesme_eksik", "yaygin_yanlis"], CTX, random.Random(0))
    assert draft.text() in {"Dün Ankaraya gittim ve herkez geldi.", "Dün ankaraya gittim ve herkez geldi."}
    assert [c.category for c in draft.changes] == ["kesme_eksik", "yaygin_yanlis"]


def test_corrupt_is_reproducible():
    a = corrupt("Bugün okula gittim ve herkes oradaydı.", ["klavye", "turkce_karakter"], CTX, random.Random(7))
    b = corrupt("Bugün okula gittim ve herkes oradaydı.", ["klavye", "turkce_karakter"], CTX, random.Random(7))
    assert a.text() == b.text()


def test_features_list_correct_edge_forms():
    found = features("Dün Ankara'ya gittim.", CTX)
    assert "kesme_eksik" in found and "buyuk_harf" in found
    assert "soru_eki" not in found


def test_normalize_does_not_confuse_dotless_i():
    # re.IGNORECASE 'ı' ile 'i'yi aynı saydığı için doğru 'eşkıya' yanlış kalıba takılıyordu.
    assert tdk_normalize("Eşkıya dağa çıktı.") == ("Eşkıya dağa çıktı.", [])
    assert tdk_normalize("Eşkiya dağa çıktı.") == ("Eşkıya dağa çıktı.", ["yaygin_yanlis"])
    assert tdk_normalize("Yanisira gitti.") == ("Yanisira gitti.", [])


def test_institution_words_are_not_treated_as_missing_apostrophe():
    # TDK: kurum adına gelen ek kesmeyle ayrılmaz; 'Meclis'e' taşıyıcısından 'Meclise' hatası üretilmez.
    assert one("Yasa Meclis'e geldi.", "kesme_eksik") is None
    assert one("Gazeteciler Cemiyeti'nin başkanı.", "kesme_eksik") is None
    assert tdk_normalize("Yasa Meclis'e ve Bakanlık'a gitti.")[0] == "Yasa Meclise ve Bakanlığa gitti."


def test_place_name_is_not_split_into_stem_and_suffix():
    ctx = Context(is_word=CTX.is_word, proper_stems=frozenset({"Deniz", "Denizli"}))
    assert one("Ben Denizli doğumluyum.", "kesme_fazla", ctx=ctx) is None


def test_keyboard_neighbors_follow_turkish_q_layout():
    from trgec.edgecases import _neighbors

    assert set(_neighbors("n")) == {"b", "m", "h", "j"}
    assert set(_neighbors("a")) == {"s", "z"}           # q ve w Türkçe harf değil
    assert set(_neighbors("i")) == {"ş", "ğ", "ü"}


def test_loanword_rule_skips_foreign_words_and_business_names():
    assert one("British Petroleum açıkladı.", "alinti_uyum") is None
    assert one("Saray Pastaneleri'nin şubesi.", "kesme_eksik") is None


# --- Okuma tablosu yardımcıları ------------------------------------------------------------------


def test_collect_proper_stems_counts_apostrophe_stems_and_skips_languages():
    from trgec.edgecases import collect_proper_stems

    texts = ["Ankara'ya gittik.", "Ankara'dan döndük.", "Ankara’da kaldık.", "Türkçe'de yanlış.",
             "Türkçe'nin yazımı.", "Türkçe'yi sevdik.", "İzmir'e bir kez."]
    stems = collect_proper_stems(texts, min_count=3)
    assert stems == frozenset({"Ankara"})  # İzmir bir kez geçti; dil adı dışarıda


def test_candidate_spans_points_at_the_correct_forms():
    from trgec.edgecases import candidate_spans

    sentence = "Dün TDK'nin raporu ve THY'nin açıklaması geldi."
    assert candidate_spans(sentence, "kisaltma_eki", CTX) == [(1, 2), (4, 5)]
    assert candidate_spans("Bugün hava güzel.", "kisaltma_eki", CTX) == []


# --- Veri boşluklarından gelen kategoriler (rapor 06) ---------------------------------------------


def test_ozel_ad_eki():
    outputs = all_outputs("Dün Mehmet'te kaldık.", "ozel_ad_eki")
    assert outputs == {"Dün Mehmet'ta kaldık.", "Dün Mehmet'de kaldık."}
    assert all_outputs("Bu Ankara'nın sorunu.", "ozel_ad_eki") == {"Bu Ankara'nin sorunu.", "Bu Ankara'ın sorunu."}
    assert "Bu Berlin'nin sorunu." in all_outputs("Bu Berlin'in sorunu.", "ozel_ad_eki")
    # Yazılışa göre uymayan ek (yabancı ad) ve q, w, x içeren adlar kullanılmaz.
    assert one("Dizi Netflix'te.", "ozel_ad_eki") is None
    assert one("Dün Mehmet'de kaldık.", "ozel_ad_eki") is None
    assert one("Silahlı Kuvvetler'in içinde.", "ozel_ad_eki") is None  # çoğul ekli ad: kurum ya da aile adı


def test_noktalama():
    outputs = all_outputs("Geldim, sonra gittik.", "noktalama")
    assert {"Geldim , sonra gittik.", "Geldim,sonra gittik.", "Geldim ,sonra gittik."} <= outputs
    assert "Geldim, sonra gittik ." in outputs
    # Sayılardaki virgül ve nokta kullanılmaz.
    assert all("3 ,5" not in o and "3,5" in o for o in all_outputs("Fiyat 3,5 lira oldu.", "noktalama"))
    # Soru eki olan cümlenin soru işareti
    assert {"Yarın gelecek misin.", "Yarın gelecek misin"} <= all_outputs("Yarın gelecek misin?", "noktalama")


def test_cumle_siniri():
    assert one("Fiyatı yüksek koymuşlar. Fiyat yine de uygun.", "cumle_siniri") == "Fiyatı yüksek koymuşlar fiyat yine de uygun."
    assert one("Dr. Ahmet geldi.", "cumle_siniri") is None  # kısaltma noktası
    assert one("Tek bir cümle var.", "cumle_siniri") is None
    # Sınır silinince tek cümle gibi okunabiliyorsa üretilmez: ikinci cümle bağlayıcıyla başlıyor ya da
    # ilk cümle yüklemle bitmiyor.
    assert one("Tanrı değil maddeydi. Ya da hızlı yaşadılar.", "cumle_siniri") is None
    no_verb = Context(is_word=CTX.is_word, proper_stems=CTX.proper_stems, is_predicate=lambda w: w == "koymuşlar")
    assert one("Ev çok güzel. Bahçe de geniş.", "cumle_siniri", ctx=no_verb) is None
    assert one("Fiyatı yüksek koymuşlar. Fiyat yine de uygun.", "cumle_siniri", ctx=no_verb) is not None


def test_bosluk():
    ctx = Context(is_word=lambda w: w in {"merasim", "salonu", "ameliyat", "çok", "güzel", "geçti"}, proper_stems=frozenset())
    outputs = all_outputs("Merasim salonu çok güzel.", "bosluk", ctx=ctx)
    assert "Merasimsalonu çok güzel." in outputs
    assert any(o.split()[0] == "Merasim" and len(o.split()) == 5 for o in outputs)  # bir sözcük bölünmüş
    # Bağlaç ve ekler başka kategorilerde: "de" ile birleştirme üretilmez.
    assert all("çokde" not in o for o in all_outputs("Bu çok de güzel.", "bosluk", ctx=ctx))


def test_missing_apostrophe_flags_proper_names_without_apostrophe():
    from trgec.edgecases import missing_apostrophe

    stems = frozenset({"Erdoğan", "Ankara", "Türk"})
    assert missing_apostrophe("Bakanlık Erdoğana cevap verdi.", stems)
    assert missing_apostrophe("Dün Ankarada kar vardı.", stems)
    assert not missing_apostrophe("Dün Ankara'da kar vardı.", stems)
    assert not missing_apostrophe("Ankaralı Türkler geldi.", stems)  # yapım ve çokluk eki
    assert not missing_apostrophe("Ankarada kar vardı.", stems)  # cümle başı bakılmaz


# --- v4: etmek ve olmak birleşikleri, hedef temizliği (rapor 08) ----------------------------------

# Testte Zemberek yerine küçük bir sözlük: bu biçimler etmek ya da olmak yardımcı fiilinin çekimi.
_AUX = {"etti": "etmek", "eder": "etmek", "etmedim": "etmek", "edildi": "etmek", "olan": "olmak", "oldu": "olmak", "olmuş": "olmak", "oluş": "olmak"}
AUX_CTX = Context(is_word=lambda w: w in {"afet"}, proper_stems=frozenset(), aux_lemma=_AUX.get)


def test_yardimci_fiil_joins_separate_compounds():
    assert all_outputs("Durumu hemen fark etti.", "yardimci_fiil", ctx=AUX_CTX) == {"Durumu hemen farketti."}
    assert all_outputs("Var olan sorunlar büyüdü.", "yardimci_fiil", ctx=AUX_CTX) == {"Varolan sorunlar büyüdü."}
    # Yardımcı fiil değilse ya da adın alamayacağı yardımcı fiilse aday yok.
    assert one("Bu konuda fark büyük.", "yardimci_fiil", ctx=AUX_CTX) is None
    assert one("Bunu hak oldu sandı.", "yardimci_fiil", ctx=AUX_CTX) is None
    # Yardımcı fiilden türemiş ad (varoluş bitişik yazılır) yanlış üretmez.
    assert one("Bu var oluş meselesi.", "yardimci_fiil", ctx=AUX_CTX) is None


def test_yardimci_fiil_breaks_sound_change_compounds():
    assert all_outputs("Anahtarını kaybetti.", "yardimci_fiil", ctx=AUX_CTX) == {"Anahtarını kayıp etti."}
    assert all_outputs("Dosya kaydedildi.", "yardimci_fiil", ctx=AUX_CTX) == {"Dosya kayıt edildi."}
    assert all_outputs("Soğuğu hissetti.", "yardimci_fiil", ctx=AUX_CTX) == {"Soğuğu hisetti."}
    assert all_outputs("Kaybolmuş bir şehir.", "yardimci_fiil", ctx=AUX_CTX) == {"Kayıp olmuş bir şehir."}
    # Gövde aynı harflerle başlasa da yardımcı fiil yoksa dokunulmaz (emri, kahraman).
    assert one("Kahraman emri verdi.", "yardimci_fiil", ctx=AUX_CTX) is None


def test_yardimci_fiil_is_not_in_v3_categories():
    from trgec.edgecases import FINDERS, V3_CATEGORIES

    # v3 karışımı bu listeyle üretildi; yeni kategori v3'ün yeniden üretimini değiştirmemeli.
    assert len(V3_CATEGORIES) == 17 and "yardimci_fiil" not in V3_CATEGORIES
    assert set(V3_CATEGORIES) < set(FINDERS)
    assert "yardimci_fiil" not in features("Durumu hemen fark etti.", AUX_CTX)


def test_target_errors():
    from trgec.edgecases import target_errors

    def errors(text):
        return target_errors(text, _AUX.get, AUX_CTX.is_word)

    assert errors("Durumu hemen farketti.") == ["farketti"]
    assert errors("Anahtarını kayıp etti.") == ["kayıp etti"]
    assert errors("Kitaplar üstüste yığıldı.") == ["üstüste"]
    assert errors("Correct: Bu cümle doğru.") == ["artık"]
    # Doğru yazımlar ve gerçek kelimeler yanlış sayılmaz.
    assert errors("Durumu hemen fark etti ve kaybetti.") == []
    assert errors("Bu bir varoluş meselesi.") == []
    assert errors("Bölgede büyük bir afet yaşandı.") == []
    assert errors("Bugün #üstüste paylaştı.") == []


# --- v4 ek kategoriler (K32 ek notu, rapor 08 bölüm 7) ---------------------------------------------

# Testte Zemberek yerine küçük bir sözlük: sözcük -> (kişi ekleri, fiil kökleri).
_VERBS = {
    "geliyorum": ({"A1sg"}, {"gel"}), "gördün": ({"A2sg"}, {"gör"}), "geldi": ({"A3sg"}, {"gel"}),
    "seviyor": ({"A3sg"}, {"sev"}), "kalıyoruz": ({"A1pl"}, {"kal"}), "kalsın": ({"A3sg"}, {"kal"}),
    "güzeldi": ({"A3sg"}, set()), "öğrenciyim": ({"A1sg"}, set()),
}
VERB_CTX = Context(
    is_word=lambda w: w in {"gelecek", "olacak"}, proper_stems=frozenset({"Moğolistan", "Türkiye", "Ankara"}),
    verb_info=lambda w: tuple(frozenset(x) for x in _VERBS.get(w, (set(), set()))),
)


def test_zamir_dada_uses_context():
    assert all_outputs("Ben de geliyorum.", "zamir_dada", ctx=VERB_CTX) == {"Bende geliyorum."}
    assert all_outputs("Sen de mi gördün?", "zamir_dada", ctx=VERB_CTX) == {"Sende mi gördün?"}
    assert all_outputs("Partiye o da geldi.", "zamir_dada", ctx=VERB_CTX) == {"Partiye oda geldi."}
    assert all_outputs("Bu da bir sorun.", "zamir_dada", ctx=VERB_CTX) == {"Buda bir sorun."}
    # Bitişik biçimin de doğru bir okuması varsa hata üretilmez: "oda güzeldi", "bizde kalıyoruz".
    assert one("O da güzeldi.", "zamir_dada", ctx=VERB_CTX) is None
    assert one("Biz de kalıyoruz.", "zamir_dada", ctx=VERB_CTX) is None
    # Kişi eki uymuyorsa (ben de ... geldi) bağlaç okuması kesin değil.
    assert one("Ben de geldi.", "zamir_dada", ctx=VERB_CTX) is None


def test_pronoun_locative_contrast():
    from trgec.edgecases import pronoun_locative_contrast

    assert pronoun_locative_contrast("Kitap bende kalsın.", VERB_CTX)
    assert pronoun_locative_contrast("Aynı dert bende de var.", VERB_CTX)
    assert pronoun_locative_contrast("Bu oda çok güzeldi.", VERB_CTX)
    assert pronoun_locative_contrast("Oda arkadaşım geldi.", VERB_CTX)
    assert not pronoun_locative_contrast("Bende geliyorum.", VERB_CTX)  # hedefte kalmış bir yanlış
    assert not pronoun_locative_contrast("Ben de geliyorum.", VERB_CTX)  # eş biçim yok
    # Belirsiz kullanımlar seçilmez: yanlış olabilirler (bende yapmak istiyorum, onlarda doymuyor).
    assert not pronoun_locative_contrast("Oda çok güzeldi.", VERB_CTX)
    assert not pronoun_locative_contrast("Pilavı yaptım, onlarda doymuyor.", VERB_CTX)
    # Cümlenin başka yerinde zamirle uyan yüklem varsa (bende ... geliyorum) seçilmez.
    assert not pronoun_locative_contrast("Bende de var, ben de geliyorum.", VERB_CTX)


def test_tabii_and_tabi_contrast():
    from trgec.edgecases import tabi_contrast

    assert all_outputs("Tabii, seni de bekliyoruz.", "tabii") == {"Tabi, seni de bekliyoruz."}
    assert tabi_contrast("Bu gelirler vergiye tabi değil.")
    assert tabi_contrast("Kurallara tabi olmak zorundayız.")
    assert tabi_contrast("Sınava tabi tutuldu.")
    # tabii'nin yanlış yazımı olabilecekler seçilmez.
    assert not tabi_contrast("Başka bir hata tabi.")
    assert not tabi_contrast("Yine de tabi bana sorsalar.")
    assert not tabi_contrast("Tabi ki gelirim.")
    assert not tabi_contrast("Tabi, ne zaman istersen.")


def test_kesme_cok_ek_only_stacked_suffixes():
    outputs = all_outputs("Kül Tigin anıtı Moğolistan'dadır.", "kesme_cok_ek", ctx=VERB_CTX)
    assert outputs and outputs <= {"Kül Tigin anıtı Moğolistandadır.", "Kül Tigin anıtı moğolistandadır."}
    assert all_outputs("Türkiye'deki seçimler yaklaşıyor.", "kesme_cok_ek", ctx=VERB_CTX) <= {"Türkiyedeki seçimler yaklaşıyor.", "türkiyedeki seçimler yaklaşıyor."}
    # Tek ek kesme_eksik'in işi; bu kategori aday bulmaz.
    assert one("Dün Ankara'ya gittik.", "kesme_cok_ek", ctx=VERB_CTX) is None


def test_sosyal_kisaltma_and_konusma_kalip():
    assert all_outputs("Selam, nasılsın?", "sosyal_kisaltma") == {"Slm, nasılsın?"}
    assert all_outputs("Ne haber?", "sosyal_kisaltma") == {"Nbr?"}
    assert all_outputs("Bu iş tamam.", "sosyal_kisaltma") == {"Bu iş tmm."}
    assert all_outputs("Bunu deyip gitti.", "konusma_kalip") == {"Bunu diyip gitti."}
    assert all_outputs("Bu doğru değil mi?", "konusma_kalip") <= {"Bu doğru deil mi?", "Bu doğru diil mi?", "Bu doğru deyil mi?", "Bu doğru di mi?"}
    # Ekli biçimler listede yoksa dokunulmaz (mesajı -> msjı üretilmez).
    assert one("Mesajı okudum.", "sosyal_kisaltma") is None


def test_konusma_gelecek():
    assert all_outputs("Yarın geleceğim.", "konusma_gelecek", ctx=VERB_CTX) == {"Yarın gelicem.", "Yarın gelecem."}
    assert all_outputs("Bunu yapacağız.", "konusma_gelecek", ctx=VERB_CTX) == {"Bunu yapıcaz.", "Bunu yapacaz."}
    assert all_outputs("Her şey olacak.", "konusma_gelecek", ctx=VERB_CTX) == {"Her şey olucak.", "Her şey olcak."}
    # Ad olan "gelecek" (istikbal) bozulmaz.
    assert one("Gelecek güzel görünüyor.", "konusma_gelecek", ctx=VERB_CTX) is None


def test_bitisik_kalip():
    assert all_outputs("Hoş geldin!", "bitisik_kalip") == {"Hoşgeldin!"}
    assert all_outputs("Şu an evdeyim.", "bitisik_kalip") == {"Şuan evdeyim."}
    assert all_outputs("Bu ne kadar güzel.", "bitisik_kalip") == {"Bu nekadar güzel."}
    # Kalıp dışındaki ikililer (ne güzel, her şey) bu kategorinin işi değil.
    assert one("Bu ne güzel.", "bitisik_kalip") is None


def test_target_errors_v4_additions():
    from trgec.edgecases import target_errors

    def errors(text):
        return target_errors(text, _AUX.get, AUX_CTX.is_word, VERB_CTX.verb_info)

    assert errors("Şuan çok mutluyum.") == ["şuan"]
    assert errors("Tabi ki gelirim.") == ["tabi"]
    assert errors("Bende geliyorum.") == ["bende (bağlaç)"]
    assert errors("Kitap bende kalsın.") == []
    assert errors("Bu gelir vergiye tabi değil.") == []
    # verb_info verilmezse (eski çağrı) bağlam denetimi yapılmaz.
    assert target_errors("Bende geliyorum.", _AUX.get, AUX_CTX.is_word) == []


def test_new_v4_categories_are_not_in_v3():
    from trgec.edgecases import FINDERS, V3_CATEGORIES

    new = {"zamir_dada", "kesme_cok_ek", "sosyal_kisaltma", "konusma_gelecek", "konusma_kalip", "bitisik_kalip", "tabii"}
    assert new <= set(FINDERS) and not new & set(V3_CATEGORIES)
