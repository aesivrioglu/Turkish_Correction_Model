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
    assert one("Dün Ankara'ya gittim.", "kesme_eksik") == "Dün Ankaraya gittim."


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
    assert one("O gün 29 Ekim 1923 idi.", "buyuk_harf") == "O gün 29 ekim 1923 idi."
    assert one("Ankara'ya gittik.", "buyuk_harf") is None  # cümle başı başka kural


def test_alinti_uyum_skips_valid_words():
    assert one("Bir saate bak.", "alinti_uyum") == "Bir saata bak."
    assert one("Onun kontrolü bende.", "alinti_uyum") == "Onun kontrolu bende."


def test_yaygin_yanlis():
    assert one("Herkes geldi.", "yaygin_yanlis") == "Herkez geldi."
    assert one("Tabii ki gel.", "yaygin_yanlis") == "Tabi ki gel."


def test_turkce_karakter_and_klavye():
    assert one("Çok güzel bir gün.", "turkce_karakter", seed=3) in {"Cok güzel bir gün.", "Çok guzel bir gün.", "Çok güzel bir gun."}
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
    assert draft.text() == "Dün Ankaraya gittim ve herkez geldi."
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
