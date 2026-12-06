from trgec.quality import (
    FLAG_ADULT,
    FLAG_COMMON_ERROR,
    FLAG_ENCODING,
    FLAG_LETTER,
    FLAG_LOWER_START,
    FLAG_PERSONAL,
    FLAG_SPACING,
    FLAG_UNKNOWN,
    damages,
    is_good_clean,
    is_good_pair,
    rewrites,
    target_flags,
    unknown_words,
)

KNOWN = {"bugün", "hava", "güzel", "çok", "okula", "gitti", "ben", "de"}


def is_word(word):
    return word in KNOWN


def test_clean_sentence_has_no_flags():
    assert target_flags("Bugün hava çok güzel.", is_word) == []


def test_unknown_lowercase_word_is_flagged_but_names_and_addresses_are_not():
    assert target_flags("Bugün hava cook güzel.", is_word) == [FLAG_UNKNOWN]
    assert unknown_words("Ahmet Ankara'ya gitti", is_word) == []
    assert unknown_words("çok güzel www.ornek.com", is_word) == []


def test_missing_space_after_punctuation():
    assert FLAG_SPACING in target_flags("Hava güzel.ben gitti")
    assert FLAG_SPACING not in target_flags("Adres gidahammaddeleri.com olarak verildi")
    assert FLAG_SPACING not in target_flags("Saat 17.00'de, T.C. adına.")


def test_turkish_lowercase_start():
    assert target_flags("ırmak aktı") == [FLAG_LOWER_START]
    assert target_flags("İstanbul güzel") == []
    assert target_flags("\"bugün\" dedi") == []  # tırnakla başlayan alıntı sayılmaz


def test_common_errors_use_turkish_lowercase():
    assert FLAG_COMMON_ERROR in target_flags("HERŞEY güzel")
    assert FLAG_COMMON_ERROR in target_flags("Yanlız gitti")


def test_encoding_personal_and_adult():
    assert FLAG_ENCODING in target_flags("Geliþim")
    assert FLAG_PERSONAL in target_flags("Ara beni 05321234567")
    assert FLAG_PERSONAL in target_flags("Bana ornek@ornek.com adresinden yaz")
    assert FLAG_ADULT in target_flags("Porno sitesi")


def test_spelling_fixes_are_not_rewrites():
    assert rewrites("bu olanağıda cok guzel", "Bu olanağı da çok güzel.") == []
    assert rewrites("her şeyi bi kez gördüm", "Her şeyi bir kez gördüm") == []
    assert rewrites("aynı cümle", "aynı cümle") == []


def test_word_replacement_and_insertion_are_rewrites():
    assert rewrites("size uygun ürün kuralım", "size uygun ürün gönderelim") == [("kuralım", "gönderelim")]
    assert rewrites("Allah gecinden versin", "Allah korusun") == [("gecinden versin", "korusun")]
    assert rewrites("çok güzel", "çok ama güzel") == [("", "ama")]


def test_foreign_letters_are_flagged():
    assert FLAG_LETTER in target_flags("Hava güzеl")  # Kiril 'е'
    assert FLAG_LETTER in target_flags("Mən gitti")
    assert FLAG_LETTER not in target_flags("Hâlâ güzel")


def test_damaged_addresses_and_units():
    assert damages("gidahammaddeleri.com adresi", "gidahammaddeleri.çöm adresi")
    assert damages("kilosu 9,500 gr oldu", "kilosu 9,500 gör oldu") == [("gr", "gör")]
    assert damages("site.com, guzel", "site.com güzel") == []
    assert damages("5 kg aldım", "5 KG aldım") == []


def test_good_pair_and_clean_filters():
    assert is_good_pair("bugün hava cok güzel", "Bugün hava çok güzel", is_word)
    assert not is_good_pair("Bugün hava güzel", "Bugün hava güzel", is_word)  # değişiklik yok
    assert not is_good_pair("Bugün hava cok guzel", "Bugün hava çok guzell", is_word)  # hedefte bilinmeyen kelime
    assert not is_good_pair("Bugün okula gitti", "Bugün çok güzel", is_word)  # yeniden yazma
    assert is_good_clean("Bugün hava çok güzel.", is_word)
    assert not is_good_clean("bugün hava çok güzel.", is_word)
    assert not is_good_clean("Bugün hava çok güzel", is_word)
    assert not is_good_clean("Çok güzel.", is_word)


def test_align_words_groups_split_and_joined_words():
    from trgec.quality import align_words

    groups = align_words("Bu olanağıda sunar.", "Bu olanağı da sunar.")
    assert ("olanağıda", "olanağı da", 0.01) in [(s, t, round(c, 2)) for s, t, c in groups]


def test_word_rewrites_catches_word_swaps_inside_long_edits():
    from trgec.quality import word_rewrites

    # Gerçek düzeltmeler geçer (Türkçe karakter, bitişik/ayrı yazım, ses düşmesi).
    assert word_rewrites("cok guzel bir gun gecti", "çok güzel bir gün geçti") == []
    assert word_rewrites("Bunu kayıp ettiğimi sandım.", "Bunu kaybettiğimi sandım.") == []
    # Başka bir kelimeye geçmek yakalanır.
    assert word_rewrites("Yarın kuralım dedi.", "Yarın gönderelim dedi.") == [("kuralım", "gönderelim")]


def test_changed_word_ratio():
    from trgec.quality import changed_word_ratio

    assert changed_word_ratio("Bu bir deneme.", "Bu bir deneme.") == 0.0
    assert changed_word_ratio("cok guzel bir gun", "çok güzel bir gün") == 0.0  # iskelet aynı
    assert changed_word_ratio("Bu olanağıda var dimi", "Bu olanağı da var değil mi") == 0.5


def test_aux_and_locative_checkers_ignore_empty_and_punctuation():
    from trgec.quality import zemberek_aux_lemma, zemberek_locative_checker

    aux, loc = zemberek_aux_lemma(), zemberek_locative_checker()
    assert aux("") is None and aux("-") is None and aux("etti") == "etmek"
    assert not loc("") and not loc("--da") and loc("evde")
