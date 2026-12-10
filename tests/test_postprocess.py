from trgec.edits import TokenEdit
from trgec.postprocess import (
    REASON_AGREEMENT,
    REASON_DISTANT,
    REASON_INVALID,
    has_invalid_word,
    is_distant,
    postprocess,
    rebuild,
    split_edits,
)


def edit(src: str, tgt: str, start: int = 0) -> TokenEdit:
    s, t = tuple(src.split()), tuple(tgt.split())
    return TokenEdit(start, start + len(s), s, t)


def test_split_edits_separates_equal_length_replacements():
    edits = split_edits("bugun cok guzel", "Bugün çok güzel")
    assert [(e.start, e.source, e.target) for e in edits] == [
        (0, ("bugun",), ("Bugün",)),
        (1, ("cok",), ("çok",)),
        (2, ("guzel",), ("güzel",)),
    ]


def test_rebuild_with_all_or_no_edits():
    source, hypothesis = "bende yarin gelcem", "Ben de yarın geleceğim"
    edits = split_edits(source, hypothesis)
    assert rebuild(source, edits) == hypothesis
    assert rebuild(source, []) == source


def test_spelling_like_changes_are_not_distant():
    assert not is_distant(edit("diyo", "diyor"), frozenset())
    assert not is_distant(edit("cok", "çok"), frozenset())  # Türkçe karakter
    assert not is_distant(edit("ankara", "Ankara"), frozenset())  # büyük harf
    assert not is_distant(edit("birşey", "bir şey"), frozenset())  # bitişik/ayrı
    assert not is_distant(edit("Ankarada", "Ankara'da"), frozenset())  # kesme
    assert not is_distant(edit("geldim", "geldim."), frozenset())  # noktalama


def test_word_substitutions_and_long_insertions_are_distant():
    assert is_distant(edit("övmüyorum", "seviyorum"), frozenset())
    assert is_distant(TokenEdit(2, 2, (), ("değil",)), frozenset())


def test_known_abbreviation_expansion_is_not_distant():
    assert is_distant(edit("tşk", "teşekkürler"), frozenset())
    assert not is_distant(edit("tşk", "teşekkürler"), frozenset({"tşk"}))
    assert not is_distant(edit("slm", "Selam"))  # varsayılan liste uç durum üreticisinden
    assert not is_distant(edit("tsk", "teşekkürler"))  # Türkçe karaktersiz yazılış da tanınır


def test_invalid_word_check_uses_lowercase_and_apostrophe_root():
    words = {"paylaşıp", "ankara", "selam"}
    is_word = words.__contains__
    assert has_invalid_word(edit("paylasip", "paylaşip"), is_word)
    assert not has_invalid_word(edit("paylasip", "Paylaşıp"), is_word)
    assert not has_invalid_word(edit("ankarada", "Ankara'da"), is_word)
    assert not has_invalid_word(edit("x", "@kullanici"), is_word)


def test_postprocess_reverts_only_risky_edits():
    is_word = {"ben", "de", "yarın", "geleceğim", "seviyorum"}.__contains__
    result = postprocess("bende yarin gelcem övmüyorum", "Ben de yarın geleceğim seviyorum", is_word=is_word)
    assert result.reverted[REASON_DISTANT] == 1  # övmüyorum -> seviyorum
    assert result.text.endswith("övmüyorum")
    assert result.text.startswith("Ben de yarın geleceğim")
    result = postprocess("paylasip geldi", "paylaşip geldi", is_word={"geldi", "paylaşıp"}.__contains__)
    assert result.reverted[REASON_INVALID] == 1 and result.text == "paylasip geldi"


def test_agreement_keeps_shared_edits_only():
    source = "bugun cok yoruldum"
    a = "Bugün çok yoruldum."
    b = "Bugün çok yoruldum"
    result = postprocess(source, a, other=b, drop_distant=False)
    assert result.text == "Bugün çok yoruldum"
    assert result.reverted[REASON_AGREEMENT] == 1


def test_empty_hypothesis_returns_source():
    assert postprocess("hava güzel", "   ").text == "hava güzel"


def test_split_edits_aligns_words_whose_spelling_changed():
    # Hiç aynı kalan token yok; anahtar hizalaması yine de kelime kelime düzeltme çıkarır.
    edits = split_edits("bende yarin gelcem", "Ben de yarın geleceğim")
    assert [(e.source, e.target) for e in edits] == [
        (("bende",), ("Ben", "de")),
        (("yarin",), ("yarın",)),
        (("gelcem",), ("geleceğim",)),
    ]


def test_split_edits_keeps_resegmented_blocks_together():
    # Kelimeler yeniden bölünmüş; token token bölmek "her -> da" gibi kaymış, uzak görünen düzeltme üretirdi.
    edits = split_edits("yada her hangi bir", "ya da herhangi bir")
    assert [(e.source, e.target) for e in edits] == [(("yada", "her", "hangi"), ("ya", "da", "herhangi"))]
    assert not is_distant(edits[0], frozenset())
    edits = split_edits("Bir kaç kez'de muhabbir", "Birkaç kez de muhabir")  # yeniden bölme + yazım
    assert len(edits) == 1 and not is_distant(edits[0], frozenset())
    # Bağımsız yazım düzeltmeleri yine kelime kelime ayrılır.
    assert len(split_edits("gelcem diyo", "geleceğim diyor")) == 2


def test_zemberek_word_checker_rejects_half_restored_word():
    from trgec.postprocess import word_checker

    is_word = word_checker()
    assert is_word("paylaşıp") and not is_word("paylaşip")
