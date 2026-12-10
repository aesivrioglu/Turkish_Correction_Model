from trgec.edits import token_edit_distance, token_edits
from trgec.guard import apply_char_guard, apply_guard, change_ratio, char_change_ratio


def test_token_edits_finds_replacement():
    edits = token_edits("herkez geldi", "herkes geldi")
    assert len(edits) == 1
    assert edits[0].source == ("herkez",) and edits[0].target == ("herkes",)


def test_identical_sentences_have_no_edits():
    assert token_edits("hava güzel", "hava güzel") == []
    assert token_edit_distance("hava güzel", "hava güzel") == 0


def test_split_counts_as_two_token_changes_at_most():
    assert token_edit_distance("bende geldim", "ben de geldim") == 2


def test_guard_keeps_small_changes():
    out, triggered = apply_guard("herkez geldi buraya", "herkes geldi buraya", max_ratio=0.5)
    assert out == "herkes geldi buraya" and not triggered


def test_guard_reverts_rewrites_and_empty_output():
    source = "film çok güzeldi"
    out, triggered = apply_guard(source, "bu yapım gerçekten harika bir eserdi bence", max_ratio=0.5)
    assert out == source and triggered
    assert apply_guard(source, "   ", max_ratio=0.5) == (source, True)


def test_change_ratio_is_zero_for_same_sentence():
    assert change_ratio("a b c", "a b c") == 0.0


def test_char_ratio_ignores_spelling_case_punctuation_and_abbreviations():
    assert char_change_ratio("bugun cok guzel", "Bugün çok güzel.") == 0.0
    assert char_change_ratio("İsrailmi?", "İsrail mi?") == 0.0  # token oranı burada 2,0
    assert char_change_ratio("Çok tşk.", "Çok teşekkürler.") == 0.0  # bilinen kısaltma sayılmaz


def test_char_ratio_grows_for_rewrites_truncation_and_additions():
    source = "film çok güzeldi ama sonu biraz uzundu"
    assert char_change_ratio(source, "bu yapım gerçekten harika bir eserdi bence") > 0.5
    assert char_change_ratio(source, "film") > 0.5
    assert char_change_ratio(source, source + " Size başka nasıl yardımcı olabilirim?") > 0.5


def test_char_guard_reverts_on_length_limit_and_empty_output():
    source = "herkez geldi buraya"
    assert apply_char_guard(source, "herkes geldi buraya", max_ratio=0.5) == ("herkes geldi buraya", False)
    assert apply_char_guard(source, "herkes geldi buraya", max_ratio=0.5, hit_length_limit=True) == (source, True)
    assert apply_char_guard(source, "  ", max_ratio=0.5) == (source, True)
