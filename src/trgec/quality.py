"""Eğitim hedeflerinin temizliğini denetleyen kurallar.

Neden: OSCAR GEC'in hedefleri kısmen düzeltilmiş. Hedefte kalan bir hata modele
"bu doğru" diye öğretilir; hatasız örneklerde (K27) etkisi doğrudandır.

target_flags bir cümlede şüpheli gördüğü durumların adlarını döndürür. Kurallar
bilerek dardır: yalnızca bağlama bakmadan söylenebilen hatalar aranır. 'sure'
(süre) gibi sözlükte bulunan ama yerinde yanlış olan kelimeler yakalanmaz; yani
buradan çıkan oran gerçek hata oranının kabaca alt sınırıdır. Öte yandan özel ad
ve yabancı kelimeler yanlışlıkla işaretlenebilir. Yalnızca iç kullanım içindir,
skor değildir.

Sözcük denetimi dışarıdan verilir (is_word). Böylece modül Zemberek'e bağlı
kalmaz; gerçek denetleyici zemberek_word_checker ile kurulur.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from functools import lru_cache
from typing import Callable

from .edits import token_edits
from .text import tr_lower

FLAG_ENCODING = "bozuk_kodlama"
FLAG_SPACING = "noktalama_bosluk"
FLAG_LOWER_START = "kucuk_harfle_baslama"
FLAG_COMMON_ERROR = "yaygin_yanlis"
FLAG_UNKNOWN = "bilinmeyen_kelime"
FLAG_PERSONAL = "kisisel_bilgi"
FLAG_ADULT = "uygunsuz_icerik"
FLAG_LETTER = "yabanci_harf"

# Windows-1254 yerine Latin-1 okunmuş metnin izleri (ý=ı, þ=ş, ð=ğ) ve çözülemeyen bayt.
_ENCODING_RE = re.compile(r"[ýþðÝÞÐ�]")
# "oldu.gaz", "buğday,gel": noktalamadan sonra boşluk yok. İki yanda en az iki harf aranır ("sav.", "T.C." takılmasın).
_SPACING_RE = re.compile(r"[a-zçğıöşü]{2}[.,!?;:]+[A-Za-zÇĞİÖŞÜçğıöşü]{2}")
_URL_RE = re.compile(r"(https?:|www\.|@|\.(?:com|net|org|tr|info|html?|php|io)\b)", re.IGNORECASE)
_PHONE_RE = re.compile(r"\b0?5\d{2}[ .-]?\d{3}[ .-]?\d{2}[ .-]?\d{2}\b")
_EMAIL_RE = re.compile(r"\b[\w.]+@[\w.]+\.\w+\b")
_ADULT_RE = re.compile(r"\b(porno|sikiş|sikis|sikti|sikiyor|siktir|escort|eskort|yarağ|yarrak|yarrağ|orospu|jigolo)", re.IGNORECASE)
# Türkçe metinde beklenmeyen harfler: Kiril "е", Azerice "ə" gibi. Göze aynı görünen harf modele bozuk çıktı öğretir.
_LETTERS = frozenset("abcçdefgğhıijklmnoöpqrsştuüvwxyzâîûABCÇDEFGĞHIİJKLMNOÖPQRSŞTUÜVWXYZÂÎÛ")
# Ölçü birimleri; OSCAR hedeflerinde "gr -> gör" gibi değişiklikler var.
_UNITS = frozenset("gr kg mg cm mm km tl dk sn lt ml gb mb kw hp".split())
_WORD_RE = re.compile(r"^[a-zçğıöşüâîû]{3,}$")

# Zemberek sözlüğünde bulunan ya da iki kelimeye bölünmesi gereken yaygın yanlışlar (yalnızca bağlamdan bağımsız olanlar).
COMMON_ERRORS = frozenset(
    "herkez yanlız yalnış birşey birşeyi birşeyler birşeyden herşey herşeyi herşeyin herşeyden herşeye hiçbirşey "
    "yada şuan şuanda birdaha herzaman arasıra simdi cok icin degil guzel oyle boyle soyle nasil baska butun "
    "yanliz turkce farketmez farkettim farkedilen".split()
)


def _tokens(text: str) -> list[str]:
    """Cümleyi boşluktan böler; baştaki ve sondaki noktalamayı, kesmeden sonraki eki ve adresleri atar."""
    words = []
    for token in text.split():
        if _URL_RE.search(token):
            continue
        token = re.split(r"['’`´]", token.strip(".,!?;:…\"“”()[]«»*-–'’‘"))[0]
        if token:
            words.append(token)
    return words


def unknown_words(text: str, is_word: Callable[[str], bool]) -> list[str]:
    """Sözlükte bulunmayan küçük harfli kelimeler. Büyük harfle başlayanlar (özel ad olabilir) sayılmaz."""
    return [t for t in _tokens(text) if _WORD_RE.match(t) and not is_word(t)]


def target_flags(text: str, is_word: Callable[[str], bool] | None = None) -> list[str]:
    """Cümledeki şüpheli durumların adları (boş liste: kurallar bir şey bulmadı)."""
    flags = []
    if _ENCODING_RE.search(text):
        flags.append(FLAG_ENCODING)
    if any(_SPACING_RE.search(token) for token in text.split() if not _URL_RE.search(token)):
        flags.append(FLAG_SPACING)
    first = re.search(r"[A-Za-zÇĞİÖŞÜçğıöşü]", text)
    if first and first.start() == 0 and first.group().islower():
        flags.append(FLAG_LOWER_START)
    if any(tr_lower(t) in COMMON_ERRORS for t in _tokens(text)):
        flags.append(FLAG_COMMON_ERROR)
    if is_word is not None and unknown_words(text, is_word):
        flags.append(FLAG_UNKNOWN)
    if any(ch.isalpha() and ch not in _LETTERS for ch in text):
        flags.append(FLAG_LETTER)
    if _PHONE_RE.search(text) or _EMAIL_RE.search(text):
        flags.append(FLAG_PERSONAL)
    if _ADULT_RE.search(text):
        flags.append(FLAG_ADULT)
    return flags


_FOLD = str.maketrans("çğıöşüâîû", "cgiosuaiu")


def _skeleton(tokens: tuple[str, ...]) -> str:
    """Kelimelerin harf iskeleti: küçük harf, Türkçe karaktersiz, boşluksuz ve noktalamasız."""
    return "".join(ch for ch in tr_lower("".join(tokens)).translate(_FOLD) if ch.isalnum())


def rewrites(source: str, target: str, min_similarity: float = 0.7) -> list[tuple[str, str]]:
    """Yazım düzeltmesi değil, yeniden yazma gibi görünen değişiklikler (boş liste: yok).

    Yazım düzeltmesinde kelimenin harf iskeleti büyük ölçüde aynı kalır: 'olanağıda'
    -> 'olanağı da' ve 'cok' -> 'çok' için benzerlik 1'dir. 'kuralım' -> 'gönderelim'
    gibi bir değişiklik ise başka bir kelimedir ve projenin kapsamı dışındadır
    (00_PROJE_OZETI: anlam ve üslup düzeltmesi yok). Yalnızca noktalama değişikliği sayılmaz.
    """
    found = []
    for edit in token_edits(source, target):
        a, b = _skeleton(edit.source), _skeleton(edit.target)
        if a != b and SequenceMatcher(a=a, b=b, autojunk=False).ratio() < min_similarity:
            found.append((" ".join(edit.source), " ".join(edit.target)))
    return found


def damages(source: str, target: str) -> list[tuple[str, str]]:
    """Hedefin bozduğu adresler ve ölçü birimleri: 'site.com' -> 'site.çöm', 'gr' -> 'gör'."""
    kept = set(target.split())
    found = [(token, "") for token in source.split() if _URL_RE.search(token) and token.rstrip(".,;:!?)") not in {t.rstrip(".,;:!?)") for t in kept}]
    for edit in token_edits(source, target):
        if len(edit.source) == len(edit.target):
            for a, b in zip(edit.source, edit.target):
                if a.strip(".,;:()") in _UNITS and tr_lower(b.strip(".,;:()")) not in _UNITS:
                    found.append((a, b))
    return found


def is_good_pair(source: str, target: str, is_word: Callable[[str], bool]) -> bool:
    """Hatalı eğitim örneği süzgeci: hedef işaretsiz, değişiklikler yazım düzeyinde, adres ve birim bozulmamış."""
    if source == target or target_flags(target, is_word):
        return False
    return not rewrites(source, target) and not damages(source, target)


def is_good_clean(text: str, is_word: Callable[[str], bool], min_words: int = 4) -> bool:
    """Hatasız örnek süzgeci: işaretsiz, büyük harf ya da rakamla başlayan, noktalamayla biten, yeterince uzun cümle."""
    if len(text.split()) < min_words or text[-1] not in ".!?…" or target_flags(text, is_word):
        return False
    return text[0].isdigit() or text[0].isupper()


def zemberek_word_checker() -> Callable[[str], bool]:
    """Zemberek'in biçimbilim çözümleyicisiyle kelime denetleyicisi (yaklaşık 6 sn'de yüklenir; sonuçlar önbellekte)."""
    from .errant_tr import _patch_typing_io

    _patch_typing_io()
    from zemberek import TurkishMorphology

    morphology = TurkishMorphology.create_with_defaults()

    @lru_cache(maxsize=None)
    def is_word(word: str) -> bool:
        return bool(morphology.analyze(word).is_correct())

    return is_word
