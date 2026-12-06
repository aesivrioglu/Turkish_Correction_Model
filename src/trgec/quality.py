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


@lru_cache(maxsize=200_000)
def _word_skeleton(word: str) -> str:
    return _skeleton((word,))


@lru_cache(maxsize=200_000)
def _distance(a: str, b: str) -> float:
    """Normalleştirilmiş harf uzaklığı (Levenshtein / uzun olanın boyu): 0 aynı, 1 tamamen farklı."""
    if a == b:
        return 0.0
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[-1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1] / max(len(a), len(b), 1)


_GROUPS = ((1, 1), (2, 1), (1, 2), (3, 1), (1, 3), (1, 0), (0, 1))


def align_words(source: str, target: str, window: int = 6) -> list[tuple[str, str, float]]:
    """Kaynak ve hedef sözcüklerini hizalar: [(kaynak grup, hedef grup, maliyet)].

    Gruplar 1-1, 2-1, 1-2, 3-1 ve 1-3 sözcüklüdür; böylece 'olanağıda' -> 'olanağı da' bir
    grup olur. Grubun maliyeti iki tarafın harf iskeletleri arasındaki uzaklıktır (Türkçe
    karakter ve noktalama farkı sayılmaz). Karşılığı olmayan sözcüğün maliyeti 1'dir.
    Yalnızca noktalamadan oluşan sözcükler hizalamaya girmez.
    """
    a = [w for w in source.split() if _word_skeleton(w)]
    b = [w for w in target.split() if _word_skeleton(w)]
    n, m = len(a), len(b)
    inf = float("inf")
    cost = [[inf] * (m + 1) for _ in range(n + 1)]
    back: list[list[tuple[int, int, float] | None]] = [[None] * (m + 1) for _ in range(n + 1)]
    cost[0][0] = 0.0
    band = window + abs(n - m)
    for i in range(n + 1):
        for j in range(max(0, i - band), min(m, i + band) + 1):
            for di, dj in _GROUPS:
                if i < di or j < dj or cost[i - di][j - dj] == inf:
                    continue
                if di and dj:
                    left = "".join(_word_skeleton(w) for w in a[i - di : i])
                    right = "".join(_word_skeleton(w) for w in b[j - dj : j])
                    c = _distance(left, right) + 0.01 * (di + dj - 2)  # eşit maliyette küçük grup tercih edilir
                else:
                    c = 1.0
                if cost[i - di][j - dj] + c < cost[i][j]:
                    cost[i][j] = cost[i - di][j - dj] + c
                    back[i][j] = (di, dj, c)
    groups = []
    i, j = n, m
    while (i or j) and back[i][j]:
        di, dj, c = back[i][j]
        groups.append((" ".join(a[i - di : i]), " ".join(b[j - dj : j]), c))
        i, j = i - di, j - dj
    return groups[::-1]


def word_rewrites(source: str, target: str, threshold: float = 0.4) -> list[tuple[str, str]]:
    """Sözcük düzeyinde yeniden yazma gibi görünen gruplar (boş liste: yok).

    rewrites() blok düzeyinde bakar: uzun bir değişiklik bloğunun içindeki tek bir kelime
    değişimini kaçırır (rapor 04, 8.4). Burada her sözcük grubu ayrı ayrı ölçülür;
    eşik 0,4 'kayıp ettiğimi' -> 'kaybettim' gibi gerçek düzeltmeleri geçirir,
    'kuralım' -> 'gönderelim' gibi başka bir kelimeyi yakalar.
    """
    return [(s, t) for s, t, c in align_words(source, target) if c > threshold]


def _ratio(groups: list[tuple[str, str, float]]) -> float:
    total = sum(len(s.split()) for s, _, _ in groups)
    changed = sum(len(s.split()) or 1 for s, t, c in groups if c > 0)
    return changed / max(total, 1)


def changed_word_ratio(source: str, target: str) -> float:
    """Kaynak sözcüklerinden değişenlerin oranı (0: hiç değişmemiş). Düzeltme yoğunluğunun ölçüsü.

    Türkçe karakter ve noktalama farkı değişiklik sayılmaz (harf iskeleti aynı kalır).
    """
    return _ratio(align_words(source, target))


def edit_profile(source: str, target: str, threshold: float = 0.4) -> tuple[list[tuple[str, str]], float]:
    """Tek hizalamayla (yeniden yazma grupları, değişen sözcük oranı); süzgeçte iki işlevi ayrı çağırmaktan hızlı."""
    groups = align_words(source, target)
    return [(s, t) for s, t, c in groups if c > threshold], _ratio(groups)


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


@lru_cache(maxsize=1)
def _zemberek_morphology():
    """Zemberek'in biçimbilim çözümleyicisi; bir kez yüklenir (yaklaşık 6 sn)."""
    from .errant_tr import _patch_typing_io

    _patch_typing_io()
    from zemberek import TurkishMorphology

    return TurkishMorphology.create_with_defaults()


def zemberek_word_checker() -> Callable[[str], bool]:
    """Zemberek'in biçimbilim çözümleyicisiyle kelime denetleyicisi (sonuçlar önbellekte)."""
    morphology = _zemberek_morphology()

    @lru_cache(maxsize=None)
    def is_word(word: str) -> bool:
        return bool(morphology.analyze(word).is_correct())

    return is_word


# Çekimli yüklemin son çekim grubundaki zaman, kip ve ek eylem ekleri (Zemberek etiketleri).
_FINITE_TAGS = re.compile(r":(Past|Narr|Prog1|Prog2|Fut|Aor|Cop|Neces|Cond|Desr|Opt)\b")
# Tek başına yüklem olabilen ad ve sıfatlar: "Param yok.", "Su mevcut."
_PREDICATE_WORDS = frozenset({"var", "yok", "değil", "mevcut", "lazım", "gerek"})


def zemberek_predicate_checker() -> Callable[[str], bool]:
    """Sözcük çekimli bir yüklem olabilir mi (okudum, koymuşlar, maddeydi, var)?

    Cümle sınırı hatası üretirken kullanılır: Türkçe cümle çoğunlukla yüklemle biter; ilk cümle
    yüklemle bitmiyorsa sınır silindiğinde iki cümle tek cümle gibi okunabilir (maddeydi. Ya da ...).
    Sıfat-fiil ve zarf-fiil (gelen, giderken) yüklem sayılmaz.
    """
    morphology = _zemberek_morphology()

    @lru_cache(maxsize=None)
    def is_predicate(word: str) -> bool:
        lower = tr_lower(word)
        if lower in _PREDICATE_WORDS:
            return True
        for analysis in morphology.analyze(lower):
            last = analysis.format_string().split("|")[-1]
            if any(f"→{pos}" in last for pos in ("Noun", "Adj", "Adv")):
                continue
            if (":Verb" in last or "→Verb" in last) and _FINITE_TAGS.search(last):
                return True
        return False

    return is_predicate


# Yardımcı fiillerin Zemberek'teki sözlük biçimleri; edilgen ve dönüşlü biçimler de sayılır.
_AUX_LEMMAS = {"etmek": "etmek", "edilmek": "etmek", "olmak": "olmak", "olunmak": "olmak"}


def zemberek_aux_lemma() -> Callable[[str], str | None]:
    """Sözcük etmek ya da olmak yardımcı fiilinin bir çekimi mi (etti, edecek, edildi, oldu, olan)?

    v4'teki yardımcı fiil kategorisi için (rapor 08). Döndürülen değer "etmek", "olmak" ya da None.
    "etki", "etek", "oluş" gibi kendi kökü olan sözcükler yardımcı fiil sayılmaz.
    """
    morphology = _zemberek_morphology()

    @lru_cache(maxsize=None)
    def aux_lemma(word: str) -> str | None:
        if not word.isalpha():  # boş ya da noktalama: Zemberek boş sözcükte hata veriyor
            return None
        for analysis in morphology.analyze(tr_lower(word)):
            lemma = analysis.format_string()[1:].split(":", 1)[0]
            if lemma in _AUX_LEMMAS:
                return _AUX_LEMMAS[lemma]
        return None

    return aux_lemma


_PERSON_RE = re.compile(r"A[123](?:sg|pl)")


def zemberek_verb_info() -> Callable[[str], tuple[frozenset[str], frozenset[str]]]:
    """Sözcüğün yüklem olarak kişi ekleri ve fiil kökleri: geliyorum -> ({A1sg}, {gel}).

    v4 ek kategorisi zamir + de/da için (K32 ek notu): "ben de geliyorum" bağlaçtır, çünkü yüklemin
    kişi eki zamirle uyuyor; "oda" ancak yüklem canlı bir özne istiyorsa "o da" olmalıdır (o da geldi).
    Kişi eki, çözümlemede son "Verb" parçasından sonra aranır: öğrenciyim -> A1sg (ad + ek-fiil).
    Yalnızca çekimli biçimler sayılır: fiilden sonra ad, sıfat ya da zarf türeyen çözümlemeler
    (yapmak, edip, geldiği) yüklem değildir.
    """
    morphology = _zemberek_morphology()

    @lru_cache(maxsize=None)
    def verb_info(word: str) -> tuple[frozenset[str], frozenset[str]]:
        if not word.isalpha():
            return frozenset(), frozenset()
        persons, lemmas = set(), set()
        for analysis in morphology.analyze(tr_lower(word)):
            text = analysis.format_string()
            if "Verb" not in text:
                continue
            tail = text[text.rfind("Verb"):]
            if "→" in tail:  # çekimsiz: fiilden ad, sıfat ya da zarf türemiş (yapmak, edip, geldiği)
                continue
            persons.update(_PERSON_RE.findall(tail))
            head = text[1:].split("]", 1)[0]  # "gelmek:Verb"
            if head.endswith(":Verb"):
                lemma = head[: -len(":Verb")]
                lemmas.add(lemma[:-3] if lemma.endswith(("mek", "mak")) else lemma)
        return frozenset(persons), frozenset(lemmas)

    return verb_info


def zemberek_locative_checker() -> Callable[[str], bool]:
    """Sözcük bulunma ekiyle bitiyor mu (evde, seferde, Çanakkale'de)? v4'teki de/da dokunulmaz örnekleri için."""
    morphology = _zemberek_morphology()

    @lru_cache(maxsize=None)
    def is_locative(word: str) -> bool:
        if not re.search(r"[dt][ae]$", word) or not word.replace("'", "").replace("’", "").isalpha():
            return False
        return any(analysis.format_string().endswith(("de:Loc", "da:Loc", "te:Loc", "ta:Loc")) for analysis in morphology.analyze(word))

    return is_locative
