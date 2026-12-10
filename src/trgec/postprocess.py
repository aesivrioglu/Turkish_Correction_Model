"""Çıkarım sonrası düzeltme süzgeçleri ve iki hipotezin uzlaşması (rapor 09, rapor 10).

Model çıktısı kaynak cümleye göre token düzeyinde düzeltmelere ayrılır. Her düzeltme ayrı ayrı
tutulur ya da geri alınır; çıktı, tutulan düzeltmeler kaynağa uygulanarak yeniden kurulur. Bu
adım sistemin parçasıdır: düzeltmeleri kendi fark hesabımızla (trgec.edits) çıkarır, skorlayıcıyı
(ERRANT-TR) kullanmaz.

Üç kural var. Doğrulamada her birinin yanlış düzeltmeleri doğrulardan çok daha fazla kestiği
ölçüldü (rapor 09, bölüm 2 ve 6):

- **Uzak değişim:** Kelime harf düzeyinde çok değişmişse düzeltme geri alınır. Örnek:
  "Alışık olduğunuz -> Alışıldığınız". Bilinen sosyal medya kısaltmalarının açılımı ("slm -> Selam")
  istisnadır.
- **Geçersiz sözcük:** Düzeltmenin yeni metninde Zemberek'in çözümleyemediği bir sözcük varsa
  düzeltme geri alınır. Örnek: "paylasip -> paylaşip" (doğrusu "paylaşıp").
- **Uzlaşma:** İkinci bir hipotez verilirse (örneğin D2 ve D2-v4) yalnızca ikisinde de bulunan
  düzeltmeler tutulur.

Neden düzeltme düzeyinde: F0.5 precision'ı recall'dan 3,6-7 kat değerli sayıyor (rapor 09,
bölüm 5). Bir grup düzeltmenin precision'ı 0,8 x F0.5'in altındaysa onu yapmamak skoru artırır.
Emniyet kemeri (K14) ise bütün cümleyi geri alır; bu modül yalnızca riskli düzeltmeyi geri alır.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Callable, Optional, Sequence

from difflib import SequenceMatcher

from .edits import TokenEdit
from .text import tokenize, tr_lower

# Uzak değişim eşiği: en az 3 harf değişmiş ve değişen harf kelimenin üçte birinden fazla.
# Rapor 09'daki sınıflandırmayla aynı eşik; doğrulamada ayarlanmadı.
DISTANT_MIN_CHARS = 3
DISTANT_RATIO = 0.34

_FOLD = str.maketrans("çğıöşüâîû", "cgiosuaiu")
_NON_WORD = re.compile(r"\W", re.UNICODE)  # noktalama, kesme işareti ve boşluk
_WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)?", re.UNICODE)  # harften oluşan sözcük (kesmeli ek dahil)
_SKIP_PREFIXES = ("@", "#", "http", "www")  # kullanıcı adı, etiket ve adres sözlükte aranmaz

REASON_AGREEMENT = "uzlaşma"
REASON_DISTANT = "uzak değişim"
REASON_INVALID = "geçersiz sözcük"


def fold_key(text: str) -> str:
    """Katlanmış harf dizisi: küçük harf, Türkçe karakter ASCII'ye, noktalama ve boşluk yok ("yarin" = "Yarın").

    Hizalamada token anahtarı, emniyet kemerinde (trgec.guard) cümle anahtarı olarak kullanılır.
    """
    return _norm(text).translate(_FOLD)


def split_edits(source: str, hypothesis: str) -> list[TokenEdit]:
    """Kaynak ile hipotez arasındaki düzeltmeler, olabildiğince kelime kelime.

    Düz token karşılaştırması (trgec.edits.token_edits) art arda değişen tokenları tek bir düzeltmede
    toplar; bir cümlede hiç aynı kalan token yoksa bütün cümle tek düzeltme olur. Bu yüzden tokenlar
    önce anahtarlarına (fold_key) göre hizalanır: "yarin" ile "yarın" aynı yerde eşleşir ve aradaki her
    yazım farkı ayrı bir düzeltme olur. Eşit uzunluktaki çok tokenlı değişim de tokenlara bölünür;
    kelimeler yeniden bölünmüşse bölünmez (_resegmented). Böylece her kelime ayrı değerlendirilir ve
    iki hipotezin düzeltmeleri birbiriyle eşleşebilir. Bütün düzeltmeler uygulanırsa hipotez aynen
    geri gelir (rebuild).
    """
    src, hyp = tokenize(source), tokenize(hypothesis)
    matcher = SequenceMatcher(a=[fold_key(t) for t in src], b=[fold_key(t) for t in hyp], autojunk=False)
    out: list[TokenEdit] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        token_by_token = tag == "equal" or (
            tag == "replace" and i2 - i1 == j2 - j1 > 1 and not _resegmented(src[i1:i2], hyp[j1:j2])
        )
        if token_by_token:
            for k in range(i2 - i1):
                if src[i1 + k] != hyp[j1 + k]:
                    out.append(TokenEdit(i1 + k, i1 + k + 1, (src[i1 + k],), (hyp[j1 + k],)))
        else:
            out.append(TokenEdit(i1, i2, tuple(src[i1:i2]), tuple(hyp[j1:j2])))
    return out


def _resegmented(src: Sequence[str], hyp: Sequence[str]) -> bool:
    """Eşit uzunluktaki blok kelimelerin yeniden bölünmesi mi ("yada her hangi → ya da herhangi")?

    Öyleyse tokenlar birbirine karşılık gelmez. Blok token token bölünürse kaymış eşleşmeler çıkar
    ("her → da") ve bunlar uzak değişim sayılıp doğru düzeltme geri alınır (rapor 10, bölüm 3).
    Ölçüt: harfler birleştirilince kalan fark, token token farkların toplamının yarısından az.
    Bağımsız yazım düzeltmelerinde ("gelcem diyo → geleceğim diyor") iki fark yaklaşık eşittir.
    """
    joined = char_distance("".join(fold_key(t) for t in src), "".join(fold_key(t) for t in hyp))
    pairwise = sum(char_distance(fold_key(a), fold_key(b)) for a, b in zip(src, hyp))
    return 2 * joined < pairwise


def rebuild(source: str, edits: Sequence[TokenEdit]) -> str:
    """Seçilen düzeltmeleri kaynağa uygular. Düzeltmeler aynı kaynak cümleden çıkarılmış olmalıdır."""
    tokens = tokenize(source)
    out: list[str] = []
    pos = 0
    for edit in sorted(edits, key=lambda e: (e.start, e.end)):
        out.extend(tokens[pos:edit.start])
        out.extend(edit.target)
        pos = max(pos, edit.end)
    out.extend(tokens[pos:])
    return " ".join(out)


def _norm(text: str) -> str:
    """Harf karşılaştırması için: Türkçe küçük harf, noktalama, kesme ve boşluk yok."""
    return _NON_WORD.sub("", tr_lower(unicodedata.normalize("NFC", text)))


def char_distance(a: str, b: str) -> int:
    """Harf düzeyinde Levenshtein uzaklığı."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


@lru_cache(maxsize=1)
def social_short_forms() -> frozenset[str]:
    """Bilinen sosyal medya kısaltmaları (slm, tşk, nbr...), katlanmış biçimde.

    Liste uç durum üreticisinden gelir. Katlandığı için Türkçe karaktersiz yazılış da tanınır
    ("tsk" = "tşk").
    """
    from .edgecases import SOCIAL_ABBREVIATIONS, SOCIAL_PHRASES

    forms = {form for variants in SOCIAL_ABBREVIATIONS.values() for form in variants}
    forms |= {short for short in SOCIAL_PHRASES.values() if " " not in short}
    return frozenset(fold_key(form) for form in forms)


def expands_short_form(edit: TokenEdit, exceptions: Optional[frozenset[str]] = None) -> bool:
    """Düzeltmenin kaynağında bilinen bir kısaltma var mı ("tşk → teşekkürler")?

    Böyle bir açılım ne uzak değişim sayılır ne de emniyet kemerinin oranına girer.
    """
    forms = social_short_forms() if exceptions is None else frozenset(fold_key(f) for f in exceptions)
    return any(fold_key(token) in forms for token in edit.source)


def is_distant(edit: TokenEdit, exceptions: Optional[frozenset[str]] = None) -> bool:
    """Düzeltme bir kelimeyi harf düzeyinde çok değiştiriyor mu?

    Büyük/küçük harf, bitişik/ayrı yazım, kesme işareti, noktalama ve Türkçe karakter
    değişiklikleri uzak sayılmaz. Kaynakta bilinen bir kısaltma varsa da uzak sayılmaz.
    Kelime ekleme ve silme, kelime en az 3 harfliyse uzak sayılır.
    """
    if expands_short_form(edit, exceptions):
        return False
    a, b = _norm(" ".join(edit.source)), _norm(" ".join(edit.target))
    if a == b or a.translate(_FOLD) == b.translate(_FOLD):
        return False
    distance = char_distance(a, b)
    return distance >= DISTANT_MIN_CHARS and distance > DISTANT_RATIO * max(len(a), len(b))


def has_invalid_word(edit: TokenEdit, is_word: Callable[[str], bool]) -> bool:
    """Düzeltmenin yeni metninde sözlüğün (Zemberek) çözümleyemediği bir sözcük var mı?

    Kelimenin kendisi, küçük harfli hali ya da kesmeden önceki kökü geçerliyse sözcük geçerlidir;
    özel adlar böylece kesmeli ekleriyle de kabul edilir. Kullanıcı adı, etiket ve adres atlanır.
    """
    for token in edit.target:
        if token.startswith(_SKIP_PREFIXES):
            continue
        for word in _WORD.findall(token):
            if len(word) < 2:
                continue
            word = word.replace("’", "'")
            root = word.split("'")[0]
            if not any(is_word(w) for w in (word, tr_lower(word), root, tr_lower(root))):
                return True
    return False


@dataclass
class PostResult:
    """Son işlemin çıktısı ve geri alınan düzeltmelerin nedene göre sayısı."""

    text: str
    kept: int
    reverted: Counter = field(default_factory=Counter)


def postprocess(
    source: str,
    hypothesis: str,
    *,
    other: Optional[str] = None,
    drop_distant: bool = True,
    is_word: Optional[Callable[[str], bool]] = None,
) -> PostResult:
    """Hipotezin düzeltmelerini süzer ve kaynağa uygular.

    other verilirse önce uzlaşma uygulanır: yalnızca other'da da bulunan düzeltmeler kalır.
    is_word verilmezse geçersiz sözcük süzgeci çalışmaz (Zemberek yüklemek için word_checker()).
    Hipotez boşsa kaynak cümle döner.
    """
    if not hypothesis.strip():
        return PostResult(" ".join(tokenize(source)), 0, Counter({"boş çıktı": 1}))
    edits = split_edits(source, hypothesis)
    reverted: Counter = Counter()
    if other is not None:
        shared = set(split_edits(source, other))
        reverted[REASON_AGREEMENT] = sum(1 for edit in edits if edit not in shared)
        edits = [edit for edit in edits if edit in shared]
    kept: list[TokenEdit] = []
    for edit in edits:
        if drop_distant and is_distant(edit):
            reverted[REASON_DISTANT] += 1
        elif is_word is not None and has_invalid_word(edit, is_word):
            reverted[REASON_INVALID] += 1
        else:
            kept.append(edit)
    return PostResult(rebuild(source, kept), len(kept), +reverted)


def word_checker() -> Callable[[str], bool]:
    """Zemberek'in sözcük denetleyicisi (ilk çağrıda yaklaşık 5 sn yüklenir)."""
    from .quality import zemberek_word_checker

    return zemberek_word_checker()
