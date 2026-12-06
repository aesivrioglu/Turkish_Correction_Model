"""Türkçe yazımın uç durumları (K30): TDK'ye göre hedef normalleştirme ve kurala dayalı hata üretimi.

Kaynak: TDK Yazım Kılavuzu, "Yazım Kuralları" sayfaları (tdk.gov.tr/icerik/yazim-kurallari/,
2026-12-03'te okundu). Kelime listeleri TDK Güncel Türkçe Sözlük'le (sozluk.gov.tr) doğrulandı.
Gerekçe, ölçümler ve bilinçli olarak dışarıda bırakılanlar: docs/raporlar/05_uc_durum_verisi.md.

Modül iki iş yapar.

1. tdk_normalize: Eğitim hedeflerindeki, bağlama bakmadan kesin söylenebilen TDK aykırılıklarını
   düzeltir. Örnek: kurum adlarına gelen ek kesmeyle ayrılmaz ("Bakanlığı'nın" -> "Bakanlığının").
   Neden gerekli: GECTurk'ün hedeflerinde bu biçim TDK'ye uygun biçimden 20 kat sık. Hedefler
   düzeltilmezse model aynı şeyi bir örnekte "doğru", uç durum verisinde "yanlış" diye görür.

2. Hata üreticiler (FINDERS): Temiz bir "taşıyıcı" cümlede bir kuralın doğru örneğini bulur ve
   onun yanlış biçimlerini önerir. Eğitim örneğinin kaynağı bozulmuş cümle, hedefi taşıyıcının
   kendisidir; hatayı biz eklediğimiz için doğru cevap kesindir.

Cümle boşluktan sözcüklere bölünür. Her sözcüğün baştaki ve sondaki noktalaması ayrılır
(split_token); kurallar yalnızca çekirdeğe bakar, noktalama yerinde kalır. Bir cümleye birden
çok hata eklenebilir; değişen sözcükler kilitlenir, ikinci hata başka bir yere düşer (Draft).
"""

from __future__ import annotations

import random
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable

from .text import tr_lower, tr_upper

# --- Ses bilgisi --------------------------------------------------------------------------------

VOWELS = "aeıioöuüâîû"
FRONT_VOWELS = "eiöüî"            # â ve û kalın sayılır: kâr-ı, mahkûm-u
ROUNDED_VOWELS = "oöuüû"
HARD_CONSONANTS = "çfhkpsşt"     # "fıstıkçı şahap": bunlardan sonra -de/-den -te/-ten olur
_TO_BACK = str.maketrans("eiöü", "aıou")
_TO_FRONT = str.maketrans("aıou", "eiöü")
_LOWER = "a-zçğıöşüâîû"
_UPPER = "A-ZÇĞİÖŞÜÂÎÛ"
_APOSTROPHES = "'’"


def last_vowel(word: str) -> str | None:
    for ch in reversed(tr_lower(word)):
        if ch in VOWELS:
            return ch
    return None


def is_front(vowel: str) -> bool:
    return vowel in FRONT_VOWELS


def high_vowel_after(vowel: str) -> str:
    """Dar ünlü uyumu: a/ı -> ı, e/i -> i, o/u -> u, ö/ü -> ü."""
    front, rounded = is_front(vowel), vowel in ROUNDED_VOWELS
    return {(False, False): "ı", (True, False): "i", (False, True): "u", (True, True): "ü"}[(front, rounded)]


def reharmonize(suffix: str, previous: str) -> str:
    """Ekin ünlülerini, önündeki ünlüye göre yeniden uyumlar (büyük ve küçük ünlü uyumu)."""
    out = []
    for ch in suffix:
        if ch in "ıiuü":
            ch = high_vowel_after(previous)
            previous = ch
        elif ch in "ae":
            ch = "e" if is_front(previous) else "a"
            previous = ch
        elif ch in VOWELS:
            previous = ch
        out.append(ch)
    return "".join(out)


def match_case(model: str, word: str) -> str:
    """word'ü model'in büyük harf düzenine uydurur (yalnızca ilk harf ya da tamamı)."""
    if model.isupper() and len(model) > 1:
        return tr_upper(word)
    if model[:1].isupper():
        return tr_upper(word[:1]) + word[1:]
    return word


# --- Sözcük bölme ve taslak --------------------------------------------------------------------

_LEAD = "\"“‘«([{"
_TRAIL = ".,;:!?…\"”»)]}"


def split_token(token: str) -> tuple[str, str, str]:
    """('"', 'Ankara'ya', '.') gibi: baştaki noktalama, çekirdek, sondaki noktalama."""
    i = 0
    while i < len(token) and token[i] in _LEAD:
        i += 1
    j = len(token)
    while j > i and token[j - 1] in _TRAIL:
        j -= 1
    return token[:i], token[i:j], token[j:]


@dataclass(frozen=True)
class Change:
    """Taşıyıcıya eklenen bir hata: doğru biçim (before) yerine yanlış biçim (after)."""

    category: str
    before: str
    after: str


@dataclass
class Draft:
    """Bozulmakta olan cümle: sözcükler, kilitli sözcükler (zaten değiştirilmiş) ve eklenen hatalar."""

    tokens: list[str]
    locked: list[bool] = field(default_factory=list)
    changes: list[Change] = field(default_factory=list)

    @classmethod
    def of(cls, sentence: str) -> "Draft":
        tokens = sentence.split()
        return cls(tokens, [False] * len(tokens))

    def is_free(self, start: int, end: int) -> bool:
        return 0 <= start < end <= len(self.tokens) and not any(self.locked[start:end])

    def replace(self, start: int, end: int, new_tokens: list[str], category: str) -> None:
        before = " ".join(self.tokens[start:end])
        self.tokens[start:end] = new_tokens
        self.locked[start:end] = [True] * len(new_tokens)
        self.changes.append(Change(category, before, " ".join(new_tokens)))

    def text(self) -> str:
        return " ".join(self.tokens)


# Aday: (başlangıç, bitiş, [yanlış biçim seçenekleri]); her seçenek yeni sözcük listesidir.
Candidate = tuple[int, int, list[list[str]]]


@dataclass
class Context:
    """Üreticilerin ortak bilgisi.

    is_word: sözcük denetleyicisi (Zemberek). Üretilen yanlış biçimin gerçekten yanlış olduğunu
             denetler: "hali" -> "halı" gibi geçerli başka bir kelimeye dönüşen hata üretilmez.
    proper_stems: havuzda kesmeyle ek almış özel adlar ("Ankara", "Türk"); "Ankaralı" gibi
             yapım ekli biçimlerin özel addan türediğini anlamak için.
    is_predicate: sözcük çekimli bir yüklem olabilir mi (Zemberek); cümle sınırı hatası yalnızca
             yüklemle biten cümlelerden sonra üretilir. Verilmezse her sözcük kabul edilir.
    """

    is_word: Callable[[str], bool]
    proper_stems: frozenset[str] = frozenset()
    is_predicate: Callable[[str], bool] = lambda word: True
    # v4 (rapor 08): sözcük etmek ya da olmak yardımcı fiilinin çekimiyse "etmek"/"olmak", değilse None.
    # Verilmezse yardımcı fiil kategorisi aday bulmaz.
    aux_lemma: Callable[[str], str | None] = lambda word: None
    # v4 ek (K32 ek notu): sözcüğün yüklem olarak kişi ekleri ve fiil kökleri (geliyorum -> {A1sg}, {gel}).
    # Verilmezse zamir + de/da kategorisi yalnızca bu/şu için aday bulur.
    verb_info: Callable[[str], tuple[frozenset[str], frozenset[str]]] = lambda word: (frozenset(), frozenset())


# --- Sözcük listeleri (TDK kılavuzu ve sözlükle doğrulandı; rapor 05) -----------------------------

# Kurum, kuruluş, kurul ve iş yeri adlarına gelen ekler kesmeyle ayrılmaz (TDK, Kesme İşareti, uyarı).
# "Birliği" bilerek yok: TDK "Avrupa Birliği'ne" yazıyor; birlik adı devlet de olabiliyor.
INSTITUTION_HEADS = (
    "Kurumu", "Bakanlığı", "Üniversitesi", "Meclisi", "Bankası", "Belediyesi", "Derneği", "Vakfı",
    "Başkanlığı", "Müdürlüğü", "Federasyonu", "Kulübü", "Partisi", "Kurulu", "Mahkemesi", "Fakültesi",
    "Lisesi", "Hastanesi", "Odası", "Şirketi", "Sendikası", "Enstitüsü", "Ajansı", "Konseyi",
    "Cemiyeti", "Örgütü", "Teşkilatı", "Komisyonu", "Konfederasyonu", "Borsası", "Akademisi", "Kütüphanesi",
    "Valiliği", "Kaymakamlığı", "Rektörlüğü", "Dekanlığı", "Komutanlığı", "Savcılığı", "Koleji", "Okulu",
    "Cumhurbaşkanlığı", "Başbakanlığı",
)
# Asıl kurum kastedilen tek sözcükler (TDK, Büyük Harfler 20): "Meclis yeni döneme..." -> Meclise, Bakanlığa.
INSTITUTION_WORDS = ("Meclis", "Bakanlık", "Başbakanlık", "Rektörlük", "Valilik", "Kaymakamlık", "Kurum", "Kurul")
# Kurum adının son sözcüğü iyelik ekiyle biter; çekim eki kaynaştırma ünsüzüyle (n, y) başlar: Kurumu-na, Kurumu-yla.
_INST_APOS_RE = re.compile(rf"\b({'|'.join(INSTITUTION_HEADS)})[{_APOSTROPHES}]([ny][{_LOWER}]+)")
_INST_WORD_RE = re.compile(rf"^({'|'.join(INSTITUTION_HEADS)})([ny][{_LOWER}]+)$")
_INST_BARE_APOS_RE = re.compile(rf"\b({'|'.join(INSTITUTION_WORDS)})[{_APOSTROPHES}]([{_LOWER}]+)")


def _join_bare_institution(m: re.Match) -> str:
    """Meclis'e -> Meclise; Bakanlık'a -> Bakanlığa (TDK, Kesme İşareti, uyarı: Başbakanlığa)."""
    word, suffix = m.group(1), m.group(2)
    if word.endswith("k") and suffix[0] in VOWELS:
        word = word[:-1] + "ğ"
    return word + suffix


def is_institution_like(stem: str) -> bool:
    """Kesmeyle ek alması TDK'ye göre yanlış olabilecek kurum adı sözcüğü mü (Bakanlığı, Meclis, Valiliği)?"""
    return stem in INSTITUTION_HEADS or stem in INSTITUTION_WORDS or bool(re.search(r"(lığı|liği|luğu|lüğü)$", stem))

# Dil adlarına gelen ekler kesmeyle ayrılmaz: Türkçenin, Türkçede (TDK, Kesme İşareti, uyarı).
LANGUAGES = (
    "Türkçe", "İngilizce", "Almanca", "Fransızca", "Arapça", "Rusça", "Farsça", "Kürtçe", "İtalyanca",
    "İspanyolca", "Japonca", "Çince", "Yunanca", "Latince", "Ermenice", "Korece", "Portekizce", "Osmanlıca",
)
NATIONS = ("Türk", "Alman", "İngiliz", "Fransız", "Rus", "Arap", "Japon", "Kürt", "Yunan", "Ermeni", "Amerikalı", "Avrupalı")

# Çok sözcüklü adların büyük harfle başlayan ikinci öğesi (TDK, Büyük Harfler C.2, C.14, C.15, C.16; 2026-12-04).
# Kişi adından sonraki unvanlar: Mustafa Efendi, Zeynep Hanım, Erol Bey. Akrabalık adları (teyze, abla)
# bilerek yok: TDK onları küçük yazar (Ayşe teyzemin).
TITLE_HEADS = ("Bey", "Hanım", "Efendi", "Paşa")
# Yer adlarında tür bildiren ikinci isim (Van Gölü, Ege Denizi), mahalle-cadde-sokak adları ve yapı adları.
# "il, ilçe, köy, belde" bilerek yok: TDK "Konya ili, Taflan köyü" diye küçük yazar.
PLACE_HEADS = (
    "Dağı", "Dağları", "Gölü", "Denizi", "Nehri", "Irmağı", "Boğazı", "Körfezi", "Kanalı", "Geçidi",
    "Yarımadası", "Adası", "Ovası", "Yaylası", "Yakası", "Mahallesi", "Meydanı", "Bulvarı", "Caddesi",
    "Sokağı", "Sarayı", "Köşkü", "Kalesi", "Köprüsü", "Kulesi", "Anıtı", "Camii",
)
_LANG_APOS_RE = re.compile(rf"\b({'|'.join(LANGUAGES)})[{_APOSTROPHES}]([{_LOWER}]+)")
_LANG_WORD_RE = re.compile(rf"^({'|'.join(LANGUAGES)})([{_LOWER}]+)$")

# Özel adlara gelen yapım ekleri ve çokluk eki kesmeyle ayrılmaz: Ankaralı, Türkler, Atatürkçü.
# "-ca/-ce" bilerek yok: eşitlik eki gibi de kullanılıyor ("Ali'ce").
_DERIV = r"(?:l[ıiuü]k|l[ıiuü]|c[ıiuü]|ç[ıiuü]|l[ae]r)"
_DERIV_APOS_RE = re.compile(rf"\b([{_UPPER}][{_LOWER}]+)[{_APOSTROPHES}]({_DERIV}[{_LOWER}]*)")
_DERIV_EXCLUDE = frozenset({"No"})  # TDK: No.lu

MONTHS = ("Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran", "Temmuz", "Ağustos", "Eylül", "Ekim", "Kasım", "Aralık")

# Ayrı yazılan birleşikler ve sık bitişik yazılan sözler (TDK, Ayrı Yazılan Birleşik Kelimeler; sözlükte ayrı madde).
# Anahtar: bitişik (yanlış) biçim; değer: ayrı (doğru) biçim.
JOINED_TO_SEPARATE = {
    "herşey": "her şey", "birşey": "bir şey", "hiçbirşey": "hiçbir şey", "pekçok": "pek çok",
    "hiçkimse": "hiç kimse", "yanısıra": "yanı sıra", "haftasonu": "hafta sonu", "haftaiçi": "hafta içi",
    "yurtdışı": "yurt dışı", "yurtiçi": "yurt içi", "yasadışı": "yasa dışı", "olağandışı": "olağan dışı",
    "geceyarısı": "gece yarısı", "önyargı": "ön yargı", "herzaman": "her zaman",
}
def _alternation(words) -> str:
    """Sözcüklerin küçük ve ilk harfi büyük biçimleri; uzun olan önce.

    re.IGNORECASE bilerek kullanılmıyor: Python onunla 'ı' ile 'i'yi aynı sayıyor ve
    'eşkiya' kalıbı doğru yazılmış 'eşkıya'yı da yakalıyor.
    """
    forms = {w for word in words for w in (word, tr_upper(word[:1]) + word[1:])}
    return "|".join(re.escape(w) for w in sorted(forms, key=len, reverse=True))


_JOINED_RE = re.compile(rf"(?<![{_LOWER}{_UPPER}])({_alternation(JOINED_TO_SEPARATE)})([{_LOWER}]*)")

# Sık yanlış yazılan kelimeler: doğru -> yanlış. Doğru biçim sözlükte var, yanlış biçim yok (sozluk.gov.tr,
# 2026-12-03). Yanlış biçimi sözlükte madde olarak bulunanlar çıkarıldı: makina, mütevazi, atelye, ahçı ve
# başka anlamlı bir kelime olan taktir.
COMMON_MISSPELLINGS = {
    "herkes": "herkez", "yanlış": "yalnış", "yalnız": "yanlız", "yalnızca": "yanlızca", "orijinal": "orjinal",
    "şoför": "şöför", "eşofman": "eşortman", "sürpriz": "süpriz", "laboratuvar": "labaratuvar",
    "antrenman": "antreman", "egzersiz": "egsersiz", "egzoz": "egsoz", "kılavuz": "klavuz", "tıraş": "traş",
    "şarj": "şarz", "pardösü": "pardesü", "kuaför": "kuafför", "bisküvi": "büsküvi", "pantolon": "pantalon",
    "itibarıyla": "itibariyle", "maalesef": "malesef", "entelektüel": "entellektüel",
    "profesyonel": "profosyonel", "tespit": "tesbit", "zarafet": "zerafet", "meyve": "meyva", "eşkıya": "eşkiya",
    "maydanoz": "maydonoz", "çikolata": "çukulata", "kurdele": "kurdela", "ambulans": "ambülans",
    "psikoloji": "pisikoloji", "matematik": "matamatik", "muhtemelen": "muhtemalen", "şampiyon": "şampion",
    "eczane": "eczahane", "hastane": "hastahane", "kahvaltı": "kahfaltı",
}
# Birden çok sözcüklü yanlışlar: (doğru sözcükler) -> (yanlış sözcükler)
MULTIWORD_MISSPELLINGS = {("tabii", "ki"): ("tabi", "ki"), ("birdenbire",): ("birden", "bire")}

# Son sesi ince söylenen alıntı kelimeler ince ünlülü ek alır: saat-e, kontrol-ü, kalb-i (TDK, Büyük Ünlü Uyumu).
# Değer: kelimenin ek alırken görünen gövdeleri (ünsüz değişimi dahil).
FRONT_SUFFIX_LOANWORDS = {
    "saat": ("saat",), "alkol": ("alkol",), "kontrol": ("kontrol",), "protokol": ("protokol",),
    "kabul": ("kabul",), "hakikat": ("hakikat",), "sadakat": ("sadakat",), "helal": ("helal",),
    "idrak": ("idrak",), "santral": ("santral",), "rol": ("rol",), "gol": ("gol",), "petrol": ("petrol",),
    "harf": ("harf",), "kalp": ("kalb",), "hayal": ("hayal",), "dikkat": ("dikkat",), "seyahat": ("seyahat",),
    "cemaat": ("cemaat",), "itaat": ("itaat",), "sembol": ("sembol",), "meçhul": ("meçhul",), "usul": ("usul",),
    "kabahat": ("kabahat",),
}  # Hepsinin sözlükteki ek bilgisi ince ünlülü (saat -ti, kontrol -lü, kalp -bi); futbol, model, sanat bu yüzden yok.
_LOAN_SUFFIX_START = re.compile(r"^(?:[eiöü]|l[eiü]|d[eiü]|t[eiü]|c[eiü]|ç[eiü]|s[ei]|y[eiü]|n[eiü])")

# Bitişik yazılmaması gereken ikililer (yanlış: birleşik yazmak). TDK ve sözlükte ayrı.
SEPARATE_PAIRS = (
    ("her", "şey"), ("bir", "şey"), ("hiçbir", "şey"), ("pek", "çok"), ("hiç", "kimse"), ("yanı", "sıra"),
    ("hafta", "sonu"), ("hafta", "içi"), ("yurt", "dışı"), ("yurt", "içi"), ("yasa", "dışı"),
    ("olağan", "dışı"), ("gece", "yarısı"), ("ön", "yargı"), ("her", "zaman"),
)
NUMBER_WORDS = frozenset(
    "bir iki üç dört beş altı yedi sekiz dokuz on yirmi otuz kırk elli altmış yetmiş seksen doksan yüz bin milyon milyar".split()
)
_ONES = ("", "bir", "iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz")
_TENS = ("", "on", "yirmi", "otuz", "kırk", "elli", "altmış", "yetmiş", "seksen", "doksan")
_BIG = ("", "bin", "milyon", "milyar", "trilyon")
# Üleştirme sayıları rakamla yazılmaz: 2'şer değil ikişer (TDK, Sayıların Yazılışı, 10).
DISTRIBUTIVES = {"ikişer": "2'şer", "üçer": "3'er", "dörder": "4'er", "beşer": "5'er", "altışar": "6'şar",
                 "yedişer": "7'şer", "sekizer": "8'er", "dokuzar": "9'ar"}

# Türkçe Q klavyenin harf sıraları. Alt sıralar yarım tuş sağa kayıktır: orta sıradaki j. tuşun
# üstünde üst sıranın j. ve j+1. tuşları, altında alt sıranın j-1. ve j. tuşları vardır.
# q, w, x Türkçe harf olmadığı için sırada yer tutar ama üretilmez.
_KEY_ROWS = ("qwertyuıopğü", "asdfghjklşi", "zxcvbnmöç")
_NOT_TURKISH = "qwx"
_FOLD_ASCII = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")
_TURKISH_CHARS = re.compile("[çğıöşüÇĞİÖŞÜ]")


# --- Sayıların okunuşu ---------------------------------------------------------------------------


def number_last_word(number: str) -> str | None:
    """Rakamla yazılmış sayının okunuşundaki son sözcük; ek bu sözcüğe göre uyar.

    '1990' -> 'doksan', '2023' -> 'üç', '100' -> 'yüz', '2000' -> 'bin', '17.30' -> 'otuz'
    (saat), '1.500' -> 'yüz' (binlik ayraç), '7,65' -> 'beş' (ondalık).
    """
    if "," in number:
        digits = number.rsplit(",", 1)[1]
    elif "." in number:
        groups = number.split(".")
        digits = "".join(groups) if all(len(g) == 3 for g in groups[1:]) else groups[-1]
    else:
        digits = number
    if not digits.isdigit():
        return None
    n = int(digits)
    if n == 0:
        return "sıfır"
    # Sondaki sıfır grupları: 2000 "iki bin", 1.500.000 "bir milyon beş yüz bin" -> son sözcük bin/milyon.
    level = 0
    while n % 1000 == 0:
        n //= 1000
        level += 1
    if level:
        return _BIG[level] if level < len(_BIG) else None
    r = n % 1000  # sıfır değil
    if r % 100 == 0:
        return "yüz"
    if r % 10 == 0:
        return _TENS[(r % 100) // 10]
    return _ONES[r % 10]


_LETTER_NAMES = {ch: ch.lower() + "e" for ch in "BCÇDFGĞHJKLMNPRSŞTVYZ"}
_ABBR_RE = re.compile(rf"^([BCÇDFGĞHJKLMNPRSŞTVYZ]{{2,6}})([{_APOSTROPHES}])([{_LOWER}]+)$")
_NUM_RE = re.compile(rf"^(\d+(?:[.,]\d+)*)([{_APOSTROPHES}])([{_LOWER}]+)$")
_ORDINAL_RE = re.compile(r"^(?:[ıiuü]?nc[ıiuü])$")


def _suffix_head(suffix: str) -> str:
    """Ekin uyum denetlenecek kısmı: -ki eki uyuma girmediği için ondan önceki bölüm (1990'daki -> da)."""
    m = re.match(r"^(.*?(?:d|t)[ae])ki", suffix)
    return m.group(1) if m else suffix


def fix_suffix(reading: str, suffix: str) -> str | None:
    """Okunuşa göre ekin doğru biçimi; kaynaştırma ünsüzü sorunu varsa None (düzeltilmez, kullanılmaz).

    reading: sayının ya da kısaltmanın okunuşundaki son sözcük ('üç', 'ke').
    """
    reading = tr_lower(reading)
    vowel = last_vowel(reading)
    if vowel is None or not suffix:
        return None
    ends_with_vowel = reading[-1] in VOWELS
    head, tail = _suffix_head(suffix), suffix[len(_suffix_head(suffix)):]
    first = head[0]
    # Kaynaştırma: ünlüyle biten okunuştan sonra ünlüyle başlayan ek olmaz (2'i değil 2'yi).
    if ends_with_vowel and first in VOWELS:
        return None
    if not ends_with_vowel and first in "yn" and len(head) > 1 and head[1] in VOWELS and not head.startswith("nc"):
        return None
    if _ORDINAL_RE.match(head) and ends_with_vowel == (first in VOWELS):
        return None
    if first in "dt":
        head = ("t" if reading[-1] in HARD_CONSONANTS else "d") + head[1:]
    return reharmonize(head, vowel) + tail


def _flip_vowels(suffix: str) -> str:
    """Ekin ünlülerini kalından inceye ya da inceden kalına çevirir (de -> da, nin -> nın)."""
    head, tail = _suffix_head(suffix), suffix[len(_suffix_head(suffix)):]
    vowel = next((ch for ch in head if ch in "aeıiouöü"), None)
    if vowel is None:
        return suffix
    return (head.translate(_TO_BACK) if is_front(vowel) else head.translate(_TO_FRONT)) + tail


# --- TDK normalleştirme ---------------------------------------------------------------------------


def _fix_number_token(match: re.Match) -> str:
    number, apostrophe, suffix = match.group(1), match.group(2), match.group(3)
    reading = number_last_word(number)
    fixed = fix_suffix(reading, suffix) if reading else None
    return f"{number}{apostrophe}{fixed or suffix}"


def _fix_abbr_token(match: re.Match) -> str:
    abbr, apostrophe, suffix = match.group(1), match.group(2), match.group(3)
    fixed = fix_suffix(_LETTER_NAMES[abbr[-1]], suffix)
    return f"{abbr}{apostrophe}{fixed or suffix}"


def tdk_normalize(text: str) -> tuple[str, list[str]]:
    """Hedef cümledeki kesin TDK aykırılıklarını düzeltir; (yeni metin, uygulanan kural adları) döndürür.

    Yalnızca bağlama bakmadan söylenebilen durumlar düzeltilir. Düzeltme işareti (â, î, û) bilerek
    dışarıda: kaynaklarımız ve organik doğrulama setleri onu tutarlı kullanmıyor (rapor 05, bölüm 3).
    İşlev idempotenttir: ikinci kez uygulanınca bir şey değişmez.
    """
    applied: list[str] = []

    def sub(name: str, pattern: re.Pattern, repl, value: str) -> str:
        new = pattern.sub(repl, value)
        if new != value:
            applied.append(name)
        return new

    text = sub("kurum_kesme", _INST_APOS_RE, r"\1\2", text)
    text = sub("kurum_kesme", _INST_BARE_APOS_RE, _join_bare_institution, text)
    text = sub("dil_kesme", _LANG_APOS_RE, r"\1\2", text)
    text = sub(
        "yapim_eki_kesme",
        _DERIV_APOS_RE,
        lambda m: m.group(0) if m.group(1) in _DERIV_EXCLUDE else m.group(1) + m.group(2),
        text,
    )

    def separate(m: re.Match) -> str:
        joined, rest = m.group(1), m.group(2)
        return match_case(joined, JOINED_TO_SEPARATE[tr_lower(joined)]) + rest

    text = sub("ayri_yazim", _JOINED_RE, separate, text)
    text = sub("sira_sayisi_nokta", re.compile(rf"\b(\d+)\.([{_APOSTROPHES}][ıiuü]?nc[ıiuü])"), r"\1\2", text)
    text = sub("ki_uyumu", re.compile(r"\b(dün|bugün|öbür|Dün|Bugün|Öbür)ki\b"), r"\1kü", text)
    text = sub("tabii", re.compile(r"\b([Tt])abi ki\b"), r"\1abii ki", text)
    text = sub("sayi_eki", re.compile(rf"(?<![\w.,])(\d+(?:[.,]\d+)*)([{_APOSTROPHES}])([{_LOWER}]+)\b"), _fix_number_token, text)
    text = sub("kisaltma_eki", re.compile(rf"\b([BCÇDFGĞHJKLMNPRSŞTVYZ]{{2,6}})([{_APOSTROPHES}])([{_LOWER}]+)\b"), _fix_abbr_token, text)
    wrong_to_right = {wrong: right for right, wrong in COMMON_MISSPELLINGS.items()}
    text = sub(
        "yaygin_yanlis",
        re.compile(rf"(?<![{_LOWER}{_UPPER}])({_alternation(wrong_to_right)})(?![{_LOWER}])"),
        lambda m: match_case(m.group(1), wrong_to_right[tr_lower(m.group(1))]),
        text,
    )
    return text, applied


# --- Hata üreticiler ----------------------------------------------------------------------------
# Her bulucu (tokens, locked, ctx, rng) -> list[Candidate] imzasına sahiptir. Bulucunun aday
# bulması, cümlede o kuralın doğru bir örneği olduğu anlamına gelir; dokunulmaz örnekler de
# bu yüzden aynı bulucularla seçilir (has_feature).


def _free_cores(tokens: list[str], locked: list[bool]):
    for i, token in enumerate(tokens):
        if not locked[i]:
            lead, core, trail = split_token(token)
            if core:
                yield i, lead, core, trail


def find_kesme_eksik(tokens, locked, ctx, rng) -> list[Candidate]:
    """Özel ada gelen çekim eki kesmeyle ayrılır; hata: kesmeyi atmak (Ankara'ya -> Ankaraya).

    Yalnızca tek sözcüklü özel adlar kullanılır. Çok sözcüklü adlarda kesme TDK'ye göre bazen
    konur (Çanakkale Boğazı'nın, Kurtuluş Savaşı'nı), bazen konmaz (kurum adları); taşıyıcının
    hangisi olduğu yazımdan kesin anlaşılmaz. Kurum adı gibi görünen sözcükler de dışarıda.
    """
    out = []
    pattern = re.compile(rf"^([{_UPPER}][{_LOWER}]+)([{_APOSTROPHES}])([{_LOWER}]+)$")
    for i, lead, core, trail in _free_cores(tokens, locked):
        m = pattern.match(core)
        if not m or m.group(1) in LANGUAGES or is_institution_like(m.group(1)):
            continue
        if i > 0:  # önceki sözcük büyük harfliyse çok sözcüklü ad; cümle başında ise sıradan bir kelime değilse
            previous = split_token(tokens[i - 1])[1]
            if previous[:1].isupper():
                # İyelik ekiyle biten ad (X Pastaneleri, Y Holdingi) iş yeri ya da kurum adı olabilir: hiç kullanılmaz.
                if i > 1 or not ctx.is_word(tr_lower(previous)) or m.group(1)[-1] in "ıiuü":
                    continue
        # Organik metinde kesmesi unutulan özel adların %44'ü küçük harfle de yazılmış (rapor 06):
        # aynı sözcükte iki hata (ankaraya), bazen Türkçe karakter de yok (istanbulda -> İstanbul'da).
        plain = m.group(1) + m.group(3)
        lower = tr_lower(plain[:1]) + plain[1:]
        options = [[lead + plain + trail], [lead + plain + trail], [lead + lower + trail], [lead + lower.translate(_FOLD_ASCII) + trail]]
        out.append((i, i + 1, options))
    return out


def find_kesme_fazla(tokens, locked, ctx, rng) -> list[Candidate]:
    """Kesme konmaması gereken yere kesme koymak: kurum adı, dil adı, yapım ve çokluk eki.

    Bakanlığına -> Bakanlığı'na, Türkçede -> Türkçe'de, Ankaralı -> Ankara'lı, Türkler -> Türk'ler.
    """
    out = []
    deriv = re.compile(rf"^({_DERIV})[{_LOWER}]*$")
    for i, lead, core, trail in _free_cores(tokens, locked):
        m = _INST_WORD_RE.match(core)
        if m and i > 0 and split_token(tokens[i - 1])[1][:1].isupper():
            out.append((i, i + 1, [[lead + m.group(1) + "'" + m.group(2) + trail]]))
            continue
        m = _LANG_WORD_RE.match(core)
        if m:
            out.append((i, i + 1, [[lead + m.group(1) + "'" + m.group(2) + trail]]))
            continue
        # Cümle başındaki büyük harf özel ad göstermez; sözcüğün kendisi bir adsa (Denizli) bölünmez.
        if i > 0 and core[:1].isupper() and ctx.proper_stems and core not in ctx.proper_stems:
            for cut in range(len(core) - 1, 1, -1):
                stem, suffix = core[:cut], core[cut:]
                if stem in ctx.proper_stems and deriv.match(suffix):
                    out.append((i, i + 1, [[lead + stem + "'" + suffix + trail]]))
                    break
    return out


def find_sayi_eki(tokens, locked, ctx, rng) -> list[Candidate]:
    """Sayıya gelen ek okunuşa uyar (1990'da, 2023'te, 2'nci); hata: uyumu bozmak, kesmeyi atmak.

    Taşıyıcıdaki ek okunuşa uymuyorsa (ör. 2023'de) aday sayılmaz. Üleştirme sayıları
    yazıyla yazılır: ikişer -> 2'şer.
    """
    out = []
    for i, lead, core, trail in _free_cores(tokens, locked):
        m = _NUM_RE.match(core)
        if m:
            number, apostrophe, suffix = m.groups()
            reading = number_last_word(number)
            if reading is None or fix_suffix(reading, suffix) != suffix:
                continue
            options = []
            flipped = _flip_vowels(suffix)
            if flipped != suffix:
                options.append(number + apostrophe + flipped)
            if suffix[0] in "dt":
                options.append(number + apostrophe + ("t" if suffix[0] == "d" else "d") + suffix[1:])
            if _ORDINAL_RE.match(suffix):
                options.append(number + "." + apostrophe + suffix)
            options.append(number + suffix)
            out.append((i, i + 1, [[lead + o + trail] for o in options]))
            continue
        lower = tr_lower(core)
        if lower in DISTRIBUTIVES:
            out.append((i, i + 1, [[lead + DISTRIBUTIVES[lower] + trail]]))
    return out


def find_kisaltma_eki(tokens, locked, ctx, rng) -> list[Candidate]:
    """Harfleri tek tek okunan kısaltmaya gelen ek son harfin okunuşuna uyar: TDK'nin (ke-nin).

    Yalnızca ünlüsüz kısaltmalar kullanılır (TDK, THY, CHP); NATO gibi kelime gibi okunanların
    okunuşu yazımdan kesin çıkarılamaz. Hata: eki kalınlaştırmak (TDK'nın, THY'ya).
    """
    out = []
    for i, lead, core, trail in _free_cores(tokens, locked):
        m = _ABBR_RE.match(core)
        if not m:
            continue
        abbr, apostrophe, suffix = m.groups()
        if fix_suffix(_LETTER_NAMES[abbr[-1]], suffix) != suffix:
            continue
        flipped = _flip_vowels(suffix)
        if flipped != suffix:
            out.append((i, i + 1, [[lead + abbr + apostrophe + flipped + trail]]))
    return out


_KI_TIME_STEMS = ("yarın", "akşam", "sabah", "gece", "sonra", "önce", "şimdi", "öğle")
_KI_ATTACHED = re.compile(rf"^([{_LOWER}]{{2,}}(?:d[ae]|t[ae]|n[ıiuü]n))ki$")
_KI_PROPER = re.compile(rf"^([{_UPPER}][{_LOWER}]+[{_APOSTROPHES}](?:[{_LOWER}]*n)?(?:d[ae]|t[ae]))ki$")
_KI_HARMONY = {"dünkü": "dünki", "bugünkü": "bugünki", "öbürkü": "öbürki"}


def find_ki_eki(tokens, locked, ctx, rng) -> list[Candidate]:
    """Sıfat ve zamir yapan -ki eki bitişik yazılır ve uyuma girmez (TDK, Büyük/Küçük Ünlü Uyumu).

    Hata: eki ayırmak (evdeki -> evde ki, sonraki -> sonra ki) ya da uyuma sokmak (dünkü -> dünki).
    """
    out = []
    for i, lead, core, trail in _free_cores(tokens, locked):
        lower = tr_lower(core)
        if lower in _KI_HARMONY:
            out.append((i, i + 1, [[lead + match_case(core, _KI_HARMONY[lower]) + trail]]))
            continue
        m = _KI_PROPER.match(core)
        if m:  # Ankara'daki -> Ankara'da ki (özel ad sözlükte olmadığı için denetlenmez)
            out.append((i, i + 1, [[lead + m.group(1), "ki" + trail]]))
            continue
        stem = None
        m = _KI_ATTACHED.match(lower)
        if m:
            stem = m.group(1)
        elif lower.endswith("ki") and lower[:-2] in _KI_TIME_STEMS:
            stem = lower[:-2]
        if stem and ctx.is_word(stem):
            out.append((i, i + 1, [[lead + match_case(core, stem), "ki" + trail]]))
    return out


_MI_RE = re.compile(r"^m([ıiuü])((?:y[ıiuü]m|s[ıiuü]n|y[ıiuü]z|s[ıiuü]n[ıiuü]z|d[ıiuü]r|d[ıiuü]rl[ae]r|yd[ıiuü][mnk]?|yd[ıiuü]n[ıiuü]z|yd[ıiuü]l[ae]r|ym[ıiuü]ş|ys[ae])?)$")


def find_soru_eki(tokens, locked, ctx, rng) -> list[Candidate]:
    """Soru eki ayrı yazılır, önceki sözcüğe uyar; sonraki ekler ona bitişir (Gelecek misin?).

    Hata: ünlüsünü yanlış uyumlamak (geliyor misin) ya da kişi ekiyle birlikte bitiştirmek
    (geliyormusun). Yalın bitiştirme GECTurk'te zaten var (rule_11).
    """
    out = []
    for i, lead, core, trail in _free_cores(tokens, locked):
        if i == 0 or locked[i - 1]:
            continue
        m = _MI_RE.match(core)
        prev_lead, prev_core, prev_trail = split_token(tokens[i - 1])
        vowel = last_vowel(prev_core)
        if not m or vowel is None or prev_trail or lead:
            continue
        expected = high_vowel_after(vowel)
        if m.group(1) != expected:
            continue
        rest = m.group(2)
        options = []
        for v in "ıiuü":
            if v != expected:
                options.append([tokens[i - 1], lead + "m" + v + reharmonize(rest, v) + trail])
        if rest:
            options.append([prev_lead + prev_core + "m" + expected + rest + trail])
        out.append((i - 1, i + 1, options))
    return out


# Baştan sonra yalnızca ek gelebilir: kesmeyle (Bey'e, Gölü'nde) ya da iyelikten sonra kaynaştırma ünsüzüyle
# (Bakanlığının, Kurumuyla). "Kuruluşları" (Kurulu + şları) ve "Beyoğlu" eşleşmez.
_HEAD_RE = re.compile(rf"^({'|'.join(TITLE_HEADS + PLACE_HEADS + INSTITUTION_HEADS)})((?:[{_APOSTROPHES}][{_LOWER}]+|[nyl][{_LOWER}]*)?)$")


def find_buyuk_harf(tokens, locked, ctx, rng) -> list[Candidate]:
    """Özel ad, dil ve millet adları ve belirli tarihteki ay adı büyük harfle başlar.

    Hata: küçük yazmak (Ankara'ya -> ankara'ya, Türkçe -> türkçe, 29 Ekim -> 29 ekim).
    Çok sözcüklü adlarda ikinci öğe de büyük harfle başlar: kişi adından sonraki unvan (Zeynep
    Hanım), yer ve yapı adlarında tür bildiren isim (Van Gölü, Galata Köprüsü, Nene Hatun Caddesi)
    ve kurum adları (Ankara Üniversitesi). Hata: ikinci öğeyi küçük yazmak (Ahmet bey, Van gölü).
    Cümle başı GECTurk'te var (rule_23); burada yalnızca cümle içi.
    """
    out = []
    proper = re.compile(rf"^[{_UPPER}][{_LOWER}]+[{_APOSTROPHES}][{_LOWER}]+$")
    names = re.compile(rf"^({'|'.join(LANGUAGES + NATIONS)})([{_LOWER}]*)$")
    month = re.compile(rf"^({'|'.join(MONTHS)})([{_APOSTROPHES}][{_LOWER}]+)?$")
    for i, lead, core, trail in _free_cores(tokens, locked):
        if i == 0:
            continue
        lowered = tr_lower(core[:1]) + core[1:]
        prev_lead, prev_core, prev_trail = split_token(tokens[i - 1])
        if _HEAD_RE.match(core) and i > 1 and prev_core[:1].isupper() and not prev_trail and not lead:
            out.append((i, i + 1, [[lead + lowered + trail]]))
        elif proper.match(core) or names.match(core):
            out.append((i, i + 1, [[lead + lowered + trail]]))
        elif month.match(core) and re.fullmatch(r"\d{1,2}", tokens[i - 1]):
            out.append((i, i + 1, [[lead + lowered + trail]]))
    return out


def find_alinti_uyum(tokens, locked, ctx, rng) -> list[Candidate]:
    """Son sesi ince söylenen alıntı kelimeler ince ek alır (saate, kontrolü, kalbi).

    Hata: eki kalınlaştırmak (saata, kontrolu, kalbı). Sonuç geçerli başka bir kelimeyse
    (hali -> halı) üretilmez.
    """
    out = []
    for i, lead, core, trail in _free_cores(tokens, locked):
        lower = tr_lower(core)
        if not lower.isalpha() or not ctx.is_word(lower):  # 'Petroleum' gibi yabancı sözcükler dışarıda
            continue
        for stems in FRONT_SUFFIX_LOANWORDS.values():
            for stem in stems:
                if lower.startswith(stem) and len(lower) > len(stem):
                    suffix = lower[len(stem):]
                    if not _LOAN_SUFFIX_START.match(suffix):
                        continue
                    wrong = stem + suffix.translate(_TO_BACK)
                    if wrong != lower and not ctx.is_word(wrong):
                        out.append((i, i + 1, [[lead + match_case(core, wrong) + trail]]))
                    break
    return out


def find_yaygin_yanlis(tokens, locked, ctx, rng) -> list[Candidate]:
    """Sık yanlış yazılan kelimeler (sözlükle doğrulanmış liste): herkes -> herkez, tabii ki -> tabi ki."""
    out = []
    for i, lead, core, trail in _free_cores(tokens, locked):
        lower = tr_lower(core)
        for right, wrong in COMMON_MISSPELLINGS.items():
            if not lower.startswith(right):
                continue
            rest = lower[len(right):]
            # Ek alan biçimde yanlış kelimenin son ünlüsü farklı uyuyorsa ek de değişirdi; yalnızca yalın biçim.
            if rest and (not rest.isalpha() or len(rest) > 6 or last_vowel(right) and last_vowel(wrong) and is_front(last_vowel(right)) != is_front(last_vowel(wrong))):
                continue
            out.append((i, i + 1, [[lead + match_case(core, wrong + rest) + trail]]))
            break
    for words, wrong_words in MULTIWORD_MISSPELLINGS.items():
        n = len(words)
        for i in range(len(tokens) - n + 1):
            if any(locked[i : i + n]):
                continue
            cores = [split_token(t) for t in tokens[i : i + n]]
            if tuple(tr_lower(c[1]) for c in cores) == words and not any(c[2] for c in cores[:-1]):
                new = [match_case(cores[min(k, n - 1)][1], w) for k, w in enumerate(wrong_words)]
                new[0] = cores[0][0] + new[0]
                new[-1] = new[-1] + cores[-1][2]
                out.append((i, i + n, [new]))
    return out


def _dotless(word: str) -> str:
    """i yerine ı (klavye dili karışınca): nedir -> nedır. Büyük İ dokunulmaz."""
    return word.replace("i", "ı")


def find_turkce_karakter(tokens, locked, ctx, rng) -> list[Candidate]:
    """Türkçe karakter hataları (organik metindeki düzenlemelerin %65'i; rapor 06).

    Üç biçim:
    - tek sözcük ASCII yazılmış: geçmesini -> gecmesini;
    - bütün cümle ASCII yazılmış (organik kaynak cümlelerinin %29'unda hiç Türkçe karakter yok);
      bunun bir kısmında i'ler de ı (klavye dili karışınca: "olumcul sılahın akıbetı nedır");
    - tek sözcükte i yerine ı (Yenı, nedır), sonuç geçersiz kelimeyse.
    Bütün cümle biçimi yalnızca henüz hiçbir yer değişmemişse ve üç sözcükte Türkçe karakter varsa.
    """
    out = []
    turkish = 0
    for i, lead, core, trail in _free_cores(tokens, locked):
        if _TURKISH_CHARS.search(core):
            turkish += 1
            out.append((i, i + 1, [[lead + core.translate(_FOLD_ASCII) + trail]]))
        if "i" in core and core.isalpha() and core.islower() and len(core) >= 4 and rng.random() < 0.35:
            wrong = _dotless(core)
            if not ctx.is_word(wrong):
                out.append((i, i + 1, [[lead + wrong + trail]]))
    if turkish >= 3 and not any(locked) and rng.random() < 0.3:
        folded = [t.translate(_FOLD_ASCII) for t in tokens]
        if rng.random() < 0.3:
            folded = [_dotless(t) for t in folded]
        return [(0, len(tokens), [folded])]
    return out


def _neighbors(ch: str) -> str:
    """Bir harfin klavyedeki komşuları: aynı sırada sağı ve solu, üst ve alt sıradaki ikişer tuş."""
    for r, row in enumerate(_KEY_ROWS):
        j = row.find(ch)
        if j < 0:
            continue
        near = row[max(0, j - 1) : j] + row[j + 1 : j + 2]
        if r > 0:
            near += _KEY_ROWS[r - 1][j : j + 2]
        if r < len(_KEY_ROWS) - 1:
            near += _KEY_ROWS[r + 1][max(0, j - 1) : j + 1]
        return "".join(c for c in near if c not in _NOT_TURKISH)
    return ""


def _typos(word: str, rng: random.Random) -> list[str]:
    """Bir sözcüğün birkaç klavye hatalı biçimi: komşu tuş, harf düşmesi, ikilenme, yer değiştirme."""
    out = []
    for _ in range(6):
        k = rng.randrange(1, len(word))  # ilk harf korunur
        op = rng.choice(("komsu", "dusme", "ikilenme", "yer"))
        if op == "komsu" and _neighbors(word[k]):
            out.append(word[:k] + rng.choice(_neighbors(word[k])) + word[k + 1 :])
        elif op == "dusme":
            out.append(word[:k] + word[k + 1 :])
        elif op == "ikilenme":
            out.append(word[:k] + word[k] + word[k:])
        elif op == "yer" and k < len(word) - 1:
            out.append(word[:k] + word[k + 1] + word[k] + word[k + 2 :])
    return [w for w in dict.fromkeys(out) if w != word]


def find_klavye(tokens, locked, ctx, rng) -> list[Candidate]:
    """Klavye hatası; yalnızca küçük harfli, en az 4 harfli sözcüklerde ve sonuç geçersiz kelimeyse."""
    out = []
    for i, lead, core, trail in _free_cores(tokens, locked):
        if len(core) >= 4 and core.isalpha() and core.islower():
            options = [w for w in _typos(core, rng) if not ctx.is_word(w)]
            if options:
                out.append((i, i + 1, [[lead + w + trail] for w in options[:3]]))
    return out


_COLLOQUIAL = (
    (re.compile(rf"^([{_LOWER}]+)yorum$"), r"\1yom"),
    (re.compile(rf"^([{_LOWER}]+)yorsun$"), r"\1yon"),
    (re.compile(rf"^([{_LOWER}]+)yoruz$"), r"\1yoz"),
    (re.compile(rf"^([{_LOWER}]+)yor$"), r"\1yo"),
    (re.compile(rf"^([{_LOWER}]*[bcçdfgğhjklmnprsştvyz])acağım$"), r"\1cam"),
    (re.compile(rf"^([{_LOWER}]*[bcçdfgğhjklmnprsştvyz])eceğim$"), r"\1cem"),
    (re.compile(r"^şöyle$"), "şöle"),
    (re.compile(r"^böyle$"), "böle"),
)


def find_konusma_dili(tokens, locked, ctx, rng) -> list[Candidate]:
    """Konuşma dilini yazıya geçirmek: geliyorum -> geliyom, yapacağım -> yapcam, bir -> bi, ne yapıyorsun -> napıyorsun."""
    out, bir = [], []
    for i, lead, core, trail in _free_cores(tokens, locked):
        lower = tr_lower(core)
        for pattern, repl in _COLLOQUIAL:
            if pattern.match(lower):
                out.append((i, i + 1, [[lead + match_case(core, pattern.sub(repl, lower)) + trail]]))
                break
        else:
            nxt = i + 1 < len(tokens) and not locked[i + 1]
            if lower == "bir" and nxt and not trail:
                bir.append((i, i + 1, [[lead + match_case(core, "bi") + trail]]))
            elif lower == "ne" and nxt and not trail:
                n_lead, n_core, n_trail = split_token(tokens[i + 1])
                if not n_lead and tr_lower(n_core).startswith("yap") and len(n_core) > 4:
                    out.append((i, i + 2, [[lead + match_case(core, "n" + tr_lower(n_core)[1:]) + n_trail]]))  # yap- -> nap-
    # "bir" hemen her cümlede var; yalnızca başka aday yoksa ve o da üç cümleden birinde kullanılır (çeşitlilik için).
    return out or (bir if rng.random() < 0.3 else [])


def find_bitisik_ayri(tokens, locked, ctx, rng) -> list[Candidate]:
    """Ayrı yazılan birleşikleri ve sayıları bitiştirmek (her şey -> herşey, on beş -> onbeş) ya da
    -ken ekini ayırmak (gelirken -> gelir ken). TDK, Ayrı Yazılan Birleşik Kelimeler ve Sayıların Yazılışı."""
    out = []
    for i in range(len(tokens) - 1):
        if locked[i] or locked[i + 1]:
            continue
        a_lead, a_core, a_trail = split_token(tokens[i])
        b_lead, b_core, b_trail = split_token(tokens[i + 1])
        if a_trail or b_lead or not a_core or not b_core:
            continue
        a, b = tr_lower(a_core), tr_lower(b_core)
        numbers = a in NUMBER_WORDS and b in NUMBER_WORDS and a != "bir" and (a, b) != ("bin", "bir")  # Binbir Gece
        if any(a == first and b.startswith(second) for first, second in SEPARATE_PAIRS) or numbers:
            out.append((i, i + 2, [[a_lead + a_core + b_core + b_trail]]))
    for i, lead, core, trail in _free_cores(tokens, locked):
        lower = tr_lower(core)
        if core.islower() and lower.endswith("ken") and len(lower) > 6 and lower not in ("erken", "iken"):
            stem = core[:-3]
            if ctx.is_word(stem):
                out.append((i, i + 1, [[lead + stem, "ken" + trail]]))
    return out


# --- Veri boşluklarından gelen kategoriler (2026-12-04, rapor 06) -------------------------------

_PROPER_SUFFIX_RE = re.compile(rf"^([{_UPPER}][{_LOWER}]+)([{_APOSTROPHES}])([{_LOWER}]+)$")


def find_ozel_ad_eki(tokens, locked, ctx, rng) -> list[Candidate]:
    """Özel ada kesmeyle gelen ek adın okunuşuna uyar (TDK, Kesme İşareti; Ünlü Uyumu; Ünsüz Benzeşmesi).

    Mehmet'te, Ankara'da, Berlin'in. Hata: ünlü uyumunu bozmak (Ankara'de), ünsüz benzeşmesini
    bozmak (Mehmet'de), kaynaştırma ünsüzünü atmak ya da eklemek (Ankara'ın, Berlin'nin).
    Yalnızca eki yazılışa göre de doğru olan ve q, w, x içermeyen adlar kullanılır: yabancı adın
    okunuşu yazımdan kesin çıkmaz (Netflix'te yazılışa göre Netflix'de olurdu; böyle adlar elenir).
    """
    out = []
    for i, lead, core, trail in _free_cores(tokens, locked):
        m = _PROPER_SUFFIX_RE.match(core)
        if not m:
            continue
        stem, apostrophe, suffix = m.groups()
        lower = tr_lower(stem)
        # Çoğul ekiyle biten ad çoğunlukla kurum ya da aile adıdır (Silahlı Kuvvetler'in): TDK'ye göre kesme almaz.
        if re.search("[qwx]", lower) or stem in LANGUAGES or is_institution_like(stem) or re.search("l[ae]r$", lower):
            continue
        if fix_suffix(lower, suffix) != suffix:
            continue
        options = []
        flipped = _flip_vowels(suffix)
        if flipped != suffix:
            options.append(flipped)
        if suffix[0] in "dt":
            options.append(("t" if suffix[0] == "d" else "d") + suffix[1:])
        if lower[-1] in VOWELS and suffix[0] in "ny" and len(suffix) > 1 and suffix[1] in VOWELS:
            options.append(suffix[1:])  # Ankara'nın -> Ankara'ın
        if lower[-1] not in VOWELS and re.match("^[ıiuü]n", suffix):
            options.append("n" + suffix)  # Berlin'in -> Berlin'nin
        options = [o for o in dict.fromkeys(options) if o != suffix]
        if options:
            out.append((i, i + 1, [[lead + stem + apostrophe + o + trail] for o in options]))
    return out


_SPACED_PUNCT = ",.;:?!"


def _plain_word(core: str) -> bool:
    """Noktalama hatası için uygun sözcük: harfle biter, adres ya da kullanıcı adı değildir."""
    return bool(core) and core[-1].isalpha() and not any(ch in core for ch in "/@#")


def find_noktalama(tokens, locked, ctx, rng) -> list[Candidate]:
    """Nokta, virgül, noktalı virgül, iki nokta, soru ve ünlem işareti kendinden önceki sözcüğe bitişik
    yazılır; ardından bir boşluk bırakılır (TDK, Noktalama İşaretleri). Soru eki içeren cümle soru
    işaretiyle biter. Organik kaynaklarda bu boşluk hataları 773 kez geçiyor, hedeflerde düzeltilmiş.

    Hata: işaretten önce boşluk (geldim .), sonra boşluk yok (geldim,sonra), ikisi birden
    (geldim ,sonra), soru işareti yerine nokta ya da hiç işaret yok (geliyor musun.).
    Sayılardaki nokta ve virgül (3,5; 09.15; 1.000) ve adresler kullanılmaz.
    """
    out, final = [], []
    n = len(tokens)
    for i, lead, core, trail in _free_cores(tokens, locked):
        if trail not in tuple(_SPACED_PUNCT) or not _plain_word(core):
            continue
        word = lead + core
        (final if i == n - 1 else out).append((i, i + 1, [[word, trail]]))
        if i + 1 < n and not locked[i + 1]:
            following = tokens[i + 1]
            if following[:1].isalpha() and not any(ch in following for ch in "/@#"):
                out.append((i, i + 2, [[word + trail + following], [word, trail + following]]))
    last = n - 1
    if n >= 3 and not locked[last]:
        lead, core, trail = split_token(tokens[last])
        if trail == "?" and core and any(_MI_RE.match(tr_lower(split_token(t)[1])) for t in tokens[:-1] + [lead + core]):
            out.append((last, last + 1, [[lead + core + "."], [lead + core]]))
    # Her cümle noktayla bittiği için "geldim ." adayı her yerde var; başka aday varsa beşte bir şansla eklenir
    # (organik kaynaklarda işaretten önce boşluk ile sonra boşluk yok oranı yaklaşık 2,5'e 1).
    return out + final if not out or rng.random() < 0.2 else out


_BOUNDARY_CONNECTORS = frozenset({
    "ya", "ve", "ama", "fakat", "ancak", "çünkü", "veya", "yahut", "hem", "de", "da", "ki", "ile", "yani",
    "oysa", "ise", "ne", "bir", "hatta", "üstelik", "yoksa", "sonra", "önce",
})


def find_cumle_siniri(tokens, locked, ctx, rng) -> list[Candidate]:
    """İki cümlenin sınırı: cümle nokta, soru ya da ünlem işaretiyle biter, sonraki cümle büyük harfle
    başlar (TDK, Büyük Harfler A; Nokta 1). Organik metinde sık: "koymuşlar fiyat" -> "koymuşlar. Fiyat".

    Hata: sınırı silmek (işareti atıp sonraki cümleyi küçük harfle başlatmak). Kısaltma noktaları
    (Dr., vb., TBMM.) kullanılmaz. Taşıyıcıların bir kısmı iki cümleden oluşur (prepare_data).
    """
    out = []
    for i in range(len(tokens) - 1):
        if locked[i] or locked[i + 1]:
            continue
        a_lead, a_core, a_trail = split_token(tokens[i])
        b_lead, b_core, b_trail = split_token(tokens[i + 1])
        if a_trail not in (".", "?", "!") or b_lead or len(a_core) < 3 or not _plain_word(a_core):
            continue
        if a_core.isupper() or not b_core[:1].isupper() or b_core.isupper() or not b_core.isalpha() and not _PROPER_SUFFIX_RE.match(b_core):
            continue
        # Sınır silinince iki cümle tek cümle gibi okunabiliyorsa (maddeydi. Ya da ... -> maddeydi ya da ...)
        # doğru cevap belirsizleşir: ilk cümle yüklemle bitmeli, ikinci bağlayıcıyla başlamamalı.
        if tr_lower(b_core) in _BOUNDARY_CONNECTORS or not ctx.is_predicate(a_core):
            continue
        lowered = tr_lower(b_core[:1]) + b_core[1:]
        out.append((i, i + 2, [[a_lead + a_core, lowered + b_trail]]))
    return out


_CLITICS = frozenset({"de", "da", "te", "ta", "ki", "mi", "mı", "mu", "mü", "ise", "ile", "ya", "ve", "ken", "dir", "dır", "tir", "tır"})


def find_bosluk(tokens, locked, ctx, rng) -> list[Candidate]:
    """Boşluk hatası (klavye): iki sözcüğü birleştirmek (merasim salonu -> merasimsalonu) ya da bir
    sözcüğü bölmek (ameliyat -> a meliyat). Sonuç geçersiz kelime olmalı. Bağlaç ve eklerin
    (de/da, ki, mi, -ken) ve listedeki birleşiklerin bitişik ya da ayrı yazımı başka kategorilerde.
    """
    out = []
    for i in range(len(tokens) - 1):
        if locked[i] or locked[i + 1]:
            continue
        a_lead, a_core, a_trail = split_token(tokens[i])
        b_lead, b_core, b_trail = split_token(tokens[i + 1])
        if a_trail or b_lead or not (a_core.isalpha() and b_core.isalpha()) or not b_core.islower():
            continue
        if len(a_core) < 2 or len(b_core) < 2 or tr_lower(a_core) in _CLITICS or b_core in _CLITICS:
            continue
        if not ctx.is_word(tr_lower(a_core + b_core)):
            out.append((i, i + 2, [[a_lead + a_core + b_core + b_trail]]))
    for i, lead, core, trail in _free_cores(tokens, locked):
        if len(core) >= 6 and core.isalpha() and core.islower():
            k = rng.randrange(2, len(core) - 1)
            left, right = core[:k], core[k:]
            if right in _CLITICS or (ctx.is_word(left) and ctx.is_word(right)):
                continue
            out.append((i, i + 1, [[lead + left, right + trail]]))
    # Birleştirme adayı neredeyse her cümlede çok; bölme ile eşit şansa yakın olsun diye seyreltilir.
    merges = [c for c in out if c[1] - c[0] == 2]
    splits = [c for c in out if c[1] - c[0] == 1]
    return rng.sample(merges, min(len(merges), 3)) + splits[:3]


# --- v4: etmek ve olmak ile kurulan birleşik fiiller (2026-12-06, rapor 08) ----------------------
# TDK, Birleşik Kelimelerin Yazılışı: etmek, olmak yardımcı fiilleriyle kurulan birleşik fiillerde ses
# düşmesi ya da türemesi olmazsa sözcükler ayrı yazılır (fark etmek, var olmak); olursa bitişik yazılır
# (kaybetmek, hissetmek). GECTurk'te bu iki kuralın (rule_17, rule_18) bütün örnekleri v3'te kullanıldı.

# Ayrı yazılan ad ve alabildiği yardımcı fiiller. Yalnızca gerçek metinde bitişik yazıldığı görülen sık adlar.
AUX_SEPARATE: dict[str, frozenset[str]] = {
    **{noun: frozenset({"etmek"}) for noun in (
        "fark", "hak", "terk", "kabul", "yardım", "rica", "teşekkür", "dans", "park", "iptal", "takip",
        "kontrol", "tespit", "devam", "ihmal", "tercih", "tahmin", "tebrik", "tamir",
    )},
    "var": frozenset({"etmek", "olmak"}),
    "yok": frozenset({"etmek", "olmak"}),
}
# Ses olaylı (bitişik) birleşikler: bitişik biçimdeki gövde -> (adın kendisi, yanlış yazımın türü, yardımcı fiiller).
# "ayrı": kaybetti -> kayıp etti (ünlü düşmesi geri alınır); "tek": hissetti -> hisetti (ünsüz türemesi yapılmaz).
AUX_JOINED: dict[str, tuple[str, str, frozenset[str]]] = {
    "kayb": ("kayıp", "ayrı", frozenset({"etmek", "olmak"})),
    "kayd": ("kayıt", "ayrı", frozenset({"etmek", "olmak"})),
    "sabr": ("sabır", "ayrı", frozenset({"etmek"})),
    "seyr": ("seyir", "ayrı", frozenset({"etmek"})),
    "emr": ("emir", "ayrı", frozenset({"etmek"})),
    "keşf": ("keşif", "ayrı", frozenset({"etmek"})),
    "nakl": ("nakil", "ayrı", frozenset({"etmek"})),
    "şükr": ("şükür", "ayrı", frozenset({"etmek"})),
    "kahr": ("kahır", "ayrı", frozenset({"etmek"})),
    "haps": ("hapis", "ayrı", frozenset({"etmek"})),
    "hiss": ("his", "tek", frozenset({"etmek"})),
    "redd": ("red", "tek", frozenset({"etmek"})),
    "hall": ("hal", "tek", frozenset({"etmek", "olmak"})),
    "zann": ("zan", "tek", frozenset({"etmek"})),
    "aff": ("af", "tek", frozenset({"etmek"})),
}
# Yardımcı fiilden türemiş adlar birleşik fiil sayılmaz: varoluş bitişik yazılır.
_AUX_NOUN_FORMS = ("oluş", "ediş", "etiş")


def _plain_or_initial(core: str, i: int) -> bool:
    """Sözcük küçük harfli mi, ya da cümle başında yalnızca ilk harfi büyük mü?"""
    lower = tr_lower(core)
    return core == lower or (i == 0 and core == tr_upper(lower[:1]) + lower[1:])


def find_yardimci_fiil(tokens, locked, ctx, rng) -> list[Candidate]:
    """etmek ve olmak birleşiklerinin yazımı, iki yönde (TDK, Birleşik Kelimelerin Yazılışı):
    ayrı yazılması gerekeni bitiştirmek (fark etti -> farketti, var olan -> varolan) ve bitişik yazılması
    gerekeni ayırmak ya da ses olayını yapmamak (kaybetti -> kayıp etti, hissetti -> hisetti).

    Bitiştirilmiş yanlış biçimler sözlük denetiminden geçmez: Zemberek "farketmek" ve "varolmak"ı
    kelime sayıyor. Bu yüzden ad listesi kısa ve elle seçilmiş tutuldu.
    """
    out = []
    for i in range(len(tokens) - 1):
        if locked[i] or locked[i + 1]:
            continue
        a_lead, a_core, a_trail = split_token(tokens[i])
        b_lead, b_core, b_trail = split_token(tokens[i + 1])
        if a_trail or b_lead or not a_core or not b_core or not b_core.islower() or not _plain_or_initial(a_core, i):
            continue
        noun = tr_lower(a_core)
        auxes = AUX_SEPARATE.get(noun)
        # "devam etmek" metinde çok sık; seyreltilmezse bu kategorinin hatalarının altıda birini tek başına alıyor.
        if noun == "devam" and rng.random() < 0.7:
            continue
        if auxes and not b_core.startswith(_AUX_NOUN_FORMS) and ctx.aux_lemma(b_core) in auxes:
            out.append((i, i + 2, [[a_lead + a_core + b_core + b_trail]]))
    for i, lead, core, trail in _free_cores(tokens, locked):
        if not core.isalpha() or not _plain_or_initial(core, i):
            continue
        lower = tr_lower(core)
        for stem, (noun, kind, auxes) in AUX_JOINED.items():
            if not lower.startswith(stem) or len(lower) <= len(stem):
                continue
            rest = lower[len(stem):]
            if not rest.startswith(_AUX_NOUN_FORMS) and ctx.aux_lemma(rest) in auxes:
                if kind == "ayrı":
                    out.append((i, i + 1, [[lead + match_case(core, noun), rest + trail]]))
                elif not ctx.is_word(noun + rest):
                    out.append((i, i + 1, [[lead + match_case(core, noun + rest) + trail]]))
            break
    return out


# --- v4 ek kategoriler (K32 ek notu, 2026-12-06; rapor 08, bölüm 7) ------------------------------
# Kullanıcının elle denemesi ve gerçek metindeki hata dağılımı (OSCAR GEC havuzu, eğitimde yok) eğitimde
# az temsil edilen türleri gösterdi. Zemberek bu yanlışların çoğunu kelime sayıyor (şuan, nekadar, hergün,
# burda, diyip, heralde, slm, tabi); üreticiler bu yüzden sözlük denetimine değil elle derlenen listelere dayanır.

# Zamir -> (bağlacın biçimi, yüklemde beklenen kişi eki). Kişi eki None ise başka bir koşula bakılır.
PRONOUN_CONJ = {
    "ben": ("de", "A1sg"), "sen": ("de", "A2sg"), "biz": ("de", "A1pl"), "siz": ("de", "A2pl"),
    "o": ("da", None), "onlar": ("da", None), "bu": ("da", None), "şu": ("da", None),
}
# "o da" ve "onlar da" bitişince gerçek bir kelime çıkar (oda, onlarda): "o da güzeldi -> oda güzeldi" başka
# anlamda doğru bir cümledir. Hata yalnızca yüklemin kökü canlı bir özne istiyorsa üretilir (o da geldi).
ANIMATE_VERBS = frozenset(
    "gel git söyle de iste bil sev düşün konuş gül ağla anla al ver oku yaz çalış bekle gör duy sor katıl yaşa "
    "öğren bak dön koş yürü kalk uyu ye iç unut hatırla inan beğen kız üzül sevin kork bağır oyna izle dinle ara "
    "bul kazan bitir çağır getir götür gönder tanı öğret yap".split()
)
# Bağlaçla karışan bulunma eki biçimleri (zamir + de/da bitişik): dokunulmaz örneklerde doğru kullanımları aranır.
PRONOUN_LOCATIVES = {"bende": "ben", "sende": "sen", "bizde": "biz", "sizde": "siz", "oda": "o", "onlarda": "onlar"}
_CLAUSE_END = ".,;:!?…"


def _clause_verb_info(tokens: list[str], start: int, ctx: Context, limit: int = 8) -> tuple[set[str], set[str]]:
    """Zamirden sonraki ilk fiilin kişi ekleri ve kökleri (cümlecik içinde, en çok limit sözcük).

    Fiil yoksa ad soylu yüklemlerin kişi ekleri döner (ben de öğrenciyim -> A1sg). Yalnızca ilk fiile
    bakılır: "ben de geliyorum ama geç kalacağım" cümlesinde yüklem "geliyorum"dur.
    """
    persons: set[str] = set()
    for token in tokens[start : start + limit]:
        _, core, trail = split_token(token)
        if core:
            p, l = ctx.verb_info(core)
            persons |= p
            if l:  # ilk fiil; ondan önceki ad soylu yüklemlerin kişi ekleri de korunur (bende yokum ... KOCA)
                return persons, set(l)
        if any(ch in _CLAUSE_END for ch in trail):
            break
    return persons, set()


def _conjunction_reading(pronoun: str, tokens: list[str], start: int, ctx: Context) -> bool:
    """Zamirden sonraki cümlecik bağlaç okumasını kesinleştiriyor mu (ben de geliyorum, o da geldi)?"""
    person = PRONOUN_CONJ[pronoun][1]
    persons, lemmas = _clause_verb_info(tokens, start, ctx)
    if "kal" in lemmas:  # bizde kalıyoruz (bizim evde) da doğru bir cümle: iki okuma da mümkün
        return False
    return person in persons if person else bool(lemmas & ANIMATE_VERBS)


def find_zamir_dada(tokens, locked, ctx, rng) -> list[Candidate]:
    """Zamirden sonraki bağlaç de/da'yı bitiştirmek: ben de -> bende, o da -> oda (TDK, Bağlaç Olan de).

    Bitişik biçim çoğu zaman gerçek bir kelimedir (bende, oda, bizde); hata ancak bağlamdan anlaşılır.
    Bu yüzden yalnızca bağlamın bağlaç okumasını kesinleştirdiği yerde üretilir:
    - ben, sen, biz, siz: aynı cümlecikte kişi eki zamirle uyan bir yüklem var (ben de geliyorum);
    - o, onlar: yüklemin kökü canlı bir özne istiyor (o da geldi);
    - bu, şu: bitişik biçim (buda, şuda) kelime değil.
    """
    out = []
    for i in range(len(tokens) - 1):
        if locked[i] or locked[i + 1]:
            continue
        a_lead, a_core, a_trail = split_token(tokens[i])
        b_lead, b_core, b_trail = split_token(tokens[i + 1])
        pronoun = tr_lower(a_core)
        if a_trail or b_lead or pronoun not in PRONOUN_CONJ or b_core != PRONOUN_CONJ[pronoun][0]:
            continue
        if not _plain_or_initial(a_core, i):
            continue
        if pronoun in ("bu", "şu") or (not b_trail and _conjunction_reading(pronoun, tokens, i + 2, ctx)):
            out.append((i, i + 2, [[a_lead + a_core + b_core + b_trail]]))
    return out


# "oda" adının kesin olduğu bağlamlar: önünde belirleyici ya da sıfat, arkasında tamlama (bu oda, oda arkadaşım).
_ODA_LEFT = frozenset(
    "bir bu şu her büyük küçük boş geniş dar ayrı tek iki üç dört yeni eski sıcak soğuk karanlık aydınlık kendi "
    "ilk son orta sessiz misafir çalışma yatak oturma bekleme toplantı ameliyat kontrol oyun güzel temiz".split()
)
_ODA_RIGHT = ("arkadaş", "kapı", "sayı", "fiyat", "servis")


def _clause_cores(tokens: list[str], start: int, limit: int = 8) -> list[str]:
    """start'tan cümlecik sonuna kadar (en çok limit sözcük) küçük harfli çekirdekler."""
    out = []
    for token in tokens[start : start + limit]:
        _, core, trail = split_token(token)
        if core:
            out.append(tr_lower(core))
        if any(ch in _CLAUSE_END for ch in trail):
            break
    return out


def pronoun_locative_contrast(text: str, ctx: Context) -> bool:
    """Cümlede bende, oda, bizde gibi biçimler kesin olarak doğru anlamında mı kullanılmış?

    Dokunulmaz örnek seçimi için. Bu cümleler eğitimde değişmeden kalır; içlerinde bir yanlış (hedefte
    kalmış "bende yapmak istiyorum") olursa model yanlışı korumayı öğrenir. Bu yüzden yalnızca açık
    bağlamlar kabul edilir:
    - bende, sende, bizde, sizde, onlarda: cümlecikte "var/yok" ya da "kal-" (bende de var, kitap bende kalsın);
    - oda: önünde belirleyici ya da sıfat (bu oda, küçük oda) ya da arkasında tamlama (oda arkadaşım).
    Biçimlerden biri bile belirsizse cümle seçilmez. Ayrıca cümlenin herhangi bir yerinde zamirle kişi eki
    uyan bir yüklem varsa (bende ... kalmam, bende ... başlamıştım) cümle seçilmez: bağlaç okuması olasıdır.
    """
    tokens = text.split()
    sentence_persons: set[str] = set()
    for token in tokens:
        core = split_token(token)[1]
        if core.isalpha():
            sentence_persons |= ctx.verb_info(core)[0]
    found = False
    for i, token in enumerate(tokens):
        _, core, trail = split_token(token)
        pronoun = PRONOUN_LOCATIVES.get(tr_lower(core))
        if pronoun is None or not _plain_or_initial(core, i):
            continue
        if pronoun == "o":  # ad bağlamı kesinse yüklem önemli değil: oda arkadaşım geldi
            left = tr_lower(split_token(tokens[i - 1])[1]) if i > 0 else ""
            right = tr_lower(split_token(tokens[i + 1])[1]) if i + 1 < len(tokens) and not trail else ""
            certain = left in _ODA_LEFT or right.startswith(_ODA_RIGHT)
        elif PRONOUN_CONJ[pronoun][1] in sentence_persons or (
            not any(ch in _CLAUSE_END for ch in trail) and _conjunction_reading(pronoun, tokens, i + 1, ctx)
        ):
            return False
        else:
            cores = [] if any(ch in _CLAUSE_END for ch in trail) else _clause_cores(tokens, i + 1)
            lemmas = set().union(*(ctx.verb_info(c)[1] for c in cores if c.isalpha())) if cores else set()
            certain = any(c.startswith(("var", "yok")) for c in cores) or "kal" in lemmas
        if not certain:
            return False
        found = True
    return found


# "tabi" (bağlı) yalnızca yüklemiyle kesin: tabi olmak, tabi tutulmak, tabi değil. "hata tabi.", "yine de tabi"
# gibi kullanımlar tabii'nin yanlış yazımıdır; önündeki sözcüğün yönelme ekine bakmak yetmiyor.
_TABI_LEGIT_RE = re.compile(rf"(?<![{_LOWER}])tabi (?:ol(?!arak)|tut|kıl|değil)")
_TABI_WRONG_RE = re.compile(rf"(?:^|[.!?]\s+)tabi(?![{_LOWER}])|(?<![{_LOWER}])tabi,|(?<![{_LOWER}])tabi ki(?![{_LOWER}])")


def find_tabii(tokens, locked, ctx, rng) -> list[Candidate]:
    """tabii (elbette, doğal olarak) -> tabi. "tabi" de bir kelimedir (bağlı: kurallara tabi);
    hata bağlamdan anlaşılır. v3'teki yaygin_yanlis yalnızca "tabii ki" ikilisini bozuyordu."""
    out = []
    for i, lead, core, trail in _free_cores(tokens, locked):
        if tr_lower(core) == "tabii" and _plain_or_initial(core, i):
            out.append((i, i + 1, [[lead + core[:-1] + trail]]))
    return out


def tabi_contrast(text: str) -> bool:
    """Cümlede "tabi" doğru anlamında (bağlı) mı geçiyor: vergiye tabi, tabi olmak? Yanlış kullanımı yoksa."""
    lower = tr_lower(text)
    return bool(_TABI_LEGIT_RE.search(lower)) and not _TABI_WRONG_RE.search(lower)


# Özel ada gelen birden çok ek: bulunma/ayrılma/ilgi + ki ya da ek-fiil, iyelik + çekim, -daki + çekim.
_STACKED_SUFFIX_RE = re.compile(
    rf"^(?:[dt][ae]ki[{_LOWER}]*"
    rf"|[dt][ae](?:d[ıiuü]r|t[ıiuü]r|ym[ıiuü]ş|yd[ıiuü]|yken|ys[ae])"
    rf"|[dt][ae]nd[ıiuü]r"
    rf"|n?[ıiuü]n(?:ki[{_LOWER}]*|d[ıiuü]r)"
    rf"|[ıiuü]?m[ıiuü]z[{_LOWER}]*|[ıiuü]?n[ıiuü]z[{_LOWER}]*"
    rf"|d[ıiuü]r|t[ıiuü]r)$"
)


def find_kesme_cok_ek(tokens, locked, ctx, rng) -> list[Candidate]:
    """Özel ada gelen birden çok ekte kesmeyi atmak: Moğolistan'dadır -> Moğolistandadır,
    Türkiye'deki -> Türkiyedeki, Türkiye'mizin -> Türkiyemizin (TDK, Kesme İşareti).

    v3'teki kesme_eksik bu biçimleri de bozabilir, ama taşıyıcılarda çok seyrekler: D2'nin 1.165 kesme
    örneğinden yalnızca biri bulunma eki + ek-fiil ('dadır). Adaylar kesme_eksik'in süzgecinden geçer
    (kurum adı ve çok sözcüklü ad dışarıda).
    """
    out = []
    for start, end, options in find_kesme_eksik(tokens, locked, ctx, rng):
        core = split_token(tokens[start])[1]
        parts = re.split(f"[{_APOSTROPHES}]", core, maxsplit=1)
        if len(parts) == 2 and _STACKED_SUFFIX_RE.match(parts[1]):
            # Asıl hata kesmenin düşmesi; kesme_eksik'in ASCII seçeneği (ikinci bir hata) burada kullanılmaz.
            out.append((start, end, options[:3]))
    return out


# Sosyal medya kısaltmaları (sesli harf düşürme): doğru -> yanlış biçimler. OSCAR GEC altınlarında açılıyor
# (slm -> Selam, cvp -> cevap); D2'nin eğitim verisinde yalnızca 8 düzeltme örneği var.
SOCIAL_ABBREVIATIONS = {
    "selam": ("slm",), "merhaba": ("mrb", "mrhb"), "teşekkürler": ("tşk", "tşkler", "tşkr"), "cevap": ("cvp",),
    "mesaj": ("msj",), "telefon": ("tlf",), "lütfen": ("ltfn", "ltf"), "falan": ("fln",), "tamam": ("tmm",),
    "benim": ("bnm",), "değil": ("dğl",),
}
SOCIAL_PHRASES = {("ne", "haber"): "nbr", ("kendine", "iyi", "bak"): "kib", ("bir", "şey"): "bşy", ("teşekkür", "ederim"): "tşk ederim"}


def _phrase_candidates(tokens, locked, phrases: dict) -> list[Candidate]:
    """Çok sözcüklü kalıpların (ne haber, bir şey) yerine geçen biçimler; ara sözcüklerde noktalama olmamalı."""
    out = []
    for words, replacement in phrases.items():
        n = len(words)
        for i in range(len(tokens) - n + 1):
            if any(locked[i : i + n]):
                continue
            cores = [split_token(t) for t in tokens[i : i + n]]
            if tuple(tr_lower(c[1]) for c in cores) != words or any(c[2] for c in cores[:-1]) or any(c[0] for c in cores[1:]):
                continue
            if not _plain_or_initial(cores[0][1], i):
                continue
            new = replacement.split()
            new[0] = cores[0][0] + match_case(cores[0][1], new[0])
            new[-1] = new[-1] + cores[-1][2]
            out.append((i, i + n, [new]))
    return out


def _word_list_candidates(tokens, locked, mapping: dict) -> list[Candidate]:
    """Tek sözcüklük liste: doğru biçim (yalın, küçük harf ya da cümle başında büyük) -> yanlış biçimler."""
    out = []
    for i, lead, core, trail in _free_cores(tokens, locked):
        wrong = mapping.get(tr_lower(core))
        if wrong and _plain_or_initial(core, i):
            out.append((i, i + 1, [[lead + match_case(core, w) + trail] for w in wrong]))
    return out


def find_sosyal_kisaltma(tokens, locked, ctx, rng) -> list[Candidate]:
    """Sosyal medya kısaltması: selam -> slm, teşekkürler -> tşk, ne haber -> nbr, tamam -> tmm."""
    return _word_list_candidates(tokens, locked, SOCIAL_ABBREVIATIONS) + _phrase_candidates(tokens, locked, SOCIAL_PHRASES)


# Konuşma dilindeki yazımlar (TDK sözlüğündeki biçim doğru). GECTurk rule_14 burda/orda türünü içeriyor;
# deil, diyip, heralde, felan, meraba, nası, noldu gibi biçimler eğitimde hemen hiç yok.
COLLOQUIAL_SPELLINGS = {
    "burada": ("burda",), "şurada": ("şurda",), "orada": ("orda",), "nerede": ("nerde",),
    "buradan": ("burdan",), "şuradan": ("şurdan",), "oradan": ("ordan",), "nereden": ("nerden",),
    "buradaki": ("burdaki",), "oradaki": ("ordaki",), "neredeyse": ("nerdeyse",), "yukarıda": ("yukarda",),
    "herhalde": ("heralde",), "falan": ("felan",), "değil": ("deil", "diil", "deyil"), "değilim": ("deilim",),
    "deyip": ("diyip",), "deyince": ("diyince",), "merhaba": ("meraba",), "hakikaten": ("hakkaten",),
    "nasıl": ("nası",),
}
COLLOQUIAL_PHRASES = {("ne", "oldu"): "noldu", ("ne", "olur"): "nolur", ("bir", "şey"): "bişey", ("değil", "mi"): "di mi"}


def find_konusma_kalip(tokens, locked, ctx, rng) -> list[Candidate]:
    """Konuşma dili yazımı, sözcük listesiyle: burada -> burda, değil -> deil, deyip -> diyip, ne oldu -> noldu."""
    return _word_list_candidates(tokens, locked, COLLOQUIAL_SPELLINGS) + _phrase_candidates(tokens, locked, COLLOQUIAL_PHRASES)


# Gelecek zamanın konuşma dilindeki yazımı: yapacağım -> yapıcam / yapacam, olacak -> olucak / olcak.
# v3'teki konusma_dili yalnızca ünlüsü düşen biçimi (yapcam) üretiyordu.
_FUTURE_RE = re.compile(rf"^([{_LOWER}]*[bcçdfgğhjklmnprsştvz])([ae])(cağım|ceğim|cağız|ceğiz|caksın|ceksin|cak|cek)$")
_FUTURE_NOUNS = frozenset({"gelecek", "yiyecek", "içecek", "giyecek", "yakacak", "açacak", "kaşıkçak"})
_FUTURE_ENDINGS = {  # ek -> (dar ünlülü biçimin sonu, ünlüsü kalan biçimin sonu ya da None)
    "cağım": ("cam", "acam"), "ceğim": ("cem", "ecem"), "cağız": ("caz", "acaz"), "ceğiz": ("cez", "ecez"),
    "caksın": ("can", None), "ceksin": ("cen", None), "cak": ("cak", "cak"), "cek": ("cek", "cek"),
}


def find_konusma_gelecek(tokens, locked, ctx, rng) -> list[Candidate]:
    """Gelecek zaman eki konuşmadaki gibi yazılmış: yapacağım -> yapıcam / yapacam, gideceğiz -> gidicez,
    olacak -> olucak / olcak. Ünlü daralması ya da düşmesi; ğ yazılmaz. Üretilen biçim kelime olmamalı."""
    out = []
    for i, lead, core, trail in _free_cores(tokens, locked):
        lower = tr_lower(core)
        m = _FUTURE_RE.match(lower)
        if not m or lower in _FUTURE_NOUNS or not _plain_or_initial(core, i):
            continue
        stem, ending = m.group(1), m.group(3)
        vowel = last_vowel(stem)
        if vowel is None:
            continue
        raised, kept = _FUTURE_ENDINGS[ending]
        forms = [stem + high_vowel_after(vowel) + raised]
        if kept:
            forms.append(stem + kept)
        forms = [f for f in forms if not ctx.is_word(f)]
        if forms:
            out.append((i, i + 1, [[lead + match_case(core, f) + trail] for f in forms]))
    return out


# Ayrı yazılan ve gerçek metinde sık bitiştirilen kalıplar (TDK, Ayrı Yazılan Birleşik Kelimeler; sözlükte ayrı):
# birinci sözcük -> ikinci sözcüğün kabul edilen biçimleri. v3'teki bitisik_ayri her şey, bir şey türünü içeriyor.
SEPARATE_PHRASES = (
    ("hoş", ("geldin", "geldiniz", "geldik")), ("hoş", ("bulduk",)), ("hoşça", ("kal", "kalın")),
    ("geçmiş", ("olsun",)), ("bir", ("sürü",)), ("üst", ("üste",)), ("art", ("arda",)), ("sıra", ("dışı",)),
    ("her", ("gün", "günü")), ("şu", ("an", "anda", "anki", "ana", "andan")), ("ne", ("kadar", "kadarlık")),
    ("ne", ("zaman", "zamandır", "zamana", "zamandan", "zamanki")), ("her", ("yer", "yerde", "yere", "yerden")),
    ("iyi", ("ki",)),
)


def find_bitisik_kalip(tokens, locked, ctx, rng) -> list[Candidate]:
    """Ayrı yazılan kalıbı bitiştirmek: hoş geldin -> hoşgeldin, şu an -> şuan, ne kadar -> nekadar, her gün -> hergün."""
    out = []
    for i in range(len(tokens) - 1):
        if locked[i] or locked[i + 1]:
            continue
        a_lead, a_core, a_trail = split_token(tokens[i])
        b_lead, b_core, b_trail = split_token(tokens[i + 1])
        if a_trail or b_lead or not a_core or not b_core or not b_core.islower() or not _plain_or_initial(a_core, i):
            continue
        a, b = tr_lower(a_core), b_core
        if any(a == first and b in seconds for first, seconds in SEPARATE_PHRASES):
            out.append((i, i + 2, [[a_lead + a_core + b_core + b_trail]]))
    return out


# v4 hedef temizliği için bilinen yanlış yazımlar (yalnızca süzgeçte kullanılır; v3 üretimini etkilemez).
# Hepsi TDK'de ayrı yazılır: üst üste, sıra dışı, art arda, bir sürü, hoş geldin, hoş bulduk, hoşça kal, ya da;
# K32 ek notuyla: şu an, ne kadar, ne zaman, her gün, her yer, iyi ki, geçmiş olsun.
V4_JOINED_WRONG = frozenset({
    "üstüste", "sıradışı", "artarda", "birsürü", "hoşgeldin", "hoşgeldiniz", "hoşbulduk", "hoşçakal", "yada",
    "şuan", "şuanda", "şuanki", "nekadar", "nezaman", "hergün", "heryer", "heryerde", "iyiki", "geçmişolsun",
    "hoşçakalın",
})
_ARTIFACT_RE = re.compile(r"\b(Correct|Corrected|Correction|Output|Answer)\s*:")


def target_errors(
    text: str,
    aux_lemma: Callable[[str], str | None],
    is_word: Callable[[str], bool],
    verb_info: Callable[[str], tuple[frozenset[str], frozenset[str]]] | None = None,
) -> list[str]:
    """Bir eğitim hedefinde kalmış, bağlama bakmadan söylenebilen yazım yanlışları (v4 temizliği, rapor 08).

    Hedef yanlışsa model yanlışı doğru diye öğrenir. Bulunanlar: dil modeli artıkları ("Correct:"),
    bitiştirilmiş etmek/olmak birleşikleri (farketti), ayrılmış ya da ünsüzü tekleşmiş ses olaylı
    birleşikler (kayıp etti, hisetti) ve bilinen bitişik yanlışlar (üstüste). #etiket, @kullanıcı ve
    adresler atlanır. Ünsüzü tekleşmiş biçim gerçek bir kelimeyse (afet) yanlış sayılmaz.

    K32 ek notuyla: bağlam gerektirmeden yanlış olan "tabi" kullanımları (tabi ki, cümle başında Tabi)
    ve verb_info verilirse kişi eki uyan yüklemle kullanılmış bende/sende/bizde/sizde (bende geliyorum).
    """
    found = ["artık"] if _ARTIFACT_RE.search(text) else []
    if _TABI_WRONG_RE.search(tr_lower(text)):
        found.append("tabi")
    if verb_info is not None:
        ctx = Context(is_word=is_word, verb_info=verb_info)
        tokens = text.split()
        for i, token in enumerate(tokens):
            _, core, trail = split_token(token)
            pronoun = PRONOUN_LOCATIVES.get(tr_lower(core))
            if pronoun not in ("ben", "sen", "biz", "siz") or not _plain_or_initial(core, i) or any(ch in _CLAUSE_END for ch in trail):
                continue
            if _conjunction_reading(pronoun, tokens, i + 1, ctx):
                found.append(f"{tr_lower(core)} (bağlaç)")
    words = [w for w in text.split() if not w.startswith(("#", "@", "http", "www."))]
    known = set(JOINED_TO_SEPARATE) | set(COMMON_MISSPELLINGS.values()) | V4_JOINED_WRONG
    split_nouns = {noun: auxes for noun, kind, auxes in AUX_JOINED.values() if kind == "ayrı"}
    single_nouns = {noun: auxes for noun, kind, auxes in AUX_JOINED.values() if kind == "tek"}
    cores = [tr_lower(split_token(w)[1]) for w in words]
    for k, core in enumerate(cores):
        if core in known:
            found.append(core)
            continue
        for nouns in (AUX_SEPARATE, single_nouns):
            for noun, auxes in nouns.items():
                rest = core[len(noun):]
                if core.startswith(noun) and rest and not rest.startswith(_AUX_NOUN_FORMS) and aux_lemma(rest) in auxes:
                    if nouns is AUX_SEPARATE or not is_word(core):
                        found.append(core)
        if core in split_nouns and k + 1 < len(cores) and aux_lemma(cores[k + 1]) in split_nouns[core]:
            if not split_token(words[k])[2]:
                found.append(f"{core} {cores[k + 1]}")
    return found


# v3 karışımının kategorileri; v3 üretimi bu listeyle yapıldı ve yeniden üretimde aynı kalmalı.
V3_CATEGORIES = (
    "kesme_eksik", "kesme_fazla", "sayi_eki", "kisaltma_eki", "ki_eki", "soru_eki", "buyuk_harf", "alinti_uyum",
    "yaygin_yanlis", "turkce_karakter", "klavye", "konusma_dili", "bitisik_ayri", "ozel_ad_eki", "noktalama",
    "cumle_siniri", "bosluk",
)

FINDERS: dict[str, Callable] = {
    "kesme_eksik": find_kesme_eksik,
    "kesme_fazla": find_kesme_fazla,
    "sayi_eki": find_sayi_eki,
    "kisaltma_eki": find_kisaltma_eki,
    "ki_eki": find_ki_eki,
    "soru_eki": find_soru_eki,
    "buyuk_harf": find_buyuk_harf,
    "alinti_uyum": find_alinti_uyum,
    "yaygin_yanlis": find_yaygin_yanlis,
    "turkce_karakter": find_turkce_karakter,
    "klavye": find_klavye,
    "konusma_dili": find_konusma_dili,
    "bitisik_ayri": find_bitisik_ayri,
    "ozel_ad_eki": find_ozel_ad_eki,
    "noktalama": find_noktalama,
    "cumle_siniri": find_cumle_siniri,
    "bosluk": find_bosluk,
    "yardimci_fiil": find_yardimci_fiil,  # v4
    # v4 ek (K32 ek notu, rapor 08 bölüm 7)
    "zamir_dada": find_zamir_dada,
    "kesme_cok_ek": find_kesme_cok_ek,
    "sosyal_kisaltma": find_sosyal_kisaltma,
    "konusma_gelecek": find_konusma_gelecek,
    "konusma_kalip": find_konusma_kalip,
    "bitisik_kalip": find_bitisik_kalip,
    "tabii": find_tabii,
}


def apply_error(draft: Draft, category: str, ctx: Context, rng: random.Random) -> bool:
    """Taslağa verilen kategoriden bir hata ekler; uygun yer yoksa False döndürür."""
    candidates = [c for c in FINDERS[category](draft.tokens, draft.locked, ctx, rng) if draft.is_free(c[0], c[1]) and c[2]]
    if not candidates:
        return False
    start, end, options = rng.choice(candidates)
    draft.replace(start, end, rng.choice(options), category)
    return True


def collect_proper_stems(texts, min_count: int = 3) -> frozenset[str]:
    """Metinlerde kesmeyle ek almış (yani özel ad olduğu belli) sözcük gövdeleri: 'Ankara', 'Türk'.

    Context.proper_stems için. En az min_count kez görülen gövdeler alınır; dil adları ve kurum
    adı başları dışarıda kalır (onlara kesme konmaz).
    """
    counts: Counter = Counter()
    for text in texts:
        for token in text.split():
            core = split_token(token)[1]
            for apostrophe in _APOSTROPHES:
                if apostrophe in core:
                    stem = core.split(apostrophe, 1)[0]
                    if len(stem) > 1 and stem[0].isupper() and stem[1:].islower():
                        counts[stem] += 1
                    break
    excluded = set(LANGUAGES) | set(INSTITUTION_HEADS)
    return frozenset(stem for stem, n in counts.items() if n >= min_count and stem not in excluded)


_CASE_SUFFIXES = tuple(sorted({
    "a", "e", "ya", "ye", "da", "de", "ta", "te", "dan", "den", "tan", "ten", "ın", "in", "un", "ün",
    "nın", "nin", "nun", "nün", "ı", "i", "u", "ü", "yı", "yi", "yu", "yü", "la", "le", "yla", "yle",
}, key=len, reverse=True))


def missing_apostrophe(text: str, proper_stems: frozenset[str]) -> bool:
    """Cümlede bilinen bir özel ad kesmesiz çekim eki almış mı (Erdoğana, Türkiyede)?

    Taşıyıcı süzgeci için: hedefte böyle bir hata kalırsa model "buna dokunma" diye öğrenir.
    Cümle başı ve yapım ekleri (Ankaralı, Türkler) bakılmaz.
    """
    for k, token in enumerate(text.split()):
        core = split_token(token)[1]
        if k == 0 or not core[:1].isupper() or any(a in core for a in _APOSTROPHES):
            continue
        for suffix in _CASE_SUFFIXES:
            if core.endswith(suffix) and core[: -len(suffix)] in proper_stems:
                return True
    return False


def candidate_spans(sentence: str, category: str, ctx: Context) -> list[tuple[int, int]]:
    """Cümlede bir kategorinin doğru yazılmış örneklerinin yeri (sözcük aralıkları).

    Dokunulmaz örneklerde modelin neye dokunmaması gerektiğini göstermek için.
    """
    draft = Draft.of(sentence)
    return [(start, end) for start, end, _ in FINDERS[category](draft.tokens, draft.locked, ctx, random.Random(0))]


def features(sentence: str, ctx: Context, categories: list[str] | None = None) -> list[str]:
    """Cümlede doğru örneği bulunan kategoriler (dokunulmaz örnek seçimi için)."""
    draft = Draft.of(sentence)
    rng = random.Random(0)
    names = categories if categories is not None else list(V3_CATEGORIES)
    return [name for name in names if FINDERS[name](draft.tokens, draft.locked, ctx, rng)]


def corrupt(sentence: str, categories: list[str], ctx: Context, rng: random.Random) -> Draft | None:
    """Cümleye sırayla kategorilerden birer hata ekler. İlk kategori zorunludur; o eklenemezse None."""
    draft = Draft.of(sentence)
    for k, category in enumerate(categories):
        if not apply_error(draft, category, ctx, rng) and k == 0:
            return None
    if draft.text() == sentence:
        return None
    return draft
