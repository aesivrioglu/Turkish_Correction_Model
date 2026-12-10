"""Emniyet kemeri: model cümleyi fazla değiştirdiyse orijinali koru.

LLM'ler düzeltmek yerine cümleyi yeniden yazmaya eğilimlidir. Bu son işlem adımı
yeniden eğitim gerektirmez. Eşik yalnızca doğrulama setinde ayarlanır, test
setlerinde ayarlanmaz (bkz. K14, K16).

İki tanım var:

- **Token oranı (K14'ün ilk tanımı, apply_guard):** değişen token sayısı / kaynak token sayısı.
  Kısa cümlede tek bir doğru düzeltme bile oranı 1'in üstüne çıkarır ("İsrailmi? → İsrail mi?"
  2,0 verir). Doğrulamada her eşikte F0.5'i düşürdü (rapor 10, bölüm 2).
- **Harf oranı (K33 taslağı, apply_char_guard):** harf düzeyinde değişim / kaynağın harf sayısı.
  Büyük/küçük harf, Türkçe karakter, boşluk ve noktalama sayılmaz; bilinen kısaltma açılımları da
  sayılmaz. Doğrulama altınlarında hiç 0,3'ü geçmedi; yarıda kesilmiş, başka cümleye dönüşmüş ya da
  sonuna metin eklenmiş çıktılarda büyür (rapor 10, bölüm 2). Çıktı üretim sınırına dayandıysa ya da
  boşsa da kaynak korunur.
"""

from __future__ import annotations

from .edits import token_edit_distance
from .postprocess import char_distance, expands_short_form, fold_key, rebuild, split_edits
from .text import squeeze_spaces, tokenize


def change_ratio(source: str, hypothesis: str) -> float:
    """Değişen token sayısının kaynak cümlenin token sayısına oranı."""
    n_source = max(1, len(tokenize(source)))
    return token_edit_distance(source, hypothesis) / n_source


def apply_guard(source: str, hypothesis: str, max_ratio: float) -> tuple[str, bool]:
    """(çıktı, kemer_devreye_girdi_mi) döndürür.

    Hipotez boşsa ya da değişim oranı max_ratio'yu aşıyorsa kaynak cümle döner.
    """
    source = squeeze_spaces(source)
    hypothesis = squeeze_spaces(hypothesis)
    if not hypothesis:
        return source, True
    if change_ratio(source, hypothesis) > max_ratio:
        return source, True
    return hypothesis, False


def char_change_ratio(source: str, hypothesis: str) -> float:
    """Harf düzeyinde değişim oranı: Levenshtein(kaynak, hipotez) / kaynağın harf sayısı.

    İki metin de katlanır (fold_key): "bugun cok guzel → Bugün çok güzel." 0 verir. Bilinen kısaltma
    açılımları oran hesaplanmadan önce geri alınır; yoksa kısa bir tweette tek bir "tşk →
    teşekkürler" bile oranı 1'in üstüne çıkarırdı.
    """
    a = fold_key(source)
    if not a:
        return 0.0
    kept = [edit for edit in split_edits(source, hypothesis) if not expands_short_form(edit)]
    return char_distance(a, fold_key(rebuild(source, kept))) / len(a)


def apply_char_guard(
    source: str, hypothesis: str, max_ratio: float, hit_length_limit: bool = False
) -> tuple[str, bool]:
    """(çıktı, kemer_devreye_girdi_mi) döndürür.

    Hipotez boşsa, üretim sınırına dayandıysa ya da harf oranı max_ratio'yu aşıyorsa kaynak cümle döner.
    """
    source = squeeze_spaces(source)
    hypothesis = squeeze_spaces(hypothesis)
    if not hypothesis or hit_length_limit or char_change_ratio(source, hypothesis) > max_ratio:
        return source, True
    return hypothesis, False
