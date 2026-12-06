"""Gerçek metindeki hata türlerinin dağılımı ve eğitim verisindeki karşılığı (rapor 08, bölüm 7).

İki ölçüm yapar; ikisi de yalnızca eğitim, doğrulama ve OSCAR GEC eğitim havuzunu okur (test setleri yok):

1. Tür dağılımı: her kaynak-hedef çiftinin token farkları (trgec.edits.token_edits, iç kullanım) kurallarla
   türlere ayrılır. Gerçek metin: OSCAR GEC havuzu (eğitimde yok; altınlar kirli ama kaynaklar gerçek
   web metni), oscar_dev, gpt_dev. Eğitim: D2-v4'ün yedi dosyası.
2. Aday kategoriler: elle seçilen kalıpların (zamir + de/da, sosyal medya kısaltması...) OSCAR kaynaklarında
   kaç cümlede geçtiği, eğitimde kaç düzeltme örneği olduğu ve taşıyıcı olabilecek doğru cümle sayısı.
   Sayımlar düzenli ifadeyle yapılır, yaklaşıktır (doğru kullanımlar da sayılabilir: bende, oda).

Kullanım:
    python scripts/error_profile.py --config configs/base.yaml [--out outputs/eval/error_profile.json]
"""
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from trgec.edits import token_edits
from trgec.text import tr_lower

ROOT = Path(".")
PROC = ROOT / "data" / "processed"
REAL = {"oscar_havuz": PROC / "pools" / "oscar_error_pool.jsonl", "oscar_dev": PROC / "oscar_dev.jsonl", "gpt_dev": PROC / "gpt_dev.jsonl"}
TRAIN = ["gecturk_train_v3", "edge_train_v3", "edge_train_v3_organik", "gpt_train_v3", "organic_clean_v3", "gecturk_dada_v4", "edge_train_v4_ek"]

FOLD = str.maketrans("çğıöşüÇĞİÖŞÜâîûÂÎÛ", "cgiosuCGIOSUaiuAIU")
VOWELS = set("aeıioöuüâîû")
LETTERS = "a-zçğıöşüâîû"
PUNCT_EDGE = re.compile(r"^[^\w']+|[^\w']+$")
DADA = {"da", "de", "ta", "te"}
MI = re.compile(r"^m[ıiuü](?:y[ıiuü]m|s[ıiuü]n|y[ıiuü]z|s[ıiuü]n[ıiuü]z|d[ıiuü]r|yd[ıiuü]|yd[ıiuü]m|yd[ıiuü]n|yd[ıiuü]k|ym[ıiuü]ş|ler|lar|d[ıiuü]rlar|ki)?$")
PRONOUNS = {"ben", "sen", "o", "biz", "siz", "onlar", "bu", "şu"}
COLLOQ = [
    (re.compile(r"yo[mnz]?$"), re.compile(r"yor(um|sun|uz)?$")),
    (re.compile(r"c[ae][mkz]$|c[ae]ğ[ıi]m$"), re.compile(r"(ac|ec)a?[ğk](ım|im|ız|iz)$|acak|ecek")),
]
COLLOQ_WORDS = {"bi": "bir", "şöle": "şöyle", "böle": "böyle", "napıyon": "ne yapıyorsun", "naber": "ne haber",
                "burda": "burada", "şurda": "şurada", "orda": "orada", "nerde": "nerede", "nası": "nasıl",
                "diil": "değil", "deil": "değil", "diye": "diye", "gibi": "gibi", "bişey": "bir şey", "bişi": "bir şey",
                "herkez": "herkes", "yanlız": "yalnız", "tabi": "tabii", "malesef": "maalesef", "birsürü": "bir sürü"}


def core(tok: str) -> str:
    return PUNCT_EDGE.sub("", tok.replace("’", "'"))


def fold(s: str) -> str:
    return tr_lower(s).translate(FOLD)


def skeleton(s: str) -> str:
    return "".join(ch for ch in tr_lower(s) if ch not in VOWELS)


def squeeze(s: str) -> str:
    return re.sub(r"(.)\1{2,}", r"\1", s)


def lev(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def classify(src: tuple, tgt: tuple) -> str:
    s = [core(t) for t in src]
    t = [core(x) for x in tgt]
    s_raw, t_raw = " ".join(src), " ".join(tgt)
    if " ".join(s) == " ".join(t):
        return "noktalama"
    s, t = [w for w in s if w], [w for w in t if w]
    sl, tl = [tr_lower(w) for w in s], [tr_lower(w) for w in t]
    if not s or not t:
        return "kelime_ekleme_silme"
    # birleşme / ayrılma
    if len(s) == 1 and len(t) == 2 and sl[0] == tl[0] + tl[1]:
        if tl[1] in DADA:
            return "zamir_dada_bitisik" if tl[0] in PRONOUNS else "bag_dada_bitisik"
        if tl[1] == "ki":
            return "ki_bitisik"
        if MI.match(tl[1]):
            return "soru_eki_bitisik"
        if tl[0] in {"ya"} and tl[1] in {"da"}:
            return "bag_dada_bitisik"
        return "bitisik_yazilmis"
    if len(s) == 2 and len(t) == 1 and sl[0] + sl[1] == tl[0]:
        if sl[1] in DADA:
            return "bulunma_eki_ayri"
        if sl[1] == "ki":
            return "ki_ayri"
        return "ayri_yazilmis"
    if len(s) == 2 and len(t) == 2 and sl[0] == tl[0] and len(s) == len(t):
        pass
    if len(s) == 1 and len(t) == 1:
        a, b = s[0], t[0]
        al, bl = tr_lower(a), tr_lower(b)
        if al == bl:
            return "buyuk_harf"
        if al.replace("'", "") == bl.replace("'", ""):
            return "kesme_eksik" if "'" in b else "kesme_fazla"
        if fold(a) == fold(b):
            return "duzeltme_isareti" if any(c in b for c in "âîûÂÎÛ") and not any(c in b for c in "çğıöşüÇĞİÖŞÜ") else "turkce_karakter"
        if fold(a.replace("'", "")) == fold(b.replace("'", "")):
            return "turkce_karakter+kesme"
        if squeeze(al) != al and (squeeze(al) == bl or lev(squeeze(al), bl) <= 1):
            return "harf_uzatma"
        if al in COLLOQ_WORDS and COLLOQ_WORDS[al].split()[0] == bl:
            return "konusma_dili" if al not in ("herkez", "yanlız", "tabi", "malesef") else "yaygin_yanlis"
        for short, full in COLLOQ:
            if short.search(al) and full.search(bl) and al[:2] == bl[:2]:
                return "konusma_dili"
        if len(al) <= 5 and len(bl) >= len(al) + 2 and skeleton(bl) == al.replace("'", ""):
            return "sesli_harf_dusurme"
        if len(al) >= 2 and len(bl) > len(al) + 2 and skeleton(bl).startswith(skeleton(al)) and not set(al) & VOWELS:
            return "sesli_harf_dusurme"
        d = lev(fold(al), fold(bl))
        if d <= 2:
            # ek ünsüzü benzeşmesi: kitapda -> kitapta, 3'de -> 3'te
            if re.search(r"[fstkçşhp]'?d[ae]", al) and re.search(r"[fstkçşhp]'?t[ae]", bl):
                return "unsuz_benzesmesi"
            if fold(al)[:-3] == fold(bl)[:-3] and d <= 1 and len(al) > 4:
                return "ek_hatasi"
            return "harf_hatasi"
        return "kelime_degisimi"
    if len(s) == 2 and len(t) == 1 and tl[0] == squeeze(sl[0] + sl[1]):
        return "ayri_yazilmis"
    if sum(len(w) for w in sl) == sum(len(w) for w in tl) and "".join(sl) == "".join(tl):
        return "bosluk_karisik"
    return "cok_kelimeli_degisim"


def load(path: Path, limit: int | None = None):
    with path.open(encoding="utf-8") as fh:
        for n, line in enumerate(fh):
            if limit and n >= limit:
                break
            yield json.loads(line)


def split_block(src: tuple, tgt: tuple):
    """Çok tokenlı bir değişimi, Türkçe karakter ve büyük harf farkı yok sayılarak hizalanan parçalara böler."""
    from difflib import SequenceMatcher
    if len(src) == len(tgt) and len(src) > 1:
        for a, b in zip(src, tgt):
            if a != b:
                yield (a,), (b,)
        return
    fs = [fold(core(x)).replace("'", "") for x in src]
    ft = [fold(core(x)).replace("'", "") for x in tgt]
    ops = SequenceMatcher(a=fs, b=ft, autojunk=False).get_opcodes()
    if len(ops) == 1:
        yield src, tgt
        return
    for tag, i1, i2, j1, j2 in ops:
        if tag == "equal":
            for a, b in zip(src[i1:i2], tgt[j1:j2]):
                if a != b:
                    yield (a,), (b,)
        elif i2 - i1 == j2 - j1 and i2 - i1 > 1:
            for a, b in zip(src[i1:i2], tgt[j1:j2]):
                yield (a,), (b,)
        else:
            yield src[i1:i2], tgt[j1:j2]


def profile(records) -> tuple[Counter, dict]:
    counts, examples = Counter(), defaultdict(Counter)
    for r in records:
        for e in token_edits(r["source"], r["target"]):
            for s, t in split_block(e.source, e.target):
                kind = classify(s, t)
                counts[kind] += 1
                examples[kind][(" ".join(core(x) for x in s), " ".join(core(x) for x in t))] += 1
    return counts, examples


# Aday kategorilerin kalıpları: (hatalı biçim, doğru biçim); büyük harfe duyarlı olan yalnızca kesme_cok_ek.
B = r"(?<![\w'])"  # sözcük başı (kesme işareti sözcüğün parçası sayılır)
E = r"(?![\w'])"   # sözcük sonu
CANDIDATES = {
  "zamir_dada": (rf"{B}(?:bende|sende|oda|bizde|sizde|onlarda|buda|şuda){E}", rf"{B}(?:ben de|sen de|o da|biz de|siz de|onlar da|bu da|şu da){E}"),
  "kesme_cok_ek": (r"\b[A-ZÇĞİÖŞÜ][a-zçğıöşü]{2,}(?:d[ae]ki|t[ae]ki|d[ae]d[ıiuü]r|t[ae]d[ıiuü]r|d[ae]n|t[ae]n)(?:ler|lar)?\b", r"\b[A-ZÇĞİÖŞÜ][a-zçğıöşü]{2,}'(?:(?:d|t)[ae](?:ki|d[ıiuü]r|ymış|ydı)|(?:d|t)[ae]n(?:d[ıiuü]r)?|[ıiuü]?m[ıiuü]z|n[ıiuü]n(?:ki)?)"),
  "sosyal_kisaltma": (rf"{B}(?:slm|mrb|mrhb|tşk|tşkler|tsk|cvp|msj|tlf|ltfn|ltf|fln|tmm|bnm|nbr|kib|bşy|dğl){E}", rf"{B}(?:selam|merhaba|teşekkürler|teşekkür|cevap|mesaj|telefon|lütfen|falan|tamam|benim|ne haber|bir şey|değil){E}"),
  "konusma_gelecek": (rf"{B}\w+(?:[ıiuü]ca[mkz]|[ıiuü]ce[mkz]|[ıiuü]cak|[ıiuü]cek|acam|ecem|acaz|ecez){E}", rf"{B}\w+(?:acağım|eceğim|acağız|eceğiz|acak|ecek){E}"),
  "konusma_kalip": (rf"{B}(?:burda|şurda|orda|nerde|burdan|ordan|nerden|burdaki|ordaki|nerdeyse|yukarda|heralde|felan|deil|diil|deyil|diyip|diyince|meraba){E}", rf"{B}(?:burada|şurada|orada|nerede|buradan|oradan|nereden|buradaki|oradaki|neredeyse|yukarıda|herhalde|falan|değil|deyip|deyince|merhaba){E}"),
  "unsuz_benzesme": (r"\w*[çfhkpsşt]'?d(?:a|e|an|en|aki|eki)\b", r"\w*[çfhkpsşt]'?t(?:a|e|an|en|aki|eki)\b"),
  "bitisik_kalip": (rf"{B}(?:hoşgeldin\w*|hoşbulduk|hoşçakal\w*|geçmişolsun|birsürü|üstüste|artarda|sıradışı|hergün|şuan\w*|nekadar\w*|nezaman|heryer\w*|iyiki){E}", rf"{B}(?:hoş geldin|hoş bulduk|hoşça kal|geçmiş olsun|bir sürü|üst üste|art arda|sıra dışı|her gün|şu an|ne kadar|ne zaman|her yer|iyi ki){E}"),
  "tabii": (rf"{B}tabi{E}(?! olm| ol)", rf"{B}tabii{E}"),
}


def candidate_table(train_records: list[dict], dev: dict[str, list[dict]]) -> list[list]:
    """Aday kategori başına: OSCAR kaynağında hatalı biçimli cümle, eğitimde düzeltme, doğrulama setlerinde düzeltme."""
    oscar = list(load(REAL["oscar_havuz"]))
    rows = []
    for cat, (wrong, right) in CANDIDATES.items():
        wr = re.compile(wrong)
        f = (lambda s: s) if cat == "kesme_cok_ek" else tr_lower
        fixed = lambda r: len(wr.findall(f(r["source"]))) > len(wr.findall(f(r["target"])))
        rows.append([cat, sum(1 for r in oscar if wr.search(f(r["source"]))), sum(1 for r in train_records if fixed(r))]
                    + [sum(1 for r in recs if fixed(r)) for recs in dev.values()])
    return rows


def main() -> None:
    import argparse

    from trgec.config import load_config

    global ROOT, PROC, REAL
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--out", default="outputs/eval/error_profile.json")
    args = parser.parse_args()
    PROC = Path(load_config(args.config)["paths"]["processed"])
    REAL = {"oscar_havuz": PROC / "pools" / "oscar_error_pool.jsonl", "oscar_dev": PROC / "oscar_dev.jsonl", "gpt_dev": PROC / "gpt_dev.jsonl"}
    out = {}
    real_profiles = {}
    for name, path in REAL.items():
        c, ex = profile(load(path))
        real_profiles[name] = (c, ex)
    train_c, train_ex = Counter(), defaultdict(Counter)
    per_file = {}
    for name in TRAIN:
        c, ex = profile(load(PROC / f"{name}.jsonl"))
        per_file[name] = c
        train_c.update(c)
        for k, v in ex.items():
            train_ex[k].update(v)
    kinds = sorted(set(train_c) | {k for c, _ in real_profiles.values() for k in c}, key=lambda k: -real_profiles["oscar_havuz"][0][k])
    print(f"{'tür':26s} {'OSCAR havuz %':>13s} {'oscar_dev %':>11s} {'gpt_dev %':>9s} {'eğitim n':>9s} {'eğitim %':>8s}")
    tot = {n: sum(c.values()) for n, (c, _) in real_profiles.items()}
    ttot = sum(train_c.values())
    rows = []
    for k in kinds:
        row = [k] + [100 * real_profiles[n][0][k] / tot[n] for n in REAL] + [train_c[k], 100 * train_c[k] / ttot]
        rows.append(row)
        print(f"{k:26s} {row[1]:13.1f} {row[2]:11.1f} {row[3]:9.1f} {row[4]:9d} {row[5]:8.2f}")
    print("toplam düzenleme:", tot, "eğitim:", ttot)
    for kind in ["harf_hatasi", "kelime_degisimi", "sesli_harf_dusurme", "konusma_dili", "ek_hatasi", "bitisik_yazilmis", "ayri_yazilmis", "unsuz_benzesmesi", "zamir_dada_bitisik"]:
        top = real_profiles["oscar_havuz"][1][kind].most_common(40)
        print(f"\n== OSCAR havuzunda en sık '{kind}' (eğitimdeki sayı) ==")
        print("  " + "; ".join(f"{a}→{b} {n} ({train_ex[kind].get((a, b), 0)})" for (a, b), n in top))
    out = {"rows": rows, "per_file": {k: dict(v) for k, v in per_file.items()},
           "oscar_top": {k: [(a, b, n, train_ex[k].get((a, b), 0)) for (a, b), n in v.most_common(300)] for k, v in real_profiles["oscar_havuz"][1].items()},
           "gpt_dev_top": {k: [(a, b, n) for (a, b), n in v.most_common(100)] for k, v in real_profiles["gpt_dev"][1].items()}}
    train_records = [r for name in TRAIN for r in load(PROC / f"{name}.jsonl")]
    dev = {name: list(load(PROC / f"{name}.jsonl")) for name in ("gpt_dev", "oscar_dev", "gecturk_dev_2k", "edge_dev")}
    cand = candidate_table(train_records, dev)
    print()
    print(f"{'aday kategori':18s} {'OSCAR (cümle)':>13s} {'eğitimde düzeltme':>18s} " + " ".join(f"{n:>15s}" for n in dev))
    for row in cand:
        print(f"{row[0]:18s} {row[1]:13d} {row[2]:18d} " + " ".join(f"{d:15d}" for d in row[3:]))
    out["candidates"] = cand
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
