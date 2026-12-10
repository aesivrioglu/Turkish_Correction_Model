"""K34 seçim kuralını uygular: ızgara koşularını NevAI-v1 ile karşılaştırır.

Kural (docs/01_KARARLAR.md, K34; sonuçlar görülmeden koda döküldü). Bir koşu tabanın yerini
ancak üç koşulun hepsi sağlanırsa alır:
    1. Üç seçim setinin (gecturk_dev_2k, gpt_dev, oscar_dev) ortalama F0.5'i tabandan en az
       1 puan yüksek; fark, aynı ayarın iki seed'i arasındaki farktan da büyük (--seed-pair).
    2. Ortalama farkın eşleştirilmiş bootstrap %95 aralığı sıfırın üstünde.
    3. Beş setin hiçbirinde (üç seçim seti, edge_dev, edge_dev_v4) anlamlı biçimde kötü değil:
       farkın %95 aralığının tamamı sıfırın altında değil.
Ayrıca aşama 2 için "en iyi" koşu yazılır: üç set ortalaması en yüksek olan (eşik yok).

Girdi: outputs/eval/<koşu>/<set>.json (scripts/evaluate.py; ERRANT-TR cs, cümle başına sayılar).
Skorlar ham çıktılardan: süzgeç ve emniyet kemeri yok. Yalnızca doğrulama setleri.

Örnek (aşama 1):
    python scripts/compare_k34.py --runs k34_lr1e-4__Mecellem-Qwen3-1.7B-TR__correct k34_lr4e-4__Mecellem-Qwen3-1.7B-TR__correct

Sınama: D2-v4'ü D2 ile karşılaştırınca rapor 08'deki farklar yeniden çıkmalı:
    python scripts/compare_k34.py --base d2_v3__Mecellem-Qwen3-1.7B-TR__correct__n512 --runs d2_v4__Mecellem-Qwen3-1.7B-TR__correct
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from trgec.bootstrap import paired_bootstrap, paired_bootstrap_mean
from trgec.metrics import prf

BASE = "d2_v4__Mecellem-Qwen3-1.7B-TR__correct"  # NevAI-v1
SELECTION_SETS = ("gecturk_dev_2k", "gpt_dev", "oscar_dev")
GUARD_SETS = SELECTION_SETS + ("edge_dev", "edge_dev_v4")
CLEAN_SETS = ("gecturk_dev_2k", "gpt_dev_clean", "oscar_dev_clean", "edge_dev", "edge_dev_v4")  # yalnızca rapor
MIN_GAIN = 1.0  # puan


def load(eval_dir: Path, run: str, name: str) -> dict:
    path = eval_dir / run / f"{name}.json"
    if not path.exists():
        raise SystemExit(f"Skor dosyası yok: {path} (önce scripts/evaluate.py)")
    return json.loads(path.read_text(encoding="utf-8"))


def aligned_counts(base: dict, other: dict) -> tuple[list, list]:
    """İki koşunun cümle başına sayıları, tabanın cümle sırasıyla. Cümle kümeleri aynı olmalı."""
    if sorted(base["ids"]) != sorted(other["ids"]):
        raise SystemExit(f"{other.get('run')} ile {base.get('run')} farklı cümlelerde ölçülmüş ({other.get('testset')})")
    position = {sentence: i for i, sentence in enumerate(other["ids"])}
    counts = other["sentence_counts"]["cs"]
    return base["sentence_counts"]["cs"], [counts[position[sentence]] for sentence in base["ids"]]


def f05(result: dict) -> float:
    counts = result["sentence_counts"]["cs"]
    return prf(sum(c[0] for c in counts), sum(c[1] for c in counts), sum(c[2] for c in counts), 0.5)[2]


def fmt(value: float, signed: bool = False) -> str:
    text = f"{value:+.1f}" if signed else f"{value:.1f}"
    return text.replace(".", ",").replace("-", "−")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", nargs="+", required=True, help="karşılaştırılacak tahmin koşuları (outputs/eval altındaki klasör adları)")
    parser.add_argument("--base", default=BASE, help=f"taban koşu (varsayılan: NevAI-v1, {BASE})")
    parser.add_argument("--seed-pair", nargs=2, metavar=("SEED42", "SEED43"), help="aynı ayarın iki seed'i: aralarındaki fark eşiğe eklenir")
    parser.add_argument("--eval-dir", default="outputs/eval")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--json", help="sonuçları ayrıca bu dosyaya yaz")
    args = parser.parse_args()

    eval_dir = Path(args.eval_dir)
    base = {name: load(eval_dir, args.base, name) for name in GUARD_SETS}

    def mean_f05(run: str) -> float:
        return 100 * sum(f05(load(eval_dir, run, name)) for name in SELECTION_SETS) / len(SELECTION_SETS)

    seed_gap = abs(mean_f05(args.seed_pair[0]) - mean_f05(args.seed_pair[1])) if args.seed_pair else 0.0
    threshold = max(MIN_GAIN, seed_gap)
    rows = []
    for run in args.runs:
        other = {name: load(eval_dir, run, name) for name in GUARD_SETS}
        per_set = {}
        for name in GUARD_SETS:
            counts_base, counts_run = aligned_counts(base[name], other[name])
            result = paired_bootstrap(counts_run, counts_base, n_boot=args.n_boot)
            per_set[name] = {key: 100 * result[key] for key in ("score_a", "diff", "low", "high")}
        mean = paired_bootstrap_mean([aligned_counts(base[name], other[name])[::-1] for name in SELECTION_SETS], n_boot=args.n_boot)
        mean = {key: 100 * mean[key] for key in ("score_a", "score_b", "diff", "low", "high")}
        conditions = {
            "1_kazanc": mean["diff"] >= threshold,
            "2_aralik": mean["low"] > 0,
            "3_kotulesme_yok": all(per_set[name]["high"] >= 0 for name in GUARD_SETS),
        }
        clean = {}
        for name in CLEAN_SETS:
            path = eval_dir / run / f"{name}.json"
            if path.exists():
                clean[name] = json.loads(path.read_text(encoding="utf-8")).get("overcorrection_rate")
        rows.append({"run": run, "mean": mean, "per_set": per_set, "conditions": conditions, "passed": all(conditions.values()), "clean_change": clean})

    print(f"Taban: {args.base} | üç set ortalaması {fmt(rows[0]['mean']['score_b'])} | eşik {fmt(threshold)} puan (seed farkı {fmt(seed_gap)})")
    print(f"Eşleştirilmiş bootstrap: {args.n_boot} yineleme, %95 aralık. Fark = koşu − taban, F0.5 puanı.\n")
    header = ["koşu", "üç set ort.", "fark (aralık)", *GUARD_SETS, "1", "2", "3", "sonuç"]
    print("| " + " | ".join(header) + " |")
    print("| " + " | ".join("---" for _ in header) + " |")
    for row in rows:
        mean = row["mean"]
        cells = [row["run"], fmt(mean["score_a"]), f"{fmt(mean['diff'], True)} ({fmt(mean['low'], True)} / {fmt(mean['high'], True)})"]
        for name in GUARD_SETS:
            s = row["per_set"][name]
            cells.append(f"{fmt(s['score_a'])}; {fmt(s['diff'], True)} ({fmt(s['low'], True)} / {fmt(s['high'], True)})")
        cells += ["evet" if row["conditions"][key] else "hayır" for key in ("1_kazanc", "2_aralik", "3_kotulesme_yok")]
        cells.append("GEÇTİ" if row["passed"] else "geçmedi")
        print("| " + " | ".join(cells) + " |")

    candidates = [(row["mean"]["score_a"], row["run"]) for row in rows] + [(rows[0]["mean"]["score_b"], args.base)]
    print(f"\nAşama 2 için en iyi (üç set ortalaması, eşiksiz): {max(candidates)[1]}")
    passed = [row for row in rows if row["passed"]]
    if passed:
        winner = max(passed, key=lambda row: row["mean"]["score_a"])
        print(f"Seçim kuralını geçen: {', '.join(row['run'] for row in passed)} | seçilen: {winner['run']}")
    else:
        print("Seçim kuralını geçen yok: taban ve ayarları kalır.")
    print("\nHatasız cümlede değişiklik oranı (yalnızca rapor; seçimde kullanılmaz):")
    for row in rows:
        print(f"  {row['run']}: " + ", ".join(f"{name} %{fmt(100 * value)}" for name, value in row["clean_change"].items() if value is not None))
    if args.json:
        Path(args.json).write_text(json.dumps({"base": args.base, "threshold": threshold, "seed_gap": seed_gap, "rows": rows}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
