"""Çıkarım sonrası süzgeçleri ve iki hipotezin uzlaşmasını tahmin dosyalarına uygular (rapor 10).

Girdi:  bir ya da iki çalışmanın tahmin klasörü (JSONL: {"id", "source", "hypothesis", "well_formed"})
Çıktı:  outputs/predictions/<cikti>/<set>.jsonl  ve  <set>.meta.json
        Skorlamak için: python scripts/evaluate.py --predictions outputs/predictions/<cikti>/<set>.jsonl --testset <set>

Örnekler:
    # D2 + iki süzgeç + emniyet kemeri
    python scripts/postprocess.py --a <D2 klasörü> --out d2_suzgec --guard 0.5 --sets gpt_dev,oscar_dev
    # D2 ile D2-v4'ün uzlaşması, süzgeçsiz
    python scripts/postprocess.py --a <D2> --b <D2-v4> --out uzlasma --no-distant --no-zemberek --sets gpt_dev
    # Yalnızca emniyet kemeri (ham model çıktısı)
    python scripts/postprocess.py --a <D2> --out d2_kemer --no-distant --no-zemberek --guard 0.5 --sets gpt_dev

Sıra: emniyet kemeri her modelin ham çıktısına uygulanır (devreye girerse o modelin çıktısı kaynak
cümle sayılır), sonra uzlaşma, sonra süzgeçler. Böylece iki modelden biri bir cümlede raydan çıktıysa
o cümleye hiç dokunulmaz.

Model yeniden çalıştırılmaz; yalnızca var olan tahminler süzülür. Test setleri bu betikle ancak
nihai değerlendirmede ve önceden kayda geçirilmiş yapılandırmayla işlenir (K16, K33 taslağı).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from trgec.convert import read_jsonl
from trgec.guard import apply_char_guard
from trgec.postprocess import postprocess, word_checker


def load(folder: Path, name: str) -> list[dict]:
    path = folder / f"{name}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} yok.")
    return read_jsonl(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--a", required=True, help="birinci çalışmanın tahmin klasörü")
    parser.add_argument("--b", help="ikinci çalışmanın tahmin klasörü (verilirse uzlaşma uygulanır)")
    parser.add_argument("--out", required=True, help="çıktı çalışmasının adı (outputs/predictions altında)")
    parser.add_argument("--sets", required=True, help="virgülle ayrılmış set adları")
    parser.add_argument("--no-distant", action="store_true", help="uzak değişim süzgecini kapat")
    parser.add_argument("--no-zemberek", action="store_true", help="geçersiz sözcük süzgecini kapat")
    parser.add_argument("--guard", type=float, default=None,
                        help="emniyet kemeri eşiği (harf oranı, K33 taslağı); verilmezse kemer çalışmaz")
    parser.add_argument("--out-root", default="outputs/predictions")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    is_word = None if args.no_zemberek else word_checker()
    out_dir = Path(args.out_root) / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in args.sets.split(","):
        rows_a = load(Path(args.a), name)
        rows_b = load(Path(args.b), name) if args.b else None
        if rows_b is not None and [r["id"] for r in rows_a] != [r["id"] for r in rows_b]:
            raise ValueError(f"{name}: iki tahmin dosyasının kimlik sırası farklı.")
        totals: Counter = Counter()
        changed = guarded = 0
        out_rows = []
        for k, row in enumerate(rows_a):
            pair = [row] + ([rows_b[k]] if rows_b is not None else [])
            hypotheses, triggered = [], False
            for r in pair:
                hypothesis = r["hypothesis"]
                if args.guard is not None:
                    hypothesis, hit = apply_char_guard(r["source"], hypothesis, args.guard, bool(r.get("hit_length_limit")))
                    triggered |= hit
                hypotheses.append(hypothesis)
            other = hypotheses[1] if rows_b is not None else None
            result = postprocess(row["source"], hypotheses[0], other=other, drop_distant=not args.no_distant, is_word=is_word)
            totals.update(result.reverted)
            changed += result.text != " ".join(row["hypothesis"].split())
            guarded += triggered
            out_rows.append({
                "id": row["id"], "source": row["source"], "hypothesis": result.text,
                "hypothesis_a": row["hypothesis"], **({"hypothesis_b": rows_b[k]["hypothesis"]} if rows_b is not None else {}),
                "well_formed": all(r.get("well_formed", True) for r in pair),
                "hit_length_limit": any(bool(r.get("hit_length_limit")) for r in pair),
                "guard_triggered": triggered, "kept_edits": result.kept, "reverted": dict(result.reverted),
            })
        with open(out_dir / f"{name}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for r in out_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        meta = {
            "a": args.a, "b": args.b, "drop_distant": not args.no_distant, "zemberek": not args.no_zemberek,
            "guard": args.guard, "guard_triggered": guarded,
            "n": len(out_rows), "sentences_changed_by_postprocess": changed, "reverted": dict(totals),
        }
        (out_dir / f"{name}.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"{name}: {len(out_rows)} cümle, son işlemle değişen {changed}, kemer {guarded}, geri alınan {dict(totals)}")


if __name__ == "__main__":
    main()
