"""Eğitim ve doğrulama hedeflerinin temizliğini ölçer (trgec.quality; iç kullanım).

Test setleri bilerek listede yoktur (K16). Çıktı: outputs/data_audit/<set>.json ve ekranda tablo.

Örnek:
    python scripts/audit_data.py
    python scripts/audit_data.py --sets oscar_train_12k
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from trgec.config import load_config
from trgec.convert import read_jsonl
from trgec.quality import target_flags, unknown_words, zemberek_word_checker

DEFAULT_SETS = ["gecturk_train_12k", "gecturk_dev_2k", "oscar_train_12k", "oscar_dev", "oscar_dev_clean"]
FORBIDDEN = {"movie_reviews", "oscar_test", "tweets"}  # kilitli test setleri (K16)


def group_of(record: dict) -> str:
    """Hatalı ve hatasız örnekler ayrı raporlanır: hatasızda hedefteki hata doğrudan 'dokunma' diye öğretilir."""
    return "hatasız" if record["source"] == record["target"] else "hatalı"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sets", nargs="+", default=DEFAULT_SETS)
    parser.add_argument("--config", default="configs/base.yaml")
    args = parser.parse_args()
    if FORBIDDEN & set(args.sets):
        raise SystemExit(f"Test setleri denetlenmez (K16): {sorted(FORBIDDEN & set(args.sets))}")

    config = load_config(args.config)
    out_dir = Path(config["paths"]["outputs"]) / "data_audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    is_word = zemberek_word_checker()

    print("| Set | Grup | Cümle | İşaretli hedef | " + "Ayrıntı |")
    print("| --- | --- | --- | --- | --- |")
    for name in args.sets:
        records = read_jsonl(Path(config["paths"]["processed"]) / f"{name}.jsonl")
        rows, totals, flagged, counts, unknown = [], Counter(), Counter(), {}, Counter()
        for record in records:
            group = group_of(record)
            flags = target_flags(record["target"], is_word)
            totals[group] += 1
            flagged[group] += bool(flags)
            counts.setdefault(group, Counter()).update(flags)
            unknown.update(unknown_words(record["target"], is_word))
            rows.append({"id": record["id"], "group": group, "flags": flags})
        for group in sorted(totals):
            detail = ", ".join(f"{k} %{100 * v / totals[group]:.1f}" for k, v in counts[group].most_common())
            print(f"| `{name}` | {group} | {totals[group]} | %{100 * flagged[group] / totals[group]:.1f} | {detail} |", flush=True)
        summary = {
            "set": name,
            "groups": {g: {"n": totals[g], "flagged": flagged[g], "flags": dict(counts[g])} for g in totals},
            "top_unknown": unknown.most_common(40),
            "rows": rows,
        }
        (out_dir / f"{name}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
