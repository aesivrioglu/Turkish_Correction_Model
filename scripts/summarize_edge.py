"""Uç durum doğrulama setinin (edge_dev) kategori bazında özeti.

Her kategori için iki tür örnek var (rapor 05, bölüm 8):
    hatalı      tek bir uç durum hatası eklenmiş cümle; hedef taşıyıcının kendisi
    dokunulmaz  o kategorinin doğru bir örneğini içeren, değişmemesi gereken cümle

Raporlanan:
    tam düzeltme   hatalı cümlelerde model çıktısının hedefle birebir aynı olma oranı
    P / R / F0.5   ERRANT-TR (cs) cümle sayımlarından, kategori içinde toplanarak
    bozma          dokunulmaz cümlelerde modelin herhangi bir değişiklik yapma oranı

Kullanım:
    python scripts/summarize_edge.py --run pilot5__Mecellem-Qwen3-1.7B-TR__correct \
        --predictions outputs/kaggle/pilot5/acilan/predictions/<koşu>/edge_dev.jsonl
Önce scripts/evaluate.py ile outputs/eval/<koşu>/edge_dev.json üretilmiş olmalı.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from trgec.config import load_config
from trgec.convert import read_jsonl
from trgec.text import squeeze_spaces


def f_beta(tp: int, fp: int, fn: int, beta: float = 0.5) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 1.0
    r = tp / (tp + fn) if tp + fn else 1.0
    f = (1 + beta**2) * p * r / (beta**2 * p + r) if p + r else 0.0
    return p, r, f


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", required=True, help="outputs/eval altındaki koşu klasörü")
    parser.add_argument("--predictions", required=True, help="edge_dev tahmin dosyası (JSONL)")
    parser.add_argument("--set", default="edge_dev", dest="name", help="edge_dev ya da edge_dev_v4 (K32)")
    parser.add_argument("--config", default="configs/base.yaml")
    args = parser.parse_args()
    config = load_config(args.config)

    gold = {r["id"]: r for r in read_jsonl(Path(config["paths"]["processed"]) / f"{args.name}.jsonl")}
    hyp = {r["id"]: squeeze_spaces(r["hypothesis"]) for r in read_jsonl(Path(args.predictions))}
    scores = json.loads((Path(config["paths"]["outputs"]) / "eval" / args.run / f"{args.name}.json").read_text(encoding="utf-8"))
    counts = dict(zip(scores["ids"], scores["sentence_counts"]["cs"]))

    rows: dict[str, dict] = defaultdict(lambda: {"n": 0, "exact": 0, "tp": 0, "fp": 0, "fn": 0, "contrast": 0, "broken": 0})
    for rid, record in gold.items():
        if rid not in hyp:
            raise SystemExit(f"Tahmin yok: {rid}")
        if record["rules"]:
            row = rows[record["rules"][0]]
            row["n"] += 1
            row["exact"] += hyp[rid] == record["target"]
            tp, fp, fn = counts[rid]
            row["tp"] += tp
            row["fp"] += fp
            row["fn"] += fn
        else:
            row = rows[record["extra"]["contrast_for"]]
            row["contrast"] += 1
            row["broken"] += hyp[rid] != record["source"]

    print(f"{'kategori':16s} {'n':>4s} {'tam %':>6s} {'P':>6s} {'R':>6s} {'F0.5':>6s} {'dokunulmaz':>10s} {'bozma %':>8s}")
    total = {"n": 0, "exact": 0, "tp": 0, "fp": 0, "fn": 0, "contrast": 0, "broken": 0}
    result = {}
    for category in sorted(rows):
        row = rows[category]
        for key in total:
            total[key] += row[key]
        p, r, f = f_beta(row["tp"], row["fp"], row["fn"])
        exact = 100 * row["exact"] / row["n"] if row["n"] else float("nan")
        broken = 100 * row["broken"] / row["contrast"] if row["contrast"] else float("nan")
        result[category] = {**row, "P": p, "R": r, "F0.5": f}
        print(f"{category:16s} {row['n']:4d} {exact:6.1f} {100*p:6.1f} {100*r:6.1f} {100*f:6.1f} {row['contrast']:10d} {broken:8.1f}")
    p, r, f = f_beta(total["tp"], total["fp"], total["fn"])
    print(f"{'TOPLAM':16s} {total['n']:4d} {100*total['exact']/max(total['n'],1):6.1f} {100*p:6.1f} {100*r:6.1f} {100*f:6.1f} "
          f"{total['contrast']:10d} {100*total['broken']/max(total['contrast'],1):8.1f}")
    out = Path(config["paths"]["outputs"]) / "eval" / args.run / f"{args.name}_categories.json"
    out.write_text(json.dumps({"categories": result, "total": total}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("->", out)


if __name__ == "__main__":
    main()
