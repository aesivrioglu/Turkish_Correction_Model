"""Terminalden cümle düzeltme: ince ayarlı modeli yükler, verilen cümleleri düzeltip ekrana yazar.

Elle denemek içindir: çıktı dosyaya yazılmaz, skor hesaplanmaz. Modelin
yüklenmesi ve cevabın üretilmesi scripts/predict.py'deki işlevlerle yapılır
(aynı istem, aynı durdurucu, açgözlü kod çözme). Bir fark var: Kaggle'da temel
model 4-bit yüklenir, yerelde (CPU) fp32. Adaptör aynı olsa da ağırlıklar
birebir aynı olmadığı için çıktı, raporda skorlanan çıktıdan yer yer farklı
olabilir. Skor için her zaman predict.py + evaluate.py kullanılır.

Varsayılan talimat "yalnızca düzelt"tir (K29: kural etiketi 2026-12-02'de
modelden çıkarıldı; D1, D2 ve D2-v4 bu talimatla eğitildi). Etiketli eski pilot
adaptörleri için --mode label verilir.

Cümle üç yoldan verilebilir:
    python scripts/correct.py --adapter <klasör> "cümle 1" "cümle 2"
    python scripts/correct.py --adapter <klasör> --file cumleler.txt    # satır başına bir cümle
    python scripts/correct.py --adapter <klasör>                        # etkileşimli; boş satır çıkar

Yerelde model CPU'da fp32 yüklenir: 2B parametreli bir model yaklaşık 8–10 GB
bellek tutar ve cümle başına onlarca saniye sürebilir. Model bir kez yüklenir,
sonra her cümle aynı modelle düzeltilir.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from predict import base_model_of, inference_settings, load_model, predict
from trgec.config import load_config
from trgec.formats import MODE_CORRECT, MODE_LABEL


def show(row: dict, mode: str) -> None:
    """Bir cümlenin sonucunu okunur biçimde yazar."""
    print(f"girdi  : {row['source']}")
    print(f"düzeltme: {row['hypothesis']}" + ("   (değişiklik yok)" if row["hypothesis"] == row["source"] else ""))
    if mode == MODE_LABEL:
        if row["edits"]:
            for edit in row["edits"]:
                print(f"  {edit['source']} => {edit['target']} | {edit['rule']}")
        else:
            print("  (liste boş)")
    if not row["well_formed"] or row["hit_length_limit"]:
        problem = "çıktı beklenen biçimde değil" if not row["well_formed"] else "çıktı uzunluk sınırına takıldı"
        print(f"  uyarı: {problem}; ham çıktı:\n{row['raw_output']}")
    print()


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stdin.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sentences", nargs="*", help="düzeltilecek cümleler (verilmezse --file ya da etkileşimli kip)")
    parser.add_argument("--file", help="satır başına bir cümle içeren metin dosyası (UTF-8)")
    parser.add_argument("--adapter", help="LoRA adaptörünün klasörü (verilmezse temel model eğitimsiz haliyle çalışır)")
    parser.add_argument("--model", help="temel modelin Hugging Face kimliği (varsayılan: adaptörün kayıtlı temel modeli)")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--mode", default=MODE_CORRECT, choices=[MODE_LABEL, MODE_CORRECT], help="correct = yalnızca düzelt (varsayılan, K29), label = düzelt ve etiketle (eski pilot adaptörleri için)")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()

    import torch

    config = load_config(args.config)
    adapter_dir = Path(args.adapter) if args.adapter else None
    model_id = args.model or (base_model_of(adapter_dir) if adapter_dir else None)
    if not model_id:
        raise SystemExit("Model belli değil: --adapter ya da --model ver.")
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    settings = inference_settings(config, args.mode, batch_size=1)

    print(f"yükleniyor: {model_id} | adaptör: {adapter_dir} | {device} | talimat: {args.mode}", flush=True)
    tokenizer, model = load_model(model_id, adapter_dir, device, config["training"]["load_in_4bit"], config["model"].get("plain_prompt"))
    print("hazır\n", flush=True)

    def run(sentences: list[str]) -> None:
        records = [{"id": str(i), "source": s} for i, s in enumerate(sentences)]
        start = time.time()
        rows = predict(records, tokenizer, model, device, settings, progress=False)
        seconds = time.time() - start
        for row in rows:
            show(row, args.mode)
        print(f"({len(rows)} cümle, {seconds:.1f} sn; cümle başına {seconds / max(len(rows), 1):.1f} sn)\n")

    if args.sentences or args.file:
        sentences = list(args.sentences)
        if args.file:
            sentences += Path(args.file).read_text(encoding="utf-8").splitlines()
        run([s.strip() for s in sentences if s.strip()])
        return

    print("Cümleyi yazıp Enter'a bas; çıkmak için boş satır.")
    while True:
        try:
            line = input("> ").strip()
        except EOFError:
            break
        if not line:
            break
        run([line])


if __name__ == "__main__":
    main()
