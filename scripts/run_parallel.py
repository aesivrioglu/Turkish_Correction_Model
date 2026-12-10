"""Birden çok run_pilot.py çağrısını Kaggle'ın iki T4'ünde yan yana çalıştırır.

K34 (2026-12-11): Kaggle oturumunda iki T4 var, run_pilot.py ise yalnızca birini kullanıyor.
Kota oturum süresiyle düştüğü için ikinci kartı kullanmak ek kota harcamaz, süreyi kısaltır.

Nasıl çalışır:
    - Her iş (bir run_pilot.py argüman dizisi) ayrı bir süreçte ve tek bir karta bağlı
      çalışır (CUDA_VISIBLE_DEVICES). Bir kart boşalınca sıradaki işi alır.
    - İkinci kart birkaç dakika sonra başlar (--stagger): iki süreç modeli aynı anda
      yükleyip işlemci belleğini aynı anda doldurmasın.
    - İşlerin çıktısı ekrana "[kart N]" önekiyle yazılır.
    - Her iş kendi özet dosyasına yazar; hepsi bitince özetler tek dosyada birleşir ve zip
      bir kez kurulur. Böylece iki süreç aynı dosyaya aynı anda yazmaz.
    - Bir işin hatası öbürünü durdurmaz; sonunda hata koduyla çıkılır.

Kullanım (Kaggle):
    python scripts/run_parallel.py --gpus 0 1 --jobs \\
        "--config configs/k34_lr1e-4.yaml --models newmindai/Mecellem-Qwen3-1.7B-TR --modes correct" \\
        "--config configs/k34_lr4e-4.yaml --models newmindai/Mecellem-Qwen3-1.7B-TR --modes correct"

Yerel deneme (CPU; kart numarası etkisizdir, yalnızca akış sınanır):
    python scripts/run_parallel.py --stagger 0 --summary <geçici>/ozet.json --no-pack --jobs \\
        "--config configs/k34_lr1e-4.yaml --models ufakai/ufakzeka-1 --modes correct --smoke-test" \\
        "--config configs/k34_lr4e-4.yaml --models ufakai/ufakzeka-1 --modes correct --smoke-test"

Yalnızca doğrulama setleri kullanılır; test setlerine dokunulmaz.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path

from trgec.pilot import merge_summaries, pack_outputs

OWN_FLAGS = ("--summary", "--no-pack", "--append")  # bu bayrakları run_parallel.py kendisi verir
PRINT_LOCK = threading.Lock()


def say(text: str) -> None:
    with PRINT_LOCK:
        sys.stdout.write(text if text.endswith("\n") else text + "\n")
        sys.stdout.flush()


def run_job(command: list[str], env: dict[str, str], prefix: str) -> int:
    """Bir işi çalıştırır; her satırı önekle ekrana yazar. Çıkış kodunu döndürür."""
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, text=True, encoding="utf-8", errors="replace")
    assert process.stdout is not None
    for line in process.stdout:
        say(prefix + line)
    return process.wait()


def visible_gpus(requested: list[str], smoke: bool) -> list[str]:
    """Kullanılabilecek kartlar. Kart sayısı istenenden azsa işler sıraya girer (süre uzar, iş kaybolmaz)."""
    if smoke:
        return requested
    import torch

    available = torch.cuda.device_count()
    if available == 0:
        raise SystemExit("GPU yok. Yerelde yalnızca --smoke-test işleri çalıştırılır (CLAUDE.md).")
    if available < len(requested):
        say(f"UYARI: {len(requested)} kart istendi, {available} kart var; işler sırayla çalışacak.")
    return requested[:available]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--jobs", nargs="+", required=True, help="her biri tırnak içinde bir run_pilot.py argüman dizisi")
    parser.add_argument("--gpus", nargs="+", default=["0", "1"], help="kullanılacak kartlar (varsayılan: 0 1)")
    parser.add_argument("--stagger", type=float, default=180, help="kartların başlama aralığı, saniye (varsayılan: 180)")
    parser.add_argument("--outputs", default="outputs", help="çıktı klasörü (yapılandırmadaki paths.outputs ile aynı olmalı)")
    parser.add_argument("--summary", help="birleşik özet dosyası (varsayılan: <outputs>/pilot_summary.json)")
    parser.add_argument("--append", action="store_true", help="var olan birleşik özete ekle")
    parser.add_argument("--no-pack", action="store_true", help="zip kurma")
    args = parser.parse_args()

    jobs = [shlex.split(job) for job in args.jobs]
    for job in jobs:
        clash = [flag for flag in OWN_FLAGS if flag in job]
        if clash:
            raise SystemExit(f"Bu bayraklar işlere yazılmaz, run_parallel.py kendisi verir: {clash}")
    smoke = all("--smoke-test" in job for job in jobs)
    if not smoke and any("--smoke-test" in job for job in jobs):
        raise SystemExit("Duman testi ile gerçek işler aynı çağrıda karıştırılmaz.")
    gpus = visible_gpus(args.gpus, smoke)

    outputs = Path(args.outputs)
    outputs.mkdir(parents=True, exist_ok=True)
    summary_path = Path(args.summary) if args.summary else outputs / "pilot_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    job_summaries = [summary_path.with_name(f"{summary_path.stem}__is{index}{summary_path.suffix}") for index in range(len(jobs))]

    pending: queue.Queue[int] = queue.Queue()
    for index in range(len(jobs)):
        pending.put(index)
    codes: dict[int, int] = {}
    seconds: dict[int, float] = {}

    def worker(gpu: str, delay: float) -> None:
        time.sleep(delay)
        while True:
            try:
                index = pending.get_nowait()
            except queue.Empty:
                return
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, PYTHONUTF8="1")
            command = [sys.executable, "scripts/run_pilot.py", *jobs[index], "--summary", str(job_summaries[index]), "--no-pack"]
            say(f"[kart {gpu}] iş {index + 1}/{len(jobs)} başlıyor: {shlex.join(jobs[index])}")
            start = time.time()
            codes[index] = run_job(command, env, f"[kart {gpu}] ")
            seconds[index] = round(time.time() - start, 1)
            say(f"[kart {gpu}] iş {index + 1} bitti: çıkış kodu {codes[index]}, {seconds[index] / 60:.1f} dk")

    threads = [threading.Thread(target=worker, args=(gpu, number * args.stagger)) for number, gpu in enumerate(gpus)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    existing = json.loads(summary_path.read_text(encoding="utf-8")) if args.append and summary_path.exists() else []
    parts = [json.loads(path.read_text(encoding="utf-8")) for path in job_summaries if path.exists()]
    summary_path.write_text(json.dumps(merge_summaries(existing, *parts), ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    say("\n===== yan yana çalışan işler =====")
    for index, job in enumerate(jobs):
        say(f"iş {index + 1}: çıkış kodu {codes.get(index)}, {seconds.get(index, 0) / 60:.1f} dk | {shlex.join(job)}")
    say(f"birleşik özet: {summary_path}")
    if not args.no_pack:
        say(f"indirilecek dosya: {pack_outputs(outputs, summary_path, outputs / 'pilot_outputs.zip')}")
    if any(codes.get(index) != 0 for index in range(len(jobs))):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
