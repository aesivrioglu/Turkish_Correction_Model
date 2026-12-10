"""Eğitim karışımı: yapılandırmadaki dosyalardan eğitim kayıtlarını toplar.

İki yazım desteklenir:

    mix: {gecturk: true, oscar: true, limit_per_source: 3000}     # ilk karışım (pilotlar)
    mix:                                                          # ikinci karışım (rapor 04)
      sources:
        - {file: gecturk_train_24k}
        - {file: gpt_train_24k, limit: 3000}
      exclude: v4_haric                                           # isteğe bağlı (K32): bu dosyadaki kimlikler atlanır

Alt küme dosyaları zaten karıştırılmış olduğu için ilk N kayıt rastgele bir örnektir.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

from .convert import read_jsonl

LEGACY_FILES = {"gecturk": "gecturk_train_12k", "oscar": "oscar_train_12k"}


def mix_sources(mix: dict[str, Any]) -> list[tuple[str, int | None]]:
    """Karışımdaki dosyalar ve sınırları: (dosya adı, en fazla kayıt ya da None)."""
    if "sources" in mix:
        if any(mix.get(key) for key in LEGACY_FILES) or mix.get("limit_per_source"):
            raise ValueError("mix.sources ile eski anahtarlar (gecturk, oscar, limit_per_source) birlikte kullanılamaz")
        return [(source["file"], source.get("limit")) for source in mix["sources"]]
    return [(name, mix.get("limit_per_source")) for key, name in LEGACY_FILES.items() if mix.get(key)]


def load_training_records(config: dict[str, Any]) -> list[dict[str, Any]]:
    """Karışımdaki kayıtları okur, birleştirir ve tohumla karıştırır (aynı yapılandırma hep aynı sırayı verir)."""
    processed = Path(config["paths"]["processed"])
    records: list[dict[str, Any]] = []
    for name, limit in mix_sources(config["mix"]):
        source = read_jsonl(processed / f"{name}.jsonl")
        if limit is not None and limit > len(source):
            raise ValueError(f"{name}: {limit} kayıt istendi, dosyada {len(source)} var")
        records += source[:limit]
    ids = [record["id"] for record in records]
    if len(set(ids)) != len(ids):
        raise ValueError("Karışımda aynı kimlik birden çok kez var")
    if config["mix"].get("exclude"):
        # Hedefinde bilinen yazım yanlışı kalmış örnekler (K32, rapor 08): dosyalar değişmez, liste ayrı tutulur.
        excluded = {record["id"] for record in read_jsonl(processed / f"{config['mix']['exclude']}.jsonl")}
        missing = excluded - set(ids)
        if missing:
            raise ValueError(f"Hariç listesinde karışımda olmayan {len(missing)} kimlik var (ör. {sorted(missing)[0]})")
        records = [record for record in records if record["id"] not in excluded]
    random.Random(config["seed"]).shuffle(records)
    return records


# Kilitli test setleri (K16): yalnızca nihai değerlendirmede açılır; eğitimin hiçbir adımı okuyamaz.
TEST_SETS = ("movie_reviews", "oscar_test", "tweets", "gecturk_test")


def load_validation_loss_records(config: dict[str, Any], per_set: int | None = None) -> list[dict[str, Any]]:
    """Eğitim sırasında validation loss hesaplanacak sabit örnek (K34).

    training.eval_loss.sets listesindeki her doğrulama setinden per_set kayıt seçilir
    (set daha küçükse tamamı). Seçim, set adına ve eval_loss.seed'e bağlı bir tohumla
    yapılır; koşunun kendi seed'inden bağımsızdır. Böylece aynı ayarın seed tekrarı ve
    öbür koşular aynı örneklerde ölçülür, eğriler birbiriyle karşılaştırılabilir.
    Test setleri reddedilir.
    """
    spec = config["training"]["eval_loss"]
    per_set = per_set or spec["per_set"]
    processed = Path(config["paths"]["processed"])
    records: list[dict[str, Any]] = []
    for name in spec["sets"]:
        if name in TEST_SETS:
            raise ValueError(f"{name} kilitli bir test seti; validation loss yalnızca doğrulama setlerinde hesaplanır (K16)")
        source = read_jsonl(processed / f"{name}.jsonl")
        records += source if len(source) <= per_set else random.Random(f"{spec.get('seed', 42)}:{name}").sample(source, per_set)
    return records
