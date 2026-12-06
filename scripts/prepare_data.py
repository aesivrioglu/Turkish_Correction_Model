"""Veri hazırlığı: ortak biçime çevirme, sızıntı taraması, örnekleme.

Görev tanımı: docs/gorevler/01_veri_hazirligi.md

Çıktı sözleşmesi (data/processed/<ad>.jsonl, satır başına bir örnek):
    {"id": str, "source": str, "target": str, "rules": [str, ...],
     "origin": "gecturk" | "oscar" | "tweets", "split": str, "extra": {...}}

Adımlar:
    convert  OSCAR testini, tweetleri ve GECTurk'ün dört M2 dosyasını (train,
             dev, test, film yorumları) ortak biçime çevirir.
    sample   GECTurk train'den katmanlı 12 binlik alt kümeyi; OSCAR eğitim
             verisinden oscar_dev, oscar_dev_clean ve eğitim alt kümesini seçer.
             Yinelemeler ve test ya da doğrulama setleriyle çakışanlar elenir.
             OSCAR akışından seçilen havuzlar data/processed/pools altında
             saklanır; oran gibi ayarlar değişince veri yeniden okunmaz.
    sample_v2  İkinci veri karışımı (rapor 04): GECTurk 24 bin, süzülmüş GPT GEC
             24 bin, süzülmüş OSCAR 6 bin, temiz organik 6 bin ve GPT GEC'in
             validation dosyasından yeni doğrulama seti. Eski dosyalara dokunmaz.
    sample_v3  Üçüncü karışım (K29, K30, rapor 05): hedefler TDK'ye göre normalleştirilir,
             GECTurk kural başına üst sınırla yeniden seçilir, uç durum eğitim ve doğrulama
             setleri üretilir, GPT GEC sözcük düzeyinde süzülür. Eski dosyalara dokunmaz.
    leakage  Üretilmiş dosyalar arasındaki bütün eğitim-test çiftlerini yeniden
             tarar ve sayıları raporlar; çakışma varsa hata verir.
İşin mantığı src/trgec altında; bu betik yalnızca dosya okur, yazar ve özet basar.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterator

from trgec.config import load_config
from trgec.convert import (
    clean_copy,
    convert_gecturk,
    convert_oscar_test,
    convert_tweets,
    gpt_record,
    oscar_clean_record,
    oscar_row_problem,
    oscar_train_record,
    read_jsonl,
    write_jsonl,
)
from trgec.edgecases import (
    V3_CATEGORIES,
    Context,
    collect_proper_stems,
    corrupt,
    features,
    missing_apostrophe,
    pronoun_locative_contrast,
    split_token,
    tabi_contrast,
    target_errors,
    tdk_normalize,
)
from trgec.leakage import dedupe_records, match_keys, run_keys, split_by_overlap, split_by_shared_run
from trgec.quality import (
    edit_profile,
    is_good_clean,
    is_good_pair,
    zemberek_aux_lemma,
    zemberek_locative_checker,
    zemberek_predicate_checker,
    zemberek_verb_info,
    zemberek_word_checker,
)
from trgec.sampling import Reservoir, capped_sample, mix_with_clean, rule_counts, stratified_sample
from trgec.text import normalize_for_match, squeeze_spaces, tr_lower

# data/raw altındaki dosya adları (kaynak ve sürümler: docs/raporlar/01_tokenizasyon.md)
OSCAR_TEST_DIR = "oscar_gec_test"
OSCAR_TEST_INP = "inp.txt"
OSCAR_TEST_REF = "ref.txt"
OSCAR_TEST_M2 = "oscar_gec_m2_W_MAPPED_LABELS.txt"
TWEETS_FILE = "tweets/data.txt"
GECTURK_DIR = "gecturk"
# Çıktı adı -> (ayrım adı, M2 dosyası, hedef dosyası). Film yorumlarının hedef dosyası yok.
GECTURK_FILES = {
    "gecturk_train": ("train", "gec_tr/gec_tr_source_annot_train.txt", "gec_tr/gec_tr_target_train.txt"),
    "gecturk_dev": ("dev", "gec_tr/gec_tr_source_annot_val.txt", "gec_tr/gec_tr_target_val.txt"),
    "gecturk_test": ("test", "gec_tr/gec_tr_source_annot_test.txt", "gec_tr/gec_tr_target_test.txt"),
    "movie_reviews": ("movie_reviews", "movie_reviews_test_sentences.txt", None),
}
# Sızıntı taramasında eğitim tarafı ve karşısındaki setler (görev 01, adım 4).
LEAKAGE_PAIRS = {
    "gecturk_train_12k": ("gecturk_dev", "gecturk_test", "movie_reviews", "oscar_test", "tweets"),
    "oscar_train_12k": ("oscar_dev", "oscar_dev_clean", "movie_reviews", "oscar_test", "tweets", "gecturk_dev", "gecturk_test"),
    "oscar_dev": ("movie_reviews", "oscar_test", "tweets"),
    "oscar_dev_clean": ("movie_reviews", "oscar_test", "tweets"),
    "gecturk_dev": ("movie_reviews", "oscar_test", "tweets"),
    "gecturk_dev_2k": ("gecturk_train_12k", "movie_reviews", "oscar_test", "tweets"),
}
OSCAR_TRAIN_FILE = "train.csv"
GPT_DIR = "gpt_gec"
# İkinci karışım: eğitim ve doğrulama dosyaları ile karşılarındaki setler (bağımsız tarama).
TEST_SETS = ("movie_reviews", "oscar_test", "tweets")
LEAKAGE_PAIRS_V2 = {
    "gecturk_train_24k": TEST_SETS + ("gecturk_dev", "gecturk_test", "gpt_dev", "gpt_dev_clean", "oscar_dev", "oscar_dev_clean"),
    "gpt_train_24k": TEST_SETS + ("gecturk_dev", "gecturk_test", "gpt_dev", "gpt_dev_clean", "oscar_dev", "oscar_dev_clean"),
    "oscar_train_6k": TEST_SETS + ("gecturk_dev", "gecturk_test", "gpt_dev", "gpt_dev_clean", "oscar_dev", "oscar_dev_clean"),
    "organic_clean_6k": TEST_SETS + ("gecturk_dev", "gecturk_test", "gpt_dev", "gpt_dev_clean", "oscar_dev", "oscar_dev_clean"),
    "gpt_dev": TEST_SETS + ("gecturk_train_12k", "oscar_train_12k"),
    "gpt_dev_clean": TEST_SETS + ("gecturk_train_12k", "oscar_train_12k"),
}
# Üçüncü karışım (rapor 05): yeni eğitim dosyaları ve uç durum doğrulama seti.
_V3_AGAINST = TEST_SETS + ("gecturk_dev", "gecturk_test", "gpt_dev", "gpt_dev_clean", "oscar_dev", "oscar_dev_clean")
LEAKAGE_PAIRS_V3 = {
    "gecturk_train_v3": _V3_AGAINST,
    "edge_train_v3": _V3_AGAINST + ("edge_dev",),
    "edge_train_v3_organik": _V3_AGAINST + ("edge_dev",),
    "gpt_train_v3": _V3_AGAINST + ("edge_dev",),
    "organic_clean_v3": _V3_AGAINST + ("edge_dev",),
    "edge_dev": TEST_SETS + ("gecturk_train_v3", "gpt_train_v3", "organic_clean_v3"),
}
# v4 (K32, rapor 08): D2-v4'ün ek dosyaları ve yeni kategorilerin doğrulama seti.
_V4_AGAINST = _V3_AGAINST + ("edge_dev", "edge_dev_v4")
LEAKAGE_PAIRS_V4 = {
    "gecturk_dada_v4": _V4_AGAINST,
    "edge_train_v4_ek": _V4_AGAINST,
    "edge_dev_v4": TEST_SETS + ("gecturk_train_v3", "gpt_train_v3", "organic_clean_v3", "edge_train_v3", "edge_train_v3_organik"),
}

NOT_WRITTEN = ("download",)
PROGRESS_EVERY = 250_000


def _read(path: Path) -> str:
    """Dosyayı satır sonlarını değiştirmeden okur (newline='' evrensel çeviriyi kapatır)."""
    if not path.exists():
        raise FileNotFoundError(f"{path} yok. Kaynaklar: docs/raporlar/01_tokenizasyon.md")
    with path.open(encoding="utf-8", newline="") as handle:
        return handle.read()


def _summary(name: str, records: list[dict], out: Path) -> None:
    unchanged = sum(1 for r in records if r["source"] == r["target"])
    print(f"{name}: {len(records)} örnek, {unchanged} tanesinde kaynak ve hedef aynı -> {out}")


def convert(config: dict) -> None:
    """Ham dosyaları ortak JSONL biçimine çevirir. Ham dosyalara dokunmaz."""
    raw = Path(config["paths"]["raw"])
    processed = Path(config["paths"]["processed"])

    oscar_dir = raw / OSCAR_TEST_DIR
    records = convert_oscar_test(
        _read(oscar_dir / OSCAR_TEST_INP),
        _read(oscar_dir / OSCAR_TEST_REF),
        _read(oscar_dir / OSCAR_TEST_M2),
    )
    out = processed / "oscar_test.jsonl"
    write_jsonl(records, out)
    _summary("OSCAR GEC test", records, out)

    records = convert_tweets(_read(raw / TWEETS_FILE))
    out = processed / "tweets.jsonl"
    write_jsonl(records, out)
    _summary("#Turki$hTweets", records, out)

    for name, (split, m2_file, target_file) in GECTURK_FILES.items():
        target_text = _read(raw / GECTURK_DIR / target_file) if target_file else None
        records = convert_gecturk(_read(raw / GECTURK_DIR / m2_file), split, target_text)
        out = processed / f"{name}.jsonl"
        write_jsonl(records, out)
        _summary(f"GECTurk {split}", records, out)

    # GECTurk dev doğrulama setimizdir. Üç gerçek test setinden biriyle aynı olan cümle
    # doğrulama tarafından çıkarılır; test setleri değiştirilmez (görev 01, adım 4).
    out = processed / "gecturk_dev.jsonl"
    dev = read_jsonl(out)
    for name in LEAKAGE_PAIRS["gecturk_dev"]:
        dev, leaked = split_by_overlap(dev, _keys_of(config, name))
        if leaked:
            print(f"GECTurk dev: {name} ile çakışan {len(leaked)} cümle çıkarıldı ({', '.join(r['id'] for r in leaked)})")
    write_jsonl(dev, out)
    _summary("GECTurk dev (çakışanlar çıkarıldıktan sonra)", dev, out)


def _oscar_train_rows(config: dict) -> Iterator[tuple[int, object, object]]:
    """OSCAR eğitim verisini akış halinde okur: (satır numarası, cümle, düzeltme).

    Veri diske kaydedilmez. Satır numarası 1'den başlar ve train.csv içindeki
    sırayı gösterir; sabit sürümle (train_revision) birlikte satırı tanımlar.
    """
    from datasets import load_dataset  # yalnızca bu adımda gerekir; içe aktarması yavaştır

    oscar = config["data"]["oscar_gec"]
    stream = load_dataset(
        oscar["hf_id_train"],
        data_files=OSCAR_TRAIN_FILE,
        split="train",
        streaming=True,
        revision=oscar["train_revision"],
    )
    for row_number, row in enumerate(stream, start=1):
        yield row_number, row.get("sentence"), row.get("correction")


def _keys_of(config: dict, name: str) -> set[str]:
    """Bir setin kaynak ve hedef cümlelerinin eşleştirme anahtarları."""
    path = Path(config["paths"]["processed"]) / f"{name}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} yok. Önce '--step convert' (ya da 'sample') çalıştır.")
    records = read_jsonl(path)
    return match_keys([r["source"] for r in records] + [r["target"] for r in records])


def _test_side_keys(config: dict) -> dict[str, set[str]]:
    """OSCAR havuzlarının taranacağı test setlerinin anahtarları (kaynak ve hedef)."""
    return {name: _keys_of(config, name) for name in ("oscar_test", "tweets", "movie_reviews")}


def _quantile(sorted_values: list[int], q: float) -> int:
    return sorted_values[min(len(sorted_values) - 1, math.ceil(q * len(sorted_values)) - 1)]


def _describe(records: list[dict], max_words: int) -> dict:
    words = sorted(len(r["source"].split()) for r in records)
    clean = sum(1 for r in records if r["source"] == r["target"])
    return {
        "n": len(records),
        "clean": clean,
        "clean_ratio": round(clean / len(records), 4),
        "words_mean": round(sum(words) / len(words), 1),
        "words_p50": _quantile(words, 0.50),
        "words_p95": _quantile(words, 0.95),
        "words_max": words[-1],
        "target_over_limit": sum(1 for r in records if len(r["target"].split()) > max_words),
    }


def _pool_signature(config: dict) -> dict:
    """Havuzların hangi ayarlarla üretildiği. Değişirse veri yeniden okunur."""
    cfg = config["sampling"]
    return {
        "source": config["data"]["oscar_gec"]["hf_id_train"],
        "revision": config["data"]["oscar_gec"]["train_revision"],
        "seed": config["seed"],
        "max_words": cfg["oscar_max_words"],
        "error_pool_k": cfg["oscar_dev_size"] + cfg["oscar_n"] + cfg["oscar_reserve"],
        "clean_pool_k": cfg["oscar_clean_pool"],
    }


def _build_oscar_pools(config: dict) -> tuple[list[dict], list[dict], dict]:
    """OSCAR eğitim verisini bir kez okur ve iki havuz üretir.

    Hatalı havuz: uygun satırlardan rastgele örnek (kaynak -> hedef).
    Hatasız havuz: aynı akıştan, farklı tohumla bağımsız ikinci bir rastgele
    örnek; bu satırların yalnızca düzeltilmiş hali kullanılır (hedef -> hedef).
    İki havuzdan da yinelemeler ve test setleriyle çakışanlar atılır; hatasız
    havuzdan ayrıca hatalı havuzda geçen satırlar ve cümleler atılır.
    """
    signature = _pool_signature(config)
    max_words, seed = signature["max_words"], signature["seed"]
    counts: Counter = Counter()
    errors, clean = Reservoir(signature["error_pool_k"], seed), Reservoir(signature["clean_pool_k"], seed + 1)

    print(f"OSCAR eğitim verisi okunuyor ({signature['source']})...", flush=True)
    for row_number, sentence, correction in _oscar_train_rows(config):
        counts["rows"] += 1
        if counts["rows"] % PROGRESS_EVERY == 0:
            print(f"  {counts['rows']:,} satır okundu, {counts['eligible']:,} uygun", flush=True)
        problem = oscar_row_problem(sentence, correction, max_words)
        if problem:
            counts[problem] += 1
            continue
        counts["eligible"] += 1
        if sentence.strip() == correction.strip():
            counts["eligible_clean"] += 1
        errors.offer((row_number, sentence, correction))
        clean.offer((row_number, sentence, correction))

    test_keys = _test_side_keys(config)
    meta: dict = {"signature": signature, "stream": dict(counts)}

    error_pool = [oscar_train_record(row, sentence, correction, "train") for row, sentence, correction in errors.result()]
    error_pool, meta["error_duplicates_dropped"] = dedupe_records(error_pool)
    meta["error_leaked_dropped"] = {}
    for name, keys in test_keys.items():
        error_pool, leaked = split_by_overlap(error_pool, keys)
        meta["error_leaked_dropped"][name] = len(leaked)

    error_rows = {record["extra"]["row"] for record in error_pool}
    error_keys = match_keys([r["source"] for r in error_pool] + [r["target"] for r in error_pool])
    clean_pool = [
        oscar_clean_record(row, correction, "train")
        for row, _sentence, correction in clean.result()
        if row not in error_rows
    ]
    meta["clean_rows_also_in_error_pool"] = signature["clean_pool_k"] - len(clean_pool)
    clean_pool, meta["clean_duplicates_dropped"] = dedupe_records(clean_pool)
    clean_pool, same_as_error = split_by_overlap(clean_pool, error_keys)
    meta["clean_same_text_as_error_pool"] = len(same_as_error)
    meta["clean_leaked_dropped"] = {}
    for name, keys in test_keys.items():
        clean_pool, leaked = split_by_overlap(clean_pool, keys)
        meta["clean_leaked_dropped"][name] = len(leaked)
    meta["error_pool"], meta["clean_pool"] = len(error_pool), len(clean_pool)
    return error_pool, clean_pool, meta


def _load_or_build_oscar_pools(config: dict, refresh: bool) -> tuple[list[dict], list[dict], dict]:
    """Havuzlar aynı ayarlarla daha önce üretildiyse diskten okur, yoksa veriyi yeniden okur."""
    pools = Path(config["paths"]["processed"]) / "pools"
    error_path, clean_path, meta_path = pools / "oscar_error_pool.jsonl", pools / "oscar_clean_pool.jsonl", pools / "oscar_pool_meta.json"
    if not refresh and all(path.exists() for path in (error_path, clean_path, meta_path)):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("signature") == _pool_signature(config):
            print(f"Havuzlar diskten okundu: {pools}")
            return read_jsonl(error_path), read_jsonl(clean_path), meta
    error_pool, clean_pool, meta = _build_oscar_pools(config)
    write_jsonl(error_pool, error_path)
    write_jsonl(clean_pool, clean_path)
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    return error_pool, clean_pool, meta


def _write_subset(config: dict, name: str, subset: list[dict]) -> Path:
    """Alt kümeyi ve kimlik listesini yazar; kimlik listesi alt kümeyi yeniden üretilebilir kılar."""
    processed = Path(config["paths"]["processed"])
    out = processed / f"{name}.jsonl"
    write_jsonl(subset, out)
    ids = processed / "splits" / f"{name}_ids.txt"
    ids.parent.mkdir(parents=True, exist_ok=True)
    ids.write_text("\n".join(r["id"] for r in subset) + "\n", encoding="utf-8", newline="\n")
    return out


def sample_gecturk(config: dict) -> None:
    """GECTurk train'den katmanlı alt kümeyi üretir (D1 ve D2'de aynı alt küme kullanılır).

    Sıra: (1) kuralı olup cümlesi değişmeyen satırlar atılır, (2) aynı kaynak
    cümleyi taşıyan yinelemeler atılır, (3) GECTurk dev, GECTurk test, film
    yorumları, OSCAR testi ve tweetlerle çakışanlar atılır, (4) kalan havuzdan
    kural başına alt sınırlı örnek seçilir (K10).
    """
    cfg, seed = config["sampling"], config["seed"]
    processed = Path(config["paths"]["processed"])
    train = read_jsonl(processed / "gecturk_train.jsonl")
    stats: dict = {"seed": seed, "train": len(train), "leaked_dropped": {}}

    pool = [r for r in train if not (r["rules"] and r["source"] == r["target"])]
    stats["noop_edit_dropped"] = len(train) - len(pool)
    pool, stats["duplicates_dropped"] = dedupe_records(pool)
    for name in LEAKAGE_PAIRS["gecturk_train_12k"]:
        pool, leaked = split_by_overlap(pool, _keys_of(config, name))
        stats["leaked_dropped"][name] = len(leaked)
    stats["pool"] = len(pool)

    subset = stratified_sample(pool, cfg["gecturk_n"], cfg["clean_ratio"], cfg["min_per_rule"], seed=seed)
    out = _write_subset(config, "gecturk_train_12k", subset)
    stats["gecturk_train_12k"] = _describe(subset, cfg["oscar_max_words"])
    full, in_pool, chosen = rule_counts(train), rule_counts(pool), rule_counts(subset)
    stats["rules"] = {
        rule: {"train": full[rule], "pool": in_pool[rule], "subset": chosen[rule]}
        for rule in sorted(full, key=lambda r: int(r.split("_")[1]))
    }
    stats_path = processed / "splits" / "gecturk_sample_stats.json"
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    _summary("gecturk_train_12k", subset, out)
    print(json.dumps({k: v for k, v in stats.items() if k != "rules"}, ensure_ascii=False, indent=2))
    print("kural: train / havuz / alt küme")
    for rule, row in stats["rules"].items():
        print(f"  {rule:8s} {row['train']:6d} {row['pool']:6d} {row['subset']:6d}")

    # Doğrulama alt kümesi: GECTurk dev'in tamamı (20.768 cümle) her adayda çıkarım için çok
    # uzundur. Aynı katmanlı yöntemle sabit bir alt küme seçilir; bütün adaylar aynı cümlelerle ölçülür.
    dev = read_jsonl(processed / "gecturk_dev.jsonl")
    dev_subset = stratified_sample(dev, cfg["gecturk_dev_n"], cfg["clean_ratio"], cfg["gecturk_dev_min_per_rule"], seed=seed)
    name = f"gecturk_dev_{cfg['gecturk_dev_n'] // 1000}k"
    out = _write_subset(config, name, dev_subset)
    _summary(name, dev_subset, out)
    dev_rules = rule_counts(dev_subset)
    print("  kural başına cümle:", ", ".join(f"{rule.split('_')[1]}:{dev_rules[rule]}" for rule in sorted(dev_rules, key=lambda r: int(r.split("_")[1]))))


def _texts_of(config: dict, names: tuple[str, ...]) -> list[str]:
    """Verilen setlerin bütün kaynak ve hedef cümleleri."""
    processed = Path(config["paths"]["processed"])
    return [r[field] for name in names for r in read_jsonl(processed / f"{name}.jsonl") for field in ("source", "target")]


def _drop_leaks(records: list[dict], config: dict, names: tuple[str, ...], stats: dict) -> list[dict]:
    """Verilen setlerle çakışan kayıtları çıkarır: önce tam eşleşme, sonra ortak kelime dizisi.

    Kelime dizisi taraması yalnızca gerçek test setlerine ve organik doğrulama
    setlerine uygulanır; GECTurk'ün sentetik ayrımlarında tam eşleşme yeterlidir.
    """
    for name in names:
        records, leaked = split_by_overlap(records, _keys_of(config, name))
        stats[f"{name}: tam"] = len(leaked)
    run_names = tuple(name for name in names if not name.startswith("gecturk"))
    records, leaked = split_by_shared_run(records, run_keys(_texts_of(config, run_names)))
    stats["ortak kelime dizisi"] = len(leaked)
    return records


def _gpt_rows(config: dict, file_name: str, split: str) -> list[dict]:
    path = Path(config["paths"]["raw"]) / GPT_DIR / file_name
    if not path.exists():
        raise FileNotFoundError(f"{path} yok. Kaynak: docs/raporlar/04_veri_kalitesi.md")
    with path.open(encoding="utf-8", newline="") as handle:
        return [gpt_record(i, row["sentence"], row["correction"], split) for i, row in enumerate(csv.DictReader(handle), start=1)]


def _clean_examples(pairs: list[dict], taken: list[dict], n: int, is_word) -> list[dict]:
    """Seçilmemiş çiftlerin hedeflerinden hatasız örnek üretir; seçilmiş cümlelerle aynı olanı almaz."""
    taken_keys = match_keys([r["source"] for r in taken] + [r["target"] for r in taken])
    candidates = [clean_copy(r) for r in pairs if is_good_clean(r["target"], is_word)]
    candidates, _ = dedupe_records(candidates)
    candidates, _ = split_by_overlap(candidates, taken_keys)
    if len(candidates) < n:
        raise RuntimeError(f"Hatasız örnek için {n} cümle gerekli, {len(candidates)} var.")
    return candidates[:n]


def sample_v2(config: dict) -> None:
    """İkinci veri karışımını üretir (rapor 04). Eski alt kümeler olduğu gibi kalır.

    Sıra her kaynakta aynıdır: yinelemeler, sonra test ve doğrulama setleriyle
    çakışanlar, sonra kalite süzgeci (trgec.quality), en son tohumlu seçim.
    """
    cfg, v2, seed = config["sampling"], config["sampling"]["v2"], config["seed"]
    processed = Path(config["paths"]["processed"])
    is_word = zemberek_word_checker()
    stats: dict = {"seed": seed, "settings": v2}

    def write(name: str, subset: list[dict]) -> None:
        out = _write_subset(config, name, subset)
        stats[name] = _describe(subset, cfg["oscar_max_words"])
        _summary(name, subset, out)

    # 1. Doğrulama: GPT GEC validation
    info: dict = {}
    dev = _gpt_rows(config, "val.csv", "dev")
    info["satır"] = len(dev)
    dev, info["yineleme"] = dedupe_records(dev)
    # İlk karışımın eğitim dosyaları da taranır: OSCAR ve GPT GEC aynı derlemden gelir ve
    # pilot3 (OSCAR ile eğitilen) bu doğrulama setinde ölçülecek.
    dev = _drop_leaks(dev, config, LEAKAGE_PAIRS_V2["gpt_dev"], info)
    dev = [r for r in dev if is_good_pair(r["source"], r["target"], is_word)]
    info["süzgeçten geçen"] = len(dev)
    stats["gpt_val"] = info
    random.Random(seed).shuffle(dev)
    gpt_dev, rest = dev[: v2["gpt_dev_n"]], dev[v2["gpt_dev_n"] :]
    write("gpt_dev", gpt_dev)
    write("gpt_dev_clean", _clean_examples(rest, gpt_dev, v2["gpt_dev_clean_n"], is_word))

    dev_sets = ("gpt_dev", "gpt_dev_clean", "oscar_dev", "oscar_dev_clean")
    against = TEST_SETS + ("gecturk_dev", "gecturk_test") + dev_sets

    # 2. GPT GEC train: hatalı çiftler ve hatasız örnekler (ayrı satırlardan)
    info = {}
    gpt = _gpt_rows(config, "train.csv", "train")
    info["satır"] = len(gpt)
    gpt, info["yineleme"] = dedupe_records(gpt)
    gpt = _drop_leaks(gpt, config, against, info)
    gpt = [r for r in gpt if is_good_pair(r["source"], r["target"], is_word)]
    info["süzgeçten geçen"] = len(gpt)
    stats["gpt_train"] = info
    random.Random(seed).shuffle(gpt)
    if len(gpt) < v2["gpt_n"]:
        raise RuntimeError(f"GPT GEC: {v2['gpt_n']} çift gerekli, {len(gpt)} var.")
    gpt_train, rest = gpt[: v2["gpt_n"]], gpt[v2["gpt_n"] :]
    write("gpt_train_24k", gpt_train)

    # 3. OSCAR: hatalı havuzun oscar_dev'den sonraki kısmı, süzülmüş
    info = {}
    oscar = read_jsonl(processed / "pools" / "oscar_error_pool.jsonl")[cfg["oscar_dev_size"] :]
    info["satır"] = len(oscar)
    oscar = _drop_leaks(oscar, config, against, info)
    oscar, same = split_by_overlap(oscar, match_keys([r["source"] for r in gpt_train] + [r["target"] for r in gpt_train]))
    info["gpt_train_24k: tam"] = len(same)
    oscar = [r for r in oscar if is_good_pair(r["source"], r["target"], is_word)]
    info["süzgeçten geçen"] = len(oscar)
    stats["oscar_pool"] = info
    if len(oscar) < v2["oscar_n"]:
        raise RuntimeError(f"OSCAR: {v2['oscar_n']} satır gerekli, {len(oscar)} var.")
    oscar_train = oscar[: v2["oscar_n"]]
    write("oscar_train_6k", oscar_train)

    # 4. Organik hatasız: kullanılmayan GPT GEC hedefleri
    write("organic_clean_6k", _clean_examples(rest, gpt_train + oscar_train, v2["clean_n"], is_word))

    # 5. GECTurk: aynı yöntem (K10), iki kat boyut
    info = {}
    train = read_jsonl(processed / "gecturk_train.jsonl")
    pool = [r for r in train if not (r["rules"] and r["source"] == r["target"])]
    pool, info["yineleme"] = dedupe_records(pool)
    pool = _drop_leaks(pool, config, against, info)
    info["havuz"] = len(pool)
    stats["gecturk_pool"] = info
    subset = stratified_sample(pool, v2["gecturk_n"], cfg["clean_ratio"], cfg["min_per_rule"], seed=seed)
    write("gecturk_train_24k", subset)
    chosen = rule_counts(subset)
    stats["gecturk_rules"] = {rule: chosen[rule] for rule in sorted(chosen, key=lambda r: int(r.split("_")[1]))}

    path = processed / "splits" / "v2_sample_stats.json"
    path.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


def leakage_v2(config: dict) -> None:
    """İkinci karışımın dosyalarını bağımsız olarak yeniden tarar (tam eşleşme ve ortak kelime dizisi)."""
    _scan(config, LEAKAGE_PAIRS_V2, "leakage_report_v2.json", "v2")


def _scan(config: dict, pairs: dict[str, tuple[str, ...]], report_name: str, label: str) -> None:
    processed = Path(config["paths"]["processed"])
    report: dict[str, dict[str, int]] = {}
    for name, others in pairs.items():
        records = read_jsonl(processed / f"{name}.jsonl")
        row = {}
        for other in others:
            row[f"{other}: tam"] = len(split_by_overlap(records, _keys_of(config, other))[1])
        run_names = tuple(other for other in others if not other.startswith("gecturk"))
        row["ortak kelime dizisi"] = len(split_by_shared_run(records, run_keys(_texts_of(config, run_names)))[1])
        report[name] = row
        print(f"  {name} ({len(records)} satır): {sum(row.values())} çakışma")
    path = processed / "splits" / report_name
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    if any(sum(row.values()) for row in report.values()):
        raise SystemExit(f"Sızıntı taraması ({label}): çakışma var. Ayrıntı: {path}")
    print(f"Sızıntı taraması ({label}): çakışma yok -> {path}")


def leakage(config: dict) -> None:
    """Üretilmiş dosyalarda bütün eğitim-test çiftlerini yeniden tarar; çakışma varsa durur.

    Eleme örnekleme adımında yapılır; bu adım sonucu bağımsız olarak doğrular
    ve sayıları data/processed/splits/leakage_report.json dosyasına yazar.
    """
    processed = Path(config["paths"]["processed"])
    report: dict[str, dict[str, int]] = {}
    for train_name, others in LEAKAGE_PAIRS.items():
        records = read_jsonl(processed / f"{train_name}.jsonl")
        report[train_name] = {}
        for other in others:
            _kept, leaked = split_by_overlap(records, _keys_of(config, other))
            report[train_name][other] = len(leaked)
            print(f"  {train_name:18s} ile {other:16s}: {len(leaked)} çakışma ({len(records)} satır tarandı)")
    path = processed / "splits" / "leakage_report.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    total = sum(count for row in report.values() for count in row.values())
    if total:
        raise SystemExit(f"Sızıntı taraması: toplam {total} çakışma var. Ayrıntı: {path}")
    print(f"Sızıntı taraması: çakışma yok -> {path}")


def sample(config: dict, refresh: bool = False) -> None:
    """OSCAR'dan doğrulama dilimlerini ve eğitim alt kümesini üretir.

    oscar_dev:        hatalı havuzun ilk 500 satırı (kaynak -> hedef).
    oscar_dev_clean:  hatasız havuzun ilk satırları (hedef -> hedef); organik
                      metinde aşırı düzeltmeyi doğrulama aşamasında ölçmek için.
    oscar_train_12k:  kalan hatalı ve hatasız satırların oscar_clean_ratio
                      oranındaki karışımı (K27). Toplam oscar_n olarak kalır.
    Üç dosya birbirinden ayrıktır; yedek satırlar kullanılmaz.
    """
    cfg = config["sampling"]
    n_train, n_dev, n_dev_clean = cfg["oscar_n"], cfg["oscar_dev_size"], cfg["oscar_dev_clean_size"]
    clean_ratio, max_words, seed = cfg["oscar_clean_ratio"], cfg["oscar_max_words"], config["seed"]
    processed = Path(config["paths"]["processed"])

    error_pool, clean_pool, meta = _load_or_build_oscar_pools(config, refresh)
    if len(error_pool) < n_dev + n_train:
        raise RuntimeError(f"Hatalı havuzda {len(error_pool)} örnek var; {n_dev + n_train} gerekli. oscar_reserve artırılmalı.")

    dev = [oscar_train_record(r["extra"]["row"], r["source"], r["target"], "dev") for r in error_pool[:n_dev]]
    dev_clean = [oscar_clean_record(r["extra"]["row"], r["target"], "dev") for r in clean_pool[:n_dev_clean]]
    train = mix_with_clean(error_pool[n_dev:], clean_pool[n_dev_clean:], n_train, clean_ratio, seed=seed)

    stats = dict(meta)
    stats["clean_ratio"] = clean_ratio
    for name, subset in (("oscar_dev", dev), ("oscar_dev_clean", dev_clean), ("oscar_train_12k", train)):
        out = _write_subset(config, name, subset)
        stats[name] = _describe(subset, max_words)
        _summary(name, subset, out)
    stats_path = processed / "splits" / "oscar_sample_stats.json"
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


def _normalized(record: dict) -> dict:
    """Kaydın hedefini TDK'ye göre normalleştirir (K29, K30); değişirse kural adı ve uygulanan düzeltmeler eklenir."""
    text, applied = tdk_normalize(record["target"])
    if not applied:
        return record
    extra = {**record.get("extra", {}), "tdk_normalize": applied}
    return {**record, "target": text, "rules": list(record["rules"]) + ["tdk_normalize"], "extra": extra}


def _edge_record(name: str, number: int, carrier: dict, draft, split: str) -> dict:
    return {
        "id": f"{name}-{number:05d}",
        "source": draft.text(),
        "target": carrier["text"],
        "rules": [change.category for change in draft.changes],
        "origin": "edgecase",
        "split": split,
        "extra": {"carrier": carrier["id"], "domain": carrier.get("domain", "haber"), "edge_edits": [vars(change) for change in draft.changes]},
    }


def _contrast_record(name: str, number: int, carrier: dict, category: str, split: str) -> dict:
    return {
        "id": f"{name}-c{number:05d}",
        "source": carrier["text"],
        "target": carrier["text"],
        "rules": [],
        "origin": "edgecase",
        "split": split,
        "extra": {"carrier": carrier["id"], "domain": carrier.get("domain", "haber"), "contrast_for": category},
    }


# Dokunulmaz örnek seçiminde kullanılmayan kategoriler: neredeyse her cümlede bir adayları var.
BROAD_CATEGORIES = ("klavye", "turkce_karakter", "konusma_dili", "noktalama", "bosluk")


def _organic_carriers(config: dict, against: tuple[str, ...], used_ids: set[str], taken_keys: set[str], is_word, proper_stems: frozenset[str], limit: int, seed: int, info: dict) -> list[dict]:
    """Uç durum için organik taşıyıcılar: GPT GEC train'in eğitimde ve hatasız örneklerde kullanılmayan
    satırlarının düzeltilmiş cümleleri (rapor 06). Haber dışı, gündelik yazı: soru cümleleri, konuşma,
    yorum. Hedefler TDK'ye göre normalleştirilir ve hatasız örnek süzgecinden geçer.
    """
    rows = _gpt_rows(config, "train.csv", "train")
    rows, _ = dedupe_records(rows)
    rows = _drop_leaks(rows, config, against, {})
    random.Random(seed).shuffle(rows)
    out, seen, suspect = [], set(), 0
    for record in rows:
        if record["id"] in used_ids:
            continue
        text = squeeze_spaces(tdk_normalize(record["target"])[0])
        key = normalize_for_match(text)
        if key in seen or key in taken_keys or not is_good_clean(text, is_word):
            continue
        if missing_apostrophe(text, proper_stems):
            suspect += 1
            continue
        seen.add(key)
        out.append({"id": record["id"], "text": text, "domain": "organik"})
        if len(out) >= limit:
            break
    info["organik_taşıyıcı"], info["organik_kesme_şüphesi"] = len(out), suspect
    return out


_SENTENCE_END = (".", "!", "?")


def _pair_carriers(carriers: list[dict], ratio: float, seed: int, max_words: int, info: dict, label: str) -> list[dict]:
    """Taşıyıcıların bir kısmını aynı alandan iki cümlelik taşıyıcıya çevirir (rapor 06).

    Neden: eğitim cümlelerinin yalnızca %1'i çok cümleli ya da 40 sözcükten uzun; organik doğrulamada
    bu oran %9. Ayrıca cümle sınırı hatası (koymuşlar fiyat -> koymuşlar. Fiyat) iki cümle ister.
    """
    rng = random.Random(seed)
    singles: list[dict] = []
    pairs: list[dict] = []
    by_domain: dict[str, list[dict]] = defaultdict(list)
    for carrier in carriers:
        by_domain[carrier.get("domain", "haber")].append(carrier)
    for domain, group in sorted(by_domain.items()):
        group = list(group)
        rng.shuffle(group)
        wanted, made, k = int(len(group) * ratio / 2), 0, 0
        while k < len(group):
            a = group[k]
            b = group[k + 1] if k + 1 < len(group) else None
            if (
                made < wanted and b is not None
                and a["text"].endswith(_SENTENCE_END) and b["text"][:1].isupper()
                and len(a["text"].split()) + len(b["text"].split()) <= max_words
            ):
                pairs.append({"id": f"{a['id']}+{b['id']}", "text": a["text"] + " " + b["text"], "domain": domain})
                made += 1
                k += 2
            else:
                singles.append(a)
                k += 1
    info[f"iki_cümle_{label}"] = len(pairs)
    return singles + pairs


_NOISE_NAMES = ("ayse", "mehmet", "can", "elif", "deniz", "burak", "zeynep", "emre", "selin", "kaan", "ece", "mert")
_NOISE_TAGS = (
    "gündem", "sondakika", "tbt", "istanbul", "ankara", "futbol", "sinema", "müzik", "kitap", "pazarkeyfi",
    "hersey", "mutluyum", "gununfotografi", "yemektarifi", "türkiye", "motivasyon", "haftasonu", "kahve",
)
_NOISE_DOMAINS = ("t.co", "bit.ly", "www.youtube.com/watch", "www.instagram.com/p", "www.ornekhaber.com/haber")
_NOISE_EMOJIS = ("😂", "😊", "❤️", "👍", "🙏", "😍", "😢", "🔥", "👏", "😅", "🤔", "🎉", "💯", "😡", "🙂", "😉")


def _add_noise(records: list[dict], ratio: float, seed: int) -> Counter:
    """Eğitim örneklerinin bir kısmına @kullanıcı, #etiket, adres ya da emoji ekler; kaynakta ve hedefte aynı.

    Model bunları olduğu gibi bırakmayı öğrenmeli (#hersey düzeltilmez). Eğitim verisinde bu belirteçler
    neredeyse hiç yok (%0,4'ten az); tweet ve web metninde sık (rapor 06).
    """
    rng = random.Random(seed)
    added: Counter = Counter()
    for record in records:
        if rng.random() >= ratio:
            continue
        kind = rng.choice(("kullanıcı", "etiket", "adres", "emoji"))
        if kind == "kullanıcı":
            token = "@" + rng.choice(_NOISE_NAMES) + rng.choice(("", "_", ".")) + str(rng.randrange(10, 99))
            record["source"], record["target"] = token + " " + record["source"], token + " " + record["target"]
        else:
            if kind == "etiket":
                token = "#" + rng.choice(_NOISE_TAGS)
            elif kind == "adres":
                slug = "".join(rng.choice("abcdefghijkmnopqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ23456789") for _ in range(rng.randrange(6, 11)))
                token = "https://" + rng.choice(_NOISE_DOMAINS) + "/" + slug
            else:
                token = rng.choice(_NOISE_EMOJIS) * rng.choice((1, 1, 2, 3))
            record["source"], record["target"] = record["source"] + " " + token, record["target"] + " " + token
        record["extra"] = {**record["extra"], "gürültü": kind}
        added[kind] += 1
    return added


def _build_edge_sets(
    carriers: list[dict], reserve: list[dict], ctx: Context, v3: dict, seed: int, stats: dict,
    categories: tuple[str, ...] = V3_CATEGORIES, names: tuple[str, str] = ("edge", "edge_dev"),
) -> tuple[list[dict], list[dict]]:
    """Uç durum eğitim seti (hatalı + dokunulmaz) ve uç durum doğrulama seti.

    Her taşıyıcı en çok bir kez kullanılır. Kategoriler nadirden sığa doğru doldurulur
    (taşıyıcısı az olan önce seçer). Bir cümleye olasılıkla ikinci ve üçüncü hata eklenir;
    ek hatalar başka kategorilerdendir ve kotadan sayılmaz.

    Doğrulama seti önce kurulur (kendi tohumuyla, yalnızca yedek taşıyıcılardan). Sonra onunla
    8 kelimelik ortak dizi paylaşan üretim taşıyıcıları atılır: GECTurk'te aynı haberden gelen
    yakın cümleler var, eğitim ve doğrulamaya ayrı ayrı düşebiliyorlar (sızıntı taraması v3).

    v4'te (rapor 08) aynı işlev yalnızca yeni kategorilerle ve başka kimlik önekleriyle çağrılır;
    v3'ün kategori listesi sabittir (V3_CATEGORIES), yeni bulucu v3 üretimini değiştirmez.

    Ayarlarda "edge_contrast_quotas" varsa (v4 ek, K32 ek notu) dokunulmaz örnekler kategori başına bu
    sayılarla seçilir ve doğrulamada yalnızca bu kategorilere dokunulmaz örnek konur. Yoksa (v3) toplam
    "edge_contrast_n" kotaların oranında bölünür.
    """
    categories = list(categories)
    train_name, dev_name = names
    narrow = [c for c in categories if c not in BROAD_CATEGORIES]
    explicit_contrast = v3.get("edge_contrast_quotas")
    # 1. Doğrulama seti: ayrılmış taşıyıcılardan, kategori başına tek hatalı ve dokunulmaz örnekler.
    rng = random.Random(seed + 1)
    rng.shuffle(reserve)
    reserve_features = {c["id"]: set(features(c["text"], ctx, narrow)) | set(BROAD_CATEGORIES) for c in reserve}
    dev: list[dict] = []
    used_dev: set[str] = set()
    for category in sorted(categories, key=lambda c: sum(1 for c2 in reserve if c in reserve_features[c2["id"]])):
        made = 0
        for carrier in reserve:
            if made >= v3["edge_dev_errors_per_category"]:
                break
            if carrier["id"] in used_dev or category not in reserve_features[carrier["id"]]:
                continue
            draft = corrupt(carrier["text"], [category], ctx, rng)
            if draft is not None:
                used_dev.add(carrier["id"])
                dev.append(_edge_record(dev_name, len(dev) + 1, carrier, draft, "dev"))
                made += 1
        if category in BROAD_CATEGORIES or (explicit_contrast is not None and category not in explicit_contrast):
            continue
        made = 0
        for carrier in reserve:
            if made >= v3["edge_dev_contrast_per_category"]:
                break
            if carrier["id"] not in used_dev and category in reserve_features[carrier["id"]]:
                used_dev.add(carrier["id"])
                dev.append(_contrast_record(dev_name, len(dev) + 1, carrier, category, "dev"))
                made += 1

    dev_runs = run_keys([r["source"] for r in dev] + [r["target"] for r in dev])
    carriers, near = split_by_shared_run(carriers, dev_runs, fields=("text",))
    stats["doğrulamayla_ortak_dizi"] = len(near)

    # 2. Eğitim seti
    rng = random.Random(seed)
    quotas: dict[str, int] = dict(v3["edge_quotas"])
    weights = [quotas.get(c, 1) for c in categories]
    rng.shuffle(carriers)

    # Hangi taşıyıcı hangi kategoriye uygun: bir kez hesaplanır. Geniş kategoriler (klavye, Türkçe karakter,
    # konuşma dili) neredeyse her cümlede uygulanabildiği için önceden denetlenmez; corrupt() olmazsa atlar.
    feature_map = {c["id"]: set(features(c["text"], ctx, narrow)) | set(BROAD_CATEGORIES) for c in carriers}
    available = {cat: sum(1 for c in carriers if cat in feature_map[c["id"]]) for cat in categories}
    stats["taşıyıcı_uygunluk"] = available

    used: set[str] = set()
    errors: list[dict] = []
    shortfall = 0
    for category in sorted(quotas, key=lambda c: available.get(c, 0)):
        need = quotas[category] + (shortfall if category in BROAD_CATEGORIES else 0)
        made = 0
        for carrier in carriers:
            if made >= need:
                break
            if carrier["id"] in used or category not in feature_map[carrier["id"]]:
                continue
            chosen = [category]
            for p in (v3["edge_second_error_p"], v3["edge_third_error_p"]):
                if rng.random() < p:
                    extra = rng.choices(categories, weights=weights)[0]
                    if extra not in chosen:
                        chosen.append(extra)
            draft = corrupt(carrier["text"], chosen, ctx, rng)
            if draft is None:
                continue
            used.add(carrier["id"])
            errors.append(_edge_record(train_name, len(errors) + 1, carrier, draft, "train"))
            made += 1
        if category in BROAD_CATEGORIES:
            shortfall = 0
        if made < need:
            shortfall += need - made
        stats.setdefault("uç_durum_kategori", {})[category] = made

    contrast: list[dict] = []
    if explicit_contrast is not None:
        targets = [c for c in categories if c in explicit_contrast]
        per_category = dict(explicit_contrast)
    else:
        contrast_quota = v3["edge_contrast_n"]
        targets = [c for c in categories if c not in BROAD_CATEGORIES]
        per_category = {c: round(contrast_quota * quotas[c] / sum(quotas[t] for t in targets)) for c in targets}
    for category in sorted(targets, key=lambda c: available.get(c, 0)):
        made = 0
        for carrier in carriers:
            if made >= per_category[category]:
                break
            if carrier["id"] not in used and category in feature_map[carrier["id"]]:
                used.add(carrier["id"])
                contrast.append(_contrast_record(train_name, len(contrast) + 1, carrier, category, "train"))
                made += 1
        stats.setdefault("dokunulmaz_kategori", {})[category] = made
    train = errors + contrast
    rng.shuffle(train)
    return train, dev


def sample_v3(config: dict, edge_only: bool = False) -> None:
    """Üçüncü veri karışımı (K29, K30, rapor 05). Eski dosyalara dokunmaz.

    edge_only: GECTurk ve uç durum adımları; GPT GEC'in yavaş süzgeci yeniden koşmaz, dosyaları
    diskten okunur (uç durum adımı onları dışarıda bırakmak için kullanır). Uç durum kuralları ya da
    GECTurk örneklemesi değişince kullanılır (--step edge_v3).

    1. GECTurk: kural başına alt ve üst sınırla yeniden seçilir (etiket kalktı; K10), hedefler TDK'ye göre normalleştirilir.
    2. GPT GEC: ikinci karışımın süzgeçlerine ek olarak sözcük düzeyinde yeniden yazma süzgeci ve
       düzeltme yoğunluğu sınırı; hedefler normalleştirilir. Organik hatasız örnekler kalan satırlardan.
    3. Uç durum: taşıyıcılar seçilmeyen GECTurk hedefleri (haber) ve kullanılmayan GPT GEC hedefleri
       (organik, rapor 06). Normalleştirilir, kalite süzgecinden geçer; %15'i doğrulama setine ayrılır.
       Bir kısmı iki cümlelik taşıyıcı olur; eğitim örneklerinin bir kısmına gürültü belirteci eklenir.
    4. Doğrulama altınlarının TDK'ye normalleştirilmiş kopyaları (*_tdk): yalnızca ikincil ölçüm için.
    """
    cfg, v3, seed = config["sampling"], config["sampling"]["v3"], config["seed"]
    processed = Path(config["paths"]["processed"])
    is_word = zemberek_word_checker()
    stats_path = processed / "splits" / "v3_sample_stats.json"
    stats: dict = json.loads(stats_path.read_text(encoding="utf-8")) if edge_only and stats_path.exists() else {}
    stats.update({"seed": seed, "settings": v3})
    dev_sets = ("gpt_dev", "gpt_dev_clean", "oscar_dev", "oscar_dev_clean")
    against = TEST_SETS + ("gecturk_dev", "gecturk_test") + dev_sets

    def write(name: str, subset: list[dict]) -> None:
        out = _write_subset(config, name, subset)
        stats[name] = _describe(subset, cfg["oscar_max_words"])
        _summary(name, subset, out)

    # 1. GECTurk
    info: dict = {}
    train = read_jsonl(processed / "gecturk_train.jsonl")
    pool = [r for r in train if not (r["rules"] and r["source"] == r["target"])]
    pool, info["yineleme"] = dedupe_records(pool)
    pool = _drop_leaks(pool, config, against, info)
    info["havuz"] = len(pool)
    subset = capped_sample(
        pool, v3["gecturk_n"], cfg["clean_ratio"], v3["gecturk_max_per_rule"], seed=seed, min_per_rule=v3["gecturk_min_per_rule"]
    )
    chosen = rule_counts(subset)
    subset = [_normalized(r) for r in subset]
    info["normalleştirilen"] = sum(1 for r in subset if "tdk_normalize" in r["rules"])
    stats["gecturk"] = info
    stats["gecturk_rules"] = {rule: chosen[rule] for rule in sorted(chosen, key=lambda r: int(r.split("_")[1]))}
    write("gecturk_train_v3", subset)

    # 2. GPT GEC ve organik hatasız (edge_only: diskteki dosyalar kullanılır; uç durum adımı onları dışarıda bırakır)
    if edge_only:
        gpt_train = read_jsonl(processed / "gpt_train_v3.jsonl")
        organic_clean = read_jsonl(processed / "organic_clean_v3.jsonl")
    else:
        info = {}
        gpt = _gpt_rows(config, "train.csv", "train")
        info["satır"] = len(gpt)
        gpt, info["yineleme"] = dedupe_records(gpt)
        gpt = _drop_leaks(gpt, config, against, info)
        gpt = [r for r in gpt if is_good_pair(r["source"], r["target"], is_word)]
        info["blok süzgeci"] = len(gpt)
        random.Random(seed).shuffle(gpt)
        # Karışık sırayla incelenir; kota dolunca durulur (hizalama yavaş). Bakılmayan satırlar hatasız havuzuna gider.
        kept, rest, examined, rejected = [], [], 0, Counter()
        for record in gpt:
            if len(kept) >= v3["gpt_n"]:
                rest.append(record)
                continue
            examined += 1
            rewritten, ratio = edit_profile(record["source"], record["target"], v3["gpt_rewrite_threshold"])
            if rewritten:
                rejected["sözcük düzeyinde yeniden yazma"] += 1
            elif ratio > v3["gpt_max_changed_ratio"]:
                rejected["yoğunluk"] += 1
            else:
                kept.append(record)
                continue
            rest.append(record)
        info["incelenen"], info["reddedilen"] = examined, dict(rejected)
        if len(kept) < v3["gpt_n"]:
            raise RuntimeError(f"GPT GEC: {v3['gpt_n']} çift gerekli, süzgeçten {len(kept)} geçti.")
        gpt_train = [_normalized(r) for r in kept]
        stats["gpt"] = info
        write("gpt_train_v3", gpt_train)
        clean_pool = [_normalized(r) for r in rest]
        organic_clean = _clean_examples(clean_pool, gpt_train, v3["clean_n"], is_word)
        write("organic_clean_v3", organic_clean)

    # 3. Uç durum (rapor 05; rapor 06: organik taşıyıcı, iki cümlelik taşıyıcı, gürültü belirteçleri)
    info = {}
    taken = {r["id"] for r in subset}
    taken_keys = match_keys([r[f] for rows in (subset, gpt_train, organic_clean) for r in rows for f in ("source", "target")])
    proper_stems = collect_proper_stems([r["target"] for r in pool])
    carriers, seen, suspect = [], set(), 0
    for record in pool:
        if record["id"] in taken:
            continue
        text = squeeze_spaces(tdk_normalize(record["target"])[0])
        key = normalize_for_match(text)
        if key in seen or key in taken_keys or not is_good_clean(text, is_word):
            continue
        if missing_apostrophe(text, proper_stems):  # hedefte kesme hatası kalmasın (rapor 06)
            suspect += 1
            continue
        seen.add(key)
        carriers.append({"id": record["id"], "text": text, "domain": "haber"})
    info["haber_taşıyıcı"], info["haber_kesme_şüphesi"] = len(carriers), suspect
    used_gpt = {r["id"] for r in gpt_train} | {r["id"].removesuffix("-c") for r in organic_clean}
    carriers += _organic_carriers(config, against, used_gpt, taken_keys | seen, is_word, proper_stems, v3["edge_organic_carriers"], seed, info)
    ctx = Context(is_word=is_word, proper_stems=proper_stems, is_predicate=zemberek_predicate_checker())
    info["özel_ad_gövdesi"] = len(ctx.proper_stems)
    reserve_cut = v3["edge_reserve_percent"]
    reserve = [c for c in carriers if int(hashlib.sha256(c["id"].encode()).hexdigest()[:8], 16) % 100 < reserve_cut]
    generation = [c for c in carriers if int(hashlib.sha256(c["id"].encode()).hexdigest()[:8], 16) % 100 >= reserve_cut]
    # İki cümlelik taşıyıcılar, ayrımdan sonra kendi içinde kurulur: bir cümle hem eğitime hem doğrulamaya düşmez.
    generation = _pair_carriers(generation, v3["edge_pair_ratio"], seed + 3, v3["edge_pair_max_words"], info, "üretim")
    reserve = _pair_carriers(reserve, v3["edge_pair_ratio"], seed + 4, v3["edge_pair_max_words"], info, "yedek")
    info["üretim"], info["yedek"] = len(generation), len(reserve)
    edge_train, edge_dev = _build_edge_sets(generation, reserve, ctx, v3, seed, info)
    info["gürültü"] = dict(_add_noise(edge_train, v3["edge_noise_ratio"], seed + 5))
    # Taşıyıcılar doğrulamayla ortak dizi paylaşmasa da aynı haberden iki cümlenin kaynakları aynı hatayı
    # alınca (Mahkemesi'nde) ortak dizi doğabiliyor; hata eklendikten sonra bir kez daha süzülür.
    edge_train, near = split_by_shared_run(edge_train, run_keys([r[f] for r in edge_dev for f in ("source", "target")]))
    info["doğrulamayla_ortak_dizi_hatadan_sonra"] = len(near)
    info["alan_eğitim"] = dict(Counter(r["extra"]["domain"] for r in edge_train))
    info["alan_doğrulama"] = dict(Counter(r["extra"]["domain"] for r in edge_dev))
    stats["edge"] = info
    # K30: D1'in uç durum taşıyıcıları yalnızca GECTurk'ten (haber); organik taşıyıcılı örnekler ayrı dosyada,
    # yalnızca D2'de. Böylece D1 ile D2 arasındaki tek fark organik veri kalır (AS2).
    write("edge_train_v3", [r for r in edge_train if r["extra"]["domain"] == "haber"])
    write("edge_train_v3_organik", [r for r in edge_train if r["extra"]["domain"] == "organik"])
    write("edge_dev", edge_dev)
    if edge_only:
        stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(json.dumps(stats["edge"], ensure_ascii=False, indent=2))
        return

    # 4. Normalleştirilmiş doğrulama altınları (ikincil ölçüm; resmi altınlar değişmez)
    for name in ("gecturk_dev_2k", "gpt_dev", "oscar_dev"):
        records = [_normalized(r) for r in read_jsonl(processed / f"{name}.jsonl")]
        stats[f"{name}_tdk: değişen"] = sum(1 for r in records if "tdk_normalize" in r["rules"])
        write_jsonl(records, processed / f"{name}_tdk.jsonl")

    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


def leakage_v3(config: dict) -> None:
    """Üçüncü karışımın dosyalarını bağımsız olarak yeniden tarar."""
    _scan(config, LEAKAGE_PAIRS_V3, "leakage_report_v3.json", "v3")


def _used_carrier_ids(records: list[dict]) -> set[str]:
    """Uç durum kayıtlarının taşıyıcı kimlikleri; iki cümlelik taşıyıcı ("a+b") iki kimlik sayılır."""
    return {part for record in records for part in record["extra"]["carrier"].split("+")}


def _has_dada_pair(text: str, is_locative) -> bool:
    """Cümlede hem ayrı yazılmış bağlaç de/da hem de bulunma ekli bir sözcük var mı (Çanakkale'de de, evde de)?"""
    tokens = text.split()
    conj = loc = False
    for k, token in enumerate(tokens):
        core = split_token(token)[1]
        previous = split_token(tokens[k - 1]) if k > 0 else ("", "", ".")
        # "ya da" ayrı bir kural (GECTurk rule_4); burada bağlaç de/da ile bulunma eki ayrımı aranıyor.
        if tr_lower(core) in ("de", "da") and not previous[2] and tr_lower(previous[1]) != "ya":
            conj = True
        elif len(core) >= 4 and is_locative(core):
            loc = True
    return conj and loc


def _pattern_contrast(carriers: list[dict], used: set[str], n: int, accept, category: str, name: str, split: str, seed: int) -> list[dict]:
    """Bir koşulu sağlayan, kullanılmamış taşıyıcılardan n dokunulmaz örnek (cümle değişmeden kalır)."""
    pool = [c for c in carriers if not (set(c["id"].split("+")) & used) and accept(c["text"])]
    random.Random(seed).shuffle(pool)
    return [_contrast_record(name, k + 1, carrier, category, split) for k, carrier in enumerate(pool[:n])]


def _dada_contrast(carriers: list[dict], used: set[str], n: int, is_locative, name: str, split: str, seed: int) -> list[dict]:
    """de/da dokunulmaz örnekleri (v4): bağlaç de/da ile bulunma ekinin aynı cümlede doğru yazıldığı taşıyıcılar.

    Neden: D2 doğrulamada doğru yazılmış bulunma ekini ayırıyordu (Çanakkale'de -> Çanakkale de,
    seferde -> sefer de; rapor 07, bölüm 5). İki biçim aynı cümlede değişmeden durunca model ayrımı görür.
    """
    return _pattern_contrast(carriers, used, n, lambda text: _has_dada_pair(text, is_locative), "de_da", name, split, seed)


def sample_v4(config: dict) -> None:
    """D2-v4 için hedefli veri turu (K32, ön kayıt 2026-12-06; rapor 08). v3 dosyalarına dokunmaz.

    Doğrulamada görülen üç zayıflığa yönelik ek dosyalar yazar (rapor 07):
    1. Temizlik: D2'nin v3 dosyalarında hedefinde bilinen bir yazım yanlışı kalmış örnekler
       (farketti, kayıt oldu, üstüste, "Correct:") -> v4_haric.jsonl. Eğitimde bu kimlikler atlanır.
    2. de/da ek seti: GECTurk'ün v3'te ve uç durum taşıyıcısı olarak kullanılmayan cümlelerinden
       rule_1, rule_6 ve rule_22 örnekleri -> gecturk_dada_v4.
    3. Uç durum ek seti: yeni yardımcı fiil kategorisi, ek klavye hataları ve de/da dokunulmaz
       örnekleri -> edge_train_v4_ek; yeni kategoriler için ayrı doğrulama seti -> edge_dev_v4.
       Taşıyıcılar v3'te kullanılmayan GECTurk ve GPT GEC hedefleri; ayrım v3'teki kimlik özetiyle aynı.
    4. K32 ek notu (rapor 08, bölüm 7): yedi ek uç durum kategorisi (zamir + de/da, çok ekli kesme,
       sosyal medya kısaltması, gelecek zamanın ve kalıpların konuşma dili yazımı, bitiştirilen kalıplar,
       tabii) ve eş biçim dokunulmazları (bende, oda, tabi doğru kullanımda). Temizliğe bağlam
       gerektirmeyen yeni yanlışlar eklendi (şuan, nekadar, tabi ki, bende geliyorum).
    """
    v3, v4, seed = config["sampling"]["v3"], config["sampling"]["v4"], config["seed"]
    processed = Path(config["paths"]["processed"])
    is_word, aux_lemma, is_locative = zemberek_word_checker(), zemberek_aux_lemma(), zemberek_locative_checker()
    verb_info = zemberek_verb_info()
    stats: dict = {"seed": seed, "settings": v4}
    against = TEST_SETS + ("gecturk_dev", "gecturk_test", "gpt_dev", "gpt_dev_clean", "oscar_dev", "oscar_dev_clean")

    def write(name: str, subset: list[dict]) -> None:
        out = _write_subset(config, name, subset)
        stats[name] = _describe(subset, config["sampling"]["oscar_max_words"])
        _summary(name, subset, out)

    def has_error(text: str) -> bool:
        return bool(target_errors(text, aux_lemma, is_word, verb_info))

    # 1. Temizlik listesi
    v3_files = {name: read_jsonl(processed / f"{name}.jsonl") for name in (*v4["clean_sources"], "edge_dev")}
    excluded = [
        {"id": r["id"], "file": name, "errors": found}
        for name in v4["clean_sources"]
        for r in v3_files[name]
        if (found := target_errors(r["target"], aux_lemma, is_word, verb_info))
    ]
    write_jsonl(excluded, processed / "v4_haric.jsonl")
    stats["temizlik"] = {"toplam": len(excluded), **Counter(e["file"] for e in excluded)}
    print(f"v4_haric: {len(excluded)} örnek hedefinde bilinen yanlış var")

    # v3'te kullanılanlar: GECTurk alt kümesi, uç durum taşıyıcıları, eğitim cümlelerinin anahtarları
    taken = {r["id"] for r in v3_files["gecturk_train_v3"]}
    used_carriers = _used_carrier_ids(v3_files["edge_train_v3"] + v3_files["edge_train_v3_organik"] + v3_files["edge_dev"])
    taken_keys = match_keys([r[f] for n in ("gecturk_train_v3", "gpt_train_v3", "organic_clean_v3") for r in v3_files[n] for f in ("source", "target")])
    train_runs = run_keys([r[f] for n in ("edge_train_v3", "edge_train_v3_organik", "gpt_train_v3", "organic_clean_v3") for r in v3_files[n] for f in ("source", "target")])
    cut = v3["edge_reserve_percent"]

    def in_reserve(record_id: str) -> bool:
        return int(hashlib.sha256(record_id.encode()).hexdigest()[:8], 16) % 100 < cut

    # 2. de/da ek seti (GECTurk havuzu v3'teki süzgeçlerden geçer)
    info: dict = {}
    pool = [r for r in read_jsonl(processed / "gecturk_train.jsonl") if not (r["rules"] and r["source"] == r["target"])]
    pool, _ = dedupe_records(pool)
    pool = _drop_leaks(pool, config, against, info)
    free = [r for r in pool if r["id"] not in taken and r["id"] not in used_carriers and not in_reserve(r["id"])]
    random.Random(seed + 11).shuffle(free)
    dada: list[dict] = []
    chosen: set[str] = set()
    for rule, n in v4["dada_rules"].items():
        made = 0
        for record in free:
            if made >= n:
                break
            if record["id"] in chosen or rule not in record["rules"]:
                continue
            record = _normalized(record)
            if has_error(record["target"]):
                continue
            dada.append(record)
            chosen.add(record["id"])
            made += 1
        info[rule] = made
    stats["dada"] = info

    # 3. Uç durum taşıyıcıları: v3'te kullanılmayan GECTurk hedefleri (haber) ve GPT GEC hedefleri (organik)
    info = {}
    proper_stems = collect_proper_stems([r["target"] for r in pool])
    carriers, seen, suspect = [], set(), 0
    for record in pool:
        if record["id"] in taken or record["id"] in used_carriers or record["id"] in chosen:
            continue
        text = squeeze_spaces(tdk_normalize(record["target"])[0])
        key = normalize_for_match(text)
        if key in seen or key in taken_keys or not is_good_clean(text, is_word):
            continue
        if missing_apostrophe(text, proper_stems) or has_error(text):
            suspect += 1
            continue
        seen.add(key)
        carriers.append({"id": record["id"], "text": text, "domain": "haber"})
    info["haber_taşıyıcı"], info["haber_şüpheli"] = len(carriers), suspect
    used_gpt = {r["id"] for r in v3_files["gpt_train_v3"]} | {r["id"].removesuffix("-c") for r in v3_files["organic_clean_v3"]} | used_carriers
    organic = _organic_carriers(config, against, used_gpt, taken_keys | seen, is_word, proper_stems, v4["edge_organic_carriers"], seed + 12, info)
    organic = [c for c in organic if not has_error(c["text"])]
    info["organik_temiz"] = len(organic)
    carriers += organic
    # Eski doğrulama setiyle (edge_dev) ortak dizi paylaşan taşıyıcı kullanılmaz.
    carriers, near = split_by_shared_run(carriers, run_keys([r[f] for r in v3_files["edge_dev"] for f in ("source", "target")]), fields=("text",))
    info["edge_dev_ile_ortak_dizi"] = len(near)
    reserve = [c for c in carriers if in_reserve(c["id"])]
    generation = [c for c in carriers if not in_reserve(c["id"])]
    # Yeni doğrulama seti D2-v4'ün v3'ten gelen eğitim dosyalarıyla da ortak dizi paylaşmamalı.
    reserve, near = split_by_shared_run(reserve, train_runs, fields=("text",))
    info["yedek_eğitimle_ortak_dizi"] = len(near)
    generation = _pair_carriers(generation, v3["edge_pair_ratio"], seed + 13, v3["edge_pair_max_words"], info, "üretim")
    reserve = _pair_carriers(reserve, v3["edge_pair_ratio"], seed + 14, v3["edge_pair_max_words"], info, "yedek")
    info["üretim"], info["yedek"] = len(generation), len(reserve)

    ctx = Context(is_word=is_word, proper_stems=proper_stems, is_predicate=zemberek_predicate_checker(), aux_lemma=aux_lemma, verb_info=verb_info)
    settings = {**v3, **{k: v4[k] for k in ("edge_quotas", "edge_contrast_quotas", "edge_dev_errors_per_category", "edge_dev_contrast_per_category")}}
    edge_train, edge_dev_v4 = _build_edge_sets(
        generation, reserve, ctx, settings, seed + 10, info, categories=tuple(v4["edge_quotas"]), names=("edge_v4", "edge_dev_v4")
    )
    # de/da dokunulmaz: önce doğrulama (yedekten), sonra eğitim (doğrulamayla ortak dizisi olmayan üretim taşıyıcılarından)
    edge_dev_v4 += _dada_contrast(reserve, _used_carrier_ids(edge_dev_v4), v4["dada_dev_contrast_n"], is_locative, "edge_dev_v4_dada", "dev", seed + 16)
    # Eş biçim dokunulmazları (K32 ek notu): bağlamda doğru olan bende, oda, bizde ve "tabi" (bağlı) değişmeden kalmalı.
    homographs = {
        "zamir_dada_es": lambda text: pronoun_locative_contrast(text, ctx),
        "tabi_es": tabi_contrast,
    }
    for k, (category, accept) in enumerate(homographs.items()):
        edge_dev_v4 += _pattern_contrast(reserve, _used_carrier_ids(edge_dev_v4), v4["homograph_dev_contrast_n"], accept, category, f"edge_dev_v4_{category}", "dev", seed + 19 + k)
    dev_runs = run_keys([r[f] for r in v3_files["edge_dev"] + edge_dev_v4 for f in ("source", "target")])
    generation, _ = split_by_shared_run(generation, dev_runs, fields=("text",))
    edge_train += _dada_contrast(generation, _used_carrier_ids(edge_train), v4["dada_contrast_n"], is_locative, "edge_v4_dada", "train", seed + 17)
    for k, (category, accept) in enumerate(homographs.items()):
        edge_train += _pattern_contrast(generation, _used_carrier_ids(edge_train), v4["homograph_contrast_n"][category], accept, category, f"edge_v4_{category}", "train", seed + 21 + k)
    info["eş_biçim_dokunulmaz"] = dict(Counter(r["extra"]["contrast_for"] for r in edge_train if r["extra"].get("contrast_for", "").endswith("_es")))
    random.Random(seed + 18).shuffle(edge_train)
    info["gürültü"] = dict(_add_noise(edge_train, v3["edge_noise_ratio"], seed + 15))
    edge_train, near = split_by_shared_run(edge_train, dev_runs)
    info["doğrulamayla_ortak_dizi_hatadan_sonra"] = len(near)
    dada, near = split_by_shared_run(dada, dev_runs)
    stats["dada"]["doğrulamayla_ortak_dizi"] = len(near)
    info["alan_eğitim"] = dict(Counter(r["extra"]["domain"] for r in edge_train))
    stats["edge"] = info

    write("gecturk_dada_v4", dada)
    write("edge_train_v4_ek", edge_train)
    write("edge_dev_v4", edge_dev_v4)
    path = processed / "splits" / "v4_sample_stats.json"
    path.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in stats.items() if k != "settings"}, ensure_ascii=False, indent=2))


def leakage_v4(config: dict) -> None:
    """v4 ek dosyalarını bağımsız olarak yeniden tarar."""
    _scan(config, LEAKAGE_PAIRS_V4, "leakage_report_v4.json", "v4")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--step", choices=["download", "convert", "leakage", "sample", "sample_v2", "leakage_v2", "sample_v3", "edge_v3", "leakage_v3", "sample_v4", "leakage_v4", "all"], default="all")
    parser.add_argument("--refresh-pools", action="store_true", help="OSCAR havuzlarını diskten okumak yerine veriyi yeniden oku")
    args = parser.parse_args()
    config = load_config(args.config)

    if args.step in NOT_WRITTEN:
        raise NotImplementedError(f"'{args.step}' adımı henüz yazılmadı. Bkz. docs/gorevler/01_veri_hazirligi.md")
    if args.step in ("convert", "all"):
        convert(config)
    if args.step in ("sample", "all"):
        sample_gecturk(config)
        sample(config, refresh=args.refresh_pools)
    if args.step in ("leakage", "all"):
        leakage(config)
    if args.step in ("sample_v2", "all"):
        sample_v2(config)
    if args.step in ("leakage_v2", "all"):
        leakage_v2(config)
    if args.step in ("sample_v3", "all"):
        sample_v3(config)
    if args.step == "edge_v3":
        sample_v3(config, edge_only=True)
    if args.step in ("leakage_v3", "all"):
        leakage_v3(config)
    if args.step == "sample_v4":
        sample_v4(config)
    if args.step == "leakage_v4":
        leakage_v4(config)
    if args.step == "all":
        print("Henüz yazılmamış adımlar atlandı: " + ", ".join(NOT_WRITTEN))


if __name__ == "__main__":
    main()
