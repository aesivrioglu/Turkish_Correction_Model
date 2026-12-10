import pytest

from trgec.convert import write_jsonl
from trgec.mixture import load_training_records, mix_sources


def _config(tmp_path, mix):
    for name, n in (("a", 5), ("b", 3), ("gecturk_train_12k", 4), ("oscar_train_12k", 4)):
        write_jsonl([{"id": f"{name}-{i}", "source": "x", "target": "x"} for i in range(n)], tmp_path / f"{name}.jsonl")
    return {"paths": {"processed": str(tmp_path)}, "seed": 42, "mix": mix}


def test_sources_and_limits(tmp_path):
    config = _config(tmp_path, {"sources": [{"file": "a", "limit": 2}, {"file": "b"}]})
    records = load_training_records(config)
    assert sorted(r["id"] for r in records) == ["a-0", "a-1", "b-0", "b-1", "b-2"]
    assert records == load_training_records(config)


def test_legacy_mix_gives_the_same_order_as_before(tmp_path):
    from trgec.convert import read_jsonl
    from trgec.examples import mix_records

    config = _config(tmp_path, {"gecturk": True, "oscar": True, "limit_per_source": 3})
    old = mix_records(read_jsonl(tmp_path / "gecturk_train_12k.jsonl"), read_jsonl(tmp_path / "oscar_train_12k.jsonl"), 3, seed=42)
    assert load_training_records(config) == old  # pilot2 ile yeni denemelerin karşılaştırılabilmesi için
    assert mix_sources({"gecturk": True, "oscar": False}) == [("gecturk_train_12k", None)]


def test_bad_mixes_are_refused(tmp_path):
    with pytest.raises(ValueError):
        mix_sources({"sources": [{"file": "a"}], "oscar": True})
    with pytest.raises(ValueError):
        load_training_records(_config(tmp_path, {"sources": [{"file": "a", "limit": 99}]}))
    with pytest.raises(ValueError):
        load_training_records(_config(tmp_path, {"sources": [{"file": "a"}, {"file": "a"}]}))


def test_exclude_list_drops_ids(tmp_path):
    config = _config(tmp_path, {"sources": [{"file": "a"}, {"file": "b"}], "exclude": "haric"})
    write_jsonl([{"id": "a-1", "file": "a", "errors": ["farketti"]}, {"id": "b-2", "file": "b", "errors": ["artık"]}], tmp_path / "haric.jsonl")
    assert sorted(r["id"] for r in load_training_records(config)) == ["a-0", "a-2", "a-3", "a-4", "b-0", "b-1"]
    # Liste karışımda olmayan bir kimlik içeriyorsa yanlış dosya verilmiş demektir.
    write_jsonl([{"id": "z-9"}], tmp_path / "haric.jsonl")
    with pytest.raises(ValueError):
        load_training_records(config)


def _eval_config(tmp_path, sets, seed=42, per_set=2):
    for name, n in (("dev_a", 10), ("dev_b", 3)):
        write_jsonl([{"id": f"{name}-{i}", "source": "x", "target": "x"} for i in range(n)], tmp_path / f"{name}.jsonl")
    return {"paths": {"processed": str(tmp_path)}, "seed": seed, "training": {"eval_loss": {"sets": sets, "per_set": per_set, "seed": 42}}}


def test_validation_loss_sample_is_fixed_and_independent_of_run_seed(tmp_path):
    from trgec.mixture import load_validation_loss_records

    records = load_validation_loss_records(_eval_config(tmp_path, ["dev_a", "dev_b"]))
    ids = [r["id"] for r in records]
    # Her setten en çok per_set kayıt; set küçükse tamamı.
    assert sum(i.startswith("dev_a") for i in ids) == 2
    assert sum(i.startswith("dev_b") for i in ids) == 2
    # Koşunun seed'i değişse de aynı örnekler (K34: seed tekrarı aynı örneklerde ölçülür).
    other = load_validation_loss_records(_eval_config(tmp_path, ["dev_a", "dev_b"], seed=43))
    assert [r["id"] for r in other] == ids
    # Setlerin sırası değişse de her setin örneği aynı kalır.
    swapped = load_validation_loss_records(_eval_config(tmp_path, ["dev_b", "dev_a"]))
    assert sorted(r["id"] for r in swapped) == sorted(ids)
    # Duman testinde daha küçük örnek istenebilir.
    assert len(load_validation_loss_records(_eval_config(tmp_path, ["dev_a"]), per_set=1)) == 1


def test_validation_loss_refuses_test_sets(tmp_path):
    from trgec.mixture import load_validation_loss_records

    for name in ("movie_reviews", "oscar_test", "tweets", "gecturk_test"):
        with pytest.raises(ValueError):
            load_validation_loss_records(_eval_config(tmp_path, ["dev_a", name]))
