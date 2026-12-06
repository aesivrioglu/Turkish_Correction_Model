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
