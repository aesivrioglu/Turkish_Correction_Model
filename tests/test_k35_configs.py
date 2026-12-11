"""K35: her yapılandırma NevAI-v1'den (D2-v4) yalnızca denenen ayarda ayrılmalı.

Ayrıca not defterindeki satırlar yapılandırmalarla tutarlı olmalı: yalnızca çıkarım yapan satırlar
hazır adaptörü kullanır ve tahminlerini ayrı klasöre yazar; eğitim satırları adaptör almaz.
"""

import ast
import json
import shlex
from pathlib import Path

import pytest

from test_k34_configs import ALWAYS, _diff
from trgec.config import adapter_run_name, load_config
from trgec.mixture import TEST_SETS

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
MODEL = "newmindai/Mecellem-Qwen3-1.7B-TR"
KUMRU = "vngrs/Kumru-2B"  # K36: aynı veri ve ayarlarla ikinci taban model
SWEEP = {"k35_rp099.yaml": 0.99, "k35_rp097.yaml": 0.97, "k35_rp095.yaml": 0.95, "k35_rp090.yaml": 0.90}


@pytest.mark.parametrize(("name", "penalty"), SWEEP.items())
def test_sweep_changes_only_the_copy_bias(name, penalty):
    diff = _diff(name)
    assert diff == {"inference.repetition_penalty": (1.0, penalty)}
    # run_name değişmediği için --adapter-from NevAI-v1'in adaptörünü bulur
    assert adapter_run_name(load_config(CONFIGS / name)["run_name"], MODEL) == "d2_v4__Mecellem-Qwen3-1.7B-TR"


def test_fp16_inference_changes_only_how_the_base_is_loaded():
    assert _diff("k25_cikarim_fp16.yaml") == {"training.load_in_4bit": (True, False)}


def test_plain_lora_changes_only_quantization():
    diff = _diff("k35_duz_lora.yaml")
    assert set(diff) == ALWAYS | {"training.load_in_4bit"}
    assert diff["training.load_in_4bit"] == (True, False)


def test_rank64_changes_only_rank_and_keeps_the_scale():
    diff = _diff("k35_rank64.yaml")
    assert set(diff) == ALWAYS | {"training.lora_r", "training.lora_alpha"}
    assert diff["training.lora_r"] == (16, 64)
    (old_alpha, new_alpha), (old_rank, new_rank) = diff["training.lora_alpha"], diff["training.lora_r"]
    assert new_alpha / new_rank == old_alpha / old_rank == 2


@pytest.mark.parametrize("name", [*SWEEP, "k25_cikarim_fp16.yaml", "k35_duz_lora.yaml", "k35_rank64.yaml"])
def test_only_validation_sets(name):
    config = load_config(CONFIGS / name)
    assert not set(config["pilot"]["eval_sets"]) & set(TEST_SETS)
    assert not set(config["training"]["eval_loss"]["sets"]) & set(TEST_SETS)
    assert config["training"]["epochs"] == 1 and config["seed"] == 42


def _notebook_jobs() -> list[list[str]]:
    notebook = json.loads((ROOT / "kaggle" / "calistirici.ipynb").read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] == "code" and "PARALLEL_RUNS = [" in source:
            start = source.index("PARALLEL_RUNS = [") + len("PARALLEL_RUNS = ")
            lines = ast.literal_eval(source[start : source.index("\n]", start) + 2])  # yalnızca liste okunur, kod çalıştırılmaz
            return [shlex.split(line) for line in lines]
    raise AssertionError("not defterinde PARALLEL_RUNS bulunamadı")


def test_notebook_jobs_match_their_configs():
    jobs = _notebook_jobs()
    assert jobs, "not defterinde PARALLEL_RUNS boş"
    for job in jobs:
        name = Path(job[job.index("--config") + 1]).name
        assert (CONFIGS / name).exists(), name
        model = job[job.index("--models") + 1]
        # K36: Kumru-2B yalnızca düz LoRA yapılandırmasıyla eğitilir; öbür bütün işler ana modelle
        assert model == MODEL or (model == KUMRU and name == "k35_duz_lora.yaml"), (name, model)
        assert job[job.index("--modes") + 1 :][:1] == ["correct"]
        inference_only = name in SWEEP or name == "k25_cikarim_fp16.yaml"
        assert ("--adapter-from" in job) == inference_only, name
        if inference_only:
            assert job[job.index("--adapter-from") + 1] == "$ADAPTORLER"
            suffix = job[job.index("--run-suffix") + 1]
            assert suffix == ("__fp16" if name == "k25_cikarim_fp16.yaml" else "__" + name.removeprefix("k35_").removesuffix(".yaml")), name
    # aynı adaptörle alınan tahminler birbirinin üstüne yazmamalı
    suffixes = [job[job.index("--run-suffix") + 1] for job in jobs if "--run-suffix" in job]
    assert len(suffixes) == len(set(suffixes))


def test_kumru_job_differs_from_plain_lora_only_in_the_base_model():
    """K36: Kumru-2B koşusu Mecellem'in düz LoRA koşusuyla aynı satır olmalı; tek fark --models."""
    jobs = [job for job in _notebook_jobs() if Path(job[job.index("--config") + 1]).name == "k35_duz_lora.yaml"]
    by_model = {job[job.index("--models") + 1]: job for job in jobs}
    if KUMRU not in by_model:
        pytest.skip("not defterinde Kumru-2B işi yok")
    assert set(by_model) == {MODEL, KUMRU}
    assert [arg for arg in by_model[KUMRU] if arg != KUMRU] == [arg for arg in by_model[MODEL] if arg != MODEL]
    config = load_config(CONFIGS / "k35_duz_lora.yaml")
    assert KUMRU in config["model"]["candidates"]  # kimliği ve lisansı doğrulanmış sekiz adaydan biri (K7)
    assert KUMRU not in config["model"]["plain_prompt"]  # pilottaki gibi kendi sohbet şablonuyla eğitilir
    # iki koşunun adaptörleri ve tahminleri ayrı klasörlere yazılır
    assert adapter_run_name(config["run_name"], KUMRU) != adapter_run_name(config["run_name"], MODEL)
