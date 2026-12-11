"""K34: ızgaranın her yapılandırması NevAI-v1'den (D2-v4) yalnızca denenen ayarda ayrılmalı.

Bir yapılandırma farkında yanlışlıkla başka bir ayar da değişirse (veri, rank, max_len) sonuç
yorumlanamaz. Bu test, yapılandırma dosyalarının çözülmüş halini NevAI-v1'inkiyle karşılaştırır.
"""

from pathlib import Path

import pytest

from trgec.config import load_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"

# Her ızgara koşusunda bilerek değişen alanlar (hepsi optimizasyonu değiştirmez):
#   run_name                    klasör adı
#   training.batch_size/grad_accum   2 x 8 = 16; NevAI-v1 de bellek yüzünden 2 x 8 ile eğitildi
#   training.eval_loss.sets     validation loss kaydı (yalnızca izleme)
ALWAYS = {"run_name", "training.batch_size", "training.grad_accum", "training.eval_loss.sets"}


def _flatten(tree, prefix=""):
    flat = {}
    for key, value in tree.items():
        path = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(_flatten(value, path + "."))
        else:
            flat[path] = value
    return flat


def _diff(name: str) -> dict:
    base = _flatten(load_config(CONFIGS / "d2_v4.yaml"))
    other = _flatten(load_config(CONFIGS / name))
    return {key: (base.get(key), other.get(key)) for key in base.keys() | other.keys() if base.get(key) != other.get(key)}


@pytest.mark.parametrize(
    ("name", "learning_rate"),
    [("k34_lr1e-4.yaml", 0.0001), ("k34_lr4e-4.yaml", 0.0004)],
)
def test_stage1_changes_only_learning_rate(name, learning_rate):
    diff = _diff(name)
    assert set(diff) == ALWAYS | {"training.learning_rate"}
    assert diff["training.learning_rate"] == (0.0002, learning_rate)
    assert diff["training.batch_size"][1] * diff["training.grad_accum"][1] == 16


def test_grid_uses_validation_sets_only():
    config = load_config(CONFIGS / "k34_lr1e-4.yaml")
    from trgec.mixture import TEST_SETS

    assert not set(config["training"]["eval_loss"]["sets"]) & set(TEST_SETS)
    assert not set(config["pilot"]["eval_sets"]) & set(TEST_SETS)
    assert config["training"]["epochs"] == 1 and config["seed"] == 42


def test_stage2_changes_only_epochs_or_seed():
    epochs = _diff("k34_lr2e-4_ep2.yaml")
    assert set(epochs) == ALWAYS | {"training.epochs"}
    assert epochs["training.epochs"] == (1, 2)
    seed = _diff("k34_lr2e-4_seed43.yaml")
    assert set(seed) == ALWAYS | {"seed"}
    assert seed["seed"] == (42, 43)
