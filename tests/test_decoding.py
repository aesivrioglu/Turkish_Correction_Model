"""K35: kopyalama eğilimi (trgec.decoding.CopyBias).

Sınananlar: hesap transformers'ın repetition_penalty'siyle aynı mı, dolgu ve durma tokenları
dışarıda kalıyor mu, sonuç dolgudan (yani cümlenin hangi grupla işlendiğinden) bağımsız mı ve
model.generate bu ayarlayıcıyı gerçekten uyguluyor mu. Model indirilmez.
"""

import importlib.util
from pathlib import Path

import pytest

from trgec.decoding import CopyBias

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]


def test_penalty_below_one_favours_tokens_in_context():
    scores = torch.tensor([[2.0, -2.0, 1.0, -1.0, 0.0]])
    context = torch.tensor([[0, 1, 0]])  # 0 ve 1 görüldü (0 iki kez); 2, 3, 4 görülmedi
    adjusted = CopyBias(0.5)(context, scores)
    # artı puan bölünür, eksi puan çarpılır: ikisi de yükselir; görülmeyenler aynı kalır
    assert adjusted.tolist() == [[4.0, -1.0, 1.0, -1.0, 0.0]]
    assert scores.tolist() == [[2.0, -2.0, 1.0, -1.0, 0.0]]  # girdi tensörü değişmedi


def test_penalty_above_one_discourages_tokens_in_context():
    scores = torch.tensor([[2.0, -2.0, 1.0]])
    adjusted = CopyBias(2.0)(torch.tensor([[0, 1]]), scores)
    assert adjusted.tolist() == [[1.0, -4.0, 1.0]]


def test_penalty_one_changes_nothing():
    scores = torch.randn(3, 11, generator=torch.Generator().manual_seed(0))
    context = torch.randint(0, 11, (3, 7), generator=torch.Generator().manual_seed(1))
    assert torch.equal(CopyBias(1.0)(context, scores), scores)


@pytest.mark.parametrize("penalty", [0.90, 0.95, 0.97, 0.99, 1.05])
def test_same_arithmetic_as_transformers_repetition_penalty(penalty):
    from transformers import RepetitionPenaltyLogitsProcessor

    scores = torch.randn(4, 50, generator=torch.Generator().manual_seed(2))
    context = torch.randint(0, 50, (4, 12), generator=torch.Generator().manual_seed(3))
    expected = RepetitionPenaltyLogitsProcessor(penalty)(context, scores.clone())
    assert torch.allclose(CopyBias(penalty)(context, scores), expected)


def test_padding_and_stop_tokens_are_left_alone():
    pad = 9  # Mecellem'de dolgu tokenı ile cevabı bitiren token aynı
    scores = torch.tensor([[1.0] * 10, [1.0] * 10])
    context = torch.tensor([[pad, pad, 3, 4], [5, 6, 3, 4]])  # ilk satır soldan dolgulu
    adjusted = CopyBias(0.5, untouched=[pad])(context, scores)
    assert adjusted[0, pad] == 1.0  # "cevabı bitir" kararı kayırılmadı
    assert adjusted[0, 3] == 2.0 and adjusted[0, 4] == 2.0
    # hazır ayar aynı girdide dolgu tokenını da kayırırdı; fark tam olarak bu
    from transformers import RepetitionPenaltyLogitsProcessor

    assert RepetitionPenaltyLogitsProcessor(0.5)(context, scores.clone())[0, pad] == 2.0


def test_result_does_not_depend_on_padding():
    pad = 0
    scores = torch.randn(1, 20, generator=torch.Generator().manual_seed(4))
    alone = torch.tensor([[7, 8, 9]])
    padded = torch.tensor([[pad, pad, pad, 7, 8, 9]])  # aynı cümle, daha uzun bir grubun içinde
    bias = CopyBias(0.95, untouched=[pad])
    assert torch.equal(bias(alone, scores), bias(padded, scores))


def test_rejects_non_positive_penalty():
    with pytest.raises(ValueError):
        CopyBias(0.0)


def test_generate_applies_the_processor():
    """Küçük, rastgele ağırlıklı bir modelde: generate'in döndürdüğü puanlar = CopyBias(ham puanlar)."""
    from transformers import GPT2Config, GPT2LMHeadModel, LogitsProcessorList

    torch.manual_seed(0)
    model = GPT2LMHeadModel(GPT2Config(vocab_size=40, n_positions=32, n_embd=16, n_layer=1, n_head=2)).eval()
    pad = 39
    input_ids = torch.tensor([[pad, pad, 5, 6, 7], [1, 2, 3, 4, 5]])
    attention_mask = (input_ids != pad).long()
    bias = CopyBias(0.9, untouched=[pad])
    out = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=2,
        do_sample=False,
        num_beams=1,
        eos_token_id=[pad],
        pad_token_id=pad,
        logits_processor=LogitsProcessorList([bias]),
        output_scores=True,
        output_logits=True,
        return_dict_in_generate=True,
    )
    raw_first_step, processed_first_step = out.logits[0], out.scores[0]
    assert torch.allclose(processed_first_step, bias(input_ids, raw_first_step))
    assert not torch.allclose(processed_first_step, raw_first_step)


def test_inference_settings_read_the_penalty_from_config():
    spec = importlib.util.spec_from_file_location("predict_script", ROOT / "scripts" / "predict.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    from trgec.config import load_config

    base = load_config(ROOT / "configs" / "d2_v4.yaml")
    assert module.inference_settings(base, "correct")["repetition_penalty"] == 1.0  # NevAI-v1 böyle ölçüldü
    assert module.inference_settings(base, "correct", repetition_penalty=0.97)["repetition_penalty"] == 0.97
    older = {**base, "inference": {k: v for k, v in base["inference"].items() if k != "repetition_penalty"}}
    assert module.inference_settings(older, "correct")["repetition_penalty"] == 1.0  # anahtar yoksa kapalı
