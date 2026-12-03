from types import SimpleNamespace

from trgec.modeling import count_parameters, parameter_count


class FakeParam:
    """numel() ve requires_grad taşıyan sahte parametre; quant_state verilirse 4-bit paketli sayılır."""

    def __init__(self, numel: int, requires_grad: bool = False, shape=None) -> None:
        self._numel = numel
        self.requires_grad = requires_grad
        if shape is not None:
            self.quant_state = SimpleNamespace(shape=shape)

    def numel(self) -> int:
        return self._numel


def test_packed_4bit_weight_is_counted_with_its_original_shape():
    # 2048 x 2048 ağırlık, 4-bit paketlenince tensörde yarısı kadar eleman kalır.
    packed = FakeParam(2048 * 2048 // 2, shape=(2048, 2048))
    assert parameter_count(packed) == 2048 * 2048
    assert parameter_count(FakeParam(10)) == 10


def test_count_parameters_separates_trainable_and_total():
    model = SimpleNamespace(parameters=lambda: [FakeParam(8, shape=(4, 4)), FakeParam(3, requires_grad=True)])
    assert count_parameters(model) == (3, 19)
