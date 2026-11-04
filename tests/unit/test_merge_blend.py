"""blend: the method of one tensor; a cosine method needs the numbers of the first pass."""

import pytest
import torch

from anima_merger.core.merge_errors import MergeError
from anima_merger.core.merge_tensors import blend
from anima_merger.core.methods import CosineRange


def test_a_cosine_method_without_the_first_pass_is_a_typed_error() -> None:
    tensor = torch.ones(2)
    with pytest.raises(MergeError, match="first pass"):
        blend("cosine_a", [tensor, tensor], 0.5, None, None)
    with pytest.raises(MergeError, match="first pass"):
        blend("cosine_b", [tensor, tensor], 0.5, 0.9, None)


def test_a_cosine_method_with_its_numbers_blends() -> None:
    a, b = torch.zeros(2), torch.ones(2)
    result = blend("cosine_a", [a, b], 1.0, 0.0, CosineRange(low=0.0, high=1.0))
    assert torch.equal(result, b)
