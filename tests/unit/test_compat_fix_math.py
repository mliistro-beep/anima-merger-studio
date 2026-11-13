"""The math of the fix on one module: the directions of the reference and the projected `down`.

Every number is compared with a dense float64 computation on the full matrices and a full SVD.
"""

import pytest
import torch

from anima_merger.core.compat_fix_math import (
    input_sharing,
    project_down,
    project_up,
    reference_directions,
    reference_output_directions,
)
from anima_merger.core.compat_fix_thresholds import NEGLIGIBLE_DIRECTION

OUT, IN = 7, 9
TOLERANCE = 1e-5


def factors(
    rank: int, *, seed: int, out: int = OUT, inn: int = IN
) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    return (
        torch.randn(rank, inn, generator=generator),
        torch.randn(out, rank, generator=generator),
    )


def dense_projector(down: torch.Tensor, up: torch.Tensor, count: int | None) -> torch.Tensor:
    """V V^T from the full SVD of the dense update (float64)."""
    update = up.double() @ down.double()
    _, s, vh = torch.linalg.svd(update, full_matrices=False)
    kept = int((s > NEGLIGIBLE_DIRECTION * s[0]).sum()) if float(s[0]) > 0 else 0
    kept = kept if count is None else min(kept, count)
    v = vh[:kept].T
    projector: torch.Tensor = v @ v.T
    return projector


@pytest.mark.parametrize("count", [None, 1, 2, 3, 50])
def test_the_directions_span_the_top_right_singular_vectors_of_the_dense_update(
    count: int | None,
) -> None:
    down, up = factors(3, seed=1)
    v = reference_directions(down, up, count)
    assert v.dtype == torch.float64 and v.shape[0] == IN
    assert v.shape[1] == (3 if count is None or count >= 3 else count)
    assert torch.allclose(v.T @ v, torch.eye(v.shape[1], dtype=torch.float64), atol=1e-12)
    assert torch.allclose(v @ v.T, dense_projector(down, up, count), atol=1e-9)


def test_a_scale_or_a_sign_of_the_factors_changes_no_direction() -> None:
    down, up = factors(3, seed=2)
    base = reference_directions(down, up, None)
    other = reference_directions(down * 1e-3, -up * 40.0, None)
    assert torch.allclose(base @ base.T, other @ other.T, atol=1e-9)


def test_a_rank_deficient_reference_has_only_its_real_directions() -> None:
    down, up = factors(2, seed=3)
    down4 = torch.cat([down, down, 0.5 * down[:1]], 0)  # rank 4 factors, rank 2 update
    up4 = torch.cat([up, up, up[:, :1]], 1)
    v = reference_directions(down4, up4, None)
    assert v.shape[1] == 2
    assert torch.allclose(v @ v.T, dense_projector(down4, up4, None), atol=1e-9)


def test_a_zero_reference_has_no_direction() -> None:
    down, up = factors(2, seed=4)
    assert reference_directions(down, torch.zeros_like(up), None).shape == (IN, 0)
    assert reference_directions(torch.zeros_like(down), up, 3).shape == (IN, 0)


def test_a_direction_far_below_the_strongest_is_not_a_direction() -> None:
    down, up = factors(2, seed=5)
    weak = up.clone()
    weak[:, 1] *= NEGLIGIBLE_DIRECTION / 10
    assert reference_directions(down, weak, None).shape[1] == 1
    kept = up.clone()
    kept[:, 1] *= NEGLIGIBLE_DIRECTION * 100
    assert reference_directions(down, kept, None).shape[1] == 2


def test_a_rank_above_the_size_of_the_module_is_handled() -> None:
    down, up = factors(5, seed=6, out=4, inn=3)  # rank 5 factors of a 4 x 3 module
    v = reference_directions(down, up, None)
    assert v.shape == (3, 3)
    assert torch.allclose(v @ v.T, dense_projector(down, up, None), atol=1e-9)


@pytest.mark.parametrize("amount", [0.0, 0.33, 0.5, 1.0])
@pytest.mark.parametrize("count", [None, 1, 3])
def test_project_down_is_the_update_times_one_minus_amount_v_vt(
    amount: float, count: int | None
) -> None:
    ref_down, ref_up = factors(3, seed=7)
    fix_down, fix_up = factors(4, seed=8)
    v = reference_directions(ref_down, ref_up, count)
    new_down = project_down(fix_down, v, amount)
    assert new_down.dtype == torch.float32 and new_down.shape == fix_down.shape
    got = fix_up.double() @ new_down.double()
    projector = dense_projector(ref_down, ref_up, count)
    want = (fix_up.double() @ fix_down.double()) @ (
        torch.eye(IN, dtype=torch.float64) - amount * projector
    )
    assert float((got - want).abs().max()) <= TOLERANCE * float(want.abs().max())


def test_amount_one_and_all_directions_leaves_no_inner_product_with_the_reference() -> None:
    ref_down, ref_up = factors(3, seed=9)
    fix_down, fix_up = factors(4, seed=10)
    new_down = project_down(fix_down, reference_directions(ref_down, ref_up, None), 1.0)
    fixed = fix_up.double() @ new_down.double()
    reference = ref_up.double() @ ref_down.double()
    assert abs(float((fixed * reference).sum())) <= 1e-6 * float(fixed.norm() * reference.norm())


def test_the_projection_is_idempotent_and_never_changes_its_input() -> None:
    ref_down, ref_up = factors(3, seed=11)
    fix_down, _ = factors(4, seed=12)
    before = fix_down.clone()
    v = reference_directions(ref_down, ref_up, None)
    once = project_down(fix_down, v, 1.0)
    twice = project_down(once, v, 1.0)
    assert torch.equal(fix_down, before)
    assert torch.allclose(once, twice, atol=1e-6)


def test_no_direction_or_amount_zero_returns_the_same_values() -> None:
    fix_down, _ = factors(4, seed=13)
    empty = torch.zeros(IN, 0, dtype=torch.float64)
    assert torch.equal(project_down(fix_down, empty, 1.0), fix_down)
    v = reference_directions(*factors(3, seed=14), None)
    assert torch.equal(project_down(fix_down, v, 0.0), fix_down)


# the output side -----------------------------------------------------------------------------


def dense_output_projector(up: torch.Tensor, down: torch.Tensor, count: int | None) -> torch.Tensor:
    """U U^T from the full SVD of the dense update (float64): the oracle of the output side."""
    update = up.double() @ down.double()
    u, s, _ = torch.linalg.svd(update, full_matrices=False)
    kept = int((s > NEGLIGIBLE_DIRECTION * s[0]).sum()) if float(s[0]) > 0 else 0
    kept = kept if count is None else min(kept, count)
    projector: torch.Tensor = u[:, :kept] @ u[:, :kept].T
    return projector


@pytest.mark.parametrize("count", [None, 1, 2, 3, 50])
def test_the_output_directions_span_the_top_left_singular_vectors_of_the_dense_update(
    count: int | None,
) -> None:
    down, up = factors(3, seed=21)
    u = reference_output_directions(down, up, count)
    assert u.dtype == torch.float64 and u.shape[0] == OUT
    assert u.shape[1] == (3 if count is None or count >= 3 else count)
    assert torch.allclose(u.T @ u, torch.eye(u.shape[1], dtype=torch.float64), atol=1e-12)
    assert torch.allclose(u @ u.T, dense_output_projector(up, down, count), atol=1e-9)


def test_the_output_directions_do_not_depend_on_a_scale_or_a_sign() -> None:
    down, up = factors(3, seed=22)
    base = reference_output_directions(down, up, None)
    other = reference_output_directions(down * 1e-3, -up * 40.0, None)
    assert torch.allclose(base @ base.T, other @ other.T, atol=1e-9)


def test_a_rank_deficient_reference_has_only_its_real_output_directions() -> None:
    down, up = factors(2, seed=23)
    down4 = torch.cat([down, down, 0.5 * down[:1]], 0)
    up4 = torch.cat([up, up, up[:, :1]], 1)
    u = reference_output_directions(down4, up4, None)
    assert u.shape[1] == 2
    assert torch.allclose(u @ u.T, dense_output_projector(up4, down4, None), atol=1e-9)


def test_a_zero_reference_has_no_output_direction() -> None:
    down, up = factors(2, seed=24)
    assert reference_output_directions(down, torch.zeros_like(up), None).shape == (OUT, 0)
    assert reference_output_directions(torch.zeros_like(down), up, 3).shape == (OUT, 0)


def test_a_rank_above_the_size_of_the_module_has_output_directions_too() -> None:
    down, up = factors(5, seed=25, out=3, inn=4)  # rank 5 factors of a 3 x 4 module
    u = reference_output_directions(down, up, None)
    assert u.shape == (3, 3)
    assert torch.allclose(u @ u.T, dense_output_projector(up, down, None), atol=1e-9)


@pytest.mark.parametrize("amount", [0.0, 0.33, 0.5, 1.0])
@pytest.mark.parametrize("count", [None, 1, 3])
def test_project_up_is_one_minus_amount_u_ut_times_the_update(
    amount: float, count: int | None
) -> None:
    ref_down, ref_up = factors(3, seed=26)
    fix_down, fix_up = factors(4, seed=27)
    u = reference_output_directions(ref_down, ref_up, count)
    new_up = project_up(fix_up, u, amount)
    assert new_up.dtype == torch.float32 and new_up.shape == fix_up.shape
    got = new_up.double() @ fix_down.double()
    projector = dense_output_projector(ref_up, ref_down, count)
    want = (torch.eye(OUT, dtype=torch.float64) - amount * projector) @ (
        fix_up.double() @ fix_down.double()
    )
    assert float((got - want).abs().max()) <= TOLERANCE * float(want.abs().max())


def test_output_side_amount_one_and_all_directions_gives_a_cosine_of_zero() -> None:
    ref_down, ref_up = factors(3, seed=28)
    fix_down, fix_up = factors(4, seed=29)
    new_up = project_up(fix_up, reference_output_directions(ref_down, ref_up, None), 1.0)
    fixed = new_up.double() @ fix_down.double()
    reference = ref_up.double() @ ref_down.double()
    cosine = float((fixed * reference).sum()) / float(fixed.norm() * reference.norm())
    assert abs(cosine) <= 1e-6


def test_the_output_projection_is_idempotent_and_never_changes_its_input() -> None:
    ref_down, ref_up = factors(3, seed=30)
    _, fix_up = factors(4, seed=31)
    before = fix_up.clone()
    u = reference_output_directions(ref_down, ref_up, None)
    once = project_up(fix_up, u, 1.0)
    twice = project_up(once, u, 1.0)
    assert torch.equal(fix_up, before)
    assert torch.allclose(once, twice, atol=1e-6)


def test_no_output_direction_or_amount_zero_returns_the_same_values() -> None:
    _, fix_up = factors(4, seed=32)
    empty = torch.zeros(OUT, 0, dtype=torch.float64)
    assert torch.equal(project_up(fix_up, empty, 1.0), fix_up)
    u = reference_output_directions(*factors(3, seed=33), None)
    assert torch.equal(project_up(fix_up, u, 0.0), fix_up)


def test_realistic_sizes_agree_with_the_dense_oracle() -> None:
    ref_down, ref_up = factors(24, seed=34, out=300, inn=200)
    fix_down, fix_up = factors(32, seed=35, out=300, inn=200)
    u = reference_output_directions(ref_down, ref_up, None)
    got = project_up(fix_up, u, 1.0).double() @ fix_down.double()
    projector = dense_output_projector(ref_up, ref_down, None)
    want = (torch.eye(300, dtype=torch.float64) - projector) @ (fix_up.double() @ fix_down.double())
    assert float((got - want).abs().max()) <= TOLERANCE * float(want.abs().max())


def test_the_projections_are_deterministic() -> None:
    ref_down, ref_up = factors(3, seed=36)
    fix_down, fix_up = factors(4, seed=37)
    for _ in range(2):
        first = project_up(fix_up, reference_output_directions(ref_down, ref_up, None), 0.7)
        again = project_up(fix_up, reference_output_directions(ref_down, ref_up, None), 0.7)
        assert first.numpy().tobytes() == again.numpy().tobytes()
    first = project_down(fix_down, reference_directions(ref_down, ref_up, None), 0.7)
    again = project_down(fix_down, reference_directions(ref_down, ref_up, None), 0.7)
    assert first.numpy().tobytes() == again.numpy().tobytes()


# how much of the input directions the two LoRAs share ----------------------------------------


def test_the_sharing_is_the_energy_of_down_inside_the_directions_and_the_chance() -> None:
    ref_down, ref_up = factors(3, seed=40)
    fix_down, _ = factors(4, seed=41)
    v = reference_directions(ref_down, ref_up, None)
    sharing = input_sharing(fix_down, v)
    projector = v @ v.T
    want = float((fix_down.double() @ projector).square().sum())
    assert sharing.shared == pytest.approx(want, rel=1e-9)
    assert sharing.total == pytest.approx(float(fix_down.double().square().sum()), rel=1e-9)
    assert sharing.chance == pytest.approx(sharing.total * 3 / IN, rel=1e-9)


def test_a_down_inside_the_directions_shares_everything_and_a_projected_one_nothing() -> None:
    ref_down, ref_up = factors(3, seed=42)
    v = reference_directions(ref_down, ref_up, None)
    inside = ref_down  # the rows of the reference lie in its own directions
    assert input_sharing(inside, v).shared == pytest.approx(input_sharing(inside, v).total)
    outside = project_down(factors(4, seed=43)[0], v, 1.0)
    assert input_sharing(outside, v).shared <= 1e-9 * input_sharing(outside, v).total


def test_with_no_direction_nothing_is_shared() -> None:
    fix_down, _ = factors(4, seed=44)
    sharing = input_sharing(fix_down, torch.zeros(IN, 0, dtype=torch.float64))
    assert sharing.shared == 0.0 and sharing.chance == 0.0 and sharing.total > 0.0
