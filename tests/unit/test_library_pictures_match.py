from pathlib import Path

from anima_merger.library.model import LibraryIndex, PictureFacts, PictureLora
from anima_merger.library.pictures_match import FoundPicture, pictures_of_run
from anima_merger.library.runs import runs_of
from tests.unit.library_index_helpers import SHA_A, SHA_B, facts

FOLDER = Path("/l/acl")
FINAL = FOLDER / "acl.safetensors"
EPOCH2 = FOLDER / "acl-000002.safetensors"


def _picture(path: str, kind: str = "beside", *, mtime_ns: int = 1, **more: object) -> PictureFacts:
    return PictureFacts.model_validate(
        {"path": Path(path), "size": 1, "mtime_ns": mtime_ns, "kind": kind, **more}
    )


def _sample(epoch: int | None, run: str | None = "acl", steps: int | None = None) -> PictureFacts:
    return _picture(
        f"/l/acl/sample/{run}_e{epoch}_{steps}.png",
        "sample",
        run_name=run,
        epoch=epoch,
        steps=steps,
    )


def _made(*loras: PictureLora, mtime_ns: int = 1, name: str = "m.png") -> PictureFacts:
    return _picture(f"/i/{name}", "generated", mtime_ns=mtime_ns, loras=loras)


def _found(*pictures: PictureFacts, final_sha: str | None = None) -> tuple[FoundPicture, ...]:
    index = LibraryIndex(
        files=(
            facts(str(FINAL), epoch=3, sha256=final_sha),
            facts(str(EPOCH2), suffix=2),
            facts("/l/other/ngl.safetensors", "ngl"),
        ),
        pictures=pictures,
    )
    run = next(run for run in runs_of(index) if run.name == "acl")
    return pictures_of_run(index, run)


def _pairs(found: tuple[FoundPicture, ...]) -> list[tuple[str, str | None, str]]:
    return [
        (item.picture.path.name, None if item.file is None else item.file.name, item.how)
        for item in found
    ]


def test_a_picture_beside_shows_the_file_of_its_name() -> None:
    found = _found(
        _picture("/l/acl/acl.preview.png"),
        _picture("/l/acl/acl-000002.webp"),
        _picture("/l/other/acl.png"),
        _picture("/l/acl/aclx.png"),
    )

    assert _pairs(found) == [
        ("acl-000002.webp", "acl-000002.safetensors", "beside"),
        ("acl.preview.png", "acl.safetensors", "beside"),
    ]
    assert all(item.certain for item in found)


def test_samples_go_to_their_epoch_and_steps_to_none() -> None:
    found = _found(_sample(3), _sample(2), _sample(0), _sample(None, steps=500), _sample(2, "ngl"))

    assert _pairs(found) == [
        ("acl_e0_None.png", None, "sample"),
        ("acl_e2_None.png", "acl-000002.safetensors", "sample"),
        ("acl_e3_None.png", "acl.safetensors", "sample"),
        ("acl_eNone_500.png", None, "sample"),
    ]


def test_a_sample_out_of_the_training_folder_or_without_run_name_is_not_its() -> None:
    elsewhere = _picture("/l/acl/x/sample/a.png", "sample", run_name="acl", epoch=2)
    unnamed = _sample(2, None)

    assert _found(elsewhere, unnamed) == ()


def test_a_generated_image_matches_by_hash_when_both_are_known() -> None:
    same = _made(PictureLora(name="renamed.safetensors", sha256=SHA_A), name="same.png")
    other = _made(PictureLora(name="acl.safetensors", sha256=SHA_B), name="other.png")

    found = _found(same, other, final_sha=SHA_A)

    assert _pairs(found) == [("same.png", "acl.safetensors", "sha256")]
    assert found[0].certain


def test_a_generated_image_matches_by_name_when_a_hash_is_missing() -> None:
    by_name = _made(PictureLora(name="acl-000002.safetensors", sha256=SHA_B), name="n.png")
    no_hash = _made(PictureLora(name="acl.safetensors"), name="h.png")

    found = _found(by_name, no_hash, final_sha=SHA_A)

    assert _pairs(found) == [
        ("n.png", "acl-000002.safetensors", "name"),
        ("h.png", "acl.safetensors", "name"),
    ]
    assert not any(item.certain for item in found)


def test_an_image_with_two_epochs_is_shown_for_both_and_newest_first() -> None:
    both = _made(
        PictureLora(name="acl.safetensors"),
        PictureLora(name="acl-000002.safetensors"),
        mtime_ns=5,
        name="both.png",
    )
    old = _made(PictureLora(name="acl.safetensors"), mtime_ns=1, name="old.png")

    assert _pairs(_found(old, both)) == [
        ("both.png", "acl-000002.safetensors", "name"),
        ("both.png", "acl.safetensors", "name"),
        ("old.png", "acl.safetensors", "name"),
    ]


def test_an_image_of_another_lora_is_not_shown() -> None:
    assert _found(_made(PictureLora(name="ngl.safetensors"))) == ()


def test_names_are_compared_in_the_form_the_pictures_keep_them() -> None:
    index = LibraryIndex(
        files=(facts("/l/a  b/a  b.safetensors", "a  b"),),
        pictures=(
            _picture("/l/a  b/sample/x.png", "sample", run_name="a b", epoch=None),
            _picture("/i/m.png", "generated", loras=(PictureLora(name="a b.safetensors"),)),
        ),
    )

    found = pictures_of_run(index, runs_of(index)[0])

    assert [item.how for item in found] == ["sample", "name"]
