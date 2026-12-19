"""The data of the LoRA Library, as kept in `library.json` and validated when read back.

Two kinds of data, never mixed:
- `FileFacts`: what the header of one file says, read again whenever the file changes (size,
  modification time) or the reader of this app does (`READER_VERSION`). Texts that come from the
  file are already escaped and shortened by the core;
- the user's own data (`UserData`): the type, the trigger words, the tags and a note, kept on a
  training (`RunRecord`, shared by its epochs) or on one file (`FileRecord`, an exception for one
  epoch). A scan never changes them. Each record keeps the SHA-256 of one file, so that the data
  follow the file when it moves (`library.moves`).

Every value read back from the file is untrusted: lengths, counts and characters are bounded.
"""

import re
import unicodedata
from typing import Annotated, Final, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, field_validator

from anima_merger.core.blockmap.labels import LABEL_TYPES, LabelType
from anima_merger.core.escape import FORBIDDEN_CATEGORIES
from anima_merger.i18n import t
from anima_merger.runtime.settings import AbsolutePath

# 2: last complete scan; 3: pictures; 4: Civitai; 5: cover of a training; 6: Civitai answers read
# from a .civitai.info file; 7: the images of a Civitai answer (older ones are read)
INDEX_VERSION: Final = 7
# Raised whenever what is read from a header changes: every file is then read again.
READER_VERSION: Final = 2

LoraType = LabelType
LORA_TYPES: Final = LABEL_TYPES

MAX_FILES: Final = 50_000
MAX_RECORDS: Final = 50_000
MAX_TEXT_CHARS: Final = 600
MAX_NOTE_CHARS: Final = 4000
MAX_WORDS: Final = 64
MAX_WORD_CHARS: Final = 200
MAX_TOP_TAGS: Final = 40
MAX_SETTINGS: Final = 200
MAX_VARIANTS: Final = 16
MAX_PICTURES: Final = 50_000
MAX_PICTURE_LORAS: Final = 32
MAX_CIVITAI: Final = 50_000
MAX_CIVITAI_IMAGES: Final = 20  # kept per answer; at most 4 are downloaded (library.civitai_images)
MAX_URL_CHARS: Final = 2048
# The levels Civitai gives an image (nsfwLevel): 1 PG, 2 PG-13, 4 R, 8 X, 16 XXX
CIVITAI_LEVELS: Final = frozenset({1, 2, 4, 8, 16})

_SHA256 = re.compile(r"[0-9a-f]{64}")
_STRICT = ConfigDict(frozen=True, extra="forbid", strict=True)


def _plain_line(value: str) -> str:
    if any(unicodedata.category(char) in FORBIDDEN_CATEGORIES for char in value):
        raise ValueError(t("it has control or invisible characters"))
    return value


def _plain_note(value: str) -> str:
    """A note may have line breaks and tabs, nothing else that is invisible."""
    _plain_line(value.replace("\n", " ").replace("\t", " "))
    return value


def _hex_digest(value: str) -> str:
    if _SHA256.fullmatch(value) is None:
        raise ValueError(t("it must be 64 lowercase hexadecimal digits"))
    return value


Line = Annotated[str, Field(max_length=MAX_TEXT_CHARS), AfterValidator(_plain_line)]
Word = Annotated[str, Field(min_length=1, max_length=MAX_WORD_CHARS), AfterValidator(_plain_line)]
Note = Annotated[str, Field(max_length=MAX_NOTE_CHARS), AfterValidator(_plain_note)]
Sha256 = Annotated[str, AfterValidator(_hex_digest)]
FileName = Annotated[
    str, Field(min_length=1, max_length=MAX_TEXT_CHARS), AfterValidator(_plain_line)
]
Count = Annotated[int, Field(ge=0)]


def _https_line(value: str) -> str:
    """An https address without spaces; the download checks again that it is on Civitai."""
    if not value.startswith("https://") or any(char.isspace() for char in value):
        raise ValueError(t("it is not an https address"))
    return _plain_line(value)


def _level(value: int | None) -> int | None:
    if value is not None and value not in CIVITAI_LEVELS:
        raise ValueError(t("it is not a level of Civitai"))
    return value


HttpsUrl = Annotated[str, Field(max_length=MAX_URL_CHARS), AfterValidator(_https_line)]

SettingGroup = Literal["training", "dataset", "noise", "base_model", "times", "tool"]
BlocksHow = Literal["given", "stamp", "guess"]
FileFormat = Literal["kohya", "peft"]


class DeclaredSetting(BaseModel):
    """One setting the training tool declared (probable); `value` None: not readable."""

    model_config = _STRICT

    group: SettingGroup
    key: Line
    value: Line | None
    shortened: bool = False


class TagEntry(BaseModel):
    """A tag of the captions and how many images had it (summed over the dataset folders)."""

    model_config = _STRICT

    tag: Line
    count: Count


class FileFacts(BaseModel):
    """What the header of one LoRA file says (see the module text).

    `path` is the path the file was found under (a link to a folder is followed, and the same
    real file is kept once, under its path outside links when there is one). `problem` is set
    when the file could not be read as a LoRA: the other facts are then mostly empty.
    """

    model_config = _STRICT

    path: AbsolutePath
    size: Count
    mtime_ns: Count
    reader: int = READER_VERSION
    run_name: Line  # ss_output_name, else the file name without the epoch suffix
    made_by_app: bool = False  # it carries a recipe or a stamp of this app: its own entry
    epoch: Count | None = None  # ss_epoch
    suffix: Count | None = None  # the -0000NN of the file name
    steps: Count | None = None
    title: Line | None = None  # modelspec.title
    blocks: Count | None = None
    blocks_how: BlocksHow | None = None
    file_format: FileFormat | None = None
    variants: tuple[Line, ...] = Field(default=(), max_length=MAX_VARIANTS)
    modules: Count = 0
    rank_min: Count | None = None
    rank_max: Count | None = None
    alpha_min: float | None = None
    alpha_max: float | None = None
    text_encoder: bool = False
    triggers: tuple[Word, ...] = Field(default=(), max_length=MAX_WORDS)
    tags: tuple[TagEntry, ...] = Field(default=(), max_length=MAX_TOP_TAGS)
    images: Count | None = None
    settings: tuple[DeclaredSetting, ...] = Field(default=(), max_length=MAX_SETTINGS)
    sha256: Sha256 | None = None  # known once some step hashed this very file
    problem: Line | None = None

    @property
    def name(self) -> str:
        return self.path.name


# civitai: an image of Civitai saved by the app (M5r6), never kept in the index, made when shown
PictureKind = Literal["beside", "sample", "generated", "civitai"]


class PictureLora(BaseModel):
    """A LoRA a generated picture was made with: its file name, and its SHA-256 when saved."""

    model_config = _STRICT

    name: FileName
    sha256: Sha256 | None = None


class PictureFacts(BaseModel):
    """A picture found for the Library (`library.pictures`), read again when it changes.

    `beside`: next to a LoRA file with its name. `sample`: made by the training tool in the
    `sample` folder, its run and epoch (or step) from its name. `generated`: made by this app or
    by Anima LoRA Studio, with the LoRAs in its own metadata. Texts are escaped and shortened.
    """

    model_config = _STRICT

    path: AbsolutePath
    size: Count
    mtime_ns: Count
    kind: PictureKind
    run_name: Line | None = None
    epoch: Count | None = None
    steps: Count | None = None
    seed: Count | None = None
    prompt: Line | None = None
    generator: Line | None = None
    loras: tuple[PictureLora, ...] = Field(default=(), max_length=MAX_PICTURE_LORAS)


class CivitaiImage(BaseModel):
    """An image of a Civitai answer: its address, its level (None: not given, never
    downloaded) and its size when the answer said it."""

    model_config = _STRICT

    url: HttpsUrl
    level: Annotated[int | None, AfterValidator(_level)] = None
    width: int | None = Field(default=None, gt=0)
    height: int | None = Field(default=None, gt=0)


CivitaiSite = Literal["com", "red"]
# network: a search of this app; file: a .civitai.info file left beside the LoRA by another program
CivitaiSource = Literal["network", "file"]
CIVITAI_SITES: Final[tuple[CivitaiSite, ...]] = ("com", "red")


class CivitaiFacts(BaseModel):
    """What one Civitai site said about the file with this SHA-256 (`library.civitai_parse`).

    `found` False keeps the "not found" of that site, so that it is not asked again until the
    user does. `source` says where the answer was read: a search of this app, or the
    `.civitai.info` file beside the LoRA (`library.civitai_info`; `checked_at_ns` is then the time
    of that file). The texts come from the site: escaped and shortened. The link is built from the
    ids, never taken from the answer.
    """

    model_config = _STRICT

    sha256: Sha256
    site: CivitaiSite
    checked_at_ns: Count
    found: bool
    model_id: Count | None = None
    version_id: Count | None = None
    model_name: Line | None = None
    version_name: Line | None = None
    model_type: Line | None = None
    base_model: Line | None = None
    creator: Line | None = None
    nsfw: bool | None = None
    # False: the answer gave no SHA-256 to compare (probable instead of certain)
    verified: bool = True
    # False: the model (creator, tags) could not be asked; the next search asks it again
    model_checked: bool = True
    trained_words: tuple[Word, ...] = Field(default=(), max_length=MAX_WORDS)
    tags: tuple[Word, ...] = Field(default=(), max_length=MAX_WORDS)
    source: CivitaiSource = "network"
    images: tuple[CivitaiImage, ...] = Field(default=(), max_length=MAX_CIVITAI_IMAGES)

    @property
    def url(self) -> str | None:
        if self.model_id is None:
            return None
        version = "" if self.version_id is None else f"?modelVersionId={self.version_id}"
        return f"https://civitai.{self.site}/models/{self.model_id}{version}"


class UserData(BaseModel):
    """What the user wrote; `triggers` None means "use the words proposed from the file"."""

    model_config = _STRICT

    type: LoraType | None = None
    triggers: tuple[Word, ...] | None = Field(default=None, max_length=MAX_WORDS)
    tags: tuple[Word, ...] = Field(default=(), max_length=MAX_WORDS)
    note: Note = ""

    @property
    def is_empty(self) -> bool:
        return self.type is None and self.triggers is None and not self.tags and not self.note


class Anchor(BaseModel):
    """The file a record was last seen with: its name, size, SHA-256 and modification time.

    The time tells a file rewritten with the same size (a training run again): LoRAs of one
    rank all have the same size. It is None in an index written before it was kept.
    """

    model_config = _STRICT

    name: FileName
    size: Count
    sha256: Sha256
    mtime_ns: int | None = Field(default=None, ge=0)


class RunRecord(BaseModel):
    """The user's data on one training: the folder of its files and its name (`run_name`)."""

    model_config = _STRICT

    folder: AbsolutePath
    name: Line
    data: UserData = UserData()
    chosen: FileName | None = None  # the file name of the epoch the user chose
    cover: AbsolutePath | None = None  # the picture the user chose to show the training
    anchor: Anchor


class FileRecord(BaseModel):
    """The user's data on one file only (an exception to the data of its training)."""

    model_config = _STRICT

    path: AbsolutePath
    data: UserData
    anchor: Anchor


class LibraryIndex(BaseModel):
    """The whole `library.json`."""

    model_config = _STRICT

    version: int = INDEX_VERSION
    files: tuple[FileFacts, ...] = Field(default=(), max_length=MAX_FILES)
    runs: tuple[RunRecord, ...] = Field(default=(), max_length=MAX_RECORDS)
    file_data: tuple[FileRecord, ...] = Field(default=(), max_length=MAX_RECORDS)
    # the folders and the time (ns since the epoch) of the last scan that was not cancelled
    scanned_folders: tuple[AbsolutePath, ...] = Field(default=(), max_length=MAX_FILES)
    scanned_at_ns: int | None = Field(default=None, ge=0)
    pictures: tuple[PictureFacts, ...] = Field(default=(), max_length=MAX_PICTURES)
    civitai: tuple[CivitaiFacts, ...] = Field(default=(), max_length=MAX_CIVITAI)

    @field_validator("version")
    @classmethod
    def _known_version(cls, value: int) -> int:
        """An older index is read as it is (its new fields take their defaults) and is
        written back with the current version."""
        if not 1 <= value <= INDEX_VERSION:
            raise ValueError(t("it must be 1 to {version}", version=INDEX_VERSION))
        return INDEX_VERSION

    @field_validator("files")
    @classmethod
    def _one_entry_per_path(cls, value: tuple[FileFacts, ...]) -> tuple[FileFacts, ...]:
        if len({item.path for item in value}) != len(value):
            raise ValueError(t("a file is listed more than once"))
        return value

    @field_validator("pictures")
    @classmethod
    def _no_civitai_pictures(cls, value: tuple[PictureFacts, ...]) -> tuple[PictureFacts, ...]:
        """The images of Civitai are made when shown (`library.civitai_pictures`), never kept."""
        if any(item.kind == "civitai" for item in value):
            raise ValueError(t("a picture of Civitai cannot be kept in the index"))
        return value

    @field_validator("civitai")
    @classmethod
    def _one_answer_per_site(cls, value: tuple[CivitaiFacts, ...]) -> tuple[CivitaiFacts, ...]:
        if len({(item.sha256, item.site) for item in value}) != len(value):
            raise ValueError(t("a Civitai answer is listed more than once"))
        return value
