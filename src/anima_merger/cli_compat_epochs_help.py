"""The help section of `compat --epochs`: plain words with the reliability label of each claim
(certo / probabile / da verificare su Anima). Only strings, the limits of the command line and the
thresholds of the epoch comparison (a module without torch); building the help never loads torch.
The thresholds are read from `core.compat_epochs_thresholds` when the text is built, never typed.
"""

from anima_merger.cli_compat_epochs_args import EPOCH_FOLDER_LIMIT, EPOCHS_MAX, EPOCHS_MIN
from anima_merger.core.compat_epochs_thresholds import (
    CONCENTRATION_FACTOR,
    FINAL_STRENGTH_BELOW,
    GROWTH_LIMIT,
    MAX_CANDIDATES,
    SAME_DIRECTION_COSINE,
    SMALL_MOVEMENT,
    STABLE_DIRECTION_COSINE,
)

TITLE = "Epochs of one LoRA (--epochs)"

_TEXT = """\
{title}
  anima-merger compat --epochs FOLDER
  anima-merger compat --epochs FILE FILE [FILE ...] [--strength S] [--weights TEXT] [--base CKPT]

What it answers. How does the LoRA change from epoch to epoch, which epochs are worth a preview
and is there a sign that the last ones are overcooked? It is answered from the weights alone,
without generating an image. The files (and the base checkpoint) are only read, and nothing is
written unless you ask for a file with --json or --csv. A sign or a candidate is a result: the
command exits with 0.

What to give. One FOLDER: the .safetensors files of the folder itself are the epochs of one
training (up to {folder_limit} files; sub-folders are not entered). Or {minimum} to {maximum} epoch
files. A folder together with files, two folders, a single file or more than {maximum} files are
refused with exit code 2 and the message says what to give instead. A path that does not
exist is refused with exit code 2 too, and named. Not together with --lora or
--all-pairs (exit code 2). --strength, --weights and --source-blocks, given once, apply to every
epoch (default strength 1, no weights): every epoch must be measured the same way, otherwise a
different strength would look like growth. --base CKPT adds how much each epoch changes the
weights it touches (a plain number with no light).

Order. The order is decided from the files, with the first of these that every file has: the
epoch number (ss_epoch; with the step count ss_steps as well when every file has it, so files
saved every N steps are accepted); the step count (ss_steps); the number at the end of the file
name (-000003; the file without a number is the final one); else the order you gave, with a
warning. Two files with the same epoch or step count are refused (one may be a copy). The order
you give the files does not matter when the files say it themselves; the header of the report
says which criterion was used.

The table (the numbers are certo: they are measured on the weights). One row per epoch; the
legend above it says which file each label is. A '-' is a number that is not defined (nothing
comes before the first epoch, or the update has size 0).
  epoch      the epoch number of the file, or #N (the position in the order used) when the files
             have no usable epoch numbers
  steps      the training steps the file records, or - when it records none
  norm       the size of the update of the LoRA over the whole transformer (the DiT)
  growth     the change of the norm since the previous epoch: per 1000 steps when every epoch
             records its steps and they rise, else per epoch, counting an epoch as about 1000
             steps; the header of the report says which one is used, for all the rows
  movement   how much the update changed since the previous epoch, as a share of its size: 0% is
             the same update, 100% is a change as large as the update itself
  cos prev   the cosine of the update with the previous epoch: 1.0000 is the same direction (the
             LoRA only got bigger), lower values mean it turned;
             a value just below 1 that would print as 1.0000 is shown as >0.9999 (<-0.9999 for the
             opposite)
  cos final  the cosine of the update with the final epoch: when it is high the LoRA already
             points where it ends
  strength   the strength at which the final epoch would have the size of this epoch, shown only
             when this epoch points like the final one (cos final of at least
             {stable:g}); probabile
  vs base    only with --base: the norm of the update over the norm of the base weights it
             changes; a plain number, with no light

Blocks and components. One line per block, always all of them: a bar of the norm of the block in
the last epoch, its share of the energy in the first and in the last epoch, the ratio of its norm
between the last and the first epoch ('-' when the first is zero), and a * on the blocks a signal
names. Components (self_attn, cross_attn, mlp, adaln) show the norm first and last.

Signals (the numbers are certo; that they mean overcooking is da verificare su Anima, and the
limits are a first calibration to be tuned with generated images).
  growth without a new direction   the norm grows by more than {growth_limit:.0%} between two epochs
             (per 1000 steps, or per epoch as above) while the cosine with the previous epoch is
             at least {same_direction:g}, counting only from the first epoch whose cosine with the
             final one is at least {stable:g} (the first epochs of a LoRA grow fast in one
             direction, which is not overcooking). Lower the strength or use an earlier epoch.
  concentrated growth   the share of a block in the energy of the update rises by
             {concentration:g} times or more from the first to the last epoch (a block that
             starts from almost nothing is counted from the smallest significant share). Lower
             the weight of those blocks; no ready --weights is given.

Candidates (da verificare su Anima), at most {max_candidates}: epochs worth a preview.
  1. the first epoch whose direction is already the final one (cosine of at least {stable:g})
     and after which the LoRA moves less than {small_movement:.0%};
  2. the last epoch before the first sign of overcooking, when its direction is already the
     final one;
  3. the final epoch at a lower strength, when the final epoch only got stronger (cosine with
     the previous epoch of at least {same_direction:g}) and the strength is below
     {final_below:g}. It comes with a ready option, numbers only: '--strength 0.53', to put
     after the --lora of that file in 'lora-merge' or 'bake', or to use as the strength of the
     LoRA in Krita or ComfyUI.
The weights do not tell the quality of the images: generate previews of the candidates (and of
the final epoch) before choosing.

Reliability. Measures (table, blocks, components, vs base): certo. The strength column:
probabile. Signals, candidates and the thresholds: da verificare su Anima.

Epochs: files (--json, --csv). --json FILE writes the whole report ("compat_epochs",
schema_version 1; no date and no folder name, only file names, so it can be shared; numbers that
are not defined are null; the thresholds the report was judged with are in it, by name, and
the two counts that cut the lists under limits). --csv FILE writes one row per epoch and
scope (total, block, component) with the numbers that scope has; position is the position of
the epoch in the order used, from 1. Both are new files: a name that already exists, or one
that does not end in .json or .csv, is refused before any work is done
(exit code 1): a file is never overwritten.

Errors and warnings of --epochs, and what to do. The same file given twice, or two files with the
same epoch or step count: remove the copy and give each epoch once. Files that are not epochs of
one training (another model size, other trained modules): give only the files of one training. A
folder with no .safetensors file, or with files of several trainings: give the folder of one
training, or the epoch files themselves. More than {maximum} epochs: use every second or third one.
A warning that the order you gave is used: the files have no epoch number, step count or
numbered name that all share, so put the files first to last. A warning that the step counts do
not increase: a resumed training or files of different trainings, so the growth is given per
epoch. Modules that could not be measured (NaN or numbers too large) are listed and left out of
every epoch; if most modules of one file are left out the training probably diverged there: run
the comparison again without that file. If no module of the DiT can be measured the command
stops (exit code 1). If --strength 0, or --weights that set every module to zero, leave
nothing to compare, the command says that the options set every module to zero (exit code 1):
give a strength other than 0, or weights that leave some block. A --base of another generation:
use the checkpoint the LoRA was trained on, or leave --base out.

Examples.
  The epochs of a training, all in one folder:
    anima-merger compat --epochs ~/training/my_lora
  Some of the files, with the base and a report to keep:
    anima-merger compat --epochs a-000010.safetensors a-000020.safetensors a.safetensors \\
        --base anima.safetensors --json epochs.json

Cancelling with Ctrl+C is safe: no file is written.
"""


def epochs_help_section() -> str:
    """The section of the help of `compat` about `--epochs`, with the limits and the thresholds
    filled in."""
    return _TEXT.format(
        title=TITLE,
        folder_limit=EPOCH_FOLDER_LIMIT,
        minimum=EPOCHS_MIN,
        maximum=EPOCHS_MAX,
        growth_limit=GROWTH_LIMIT,
        same_direction=SAME_DIRECTION_COSINE,
        stable=STABLE_DIRECTION_COSINE,
        concentration=CONCENTRATION_FACTOR,
        small_movement=SMALL_MOVEMENT,
        final_below=FINAL_STRENGTH_BELOW,
        max_candidates=MAX_CANDIDATES,
    )
