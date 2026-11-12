"""The help of `lora-merge`: plain words, with the reliability label of each claim (certo /
probabile / da verificare su Anima). Only strings; building the help never loads torch."""

from anima_merger.cli_help import OUTPUT_RULES
from anima_merger.core.lora_format import MAX_LORA_RANK
from anima_merger.core.source_limits import MAX_MERGE_LORAS

_TEXT = """\
Merge several LoRAs into one new LoRA. Each LoRA has its own strength (also negative, which
subtracts it) and its own weights per block of the transformer, and the result holds the sum of
their updates. With one single LoRA the command changes its strength, inverts it or zeroes some
blocks. The math is done in float32 and the tensors are processed one at a time, so memory stays
low. Up to {max_loras} LoRAs can be merged in one run; the same file may be given twice (a warning
reminds you that the changes add up).

Options of one LoRA. Every --lora FILE opens a group, and --strength, --weights and
--source-blocks apply to the most recent --lora, until the next one. An option before the first
--lora, or given twice for the same LoRA, is refused with exit code 2.
  --strength S        how strongly the LoRA is used (default 1). 0 gives nothing of it, 0.5 is
                      half, more than 1 exaggerates it and a negative number subtracts it.
  --weights TEXT      how strongly each block takes the LoRA, as text (global=0.5,
                      blocks.0-13=0.2) or as a plain list, like 'merge --weights'. Default
                      global=1. They are written for the generation the MERGE ends in (see
                      'Different generations'), not for the generation of that LoRA. What each
                      block does on Anima is not verified (da verificare su Anima).
  --source-blocks N   the generation the LoRA was made for (28, 40 or 52 blocks), if you know it.
                      Otherwise the stamp left by 'remap' is used, else the smallest generation
                      that holds the blocks of the file, which is a guess and is said so in the
                      summary (probabile).

Strengths. 1 + 1 is like loading both LoRAs at full strength (certo, on the weights). 0.5 + 0.5
is not 'the average' you may expect: it halves most of what each LoRA has of its own, because two
LoRAs, even of the same subject, change the model in almost unrelated (nearly orthogonal)
directions (a study of two LoRAs of the same subject: cosine 0.08 against 0.02 for different
subjects; probabile). In a first test, 0.4 + 0.4 gave good results (probabile; a single test, try
your own LoRAs).

Mode (--mode, default concat).
  concat   puts the ranks of the LoRAs side by side. Nothing is lost: the file is about as large
           as the sum of the LoRAs, and it behaves like loading them together with the same
           strengths (certo on the weights; how it looks in Krita is da verificare su Anima). The
           rank of a module is the sum of the ranks, at most {max_rank}: above that use svd or
           merge fewer LoRAs.
  svd      reduces the sum to the rank you give with --rank N (required, 1 to {max_rank}) and
           loses the smaller parts. The energy kept is the share of the squared size of the
           update that the rank holds, said per module and in total, and the 5 modules that keep
           least are listed. Under 90% in a module a warning is given. The measure is certo; what
           the loss does to the images is da verificare su Anima. It is measured on the float32
           factors; rounding to bf16 or fp16 adds its own loss on top.
--rank without --mode svd is refused (exit code 2), as is --mode svd without --rank: concat has
no rank to choose, and a rank is never guessed.

Rank rules (--rank-method, --rank-param). Only with --mode svd. By default (fixed) every module
gets --rank. With --rank-method sv_ratio, sv_cumulative, sv_fro or sv_knee and --rank-param X each
module gets the rank its own singular values call for, and --rank becomes the maximum a module may
get (it stays required). The ranks are told as minimum, median and maximum. The rules, the meaning
of X and their labels are in 'anima-merger lora-resize --help'; they work the same here, on the
sum of the updates. --check does not read the factors, so with a rule the ranks and the size shown
are the largest possible; the real run is smaller. The options without --mode svd are refused
(exit code 2).

Different generations. The merge ends in the largest generation among the LoRAs (28, 40 or 52
blocks). A LoRA made for a smaller one is moved in memory with the mapping of 'remap', and a
warning says so: the mapping is certo, how well such a LoRA works on the larger model is da
verificare su Anima. Block weights must be written for that generation. If they do not fit, the
error names the LoRA and says which LoRA decided the generation.

Text encoder (--no-te). The text encoder part of the LoRAs (modules lora_te_*) is merged like
the rest, with the strength of each LoRA only: block weights belong to the transformer. Whether
Krita or another program applies a text encoder part for Anima is da verificare su Anima, and a
warning says so. --no-te leaves it out. The PEFT format cannot hold it: PEFT with a text encoder
part and no --no-te is refused (exit code 1); add --no-te or choose kohya.

Metadata (--metadata, default merged). The recipe is always saved: see it with 'anima-merger
recipe FILE'. Besides it:
  merged   the training keys that all the LoRAs agree on, the tags added up (a warning names the
           keys left out because they differ)
  minimal  as merged, without the tags
  first    the metadata of the first LoRA, without hash, rank, alpha and network arguments, which
           would no longer be true
  all      the metadata of every LoRA, under lora1., lora2., ...
first and all copy the texts as they are and do not check what they say; entries with control
characters or too long are skipped, with a warning.

Format (--format, default kohya): kohya (the usual format of trainers, with the alpha) or peft.
Both carry the same update (certo). Precision (--precision, default keep): keep stores the result
in the type of the factors of the first LoRA; fp32, bf16 or fp16 convert it. There is no fp8: the
values of a LoRA are too small for it (certo, measured on a real LoRA: about 14% of the values
became zero).

Hash (--no-hash). By default the SHA-256 of every LoRA is computed for the recipe, which reads
every file once more. --no-hash skips it: the recipe then records no hash.

Check (--check). Runs all the checks, prints what was understood, what was found and the disk
space needed against the free one, then stops: it creates nothing. --out is still required, so a
destination problem is reported too. Exit code 0 if there is no error, 1 otherwise.

Disk space. Before any writing the command compares the size of the result with the free space of
the folder of --out and stops with exit code 1 if it does not fit (the estimate does not count
the header or the overhead of the file system: leave some margin).

Errors you may meet, and what to do. Rank above {max_rank} in concat: use --mode svd with a rank,
or merge fewer LoRAs. A module with other sizes in two LoRAs: they were made for different
models, merge only LoRAs of the same Anima model. Nothing to merge: every strength or block
weight is 0, give at least one LoRA a strength and weights above 0. PEFT with a text encoder
part: --no-te or kohya. Metadata too large: use --metadata merged or minimal. An error stops the
command before anything is created; a warning is printed with its reliability label and the work
goes on: the decision is yours.

Examples.
  Two LoRAs at 0.4 each:
    anima-merger lora-merge --out mix.safetensors \\
        --lora style.safetensors --strength 0.4 --lora character.safetensors --strength 0.4
  The same, reduced to rank 32, without the text encoder part:
    anima-merger lora-merge --out mix32.safetensors --mode svd --rank 32 --no-te \\
        --lora style.safetensors --strength 0.4 --lora character.safetensors --strength 0.4

{output_rules}"""

LORA_MERGE_EXIT_CODES = """\
exit codes:
  0    the LoRA was written; with --check, no error was found (warnings do not change the code)
  1    an input file, a value or the destination is not valid, or a check found an error; nothing
       is written, and a merge that fails midway leaves no output file
  2    wrong command line (for example --strength before the first --lora, an option given twice
       for the same LoRA, no LoRA, too many LoRAs, --rank without --mode svd)
  130  cancelled with Ctrl+C; the unfinished file is removed
  141  the program reading the output (for example 'head') closed it early; the file may
       already be written, so look before running again
"""


def lora_merge_description() -> str:
    """The long help of `lora-merge`, with the limits and the output rules filled in."""
    return _TEXT.format(
        max_loras=MAX_MERGE_LORAS, max_rank=MAX_LORA_RANK, output_rules=OUTPUT_RULES
    )
