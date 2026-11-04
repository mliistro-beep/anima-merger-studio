"""The help texts of `merge`, `convert`, `remap` and `recipe`: plain words, with the reliability
label of each claim (certo / probabile / da verificare su Anima).

The lists of methods and presets are built from the data tables of the core, so a new method or
preset shows up here with its description and label without a second copy of the text. Only
pure modules are imported: building the help never loads torch.
"""

import textwrap

from anima_merger.cli_merge_usage import preset_ignores_low
from anima_merger.core.methods_registry import METHODS
from anima_merger.core.weights_presets import PRESETS

_WIDTH = 96


def _wrapped(text: str, indent: str) -> str:
    return textwrap.fill(
        " ".join(text.split()), width=_WIDTH, initial_indent=indent, subsequent_indent=indent
    )


def methods_block() -> str:
    """Each method: name, label, the roles of its models, and its description."""
    entries = []
    for info in METHODS.values():
        count = "two or more" if info.variable_count else str(info.min_inputs)
        head = f"  {info.name} [{info.reliability}]  models: {', '.join(info.roles)} ({count})"
        entries.append(f"{head}\n{_wrapped(info.description, '      ')}")
    return "\n".join(entries)


def presets_block() -> str:
    """Each preset: name and the first sentence of its description; a preset whose value is the
    upper bound everywhere says that --low is not used with it."""
    entries = []
    for name, preset in PRESETS.items():
        sentence = preset.description.split(". ")[0].rstrip(".") + "."
        if preset_ignores_low(preset):
            sentence += " It uses only --high (that is its value everywhere); --low is refused."
        entries.append(
            textwrap.fill(
                " ".join(sentence.split()),
                width=_WIDTH,
                initial_indent=f"  {name}: ",
                subsequent_indent="      ",
            )
        )
    return "\n".join(entries)


_OUTPUT_RULES = """\
Output files. The result is never written over an existing file, and your source files are only
read: choose a new name with --out (it must end in .safetensors). While the command works it
writes beside the destination to a file named like NAME.safetensors.<16 hex digits>.partial and
renames it only when everything is written, so a file with the final name is always complete.
Ctrl+C or an error removes the .partial file. A .partial file that stays on disk is a leftover of
a run that was killed (power cut, kill -9): it only takes space, and it is safe to delete when no
other run is writing to that folder.
"""

_MERGE_EXIT_CODES = """\
exit codes:
  0    the merge was written; with --check, no error was found (warnings do not change the code)
  1    an input file, a value or the destination is not valid, or a safety check found an error;
       nothing is written, and a merge that fails midway leaves no output file
  2    wrong command line (for example no weights for a method that needs them, or the wrong
       number of models for the method)
  130  cancelled with Ctrl+C; the unfinished file is removed
  141  the program reading the output (for example 'head') closed it early; the file may
       already be written, so look before running again
"""

_MERGE_TEXT = """\
Merge two or more Anima checkpoints into a new checkpoint file, with a weight for each block of
the transformer if you want. Every tensor is read one at a time, so the memory used is about the
size of one tensor, not of a whole model; the math is done in float32.

Order of the models. The order you give is the order of the roles: A first, then B, then C (or
the others), as the method says. Put the largest model first as A, the one with the most blocks
(Anima 2B has 28, 2.9B has 40, 3.8B has 52): a smaller model first is refused, and the larger
model must be A so that its extra blocks are not lost. A also decides the layout and, by default,
the stored type of the result.

Methods (--method, default weighted_sum). The label in brackets says how far the claim is known:
certo = plain math, probabile = known to work on other models, da verificare su Anima = nobody
has checked it on Anima images.
{methods}

Weights. Give them in exactly one of three ways:
  --weights TEXT      the named form lists only what you want to change, for example
                          --weights "global=0.5, blocks.0-13=0.2, blocks.14-27=0.8"
                      global is the weight of everything, blocks.A-B is a range of blocks (both
                      ends included), blocks.12 is one block (it wins over its range);
                      groups (x_embedder, t_embedder, llm_adapter, final_layer) follow global
                      unless set; components (self_attn, cross_attn, adaln, mlp) multiply the
                      weight of their tensors (block 5 at 0.6 with mlp=0.5 gives 0.3 for the
                      mlp of block 5); the key of one tensor, without the file prefix, sets
                      that tensor alone. Negative numbers are accepted. The plain
                      list is one number per block or group, in the order of the sliders:
                      --weights 0.5,0.5,0.3,... Numbers use a point as the decimal separator
                      (0.5, not 0,5). Before working, the command prints the weights back in the
                      named form: read that line, it catches a misread value.
  --preset NAME       a shape over the position of the blocks; --low and --high set the value at
                      the bottom and the top of the shape (default 0 and 1). The presets only
                      use the position of the block: what each block does on Anima is not
                      verified, so no preset claims a meaning (da verificare su Anima):
{presets}
  --random-seed N     reproducible random weights between --low and --high (default 0 and 1):
                      the same seed, bounds and model layout always give the same weights, and
                      the seed is saved in the recipe. It is an exploration tool, not a recipe
                      for a good model.
For weighted_sum, add_difference and slerp the weights are required, because a silent default
would be a guess. For weighted_sum a weight of 0 gives A unchanged and 1 gives B; for the
automatic methods (cosine, Model Stock) the default is global=1, the full automatic result.

Precision (--precision, default keep). keep: every tensor keeps the type stored in A. fp32, bf16
and fp16 convert the result (fp16 refuses a value it cannot hold, naming the tensor). fp8 (F8_E4M3)
makes the file much smaller but loses detail: measured on a real checkpoint, 10% of the values
became zero and the relative error was 2.7%, and a value above 448 in magnitude is refused. The
effect of fp8 on images is unverified (da verificare su Anima). A few tensors (buffers, the
Semantic Connector) are copied as they are from A and keep their own type: a warning says so.

Prefix (--keep-prefix). The result uses the key prefix net. (the one of the base v1.0 files)
unless you ask to keep the prefix of A (for example model.diffusion_model., the one of the
aesthetic v1.1 files). Both prefixes loaded in the tools that were checked (probabile).

New blocks (--new-blocks). When A has more blocks than another model, the blocks A has and the
other lacks are 'new'. keep_a (default) leaves them as in A (certo: nothing is mixed in);
from_source blends them with the block they were copied from in the other model, which is
unverified on Anima (da verificare su Anima).

Hash (--no-hash). By default the SHA-256 of each source is computed for the recipe, which reads
every source file once more (slow on large files). --no-hash skips it: the recipe then records
no hash, and you can no longer prove later which exact files were used.

Check (--check). Runs all the safety checks and prints what was understood and what was found,
then stops: it creates nothing. --out is still required with --check, so that a destination
that already exists, is not a .safetensors name, is one of the sources, is in a folder that cannot
be written (an early check: the real write has the last word) or has .partial leftovers beside it
is reported too. Exit code 0 if there is no error, 1 otherwise.

Findings. An error stops the command (exit code 1). A warning is printed with its reliability
label and the work goes on: the decision is yours. The result also lists the tensors blended,
copied as they are, and kept from A. The recipe (method, sources with hashes, weights, options,
app version) is saved inside the output file: see it with 'anima-merger recipe FILE'.

Reliability. The mixing is plain math and the output file is checked, but how a merged model
looks in images depends on the models: nobody has measured it for Anima merges, and the
reliability of the method is printed at the end.

{output_rules}"""


def merge_description() -> str:
    return _MERGE_TEXT.format(
        methods=methods_block(), presets=presets_block(), output_rules=_OUTPUT_RULES
    )


MERGE_EXIT_CODES = _MERGE_EXIT_CODES

_CONVERT_TEXT = """\
Change one thing of a model file and write the result as a new file: its precision, the format of
a LoRA, or the key prefix of a checkpoint. Give exactly one of --precision, --format, --prefix.
The tensors are processed one at a time, so memory stays low.

--precision fp32|bf16|fp16|fp8 rewrites every float tensor in that type (a checkpoint or a LoRA).
bf16 and fp16 halve the size of an fp32 file; fp16 refuses a value it cannot hold, naming the
tensor, and bf16 keeps the range but fewer digits (certo). fp8 (F8_E4M3) is only for checkpoints,
never for a LoRA (its values are small: measured on a real LoRA, about 14% of the values became
zero), and on a checkpoint it loses detail too (10% of the values became zero, 2.7% relative
error; a value above 448 in magnitude is refused). The effect of fp8 on images is unverified (da
verificare su Anima). ComfyUI 'fp8 scaled' files are refused. Tensors that are not floats are
copied as they are. A warning tells you how many values became zero.

--format kohya|peft converts a LoRA between the two formats, with the same effect (certo): the
tensors are renamed. kohya to PEFT multiplies the strength (alpha / rank) into the up matrices,
because PEFT files have no alpha, so the numbers inside change a little by rounding in the stored
type. A LoRA with a text encoder part cannot go to PEFT (the part would be lost) and is refused.

--prefix net.|model.diffusion_model. renames the keys of a checkpoint (net. is the prefix of the
base v1.0 files, model.diffusion_model. the one of the aesthetic v1.1 files; both loaded in the
tools that were checked, probabile): only names change, the bytes of every tensor stay the same
(certo). Choosing the prefix the file already has is refused
as nothing to do.

The metadata of the source is kept, except the hashes that stop being true.

{output_rules}"""

_CONVERT_EXIT_CODES = """\
exit codes:
  0    the file was written
  1    the file, a value or the destination is not valid, or the operation is refused (for
       example fp8 for a LoRA); nothing is written
  2    wrong command line (for example two of --precision, --format, --prefix)
  130  cancelled with Ctrl+C; the unfinished file is removed
  141  the program reading the output closed it early; the file may already be written, so
       look before running again
"""


def convert_description() -> str:
    return _CONVERT_TEXT.format(output_rules=_OUTPUT_RULES)


CONVERT_EXIT_CODES = _CONVERT_EXIT_CODES

_REMAP_TEXT = """\
Move a LoRA made for a smaller Anima generation to a larger one (28, 40 or 52 blocks) by renaming
the blocks of its modules, so the LoRA can be used with the larger model. Only names change:
every tensor is copied as it is. The mapping between generations is certo; which generation a
LoRA was really trained for is not always known (see below).

--blocks N is the generation to go to (28, 40 or 52): larger than the source, never smaller.
--source-blocks N is the generation the LoRA was made for, when you know it; it always wins. If
you leave it out, the command uses the remap stamp this app wrote in the file when the LoRA was
remapped before, and else the smallest generation that holds the blocks of the file: that is
only the minimum, a guess (da verificare su Anima), because the file does not say. A LoRA made
for a larger generation that only touches the first blocks looks like a smaller one; if you know
it, give --source-blocks, since with the wrong source the blocks land in the wrong places. The
command prints the source it used and every warning about it. The file written gets a stamp so a
later remap knows where it started.

A checkpoint is not expanded on its own: its new blocks would only be copies of old ones, and a
model with copies is not a real larger model. If you give a checkpoint the command explains this
and exits with 1; merge it with a larger model instead, with the larger one first as model A
(anima-merger merge).

The other metadata (ss_network_*, modelspec.*) is kept as the training tool wrote it and is not
updated. How well a remapped LoRA works on the larger model is to verify on Anima.

{output_rules}"""

_REMAP_EXIT_CODES = """\
exit codes:
  0    the LoRA was written
  1    the file or the destination is not valid, the file is a checkpoint, a LoRA that cannot be
       remapped, the same or a smaller generation was asked; nothing is written
  2    wrong command line (for example no --blocks)
  130  cancelled with Ctrl+C; the unfinished file is removed
  141  the program reading the output closed it early; the file may already be written, so
       look before running again
"""


def remap_description() -> str:
    return _REMAP_TEXT.format(output_rules=_OUTPUT_RULES)


REMAP_EXIT_CODES = _REMAP_EXIT_CODES

RECIPE_DESCRIPTION = """\
Show the recipe stored inside a model made by this app: the method, the sources with their roles
(A, B, C...), file names and SHA-256 (or 'not hashed'), the precision, the key prefix, the way
new blocks were filled, the seed of random weights, the version of the app, and the weights in
the named form you can type back into 'merge --weights'. The method is shown with its
reliability label (certo / probabile / da verificare su Anima).

Only the header of the file is read, so it is instant and uses almost no memory. Nothing is
changed. A recipe says how a file was made, not whether the result is good, and the file names
are those of the sources at that time (no folders are stored).

A file with no recipe (made by another tool, or the recipe was removed) is not an error: a
plain message is printed and the exit code is 0 (the model itself is fine). A damaged recipe or
one written by a newer version of the app is an error: the message says what to do and the exit
code is 1. If the weights cannot be shown in the named form, the raw values are printed.
"""

RECIPE_EXIT_CODES = """\
exit codes:
  0    the recipe was shown, or the file has none
  1    the file cannot be read, or its recipe is damaged or from a newer app
  2    wrong command line
  141  the program reading the output closed it early
"""
