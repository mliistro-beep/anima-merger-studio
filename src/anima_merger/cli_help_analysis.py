"""The help of `analyze` and `compare`: what each number means, in plain words, with its label
of reliability (certo / probabile / da verificare su Anima).

Pure text, nothing imported: building the help never loads torch.
"""

_EXPORT_RULES = """\
Files. --json and --csv write a new file each, with the name you give (it must end in .json or
.csv, the folder must exist). Nothing is ever overwritten: if the file exists, the command stops
before reading anything, and your model files are only read. The JSON has a "schema_version"
(now 1), no date and no folder names, so the same files always give the same JSON. The CSV is a
long table, one row per thing measured; a text cell that starts with = + - @ gets a leading '
so a spreadsheet does not read it as a formula. A number that cannot be defined (a cosine when
one side is all zeros) is null in the JSON and an empty cell in the CSV.
"""

ANALYZE_TEXT = """\
Look inside one Anima checkpoint or LoRA and report what it is and whether it looks healthy. The
file is looked at as what it is, from its header: a checkpoint gets the report below, a LoRA gets
the LoRA report described further down, and anything else is refused with what it is.

For a checkpoint: size, number of parameters, the generation found from the keys (28, 40 or 52
blocks), the key prefix, the storage types, the tensors by group, the metadata, and, unless you
ask for the header only, an integrity check and the norm of the weights of each block.

What each part means.
  Structure (certo): read from the header only. The keys and shapes are checked against the
  layout of the generation. A file that has the Anima marker but fails the check is not analysed
  further: the command prints what it knows (size, types, metadata), the reason, and which
  keys are missing or extra compared with the layout (when its block count is a known
  generation), and exits with 1.
  Metadata (certo that the file says it; not verified): the recipe this app wrote, if any, is
  read and checked. Keys that start with ss_ are what training tools wrote. All other keys, for
  example the merge_type, merge_method, block_weights or base_alpha that other merge programs
  write, are shown as the file states them: this app does not interpret them and cannot know
  that they are true. Text is escaped and shortened, long lists are cut with the exact total.
  Integrity (certo, read from the values): tensors with NaN or infinite values (the file is
  damaged or the merge that made it went wrong), and tensors that are all zeros. All-zero tensors
  can be normal: the blocks added when Anima grew to 40 and 52 blocks were made with some
  projections set to zero (probable). Mixed storage types (for example some tensors in float32
  and the rest in bf16) are information, not an error: real files may do that.
  Norm per block (certo as a number): the length of all the weights of the block taken as one
  vector (L2 norm, summed in float64; NaN and infinite values are left out). It tells how big the
  weights are, not what they do; compare blocks of the same file, or the same block of related
  files. A small or a large norm alone is not good or bad (da verificare su Anima).

--header-only reads no weights: it is instant and never loads torch, and it skips the integrity
check and the norms. Without it every tensor is read once, one at a time, so memory stays near
the size of one tensor, but a 4 GB file takes a while; progress is shown on a terminal.

Other files. A file that is neither an Anima checkpoint nor a LoRA (a text encoder, a VAE, a
model of another family) is not analysed: the command says what the file is, points to
'anima-merger inspect FILE', and exits with 1. A ComfyUI "fp8 scaled" file is refused, as
everywhere in this app, because its weights are wrong unless the stored scales are applied.

A LoRA. For a LoRA the command reports, in this order: the file (name, size, format, the
generation it is read for and how that was decided, the storage types); the modules (how many
per group, the rank with its minimum, median and maximum and the counts, alpha and scale, and
what the metadata declares against the real values); findings (warnings about the file, printed
as 'warning: ...', they are not errors of the command); the weights (the norm of the update of
the transformer and of the text encoder, the share of each component, one line per block with its
share and a bar of # scaled to the strongest block, and the parts outside the main blocks on one
line); the effective rank; the zero and negligible modules; the training settings, the tags and
the trigger candidates the file declares; and the recipe of this app, if the file has one.

What each LoRA part means.
  Modules and weights (certo): the rank, alpha and scale are read from the shapes and the alpha
  numbers, never from the metadata; the norms, the shares and the effective rank are measured on
  the tensors. The norm of a module is the length of its update (scale x up x down); its share is
  its part of the energy (the norm squared) of the whole transformer; the effective rank is the
  smallest rank that holds 90% or 95% of the energy of the module, so a rank-32 LoRA with an
  effective rank of 16 uses about half of its rank. On a real rank-32 character LoRA the
  effective rank at 90% had a median of 16.
  What each block does on Anima (da verificare su Anima): the heatmap says where the update is,
  not what it changes. A big share in a block is neither good nor bad by itself; compare LoRAs
  and test with images.
  Declared by the training tool (probabile): the training settings, the declared dim and alpha,
  the tags and the trigger candidates are what the tool wrote in the metadata, not measured on
  the weights, and a tool can write anything (the output name has been seen to be wrong). A value
  that cannot be read is shown as not readable, a text that was cut is marked shortened, and the
  other keys are only counted.
  Trigger candidates (probabile): a tag that is in nearly every image of a folder is a likely
  trigger when it also appears in the output name, the file name or the folder name (the report
  says where); on that rank-32 example its trigger came from the output name (probabile). A tag
  that is in every image can be just a common description like 'photo' or '1girl': 'always in the
  captions' is not a trigger by itself, and a LoRA trained without a trigger word has none.

--source-blocks N (LoRAs only) is the generation the LoRA was made for: 28, 40 or 52 blocks. The
report says how the generation was decided: given by you, taken from the stamp of an earlier
remap (a file can carry a wrong stamp), or a guess, the smallest generation that holds the blocks
of the file. A guess is only a lower bound: a LoRA made for a larger model that touches only low
blocks looks the same, so it is da verificare su Anima; give --source-blocks N when you know it.
A wrong or too small generation stops the command with exit code 1 and an explanation. For a
checkpoint the option is refused with exit code 1, because a checkpoint has no source generation
to choose.

Variants. A LoRA of another type (LoHa, LoKr, DoRA, OFT, LoCon, a full difference) is not a plain
pair of low-rank matrices, so the norms, shares and effective rank do not apply to it: the report
shows what the header and the metadata say, and why the weights are not measured.

With a LoRA, --header-only is instant and never loads torch: no norms, no shares, no effective
rank and no zero or negligible modules, one line says that the weights were not read. Without
it every module is read once; a very high rank takes seconds, and Ctrl+C is checked between
modules.

LoRA files. For a LoRA, --json writes a document with "kind": "lora" and its own
schema_version (now 1): the file, the generation, the network, the Turbo sign, every module, the
cells of the heatmap, the findings with their code, severity and reliability, every setting with
its state (ok, shortened or not readable), the tags (20 tags per folder) and the trigger
candidates. --csv writes one row per module (module, group, block, component, rank, alpha,
scale, norm, energy, effective_rank_90, effective_rank_95) with 6 significant digits; a number
that is not known (weights not read) is an empty cell in the CSV and null in the JSON.

{export_rules}"""

ANALYZE_EXIT_CODES = """\
exit codes:
  0    the analysis was done. Problems found in the weights (NaN, infinite values, zero tensors)
       are results, not errors: read the Integrity lines
  1    the file cannot be read, is not an Anima checkpoint or LoRA, is a LoRA that cannot be
       analysed (another model, too new, damaged) or a wrong --source-blocks, is a checkpoint
       given --source-blocks, was rejected by the structure check (it is explained), or a
       --json/--csv destination is not valid
  2    wrong command line
  130  cancelled with Ctrl+C; nothing was written
  141  the program reading the output (for example 'head') closed it early
"""

COMPARE_TEXT = """\
Compare two Anima checkpoints: how far apart their weights are, block by block, so you can see
where two models differ and choose block weights for a merge. Both files are only read, one pair
of tensors at a time.

What each number means (all are certo as numbers for these two files).
  delta norm: the length of the difference A - B over the tensors compared, as one vector (L2).
  relative distance: delta norm divided by the norm of A, in percent. 0% is the same weights;
  1% is a difference one hundredth of the size of the weights of A.
  cosine: how much A and B point the same way, from 1 (the same direction) to -1 (opposite).
  Two fine-tunes of the same base are usually very close to 1 (probable, measured on a few pairs
  only), so look at how far it is from 1.
  identical tensors: tensors with the same type and the same stored bits in A and B (-0.0 and
  0.0 are different bits).
All sums are made in float64 over float32 values, so big tensors do not overflow.

Precision. Every value is converted to float32 before it is compared (the sums are float64), so
for a file stored in F64 a difference smaller than float32 can show gives a distance of 0 and
shows as 0; 'identical' is not affected, because F64 tensors are compared as stored.

How to read it. A block's distance says WHERE the models differ, not WHAT changes: it is a
measure of the weights, and a small distance does not prove that the images will look alike
(da verificare su Anima, with generated images). Use it to pick blocks, then test the merge.

Two totals, never one. 'Main blocks' covers the transformer blocks; 'outside the blocks' covers
x_embedder, t_embedder, llm_adapter and final_layer. They are separate on purpose: one tensor of
the llm_adapter (its embedding) is far larger than any block tensor, so a single total over
everything is dominated by it (measured on one real pair: 0.01% over everything while the blocks
were at 0.6-1.1%; to verify on other pairs).

Order and generations. The larger model is taken as A (as in a merge), and the relative distance
is measured against it. If you give the smaller one first, the command swaps them and says so:
nothing is written, so there is nothing to protect and the numbers do not depend on the order
except for that denominator. Models of 28, 40 and 52 blocks can be compared: blocks meet by the
same map a merge uses (the block numbers shown are those of A, with the block of B in
brackets). The blocks that only A has (added when Anima grew), the pos_embedder buffers, the
Semantic Connector, and tensors with different shapes or types are not compared: they are
listed with counts, never hidden.

A tensor with NaN or infinite values stops the comparison with a message: run 'analyze' on that
file first to find them.

{export_rules}"""

COMPARE_EXIT_CODES = """\
exit codes:
  0    the comparison was done
  1    a file cannot be read, is a LoRA, is not a valid Anima checkpoint, has NaN or infinite
       values, or a --json/--csv destination is not valid
  2    wrong command line
  130  cancelled with Ctrl+C; nothing was written
  141  the program reading the output (for example 'head') closed it early
"""


def analyze_description() -> str:
    return ANALYZE_TEXT.format(export_rules=_EXPORT_RULES)


def compare_description() -> str:
    return COMPARE_TEXT.format(export_rules=_EXPORT_RULES)
