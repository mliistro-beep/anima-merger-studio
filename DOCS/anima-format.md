# Anima file format

What the Anima checkpoints and LoRAs on disk actually contain, and the merge control it allows.
Read from the safetensors headers only (no weights loaded) on 2026-10-30: 2 checkpoints,
the Qwen3 text encoder and 293 Anima LoRAs. Linked from [PLAN.md](../PLAN.md) (section 2) and
[milestones.md](milestones.md) (M0).

## Checkpoint (DiT only)

`anima_baseV10.safetensors` and `anima_aestheticV11.safetensors`: 2.091B parameters, 685
tensors, all BF16, no metadata.

- **Two key prefixes**: `net.` (base v1.0) and `model.diffusion_model.` (aesthetic v1.1).
  After stripping the prefix the keys and shapes are identical, so the files can be merged;
  the profile must accept both and the output prefix is a choice.
- **28 main blocks** `blocks.0` to `blocks.27`, hidden size 2048. Each block has 16 linear
  weights plus 4 norm vectors:

  | Component | Tensors (shape) |
  |---|---|
  | `self_attn` | `q_proj`, `k_proj`, `v_proj`, `output_proj` (2048x2048); `q_norm`, `k_norm` (128) |
  | `cross_attn` | `q_proj` (2048x2048), `k_proj`, `v_proj` (2048x1024, input from the text side), `output_proj` (2048x2048); `q_norm`, `k_norm` (128) |
  | `mlp` | `layer1` (8192x2048), `layer2` (2048x8192) |
  | `adaln_modulation_{self_attn,cross_attn,mlp}` | `.1` (256x2048), `.2` (6144x256) each |

- **Outside the main blocks**: `x_embedder.proj.1` (2048x68), `t_embedder.1.linear_1/2`,
  `t_embedding_norm`, `final_layer` (adaLN + `linear` 64x2048) and `llm_adapter`:
  6 blocks of its own (hidden size 1024, `self_attn`, `cross_attn` with `o_proj`,
  `mlp.0`/`mlp.2` with bias, 3 norms), `embed` (32128x1024), `out_proj`, `norm`. The adapter
  turns the Qwen3 text features into the 1024-dim input of the DiT cross-attention.
- **Not in the checkpoint**: text encoder `qwen_3_06b_base.safetensors` (Qwen3 0.6B, 310
  tensors, 28 layers, keys `model.layers.N.{self_attn,mlp}.*`) and `qwen_image_vae.safetensors`.

## Other Anima generations (verified on real files on 2026-10-30)

First found in the survey of 2026-10-30 ([ricerca-app-simili-2026-10-30.txt](ricerca-app-simili-2026-10-30.txt)),
then checked on the downloaded files in `~/Modelli/Anima/` (sizes and SHA-256 equal to Hugging
Face):

| Generation | Blocks | File | Tensors | Notes |
|---|---|---|---|---|
| Anima 2B: base, aesthetic, turbo | 28 | CircleStone Labs | 685 | turbo is distilled: CFG 1, 8-12 steps |
| Anima-2.9B preview v1 | 40 | `Gazingstars123/Anima-2.9B` | 928 | the 685 of 2B with 40 blocks, plus `pos_embedder.{seq, dim_spatial_range, dim_temporal_range}` (RoPE buffers: copy, never blend); the 28 old blocks are unchanged, the new layers and part of `llm_adapter` were trained |
| Anima-3.8B ("Pro52") | 52 | `lylogummy/Anima-3.8B`, `Anima-3.8B.safetensors` | 1168 | same layout with 52 blocks; built on Anima-2.9B preview v1, training only the inserted blocks (metadata `expansion_source`, `train_only_inserted_blocks`) |
| Anima-3.8B v1.1 | 52 | same repo, `Anima-3.8B-v1.1.safetensors` | 1358 | the 1168 key names of Anima-3.8B, with 35 blocks retrained, plus 190 keys of the "Semantic Connector" under `anima_v2_connector.` |

Block manifests, both from the original sources:

- 28 -> 40: `expand_manifest.json` in the Anima-2.9B repository: `insertion_positions`
  `[2, 5, 8, 11, 14, 17, 21, 24, 27, 30, 33, 36]`, `inserted_to_source` (new block -> copied
  block, e.g. 2 <- 1, 36 <- 24) and the list of tensors zeroed at insertion (output projections
  and adaLN modulations of the new blocks).
- 40 -> 52: in the metadata of Anima-3.8B (`old_block_count`, `new_block_count`,
  `insertion_positions` `[3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47]`, `inserted_to_source`,
  e.g. 3 <- 2, 47 <- 35).

Semantic Connector (Anima-3.8B v1.1), 190 BF16 tensors under `net.anima_v2_connector.`:
`semantic_resampler` (93), `quality_anchor` (49), `v2_attentions` (36), `v2_query_norms` (6),
`v2_semantic_norms` (6). Metadata: architecture
`anima_qwen35_quality_anchored_semantic_connector_v2`, Qwen3.5 4B layers `[7, 15, 23, 31]`, the
native `llm_adapter` frozen. It is evaluated at every denoising step and needs the separate
Qwen3.5 4B text encoder and dedicated ComfyUI/Forge nodes. The app treats it as an opaque group:
preserved, never merged and never remapped.

Checked on the weights on 2026-11-01, comparing every tensor at the position the manifests give:

| Step | Old blocks | Other tensors |
|---|---|---|
| base v1.0 -> 2.9B | 28 of 28 byte-identical | 76 of the 118 `llm_adapter` tensors differ, by up to 6.5% relative |
| 2.9B -> 3.8B | 40 of 40 byte-identical | all identical |
| 3.8B -> 3.8B v1.1 | 35 of the 52 blocks differ, by up to 7.6% relative (18 of the original 28) | all identical |

So the manifests are certain. The changed blocks of v1.1 are exactly the list in its metadata key
`qwen35_joint_dit_blocks`, while its `train_only_inserted_blocks: 1` is misleading. Likely effect
(probable, to verify on generated images): a 28-block LoRA remapped to 2.9B or 3.8B meets its blocks
unchanged but a different `llm_adapter`; on v1.1 it fits less well.

The app keeps the two manifests as data in `core/arch/manifests/` (only block counts, insertion
positions and source blocks, with the source named) and composes 28 -> 52 from them. Going down is
refused. The weights are under the CircleStone Non-Commercial License and `expand_manifest.json`
has no license of its own: the files hold only these few numbers, to review before any public
release.

The generation of a LoRA cannot be read from the file: `ss_base_model_version` is just `anima`, and
a LoRA made for 40 blocks that touches only blocks under 28 looks like a 28-block one. The app
reports only the smallest generation that holds its blocks (`at least N blocks`), so remapping (F8)
must ask the user for the source generation.

Rules taken from the existing tools (ComfyUI-Anima-Remap, Merge Studio):

- A manifest records old and new block counts, insertion positions and the source block of each
  new block; 28->40 and 40->52 compose into 28->52.
- LoRAs and models go up only (28 to 40 or 52); a file made for more blocks than the target
  model cannot be remapped down.
- In a cross-generation merge the larger model is A; new blocks keep A's values, or optionally
  get an approximation from the neighbouring old blocks.
- `llm_adapter.blocks` and the Semantic Connector are not part of the block numbering and are
  never remapped.

## LoRA formats found

The 293 files are all distinct: 262 are the user's own (`~/LoRA/Anima`, almost all character
LoRAs made the same way: rank 32, alpha 16, attention + MLP); 31 come from Civitai
(Krita's `models/loras/_anima`, whose `TEST` folder only holds links to `~/LoRA/Anima`
folders). The variety for the block map comes from the Civitai side, which is being extended.

| Format | Files | Producer | Module key example | Alpha |
|---|---|---|---|---|
| kohya | 288 | sd-scripts (`networks.lora_anima`) | `lora_unet_blocks_0_cross_attn_k_proj.lora_down.weight` | `alpha` tensor per module |
| PEFT | 5 | ai-toolkit (4), unknown (1) | `diffusion_model.blocks.0.cross_attn.k_proj.lora_A.weight` | no tensor, so loaders apply scale 1; `ss_network_alpha` in metadata (4 of 5) is ignored by ComfyUI and differs from the rank in 2 files |

Modules covered:

| Modules per block | Total | Files |
|---|---|---|
| 10: `self_attn` and `cross_attn` q/k/v/output_proj, `mlp.layer1/2` | 280 | 281 |
| 16: the 10 above plus the 6 adaLN linears | 448 | 11 |
| 10 plus the text encoder (`lora_te_layers_N_{self_attn,mlp}_*`, 196 modules) | 476 | 1 (`80FantaStyleAnimaV2LYCO`) |
| 16 per block plus 60 of `llm_adapter` (`anima-turbo-lora-v0.2`, added 2026-11-04) | 508 | 1 |
| embedders, `final_layer` | - | none |

- No LoHa, LoKr or DoRA in the collection: the "LYCO" file is a plain LoRA with a text encoder part.
- Ranks 8 to 64; alpha varies (rank 32 with alpha 16 gives scale 0.5).
- Scale rule, as ComfyUI applies it (and so Krita; read in ComfyUI `comfy/lora.py` and
  `comfy/weight_adapter/lora.py`): with a `<module>.alpha` tensor the scale is alpha / rank, even
  for alpha 0 (scale 0) and in any key format; without one the scale is 1. `ss_network_alpha` is
  never read. The app follows this rule so a merge or bake matches what the user sees in Krita;
  a metadata alpha that disagrees is reported as a warning. sd-scripts turns alpha 0 into the
  rank only inside its training constructor; saved files hold the real value.
- Key mapping verified: kohya `lora_unet_blocks_N_<comp>_<tensor>` and PEFT
  `diffusion_model.blocks.N.<comp>.<tensor>` map to `<prefix>blocks.N.<comp>.<tensor>.weight`;
  `lora_te_layers_N_mlp_down_proj` maps to `model.layers.N.mlp.down_proj.weight` of the text encoder.

## Merge control levels

Levels: 1 global, 2 group of blocks (a convention: DiT blocks are uniform, no IN/MID/OUT),
3 block (28 plus the extras), 4 component (self_attn, cross_attn, mlp, adaLN), 5 single tensor,
6 element (TIES/DARE masks).

| Operation | Levels | Constraints |
|---|---|---|
| F1 checkpoint merge | 1-6 | Prefix conversion; DiT only, text encoder and VAE unchanged |
| F2 LoRA into checkpoint | 1-5 per LoRA, only on the modules it has | adaLN control has no effect on 281 of 293 files (disable it in the UI); the text encoder part cannot go into the DiT |
| F3 LoRA merge | 1-5: exact by rank concatenation, approximate by SVD | Mixed formats, ranks and alphas are fine once alpha is folded into `up` |
| F4 LoRA extraction | rank global, per block, per component or dynamic (energy threshold) | Base v1.0 and aesthetic v1.1 are compatible, a ready test pair |
| F5 analysis | all | Metadata from the header is instant; weight statistics stream about 4 GB |

Design consequences:

1. F1 UI: a 28 x 4 grid (blocks x components); by default only the block slider is used and the
   component columns are optional multipliers. The extras get their own sliders.
2. `llm_adapter` and the cross-attention `k_proj`/`v_proj` are the two sides of the text
   interface. Hypothesis to test: mixing them with very different weights may break prompt
   following, so offer "tie the adapter to cross-attention".
3. F3: merge by concatenating ranks (exact, e.g. 32 + 32 = 64), optional SVD down to a target
   rank with the retained energy reported per module. Blending `up` and `down` separately with
   zero padding (the NeoMerger approach) is not the sum of the deltas (cross terms), so it is
   not used.
4. LoRAs with a text encoder part, in F2: bake it into a copy of the Qwen3 file, drop it with a
   warning, or save it as a separate LoRA.
5. F4 extracts the standard 280 modules by default; the 448 set (with adaLN) is in use by
   published LoRAs; `llm_adapter` and embedder modules stay off until loaders are tested.

## sd-scripts inference (for F7)

`anima_minimal_inference.py` (sd-scripts `690ea7f`, the commit Lora Studio pins) accepts several
LoRAs with their own multipliers (`--lora_weight` and `--lora_multiplier` take several values) and
any DiT file (`--dit`). It keeps only the `lora_unet_*` keys, so PEFT LoRAs are ignored without a
warning: convert them to the kohya format before generating.

## Output prefix

Both prefixes load in the tools checked on 2026-10-30, so the app writes `net.` by default (the
original base v1.0 format) with the option to keep the prefix of model A:

- sd-scripts (`library/anima_utils.py`, commit `690ea7f`) strips both `net.` and
  `model.diffusion_model.` when loading, and saves a DiT with `net.` "for ComfyUI compatibility".
- ComfyUI (the copy under Krita AI Diffusion, `comfy/model_detection.py`) looks for both prefixes
  and detects Anima from the key `<prefix>llm_adapter.blocks.0.cross_attn.q_proj.weight`: an
  output must never drop the `llm_adapter` keys.
- Forge: not installed here, not checked.

## Block map of LoRAs (M0.8)

Where a LoRA concentrates its change to the DiT, measured from its weights with
`anima-merger blockmap`. Reliability: the method is certain, the meaning is **probable** until the
Effective Block Analyzer (F7) confirms it on generated images. The numbers say where the LoRA
changes the model, not what is visible in the image.

Method: for each module the energy is `||scale * up @ down||^2` with `scale = alpha / rank`,
computed in float64 from the rank x rank Gram matrices. Energies are summed per block and
component (`self_attn`, `cross_attn`, `mlp`, `adaln`, with extras apart) and divided by the DiT
total, so the shares of a LoRA add up to 1; the text encoder part stays outside the total. The
statistical unit of a group is the training folder, with its epochs averaged cell by cell.

Run of 2026-11-01: 306 LoRA, 73 training folders, 28 blocks, hand-made type labels (the labels file
and `info.json` were kept with the tables). Median share, with p25-p75 in brackets:

| Type | n | self_attn | cross_attn | mlp | adaln |
|---|---|---|---|---|---|
| character | 47 | 29.9% (29.5-30.4) | 26.3% (25.4-26.7) | 43.8% (43.3-44.7) | 0% (0-0) |
| style | 21 | 29.1% (27.7-31.1) | 28.1% (24.0-29.8) | 39.0% (36.6-40.0) | 0% (0-17.4) |

| Block | 0 | 5 | 10 | 14 | 15 | 16 | 17 | 18 | 20 | 26 | 27 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| character | 1.3% | 2.4% | 3.2% | 4.8% | 6.2% | 5.9% | 6.6% | 5.0% | 4.0% | 4.8% | 3.6% |
| style | 1.8% | 3.2% | 3.8% | 4.5% | 4.8% | 5.0% | 5.0% | 4.1% | 3.6% | 3.7% | 2.4% |

What can be read from it (all probable):

- Characters and styles peak in the same blocks, 15 to 17; the peak is sharper for characters.
- Characters give more weight to the MLP (44% against 39%), styles slightly more to cross-attention.
- adaLN follows how the LoRA was trained more than its type: 0% in the `kohya` group, 22% in
  `kohya+adaln`, 18% in `peft+adaln`.

Limits:

- Nearly all the characters come from one trainer with similar settings, so the narrow ranges and
  part of the difference from styles may come from the trainer and not from the type.
- Groups with few folders (concept 2, detail 2, other 1) are only indicative.
- Energy measures the size of the change in weight space. A large change is not necessarily a
  visible one, and the blocks may interact.
- Only 28-block LoRAs are mapped, because shares over different block counts cannot be compared
  directly; LoRAs with blocks above 27 are skipped with the reason. A LoRA for a larger generation
  that touches only the first 28 blocks cannot be told apart, and would be mapped on the wrong block
  numbers.
- The rank group uses the largest DiT rank. A rank above 4096 is refused, because the Gram matrices
  would need too much memory (real files here reach 64).
- With `--hash` the files are read a second time after mapping, so a file replaced between the two
  reads would get a hash that does not match its map.
- The tables and `info.json` hold full paths: they reveal the user name and folder layout if shared.

## Still to verify with real runs

- How much of a light LoRA survives bf16 rounding after a bake (math in fp32, output in bf16).
- That extracted LoRAs with adaLN modules load correctly.

## New files checked on 2026-11-04

All numbers are measured on the weights; what they do to images is not verified. `inspect` read all of them;
the ComfyUI code of Krita loads westernMix as `Anima` with 28 blocks and the Turbo and UltraM40k LoRA with no key
left out (CPU, no image generated).

`anima-turbo-lora-v0.2.safetensors` is a **LoRA, not a checkpoint**: PEFT, rank 32, BF16, 508 modules (448 of the
blocks with adaLN, 60 of `llm_adapter`, which hold about 0% of the energy). Its only metadata is `format`. So the file
gives no way to tell how it was made, and the only sign of Turbo is its name. Compared with other LoRA:

| LoRA | Images | Passes per image | Rank | Norm | Blocks 0-10 / 11-17 / 18-27 | self / cross / mlp / adaLN |
|---|---:|---:|---:|---:|---|---|
| Turbo v0.2 | not stated | not stated | 32 | 0.79 | 27.2 / 21.3 / 51.4 | 17.5 / 15.8 / 25.8 / 40.9 |
| median of 34 LoRA with the user's settings | 25-221 | 38 or more | 32 | 8.88 | 24.7 / 34.8 / 40.3 | 30 / 26 / 44 / 0 |

Its norm is about a tenth of a character LoRA, 41% of it is in adaLN (time conditioning) and over half is in blocks
18-27, the opposite of the shift below. Hypothesis (to verify on Anima): a distillation LoRA changes how time steps are
handled more than what is drawn.

`westernMixAnimaV30_v30.safetensors` is a checkpoint with 28 blocks, F16, prefix `model.diffusion_model.`, no NaN or zero
tensors. Its metadata is a NeoMerger recipe: weighted sum, `model_a` JANIMAAnima v1.0, `model_b` westernMix v1.0, 28 block
weights between 0.45 and 0.6; these are the file's words, not checked. Against base v1.0, relative distance per block goes
from 1.09% (block 0) down to about 0.5% (blocks 24-27): early blocks moved most. Self and cross attention 0.93%, mlp 0.80%,
adaLN 0.26%. It does not move towards aesthetic v1.1 (projection under 2% on every block), and is closer to base than
to aesthetic. 37 of 118 `llm_adapter` tensors and a few tensors per block are byte-identical to base. A merge with
base passes `merge --check` with no finding.

Block map run of 2026-11-04: 322 LoRA, 80 training folders, all labeled (tables, `info.json` and the labels used are in
`~/.cache/anima-merger-dev/new-analysis/blockmap2`). The medians hardly move compared with the run of 2026-11-01:

| Type | n before, now | self_attn | cross_attn | mlp | adaln | Top blocks |
|---|---|---|---|---|---|---|
| character | 47, 52 | 29.9% | 26.3% | 43.8% | 0% | 17, 15, 16 |
| style | 21, 21 | 29.1% | 28.1% | 39.0% | 0% | 17, 16, 15 |
| concept | 2, 3 | 31.3% | 24.2% | 37.9% | 0% | 17, 16, 15 |
| other | 1, 2 | 22.5% | 16.6% | 30.8% | 30.1% | 25, 26, 19 |

Concept and other have too few folders to mean much, and "other" now holds two unrelated files (Turbo and `derhypetrain`).
A median over a group hides the shift below: `blb`, `lsg` and `sbh` are 3 of the 52 characters.

Block shift against training (0-10 share; before, the only LoRA below 90 passes per image also had over 200 images):

| LoRA | Images | Passes | Trained by | 0-10 | 18-27 |
|---|---:|---:|---|---:|---:|
| `AnimaUltraM40k` | 61 | 36 | other author, rank 16, adaLN | 41.7 (38.5 without adaLN) | 28.9 |
| `sbh_thesiobhanmiller` | 196 | 28 | the user, same TOML as `blb` | 33.7 | 31.5 |
| `blb_biancalabomb_V2` | 230 | 21 | the user | 36.4 | 30.7 |
| `personaggio_a` | 236 | 21 | the user | 35.6 | 29.4 |
| `@bosrisv_anima_test3` | 221 | 38 | the user, a style | 38.2 | 31.1 |
| `JuliePowerAnima` | 37 | 114 | other author, LR 5e-5, alpha = rank | 28.0 | 43.3 |
| `Monster_concept` | 52 | 160 | other author, rank 8, Prodigy | 26.9 | 33.1 |

UltraM40k is the first case that separates the two: few images and few passes, and the shift is there. All 5 LoRA with 40
passes or fewer have 33.7-41.7% in blocks 0-10; those with 90-125 passes have 22.3-28.0%. Hypothesis (probable on the weights,
one file with other settings): the number of times each image is seen matters, not the number of images. Trainer, LR, rank
and adaLN differ, so this does not prove it. The planned test with 65 images of `blb` at 3 x 25 stays the way to settle it.

## Related projects

- `AkiumAI/NeoMerger` (CC BY-NC 4.0, no code reuse): Anima block merge over the same 28 blocks
  (BLK_00-BLK_27), LoRA bake-in, LoRA merge by zero padding, block similarity analyzer.
- `eduardoabreu81/sd-webui-merge-studio`: Forge Neo extension, merge and LoRA bake on
  quantized checkpoints, Anima included.
