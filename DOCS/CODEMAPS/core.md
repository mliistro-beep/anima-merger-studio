Last updated: 2026-11-14

# Core codemap - `src/anima_merger/core/`

**Entry points:** `core/inspect/run.py::inspect_paths`, `core/blockmap/run.py::block_map_paths`,
`core/lora_format/parse.py::parse_lora`, `core/arch/detect.py::detect_anima`.
Rule (DOCS/CONTRIBUTING.md): no Qt in `core/`; every operation is callable from the CLI and from tests.

## Packages and modules

| Module | Role | Main public API | Depends on (internal) |
|--------|------|-----------------|------------------------|
| `errors.py` | Root of the expected failures | `AnimaMergerError(ValueError)` | none |
| `io.py` | Safetensors header reader, pure Python, never reads tensor data | `read_header(path, max_header_bytes)`, `SafetensorsHeader`, `TensorInfo`, `SafetensorsHeaderError`, `DTYPE_SIZES`, `open_regular`, `short_text` | errors |
| `io_tensor.py` | Reads a few scalar tensors (LoRA alphas), one open per file | `read_scalars(header, keys)`, `ScalarReadError`, `FileChanged` | io |
| `io_tensor_data.py` | Reads whole tensors one at a time as float32; **imports torch** | `open_tensors(header, max_tensor_bytes)` (context manager), `TensorReader`, `TensorReadError`, `TensorNotFinite` (a tensor with NaN or infinite values), `DEFAULT_MAX_TENSOR_BYTES` (256 MiB) | io, io_tensor |
| `messages.py` | Builds "what is wrong / what to do" text | `message(path, problem, advice)`, `count_phrase` | io |
| `escape.py` | Makes file-system text safe to save (surrogates to escapes) and CSV cells safe for spreadsheets (leading quote before `= + - @`, tab, CR), used by every CSV writer | `escape_surrogates(text)`, `csv_text_cell(text)` | none |
| `jobs.py` | Progress and cancellation shared by long operations | `ProgressFn`, `CancelFn`, `Cancelled` (`Exception`, not an AnimaMergerError) | none |
| `io_write.py` | Writes a safetensors file one tensor at a time from a plan; never overwrites; refuses early without disk space | `write_safetensors`, `planned_file_bytes` (size of the file a write would make, header and metadata included), `PlannedTensor`, `SafetensorsPlanError`, `TensorStreamError` | atomic_file, io, jobs, messages |
| `precision.py` | fp32, bf16, fp16, fp8 output one tensor at a time; refuses overflow; fp8 only for checkpoints; **imports torch** | `Precision`, `encode_tensor`, `convert_precision`, `PrecisionError`, `PrecisionOverflow`, `Fp8NotAllowed`, `UnsupportedSource` | io, io_tensor_data, io_write, inspect, arch |
| `weights.py`, `weights_names.py`, `weights_errors.py`, `weights_data.py` | Per-block weights of one profile: global, ranges, blocks and extras, component factors (multiplied), single tensors; limit 10 also on the product | `BlockWeights`, `BlockRange`, `MAX_WEIGHT`, `WeightsError` | arch, messages |
| `weights_text.py` | Compact string: plain list in slider order or named form; refuses decimal commas | `parse_weights`, `format_weights`, `format_weight_list` | weights |
| `weights_presets.py` | Neutral position presets, interpolation, random weights from a seed | `PRESETS`, `preset_weights`, `interpolate`, `random_weights` | weights |
| `methods.py`, `methods_cosine.py`, `methods_errors.py`, `methods_registry.py` | Merge formulas, one tensor at a time, fp32: weighted sum, add difference, SLERP, Model Stock, cosine A and B (two passes); registry with plain descriptions; **`methods.py` imports torch** | `weighted_sum`, `add_difference`, `slerp`, `model_stock`, `model_stock_ratio`, `tensor_similarity`, `cosine_range`, `cosine_ratio`, `cosine_a`, `cosine_b`, `METHODS`, `MethodError` | errors, messages |
| `merge_ckpt.py`, `merge_request.py`, `merge_plan.py`, `merge_tensors.py`, `merge_scan.py`, `merge_progress.py`, `merge_recipe.py`, `merge_snapshot.py`, `merge_errors.py` | Checkpoint merge one tensor at a time, cosine with a first pass, sources checked unchanged before publishing | `check_merge`, `merge_checkpoints`, `MergeRequest`, `MergeResult`, `MergeStats`, `MergeError` | safety, methods, weights, remap_merge_map, precision, io_write, recipe, hashing |
| `recipe.py`, `recipe_bake.py`, `recipe_lora_merge.py` | Recipe in the metadata key `anima_merger.recipe`: file names only, validated when read. Schema 5 = LoRA conflict fix (`recipe_lora_fix.py`, registered in `parse_any_recipe`; `MAX_KNOWN_VERSION` is 5). Schema 1 = merge (unchanged), schema 2 = bake (checkpoint, LoRAs with strength, weights, source and mapped generation), schema 4 = LoRA extraction (base and tuned checkpoints with sha256, prefix and blocks, module groups, rank rule, energy kept or null for a fixed rank, `svd` method/oversample/power iterations/seed, format, precision); schema 3 = LoRA merge or resize (LoRAs as in schema 2, mode, rank, energy kept, metadata option, format, precision; optional `operation` `lora_merge`/`lora_resize` and rank rule `rank_method`/`rank_param`, absent in older recipes, which stay byte-identical); `parse_recipe` refuses schema 3 with its own message, `AnyRecipe` lives in `recipe_lora_merge.py` | `Recipe`, `read_recipe`, `parse_recipe`, `build_recipe`, `BakeRecipe`, `build_bake_recipe`, `LoraMergeRecipe`, `build_lora_merge_recipe`, `AnyRecipe`, `parse_any_recipe`, `read_any_recipe`, `RecipeError` | pydantic, escape |
| `lora_merge.py`, `lora_merge_request.py`, `lora_merge_prepare.py`, `lora_merge_plan.py`, `lora_merge_factors.py`, `lora_merge_tensors.py`, `lora_merge_metadata.py`, `lora_merge_recipe.py`, `lora_merge_check.py`, `lora_merge_result.py`, `lora_merge_errors.py` | Merge N LoRAs into one (F3), one module at a time. `concat` (default): factors side by side, sign and scale on `up`, alpha = rank, exact sum. `svd`: two QR and the SVD of the small R×R core (float64), never the full matrix; rank fixed or from a `RankRule` (`rank_rule`, last field of the request); two passes: the first measures the energy and chooses the rank of each module, the plan, header and recipe are rebuilt with those ranks, the second writes with the planned ranks; near-cancelling sums count as kept (`NEGLIGIBLE_ENERGY`). Target = largest generation, smaller ones remapped in memory (`LoraSource.remapped`); text encoder part merged with the strength alone or left out; metadata `merged`/`minimal`/`first`/`all` with untrusted values validated, encoded size checked before hashing; `MergeCheck.estimated_bytes` is the whole file (header with the recipe measured with sample hashes and energy) | `LoraMergeRequest`, `MergeEntry`, `MergeMode`, `MetadataMode`, `check_lora_merge`, `merge_loras`, `MergeCheck`, `LoraMergeResult`, `MergeStats`, `MergeEnergy`, `ModuleEnergy`, `ENERGY_WARNING_THRESHOLD` | lora_delta, lora_format, lora_findings, safety, precision, io_write, output_destination, hashing, recipe_lora_merge |
| `lora_rank_rules.py` | Rank of a module from its singular values, pure Python: `fixed` (looks at no value), `sv_ratio`, `sv_cumulative`, `sv_fro` (formulas of sd-scripts `resize_lora.py`, Apache-2.0), `sv_knee` (Kneedle on the cumulative energy, param = multiplier of the knee); capped at the maximum, the number of values and the module rank, at least 1; zero module (largest value at or under 1e-6) gives 1 with a dynamic rule | `RankMethod`, `RankRule`, `choose_rank`, `is_finite_number` | lora_merge_errors, lora_format |
| `compat.py`, `compat_export.py`, `compat_request.py`, `compat_errors.py`, `compat_types.py`, `compat_module.py`, `compat_measures.py`, `compat_plan.py`, `compat_run.py`, `compat_base.py`, `compat_aggregate.py`, `compat_verdict.py`, `compat_prompt.py`, `compat_advice.py`, `compat_report.py` | Compatibility of 2-8 LoRAs (F6), measured on the factors only (r x r Grams, normalized before QR): per pair, block, component and total the energy-weighted cosine of the updates, the overlap of the output directions at 90% energy with its chance level and the chance-adjusted value, the strength ratio of the sum over the strongest alone; for 3+ LoRAs the sum with thresholds scaled by sqrt(N/2); optional base: the sum relative to the base tensors the LoRAs touch (one at a time); cross_attn k/v shares and measures, same likely trigger and several-adaLN findings, text encoder apart; traffic light (thresholds to verify) on significant blocks; suggestions (lower the LoRA needing the smaller change, limit blocks when B keeps 40% of its energy, distinct triggers); modules of different sizes refused (`LoraSizesDiffer`), too-large energies (> 1e150) and NaN as problems. Pairs keep the three whole-DiT lights and the pair light; `compat_export.compat_document` builds the JSON. Torch only in `compat_measures.py` and `compat_run.py` | `check_compatibility`, `CompatRequest`, `CompatReport`, `PairResult`, `BlockRow`, `Combined`, `Suggestion`, `Light`, `MAX_COMPAT_LORAS` | lora_merge_prepare, lora_merge_factors, lora_delta, blockmap.norms, lora_tags, lora_findings, safety, merge_snapshot, weights_text |
| `compat_epochs.py`, `compat_epochs_request.py`, `compat_epochs_files.py`, `compat_epochs_meta.py`, `compat_epochs_order.py`, `compat_epochs_prepare.py`, `compat_epochs_check.py`, `compat_epochs_run.py`, `compat_epochs_sums.py`, `compat_epochs_rows.py`, `compat_epochs_signals.py`, `compat_epochs_candidates.py`, `compat_epochs_report.py`, `compat_epochs_thresholds.py`, `compat_epochs_types.py`, `compat_epochs_export.py`, `compat_training.py` | Comparison of 2-30 epochs of one LoRA (F6, M2.8a), from the factors only and without pairs (cost grows with the epochs, not their square): epochs from a folder (headers only, at most 200 files, one training) or a list, ordered by `ss_epoch` (with steps: (epoch, steps)), `ss_steps`, the `-0000NN` suffix, or the given order with a warning; same strength and block weights required; files recognized in groups of `MAX_MERGE_LORAS`; per epoch norm, growth (per 1000 steps or per epoch, one unit per report), movement, cosine with the previous and the final epoch, equivalent strength of the final epoch, optional update relative to the touched base tensors (plain number); per block norm and energy share, per component norm, top growing blocks; signals `growth_without_direction` (only once the direction is the final one) and `concentrated_growth` (thresholds to verify, in `compat_epochs_thresholds.py`); up to 3 candidate epochs; a module with a problem in one epoch is left out of all, with a warning per file, and `NoModulesMeasured` when no DiT module is left. `compat_epochs_export.epochs_document` builds the JSON (same rules as `compat_export`, whose helpers it reuses; judgement thresholds under `thresholds`, counts under `limits`, named explicitly). `compat_training.py` adds the "same training" hint to the normal check, naming `compat --epochs`. No torch: reads go through `compat_run.for_each_task`, shared with `measure_all` | `compare_epochs`, `EpochsRequest`, `EpochsReport`, `EpochRow`, `EpochBlockRow`, `EpochSignal`, `EpochCandidate`, `find_epoch_files`, `EpochGroup`, `MAX_EPOCHS`, `MAX_FOLDER_FILES`, `same_training_findings`; errors `InvalidEpochsRequest`, `EpochsNotComparable`, `DuplicateEpoch`, `EpochFolderError`, `NoModulesMeasured` | compat_run, compat_plan, compat_measures, compat_base, compat_verdict, lora_merge_prepare, merge_snapshot, inspect.scan, safety_types |
| `compat_fix.py`, `compat_fix_request.py`, `compat_fix_checks.py`, `compat_fix_plan.py`, `compat_fix_load.py`, `compat_fix_math.py`, `compat_fix_correct.py`, `compat_fix_measure.py`, `compat_fix_guard.py`, `compat_fix_tensors.py`, `compat_fix_state.py`, `compat_fix_report.py`, `compat_fix_findings.py`, `compat_fix_recipe.py`, `compat_fix_thresholds.py`, `compat_fix_types.py`, `compat_fix_errors.py`, `compat_fix_export.py`, `recipe_lora_fix.py`, `lora_output_precision.py` | Conflict fix between two LoRAs (F6, M2.9a; command `compat-fix`, M2.9b): the reference stays as is, the other is corrected by projection (NP-LoRA, arXiv 2511.11051) and written as a new LoRA. `side` `output` (default): `up' = up - t * U_k (U_k^T up)`, U_k = left singular vectors of the reference update, from QR of the factors and an SVD of the small core (never a dense SVD); `input`: the same on `down` with the right singular vectors, as in the paper. `amount` 0-1, `directions` all or N (at most `MAX_FIX_RANK` 1024), `blocks`. Header-only refusals before any tensor is read (generations, blocks, sizes, rank above 1024 in any module of a pair that is measured); modules only one LoRA has, text encoder modules and modules without update are copied (converted if the precision differs). Report: cosine, overlap, strength ratio before and after and the remaining share, in total, per block and per component; findings: mostly erased (under 40%), low blocks, same initialisation (input side only: share of the `down` energy inside the reference input directions against chance, thresholds to verify), overlap removed / lower / may move by case, rounding, copied modules, blocks limited (`FIX_BLOCKS_LIMITED`: with `blocks` the totals do not go to 0), damaged modules of the source (copied, said explicitly). `estimate_compat_fix_bytes` gives the exact size of the output from the headers alone (plan and metadata, no factor read, no hash): the command uses it so a real run is one pass. `compat_fix_export.fix_result_document` and `fix_check_document` build the `--json` document (`kind: compat_fix`, file names only, problems capped at `MAX_JSON_PROBLEMS` with `problems_total`). A result with NaN or values that do not fit the precision is refused (`FixResultDamaged`), also in the copy path; only non-finite source values (`TensorNotFinite`) are a per-module problem, other read errors stop the job. `compat_fix_guard.computing` maps `LinAlgError` and allocation failures of the whole per-module work to typed errors and lets other `RuntimeError`s through. Recipe schema 5 (`recipe_lora_fix.py`: strict, strength 1, neutral weights, no remap, different hashes). `lora_output_precision.stored_precision` is shared with `lora_merge_plan`. `FixRun` is the only mutable object (keeps torch out of the report). Torch only in `compat_fix_math.py`, `compat_fix_correct.py`, `compat_fix_measure.py`, `compat_fix_load.py`, `compat_fix_guard.py`, `compat_fix_tensors.py` | `check_compat_fix`, `run_compat_fix`, `estimate_compat_fix_bytes`, `CompatFixRequest`, `LoraFixReport`, `LoraFixCheck`, `LoraFixResult`, `FixCell`, `FixCounts`, `LoraFixRecipe`, `build_lora_fix_recipe`, `parse_lora_fix_recipe`, `read_lora_fix_recipe`, `stored_precision`; errors `CompatFixError`, `InvalidCompatFixRequest`, `FixSameFile`, `FixGenerationsDiffer`, `FixBlocksOutOfRange`, `NothingToCorrect`, `FixRankTooLarge`, `FixResultDamaged`, `FixMathFailed`, `FixOutOfMemory` | compat_measures, compat_plan, lora_merge_prepare, lora_merge_factors, lora_delta, io_tensor_data, precision, recipe, safe_write, hashing, safety_types |
| `lora_analysis.py`, `lora_analysis_types.py`, `lora_analysis_header.py`, `lora_analysis_weights.py`, `lora_analysis_views.py`, `lora_analysis_errors.py`, `lora_analysis_export.py` | Analysis of one LoRA (F5), results only (problems in the file never raise): header part (format, generation and how decided, groups, per-module rank/alpha/scale, rank distribution, declared vs actual dim/alpha, Turbo sign, our recipe; LoHa/LoKr and other variants header-only, counted on the largest supported profile); weights part (norm and energy per module with `delta_energy` as `blockmap`, cells per block and component for every generation, effective rank 90/95% from the scaled small core, zero and negligible modules, a module whose spectrum cannot be computed marked as a problem); `by_block`, `by_component` views; `CheckpointNotLora` for a checkpoint; `lora_analysis_document` for the JSON (kind lora, schema 1, finding messages without the path). Only `lora_analysis_weights.py` imports torch | `analyze_lora`, `LoraAnalysis`, `ModuleRow`, `CellRow`, `WeightMeasures`, `MODULE_COLUMNS`, `by_block`, `by_component`, `LoraNotAnalyzable`, `CheckpointNotLora` | lora_format, arch, blockmap.norms, lora_merge_factors, safety_turbo, safety_lora, recipe, lora_training_info, lora_tags |
| `lora_training_info.py`, `lora_training_dataset.py`, `lora_setting.py` | The `ss_*` and `modelspec.*` settings grouped (training, dataset with folders/repeats/images and resolution, noise and timesteps, base model, times in UTC with duration, tool, other keys by name), each value untrusted: numbers and ids strict (else "not readable"), display texts escaped and shortened | `read_training_info`, `TrainingInfo`, `Setting`, `DatasetInfo` | pydantic, escape |
| `lora_tags.py`, `lora_tag_frequency.py` | `ss_tag_frequency` read with limits (also used by the merge metadata, which keeps no name limit); top 20 tags per folder; trigger candidates (in 95% of the images; "likely trigger" when the tag is a run of whole words of the output, file or folder name, with the kohya repeat prefix and epoch suffix removed and trailing digits tried off; with an estimated image count only name matches), bounded matching against crafted inputs | `read_tags`, `TagsInfo`, `TriggerCandidate`, `read_tag_frequency`, `parse_tag_frequency` | pydantic, escape |
| `lora_extract.py`, `lora_extract_request.py`, `lora_extract_plan.py`, `lora_extract_factors.py`, `lora_extract_tensors.py`, `lora_extract_result.py`, `lora_extract_check.py`, `lora_extract_recipe.py`, `lora_extract_errors.py`, `recipe_lora_extract.py` | LoRA from the difference of two checkpoints (F4): D = B - A per module in float32, never more than one module's D; exact float64 SVD for small modules, else an own seeded randomized SVD (oversample 10, 4 power iterations, D scaled by its max-abs) with the energy share against the exact ||D||^2; groups attention+MLP (default), adaLN, llm_adapter; rules fixed (default 32), sv_ratio, sv_fro (sv_cumulative, sv_knee refused: extract high, then resize); identical modules skipped (cheap equality pre-pass for a fixed rank, which decomposes once and leaves the recipe energy null; two decomposing passes with a dynamic rule, energy checked between them); same generation and shapes required, prefixes may differ, the same file twice is an error; per-module energy and ||D||/||W_A||, per-block change, 5 weakest; precision keep = the widest stored type of B. Only `lora_extract_factors.py` and `lora_extract_tensors.py` import torch | `LoraExtractRequest`, `ExtractGroup`, `check_lora_extract`, `extract_lora`, `ExtractCheck`, `LoraExtractResult`, `ExtractSummary`, `ExtractedModule`, `BlockChange`, `LoraExtractRecipe` | arch, io, io_tensor_data, lora_format, lora_rank_rules, lora_merge_result, io_write, output_destination, merge_snapshot, hashing, safety, recipe |
| `lora_resize.py`, `lora_resize_request.py`, `lora_resize_result.py` | Resize of one LoRA (F3) as a thin layer over the LoRA merge (strength 1, neutral weights, svd with the rule, purpose `RESIZE_PURPOSE`): metadata `first` by default; `check_lora_resize(scan=True)` makes the first pass (ranks, size, energy) without writing; result with ranks before and after, sizes, energy, the 5 weakest modules, per-module `ResizeModule` | `LoraResizeRequest`, `check_lora_resize`, `resize_lora`, `LoraResizeCheck`, `LoraResizeResult`, `ResizeSummary`, `ResizeModule`, `RankSpread` | lora_merge, lora_rank_rules |
| `lora_findings.py` | Findings shared by bake and LoRA merge (remap in memory, estimated generation, unverified modules, same file twice); bake texts unchanged | `bake_lora_findings`, `merge_lora_findings`, `file_identity`, `TEST_ADVICE` | safety, remap_lora_text |
| `lora_apply.py`, `lora_apply_request.py`, `lora_apply_prepare.py`, `lora_apply_plan.py`, `lora_apply_tensors.py`, `lora_apply_rounding.py`, `lora_apply_check.py`, `lora_apply_recipe.py`, `lora_apply_result.py`, `lora_apply_errors.py` | Bake LoRAs into a checkpoint (F2): one checkpoint tensor at a time, all updates added in float32 (`addmm_`), one rounding; weight-0 modules never read; a smaller-generation LoRA remapped in memory with the `remap` manifests (`LoraSource.remapped`, `MemoryRemap`), a larger one refused; text encoder part left out and reported; rounding loss measured per tensor (not for fp32) | `BakeRequest`, `LoraEntry`, `check_bake`, `bake_loras`, `BakeResult`, `BakeStats`, `RoundingStats`, `LOSS_WARNING_THRESHOLD` | lora_delta, safety, precision, io_write, output_destination, merge_snapshot, hashing, recipe_bake, remap_lora_names |
| `lora_te_plan.py`, `lora_te_split.py` | Text encoder part of a LoRA saved apart (`bake --te-dir`): safe names `<stem>-te.safetensors` (no control/format/separator characters, NFC+casefold collisions, length with `.partial`), `lora_te_*` tensors copied byte for byte, metadata without `anima_merger.*` and whole-file hash keys plus the stamp `anima_merger.text_encoder_part`; removal only of files still with the identity recorded at publish (device, inode, size and mtime in ns: on ext4 a freed inode is reused at once, so the inode alone is not enough). Only `lora_te_split.py` imports torch | `plan_te_parts`, `TePart`, `te_file_name`, `STAMP_KEY`, `write_te_parts`, `WrittenFile`, `remove_written`, `Removal`, `TeSplitError` and subclasses | lora_format, atomic_file, io, io_write, escape |
| `source_limits.py` | Limits shared by requests, recipes and the CLI, no dependencies | `MAX_SOURCES`, `MAX_BAKE_LORAS`, `MAX_MERGE_LORAS` | none |
| `output_destination.py` | Destination and leftover `.partial` checks shared by merge and bake | `check_output_destination`, `destination_findings`, `leftover_findings` | atomic_file, safety_types |
| `analyze.py`, `analyze_types.py`, `analyze_structure.py`, `analyze_meta.py`, `analyze_scan.py`, `analyze_math.py`, `analyze_compare.py`, `analyze_compare_types.py`, `analyze_export.py` | Analysis of a checkpoint and comparison of two: facts, integrity, distances per block and component, JSON and CSV | `analyze_checkpoint`, `compare_checkpoints`, `CheckpointAnalysis`, `Comparison` | arch, io, io_tensor_data, remap_merge_map, safe_write |
| `turbo_sign.py` | The pure check for the word Turbo, shared wording | `has_turbo_word`, `LORA_METADATA_KEYS` | none |
| `hashing.py` | SHA-256 streamed from a regular file, cancellable per chunk | `sha256_of_file`, `hash_files`, `HashError` | io, jobs |
| `lora_delta.py`, `lora_delta_source.py`, `lora_delta_index.py`, `lora_delta_weight.py`, `lora_delta_shapes.py`, `lora_delta_errors.py` | The update a LoRA module makes to a checkpoint weight, `weight * alpha/rank * (up @ down)` in float32, as ComfyUI applies it; the base of bake, LoRA merge, extraction and compatibility (M2). The index maps each checkpoint key to the modules of one or more LoRAs, checks shapes against the checkpoint header, refuses a LoRA of another generation (resolved like `remap`: explicit, stamp, or minimum) and reports text encoder modules left out. Only `lora_delta.py` imports torch | `FLOAT32_ADVICE` (shared text of the "too large for float32" errors: a very large strength or block weight first, a damaged file only otherwise), `read_factors(reader, source, module)`, `module_delta`, `module_delta_for(module, down, up, weight)`, `effective_weight`, `LoraSource.of(...)`, `build_delta_index`, `LoraDeltaIndex`, `LoraContribution`, `TextEncoderLeftOut`, `check_factor_shapes` | arch, io, io_tensor_data, lora_format, weights, remap_lora_source, remap_stamp |
| `remap_lora.py`, `remap_lora_source.py`, `remap_lora_names.py`, `remap_lora_text.py`, `remap_stamp.py`, `remap_keys.py`, `remap_write.py` | LoRA to a larger generation: only block numbers change, tensors byte for byte; source from the minimum or a metadata stamp (a default, never a limit) | `remap_lora`, `LoraRemapResult`, `read_stamp`, `with_stamp`, `write_renamed` | arch, lora_format, io_write, io_tensor_data |
| `remap_checkpoint.py` | Prefix `net.` and `model.diffusion_model.`; refuses to expand a checkpoint alone | `convert_checkpoint_prefix`, `remap_checkpoint` | arch, io_write, io_tensor_data |
| `remap_weights.py` | `BlockWeights` to more blocks: a new block takes the value of its source | `remap_weights` | arch, weights |
| `remap_merge_map.py` | For the merge: which key of the smaller model matches each key of A | `merge_key_map`, `MergeKeyMap`, `KeyMatch` | arch, weights |
| `remap_errors.py` | Typed errors of the remap | `RemapError` and subclasses | errors |
| `safety.py`, `safety_types.py`, `safety_checkpoints.py`, `safety_lora.py`, `safety_output.py`, `safety_turbo.py` | Pure checks before an operation, from headers only: findings with level, stable code, message, reliability | `SafetyReport`, `Finding`, `Code`, `LoadedCheckpoint`, `check_checkpoints`, `check_distinct_files`, `check_lora_on_checkpoint`, `check_output_complete`, `check_merge_weights`, `SafetyCheckFailed` | arch, lora_format, io, weights |
| `atomic_file.py` | Writes a binary file with no half-written result (visible `.partial` temp file, hard-link publish, folder sync); finds leftovers | `check_destination`, `check_not_protected`, `exists_error`, `write_atomic`, `leftover_partials`, `SafeWriteError` | errors, messages |
| `run_notes.py` | The notes of one run for the History (M4.9a), standard library only: `collecting()` (nested collections see the inner notes too), `note_written` (called by `write_atomic` after the publish, by the blocks files, the grid sheets and the image events of the generation script), `note_error` (called by `cli.print_error`); never raise (a relative path whose working folder is gone is not kept); thread-safe, at most `MAX_NOTES` files kept (the rest counted) | `collecting`, `note_written`, `note_error`, `RunNotes`, `MAX_NOTES` | - |
| `file_lock.py` | The lock held around a change of a file that several runs may change together (History, Library); stdlib only | `locked`, `lock_file` | - |
| `safe_write.py` | CSV and text on top of `atomic_file.py`; re-exports its checks and error | `check_destination`, `publish_checked`, `write_csv_rows`, `write_text_file`, `SafeWriteError` | atomic_file, messages |
| `arch/` | Anima generations as data; recognition of a checkpoint; LoRA target names; block manifests | see below | io, messages (detect only) |
| `lora_format/` | Plain LoRA files (kohya and PEFT) read against the arch profiles | `identify_lora`, `parse_lora`, `count_anima_modules`, `ParsedLora`, `LoraModule`, `MAX_LORA_RANK` (4096) | arch, io, io_tensor, messages |
| `inspect/` | Classify model files from headers, report, CSV export | `inspect_file`, `inspect_paths`, `write_csv`, `check_csv_destination`, `csv_rows`, `CSV_COLUMNS`, `FileKind`, `FileReport`, `InspectResult` | arch, lora_format, io, io_tensor, safe_write, messages, jobs |
| `blockmap/` | Per-block, per-component size of a LoRA's update; groups; tables | see below | arch, lora_format, inspect, io, io_tensor_data (torch), safe_write, jobs, messages, escape |

### arch/

| Module | Role |
|--------|------|
| `profile.py` | `GENERATIONS` table (28 -> `anima-2b`, 40 -> `anima-2.9b`, 52 -> `anima-3.8b`, all `supported=True`), `GenerationSpec`, `VariantSpec`, `SEMANTIC_CONNECTOR` (opaque group `anima_v2_connector`), `build_profile(generation, variant)` (cached), `ArchProfile`, `lora_generation()` (smallest supported = 28 blocks), `generation_containing_block`, `find_variant` |
| `layout.py` | Declarative key layout shared by generations: `TensorSpec`, `Component` (`self_attn`, `cross_attn`, `mlp`, `adaln`), `Kind`, `MAIN_BLOCK`, `ADAPTER_BLOCK` (6 adapter blocks), `FIXED_TENSORS`, `POS_EMBEDDER_TENSORS` (extra for 40 and 52) |
| `detect.py` | `detect_anima(header, generations)`: prefix (`net.` or `model.diffusion_model.`), block count read from the file, structure and shape checks, key classification; engine for all generations, no per-generation code |
| `model.py` | Result of recognition: `AnimaModel`, `KeyInfo`, `PREFIXES`, `MARKER_KEY` (`llm_adapter.blocks.0.cross_attn.q_proj.weight`), `strip_prefix`, `add_prefix` |
| `lora_names.py` | `LoraTarget`, `build_lora_targets(tensors, part, omit)`, `kohya_module_name`, `KOHYA_UNET_PREFIX` (`lora_unet`), `KOHYA_TE_PREFIX` (`lora_te`), `PEFT_DIT_PREFIX`, `LoraPart` (`dit`, `text_encoder`) |
| `text_encoder.py` | Qwen3 0.6B text encoder as data: `QWEN3_0_6B` (`TextEncoderSpec`), `build_text_encoder_profile`, `text_encoder_matches(shapes, profile)`, `TE_SIZE_NAMES` |
| `manifest.py` | `BlockManifest` (frozen), `validate_manifest`, `compose(first, second)`, `manifest_between(old, new)` (composes known steps; pure, no pydantic) |
| `manifest_files.py` | Loads `manifests/anima_<old>_to_<new>.json` through `importlib.resources`; `load_step`, `parse_manifest`, `ManifestFile` (pydantic, imported lazily by `manifest.py`) |
| `errors.py` | `ArchitectureError` and its subclasses, `ManifestError` and its subclasses (see error hierarchy) |
| `__init__.py` | Re-exports the public names, with `__all__` |

### blockmap/

| Module | Role |
|--------|------|
| `model.py` | `CellKey`, `Cell`, `EnergySummary`, `LoraBlockMap` (frozen; `cells` read-only, in layout order), `COMPONENTS`. Energy is \|\|dW\|\|^2 at strength 1; shares sum to 1 over the DiT; the text encoder is kept out of the shares |
| `compute.py` | `lora_block_map(header, parsed, progress, cancel)`, `epoch_of(header)` (reads `ss_epoch`) |
| `norms.py` | `delta_energy(down, up, scale)` on torch tensors; **imports torch** |
| `run.py` | `block_map_paths(paths, recursive, on_map, progress, cancel)`: one map per 28-block LoRA found; other files become `SkippedFile` with a `SkipReason` |
| `result.py` | `BlockMapResult`, `SkippedFile`, `SkipReason` (StrEnum), `reason_for_kind`, `MapFn` |
| `groups.py` | `group_maps(maps, labels)`, `group_typed(typed)`, `GroupsReport`, `GroupStats`, `Stats`, `quantile`, `UNLABELED` |
| `labels.py` | Labels CSV: `read_labels(path)`, `label_for`, `label_usage`, `LoraLabels`, `LabelRow`, `LabelUsage`, `LabelType` (`character`, `style`, `concept`, `detail`, `other`); header `path,type,note`; pydantic models; limits 1 MiB and 10,000 rows |
| `hashing.py` | `sha256_of_file` and `hash_files(paths, progress, cancel)`, streamed in 8 MiB chunks |
| `csv_out.py` | Writes the tables: `write_file_table`, `write_group_table`, `write_skipped_table`, `protected_files`, row builders |
| `info_out.py` | `info_document(...)` and `write_info(...)`: JSON of the run (time in UTC, versions, inputs); **imports torch, numpy and pydantic** at top level |
| `errors.py` | `BlockMapError` and `InvalidFactors` (see error hierarchy) |
| `__init__.py` | Re-exports with `__all__`; importing the package loads torch (`norms.py`, `info_out.py`) |

### inspect/

| Module | Role |
|--------|------|
| `kinds.py` | `FileKind` (StrEnum: `checkpoint`, `lora`, `text_encoder`, `unsupported_generation`, `not_anima`, `lora_rejected`, `checkpoint_rejected`, `unreadable`), group-name builders (`checkpoint_group`, `lora_group`, `unsupported_group`, ...), feature names (`adaln`, `extra`, `te`) |
| `classify.py` | `inspect_file(path)`: reads one header, returns a `FileReport` |
| `report.py` | `CheckpointDetail`, `LoraDetail`, `FileReport`, `InspectResult` (frozen), `ReportFn` |
| `scan.py` | `scan_inputs(paths, recursive)`: validates inputs, walks folders, never follows folder links; `.ckpt .pt .pth .bin` are only recorded (`ignored`), never opened; `FileScan`, `InspectPathError` |
| `run.py` | `inspect_paths(paths, recursive, on_report, progress, cancel)`: one report per file, never stops at one bad file |
| `csv_rows.py` | `CSV_COLUMNS` (fixed, 24), `csv_rows(result)`; cells that look like formulas get an apostrophe |
| `csv_export.py` | `write_csv(result, dest, overwrite)` |
| `csv_destination.py` | `check_csv_destination(dest, overwrite)`: checks the name before the scan; creates nothing |

### lora_format/

| Module | Role |
|--------|------|
| `parse.py` | `parse_lora(header, profile, text_encoder)`: DiT part against the Anima profile, text encoder part (kohya `lora_te_*`) against Qwen3 0.6B |
| `keys.py` | `scan_keys`, `resolve_modules`, `resolve_text_encoder`, `ModuleKeys`, `KeyScan`: sorts keys into modules; refuses LoHa, LoKr, DoRA, LoCon, OFT and full-weight diffs (`_VARIANT_MARKERS`) |
| `model.py` | `LoraModule`, `ParsedLora` (frozen), `LoraFileFormat` (`kohya`, `peft`), `AlphaSource` (`tensor`, `rank`) |
| `identify.py` | `identify_lora(header)`: the single rule on what a LoRA is and of which generation; returns `IdentifiedLora`, `BeyondSupportedLora`, `NotAnimaLora` or `RejectedLora` |
| `names.py` | `kohya_key_names`, `peft_key_names`: tensor names of a module in each format, shared by `convert` and the LoRA merge |
| `convert.py` | `convert_lora_format`: kohya and PEFT in both directions, scale baked into `up` towards PEFT, text encoder part refused; reaches torch through `precision.py`, so not exported by the package |
| `alpha.py` | `read_alphas`, `resolve_alpha`, `metadata_alpha` (`ss_network_alpha`, informational only); alpha read the way ComfyUI reads it |
| `shapes.py` | `module_rank`, `fit_sizes`, `LoraLayout` (Protocol), `MAX_LORA_RANK` |
| `recognize.py` | `count_anima_modules(header, profile, text_encoder)`: says whether a LoRA has anything for Anima |
| `errors.py` | `LoraFormatError` and subclasses |

### io and friends

- `io.py` limits: header at most 16 MiB, at most 200,000 tensors, rank at most 8. Only regular files
  are opened (FIFOs and devices refused).
- `io_tensor_data.py`: opens the file once per `with` block, checks size and length prefix against
  the header (`FileChanged`), refuses NaN and infinite values by default, little-endian hosts only.
- `atomic_file.py`: temp file `<name>.<16 hex>.partial`, visible, created exclusively; published
  with a hard link (fails if the target exists) or, with `overwrite`, an atomic rename; the folder
  is synced at the end. A write or flush failure of the handle given to `fill` is a
  `SafeWriteError`; just before publishing the partial must still be the file this run created;
  any other exception from `fill` (`Cancelled`, a source read error) passes
  unchanged. `leftover_partials` lists what a killed run left and deletes nothing.
- `safe_write.py`: UTF-8 text wrapper over `write_atomic`; only encoding failures of the output
  itself become the encoding error.

## Data flow

```
path -> scan_inputs -> read_header (io) -> detect_anima (arch) -> FileReport (inspect)
                                      \-> count_anima_modules / parse_lora (lora_format)
LoRA file -> parse_lora -> ParsedLora -> open_tensors (io_tensor_data, torch) -> lora_block_map
          -> LoraBlockMap -> group_maps (+ read_labels) -> GroupsReport -> csv_out / info_out
```

## Data files

- `core/arch/manifests/anima_28_to_40.json`: `old_blocks` 28, `new_blocks` 40, 12 `insertions`
  (new block -> source block), `source` text (Gazingstars123/Anima-2.9B expand_manifest.json).
- `core/arch/manifests/anima_40_to_52.json`: `old_blocks` 40, `new_blocks` 52, 12 `insertions`,
  `source` text (metadata of lylogummy/Anima-3.8B).
- The manifests are read with `importlib.resources`, validated by `ManifestFile` (extra keys
  forbidden), and then by `validate_manifest`. Both files are packaged (`pyproject.toml`
  `package-data`).
- The generation table itself is Python data (`arch/profile.py`), not a file.
- Labels CSV is user input (not packaged): header `path,type,note`.

## Error hierarchy

Base: `AnimaMergerError(ValueError)` in `core/errors.py`.

```
AnimaMergerError
├── SafetensorsHeaderError              (io.py)
│   ├── ScalarReadError                 (io_tensor.py)
│   ├── FileChanged                     (io_tensor.py)
│   ├── TensorReadError                 (io_tensor_data.py)
│   │   ├── TensorValueTooLarge
│   │   └── TensorNotFinite
│   └── ScaledFp8File                   (io.py)
├── ArchitectureError                   (arch/errors.py)
│   ├── NotAnimaModel
│   ├── LoraNotCheckpoint
│   ├── MixedPrefixes
│   ├── IncompleteModel
│   ├── InconsistentShapes
│   ├── UnsupportedGeneration
│   └── ManifestError
│       ├── InvalidManifest
│       ├── CannotRemapDown
│       └── UnknownBlockCount
├── LoraFormatError                     (lora_format/errors.py)
│   ├── LoraKeyMismatch, MixedLoraFormats, IncompleteLoraModule, LoraShapeMismatch,
│   │   LoraBlockOutOfRange, UnsupportedLoraType, InvalidLoraAlpha, LoraNotConvertible
├── BlockMapError                       (blockmap/errors.py)
│   ├── InvalidFactors
│   ├── LabelsError                     (blockmap/labels.py)
│   └── HashError                       (blockmap/hashing.py)
├── LoraDeltaError                      (lora_delta_errors.py)
│   ├── InvalidLoraFactors (also a LoraFormatError), InvalidDeltaValue, LoraFileMismatch
│   └── LoraTargetMismatch
│       └── LoraGenerationMismatch
├── BakeError                           (lora_apply_errors.py)
│   ├── InvalidBakeRequest, LoraNotUsable
├── LoraMergeError                      (lora_merge_errors.py)
│   ├── InvalidLoraMergeRequest, LoraNotMergeable, LoraSizesDiffer, RankTooLarge, NothingToMerge,
│   │   FormatCannotHoldTextEncoder, UnsupportedStoredType, MetadataTooLarge
├── SafeWriteError                      (atomic_file.py)
├── MergeError                          (merge_errors.py)
│   ├── InvalidMergeRequest, StoredDtypeNotSupported
├── RecipeError                         (recipe.py)
│   ├── InvalidRecipe, UnsupportedRecipeVersion
├── HashError                           (hashing.py)
├── RemapError                          (remap_errors.py)
│   ├── NothingToRemap, InvalidSourceGeneration, LoraNotRemappable, UnknownPrefix,
│   │   CheckpointRemapNotSupported, KeyCollision, UnknownNewBlocksMode
├── MethodError                         (methods_errors.py)
│   ├── ShapeMismatch, InvalidMethodWeight, NonFiniteResult, TooFewModels, EmptySimilarities, InvalidTrim, UnknownMethod
├── WeightsError                        (weights_errors.py)
│   ├── InvalidWeightValue, InvalidWeightRange, UnknownWeightName, BlockCountMismatch, WeightsTextError
├── SafetyCheckFailed                   (safety_types.py)
├── PrecisionError                      (precision.py)
│   ├── PrecisionOverflow, Fp8NotAllowed, UnsupportedSource
├── SafetensorsPlanError                (io_write.py)
├── TensorStreamError                   (io_write.py)
└── InspectPathError                    (inspect/scan.py)

Outside the hierarchy: Cancelled(Exception) (jobs.py); plain ValueError for programming errors
(e.g. non-positive max_tensor_bytes).
```

Other code paths: `pydantic.ValidationError` is converted to `InvalidManifest` (manifest_files)
and to `LabelsError` (labels). The text of every typed error says what is wrong and what to do.

## External dependencies (from `pyproject.toml`)

- torch >= 2.9: `io_tensor_data.py`, `blockmap/norms.py`, `blockmap/info_out.py`, `lora_delta.py`, `lora_apply_tensors.py`, `lora_apply_rounding.py`, `lora_merge_factors.py`, `lora_merge_tensors.py` (and the M1 modules listed in INDEX.md).
- numpy >= 2.3.2: `blockmap/info_out.py` (imported at top level, to record its version in the info file).
- pydantic >= 2.14: `blockmap/labels.py`, `blockmap/info_out.py`, `arch/manifest_files.py` (the last one lazily).
- Standard library only elsewhere (`struct`, `json`, `csv`, `hashlib`, `secrets`, `unicodedata`, ...).

## Related areas

- [cli.md](cli.md): the command line that calls these operations.
- [tests.md](tests.md): tests for each package, synthetic models, real-file integration.
- [INDEX.md](INDEX.md): overview and dependency direction.
