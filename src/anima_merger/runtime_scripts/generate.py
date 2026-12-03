"""Generate one image with Anima (and optionally LoRAs), fitted to the free GPU memory.

Run as `python -m anima_merger.runtime_scripts.generate` by the Python of the runtime venv.
Models are loaded one at a time (text encoder, DiT, VAE) with the helpers of sd-scripts'
anima_minimal_inference; the sampler is ER-SDE or Euler (preview/samplers.py). LoRAs are fused
into the DiT weights by sd-scripts while it loads; PEFT LoRAs are renamed to kohya keys in
memory first (preview/lora_keys.py). The options, the choice of the memory profile and the
lines printed for the app are in preview/script_run.py.

sd-scripts builds the DiT with a fixed count of 28 blocks and refuses a file that has more:
here the count comes from the app, which read it from the file (`--blocks`), so the later
generations of Anima load too.

Ported from Anima LoRA Studio (runtime_scripts/generate.py).
"""

import argparse
import contextlib
import gc
import os
import sys
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import torch

from anima_merger.core.errors import AnimaMergerError
from anima_merger.preview.image_metadata import png_texts
from anima_merger.preview.lora_block_scale import (
    BlockScaleError,
    LoraBlockScaling,
    scale_lora_tensors,
)
from anima_merger.preview.lora_keys import kohya_names
from anima_merger.preview.merge_job import (
    MergeJob,
    MergeJobError,
    read_job_file,
    verify_job_stamps,
)
from anima_merger.preview.merge_source import MergeSourceError, open_merged
from anima_merger.preview.profile_choice import MIB, MemoryBudget, available_ram_mib
from anima_merger.preview.request import MAX_TEXT_TOKENS
from anima_merger.preview.samplers import (
    comfy_noise_generator,
    denoiser_from_velocity,
    er_sde,
    euler,
    flow_sigmas,
)
from anima_merger.preview.script_run import (
    EXIT_FAILED,
    PARTIAL_SUFFIX,
    ImageExists,
    PartialExists,
    Profile,
    create_partial,
    give_name,
    parse_options,
    parse_profiles,
    partial_path,
    report_loras,
    try_profiles,
)

LATENT_SCALE = 8
MEMINFO = "/proc/meminfo"
MAX_ERROR_CHARS = 600


def say(kind: str, text: str) -> None:
    print(f"{kind}: {text}", flush=True)  # noqa: T201 - the script reports through stdout


def inference_args(ami: Any, options: argparse.Namespace, profile: Profile) -> Any:
    """anima_minimal_inference's own argument namespace for this profile."""
    argv = [
        "--dit", options.dit, "--vae", options.vae, "--text_encoder", options.qwen3,
        # One item each: as two, argparse takes a prompt starting with "-" for an option.
        f"--prompt={options.prompt}", f"--negative_prompt={options.negative_prompt}",
        "--image_size", str(profile.height), str(profile.width),
        "--infer_steps", str(options.steps), "--guidance_scale", str(options.cfg),
        "--flow_shift", str(options.flow_shift), "--seed", str(options.seed),
        "--save_path", str(Path(options.output).parent),
    ]  # fmt: skip
    if options.loras:
        argv += ["--lora_weight", *(path for path, _ in options.loras)]
        argv += ["--lora_multiplier", *(str(strength) for _, strength in options.loras)]
    if profile.text_encoder_cpu:
        argv.append("--text_encoder_cpu")
    saved, sys.argv = sys.argv, ["anima_minimal_inference.py", *argv]
    try:
        return ami.parse_args()
    finally:
        sys.argv = saved


def set_strategies(options: argparse.Namespace) -> None:
    from library import strategy_anima, strategy_base  # type: ignore[import-not-found]

    tokenize = strategy_anima.AnimaTokenizeStrategy(
        qwen3_path=options.qwen3, t5_tokenizer_path=None, qwen3_max_length=MAX_TEXT_TOKENS,
        t5_max_length=MAX_TEXT_TOKENS,
    )  # fmt: skip
    strategy_base.TokenizeStrategy.set_strategy(tokenize)
    strategy_base.TextEncodingStrategy.set_strategy(strategy_anima.AnimaTextEncodingStrategy())


def encode_texts(
    ami: Any, args: Any, device: torch.device, texts: Sequence[str]
) -> dict[str, list[torch.Tensor]]:
    """Raw text encoder outputs for each of `texts`, kept on the CPU; the encoder is loaded once."""
    from library import strategy_base

    te_device = torch.device("cpu") if args.text_encoder_cpu else device
    no_lora = argparse.Namespace(**{**vars(args), "lora_weight": None})
    text_encoder = ami.load_text_encoder(no_lora, dtype=torch.bfloat16, device=te_device)
    tokenize = strategy_base.TokenizeStrategy.get_strategy()
    encode = strategy_base.TextEncodingStrategy.get_strategy()
    embeds = {}
    with torch.no_grad():
        for text in texts:
            tokens = tokenize.tokenize(ami.process_escape(text))
            embed = encode.encode_tokens(tokenize, [text_encoder], tokens)
            embeds[text] = [part.cpu() for part in embed]
    del text_encoder
    free(device)
    return embeds


def _encode_prompts(ami: Any, args: Any, device: torch.device) -> list[list[torch.Tensor]]:
    """Raw text encoder outputs for the prompt and the negative prompt, kept on the CPU."""
    embeds = encode_texts(ami, args, device, (args.prompt, args.negative_prompt))
    return [embeds[args.prompt], embeds[args.negative_prompt]]


@contextlib.contextmanager
def _peft_loras_renamed(ami: Any) -> Iterator[None]:
    """sd-scripts reads each LoRA with its module's load_file and keeps only kohya keys: while
    the DiT loads, that function also renames PEFT keys. Other files are as read."""
    original = ami.load_file

    def load(path: Any, *args: Any, **kwargs: Any) -> Any:
        tensors = original(path, *args, **kwargs)
        names = kohya_names(tensors)
        return {names.get(key, key): value for key, value in tensors.items()} if names else tensors

    ami.load_file = load
    try:
        yield
    finally:
        ami.load_file = original


_SCALE_NOT_READ = (
    "the LoRA {name} was read {count} times instead of once while the model loaded, so its block "
    "scale was not applied and the image would not be the one asked for. No image was made. If "
    "the LoRA is used at a strength of 0 it may not be read at all (probabile): use another "
    "strength, since the scale of the blocks of a LoRA at strength 0 would change nothing. "
    "Otherwise run 'anima-merger setup --check' and report it"
)


@contextlib.contextmanager
def _lora_blocks_scaled(ami: Any, scalings: Sequence[LoraBlockScaling]) -> Iterator[None]:
    """While the DiT loads, each LoRA of `scalings` is read with the `lora_up` of its chosen
    blocks multiplied by its value (`preview/lora_block_scale.py`): the same as a strength of
    its own for those blocks. It runs after the renaming of PEFT keys, so it is entered after
    `_peft_loras_renamed`. A LoRA that is read other than once, or that has no weights in a
    chosen block, is an error, never an image of the unscaled LoRA."""
    if not scalings:
        yield
        return
    original = ami.load_file
    by_path = {scaling.path: scaling for scaling in scalings}
    reads = dict.fromkeys(by_path, 0)

    def load(path: Any, *args: Any, **kwargs: Any) -> Any:
        tensors = original(path, *args, **kwargs)
        scaling = by_path.get(str(path))
        if scaling is None:
            return tensors
        reads[scaling.path] += 1
        return scale_lora_tensors(tensors, scaling)

    ami.load_file = load
    try:
        yield
    finally:
        ami.load_file = original
    # Only on a normal exit, on purpose: when the load itself raised, that error is the one to
    # show, and the counts of a load that stopped half way would say nothing.
    for path, count in reads.items():
        if count != 1:
            raise BlockScaleError(_SCALE_NOT_READ.format(name=Path(path).name, count=count))


@contextlib.contextmanager
def _block_count(blocks: int) -> Iterator[None]:
    """While the DiT loads, sd-scripts builds it with `blocks` blocks instead of its fixed 28."""
    from library import anima_models

    original = anima_models.Anima

    def build(**config: Any) -> Any:
        return original(**{**config, "num_blocks": blocks})

    anima_models.Anima = build
    try:
        yield
    finally:
        anima_models.Anima = original


_NOT_APPLIED = (
    "the temporary merge was not applied: sd-scripts opened the model file {count} times instead "
    "of once, so it did not read the model the expected way and the image would not be of the "
    "merge. No image was made. Run 'anima-merger setup --check' and report it; meanwhile save the "
    "merge with 'anima-merger merge ... --out FILE' and use --model FILE"
)


def _say_merge(done: int, total: int) -> None:
    say("MERGE", f"{done}/{total}")


@contextlib.contextmanager
def _merged_weights(job: MergeJob | None, dit: str) -> Iterator[None]:
    """With a temporary merge, the file of the DiT that sd-scripts opens is the merge of the
    sources of `job`: its reader (`library.lora_utils.MemoryEfficientSafeOpen`) is replaced by one
    that serves the merged tensors one at a time (`preview/merge_source.py`); any other file is
    read as before. The design depends on sd-scripts opening the DiT through that module name
    (`load_safetensors_with_fp8_optimization_and_hook`, at the pinned commit), as the hooks above
    depend on the others; the real runs of M3.6 are what proves it. The sources are compared with
    their stamps of the start right before the merge, the model file is never expanded as a part of
    a split model, and a load that ends without having read the merge exactly once is an error,
    never an image of plain model A."""
    if job is None:
        yield
        return
    from library import lora_utils

    original = lora_utils.MemoryEfficientSafeOpen
    original_split = lora_utils.get_split_weight_filenames
    served = [0]

    def open_file(filename: Any, *args: Any, **kwargs: Any) -> Any:
        if str(filename) == dit:
            verify_job_stamps(job)  # still the files of the start, right before the merge
            served[0] += 1
            return open_merged(job, _say_merge)
        return original(filename, *args, **kwargs)

    def split_names(model_file: Any) -> Any:
        # a name like `x-00001-of-00002.safetensors` would be expanded into other files, which
        # are not the merge: the file of model A is always one file
        return None if str(model_file) == dit else original_split(model_file)

    lora_utils.MemoryEfficientSafeOpen = open_file
    lora_utils.get_split_weight_filenames = split_names
    try:
        yield
    finally:
        lora_utils.MemoryEfficientSafeOpen = original
        lora_utils.get_split_weight_filenames = original_split
    if served[0] != 1:  # a clean load that did not read the merge once would be plain model A
        raise MergeSourceError(_NOT_APPLIED.format(count=served[0]))


def load_dit(
    ami: Any, args: Any, options: argparse.Namespace, profile: Profile, device: torch.device
) -> Any:
    with (
        _peft_loras_renamed(ami),
        _lora_blocks_scaled(ami, options.block_scalings),
        _block_count(options.blocks),
        _merged_weights(options.merge, options.dit),
    ):
        if not profile.blocks_to_swap:
            return ami.load_dit_model(args, device, torch.bfloat16)
        dit = ami.load_dit_model(args, torch.device("cpu"), torch.bfloat16)
    dit.enable_block_swap(profile.blocks_to_swap, device)
    dit.move_to_device_except_swap_blocks(device)
    dit.switch_block_swap_for_inference()
    return dit


def cross_attention(dit: Any, embed: list[torch.Tensor], device: torch.device) -> torch.Tensor:
    with torch.no_grad():
        crossattn = dit._preprocess_text_embeds(
            source_hidden_states=embed[0].to(device),
            target_input_ids=embed[2].to(device),
            target_attention_mask=embed[3].to(device),
            source_attention_mask=embed[1].to(device),
        )
    crossattn[~embed[3].to(device).bool()] = 0
    result: torch.Tensor = crossattn.to(torch.bfloat16)
    return result


def sample(
    ami: Any,
    dit: Any,
    options: argparse.Namespace,
    profile: Profile,
    conds: tuple[torch.Tensor, torch.Tensor],
    device: torch.device,
) -> torch.Tensor:
    positive, negative = conds
    shape = (
        1,
        dit.LATENT_CHANNELS,
        1,
        profile.height // LATENT_SCALE,
        profile.width // LATENT_SCALE,
    )
    seed_generator = torch.Generator(device="cpu").manual_seed(options.seed)
    # float32 noise drawn on the CPU, as ComfyUI does: the same seed, the same image
    latents = ami.randn_tensor(shape, generator=seed_generator, device=device, dtype=torch.float32)
    padding_mask = torch.zeros(1, 1, shape[-2], shape[-1], dtype=torch.bfloat16, device=device)
    use_cfg = options.cfg != 1.0
    done = [0]

    def velocity(x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        model_input = x.to(torch.bfloat16)
        t = sigma.to(device, torch.bfloat16).reshape(1)
        with torch.no_grad():
            prediction: torch.Tensor = dit(model_input, t, positive, padding_mask=padding_mask)
            prediction = prediction.float()
            if use_cfg:
                unconditional = dit(model_input, t, negative, padding_mask=padding_mask).float()
                prediction = unconditional + options.cfg * (prediction - unconditional)
        done[0] += 1
        say("STEP", f"{done[0]}/{options.steps}")
        return prediction

    sigmas = flow_sigmas(options.steps, options.flow_shift, device)
    if options.sampler == "euler":
        return euler(velocity, latents, sigmas).to(torch.bfloat16)
    noise_generator = comfy_noise_generator(options.seed, device)
    denoise = denoiser_from_velocity(velocity)
    image = er_sde(denoise, latents, sigmas, noise_generator, flow_shift=options.flow_shift)
    return image.to(torch.bfloat16)


def save(
    pixels: torch.Tensor, output: Path, texts: dict[str, str], *, name_partial: bool = False
) -> None:
    """Write the PNG next to its place, then give it its name; an image that is already there
    is never replaced (ImageExists, the new one stays as `<name>.partial`). A grid makes many
    images, so with `name_partial` the PARTIAL line says which file it created."""
    from PIL import Image  # type: ignore[import-not-found]
    from PIL.PngImagePlugin import PngInfo  # type: ignore[import-not-found]

    image = ((torch.clamp(pixels, -1.0, 1.0) + 1.0) * 127.5).to(torch.uint8).cpu().numpy()
    output.parent.mkdir(parents=True, exist_ok=True)
    info = PngInfo()
    for key, text in texts.items():
        info.add_itxt(key, text)  # iTXt: UTF-8, prompts may hold any character
    partial = partial_path(output)
    with create_partial(partial) as handle:  # new file or PartialExists; never followed
        # from now on the app may delete it
        say("PARTIAL", f"created {partial}" if name_partial else "created")
        Image.fromarray(image.transpose(1, 2, 0)).save(handle, format="PNG", pnginfo=info)
    try:
        give_name(partial, output)
    except ImageExists:
        say("KEPT", str(partial))  # the image is complete: the app must not delete it
        raise


def free(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def load_vae(args: Any, profile: Profile) -> Any:
    """The VAE on the CPU; decode_latent moves it to the GPU. Tiles (256 px, sd-scripts'
    default) keep the decode memory small whatever the image size."""
    from library import anima_train_utils

    vae = anima_train_utils.load_qwen_image_vae(args, device="cpu", disable_mmap=True)
    vae.to(torch.bfloat16).eval()
    if profile.vae_tiling:
        vae.enable_tiling()
    return vae


def generate(ami: Any, options: argparse.Namespace, profile: Profile, device: torch.device) -> None:
    args = inference_args(ami, options, profile)
    embeds = _encode_prompts(ami, args, device)
    dit = load_dit(ami, args, options, profile, device)
    conds = (cross_attention(dit, embeds[0], device), cross_attention(dit, embeds[1], device))
    latents = sample(ami, dit, options, profile, conds, device)
    del dit, conds
    free(device)
    vae = load_vae(args, profile)
    texts = png_texts(options.png_parameters, options.png_settings)
    save(ami.decode_latent(vae, latents, device), Path(options.output), texts)
    del vae
    free(device)


def free_mib(device: torch.device) -> int | None:
    if device.type != "cuda":
        return None
    free, _total = torch.cuda.mem_get_info(device)
    return free // MIB


def system_ram_mib() -> int | None:
    try:
        return available_ram_mib(Path(MEMINFO).read_text(encoding="ascii"))
    except (OSError, UnicodeDecodeError):  # not Linux, or no /proc
        return None


def run(ami: Any, options: argparse.Namespace, profiles: tuple[Profile, ...]) -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    budget = MemoryBudget(
        free_vram_mib=free_mib(device),
        vram_margin_mib=options.margin_mib,
        available_ram_mib=system_ram_mib(),
        ram_margin_mib=options.ram_margin_mib,
    )
    set_strategies(options)

    def attempt(profile: Profile) -> bool:
        failed = False
        try:
            generate(ami, options, profile, device)
        except torch.OutOfMemoryError:
            failed = True
        if failed:
            free(device)  # outside the except block, so the error's tensors can be released
            return False
        say("IMAGE", options.output)
        return True

    return try_profiles(profiles, budget, attempt, say, sys.platform)


def _exists(output: str) -> str:
    return f"There is already a file named {output}: it was not replaced."


def _taken_meanwhile(output: str) -> str:
    return (
        f"The image was made, but a file named {output} appeared meanwhile and was not "
        f"replaced. The image is kept as {output}{PARTIAL_SUFFIX}"
    )


def _partial_exists(output: str) -> str:
    return (
        f"There is already a file or link named {output}{PARTIAL_SUFFIX}: it was left as it is "
        "and nothing was written. Delete it if it is not needed, or choose another name"
    )


def _job_does_not_match(job: MergeJob, options: argparse.Namespace) -> str:
    return (
        f"The merge request does not match the command: it is for the checkpoint {job.sources[0]} "
        f"with {job.blocks} blocks, and the script was given {options.dit} with {options.blocks} "
        "blocks. Run the command again"
    )


_OUT_OF_RAM = "Not enough RAM for the generation. Close other programs and run the command again"
_OUT_OF_RAM_MERGE = (
    "Not enough RAM for the temporary merge. Close other programs, or save the merged model "
    "with 'anima-merger merge ... --out FILE' (the line printed above shows it ready) and use "
    "--model FILE in place of --merge"
)


def _failure_prefix(merging: bool) -> str:
    return "The temporary merge failed" if merging else "The generation failed"


def _read_merge(options: argparse.Namespace) -> bool:
    """Read the file of the merge, when there is one; False (the error said) when it cannot be
    used. Done before anything is loaded."""
    if options.merge_job is None:
        return True
    try:
        job = read_job_file(options.merge_job)
    except MergeJobError as error:
        say("ERROR", " ".join(str(error).split())[:MAX_ERROR_CHARS])
        return False
    if str(job.sources[0]) != options.dit or job.blocks != options.blocks:
        say("ERROR", _job_does_not_match(job, options))
        return False
    try:
        verify_job_stamps(job)
    except MergeJobError as error:
        say("ERROR", " ".join(str(error).split())[:MAX_ERROR_CHARS])
        return False
    options.merge = job
    return True


def main() -> int:
    options = parse_options(sys.argv[1:])
    try:
        profiles = parse_profiles(options.profiles)
    except ValueError as error:
        say("ERROR", str(error))
        return EXIT_FAILED
    if not profiles:
        say("ERROR", "No memory profile given.")
        return EXIT_FAILED
    if os.path.lexists(options.output):  # said now, not after the whole generation
        say("ERROR", _exists(options.output))
        return EXIT_FAILED
    if not _read_merge(options) or not report_loras(options.loras, say):
        return EXIT_FAILED
    sys.path.insert(0, options.sd_scripts)
    import anima_minimal_inference as ami  # type: ignore[import-not-found]

    return guarded_run(
        lambda: run(ami, options, profiles),
        output=lambda: options.output,
        merging=options.merge is not None,
    )


def guarded_run(call: Callable[[], int], *, output: Callable[[], str], merging: bool) -> int:
    """`call()`, with the expected failures of the generation as an ERROR line and exit code 1;
    `output()` is the image being made when it failed (a grid makes many)."""
    try:
        return call()
    except ImageExists:  # the name was taken while the image was being made
        say("ERROR", _taken_meanwhile(output()))
    except PartialExists:
        say("ERROR", _partial_exists(output()))
    except AnimaMergerError as error:  # the temporary merge: a source changed, a check of merge
        text = " ".join(str(error).split())[:MAX_ERROR_CHARS]
        say("ERROR", f"{_failure_prefix(merging)}: {text}")
    except MemoryError:  # the RAM ran out while a model was being made or loaded
        say("ERROR", _OUT_OF_RAM_MERGE if merging else _OUT_OF_RAM)
    except (RuntimeError, OSError) as error:  # a file sd-scripts cannot load, a full disk
        text = " ".join(str(error).split())[:MAX_ERROR_CHARS]
        say("ERROR", f"The generation failed ({type(error).__name__}): {text}")
    return EXIT_FAILED


if __name__ == "__main__":
    sys.exit(main())
