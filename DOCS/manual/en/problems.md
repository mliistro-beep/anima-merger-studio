# Problems and what to do

The common errors, in plain words.

[User manual](index.md)

When a job cannot be done, the app says what is wrong and what you can do; the **?** beside the
message opens its card. A job that stops never leaves a half-written file: an output exists only
when it is complete. Here are the most common cases.

## The file is not accepted

- **"The file cannot be read as a model"**: the path is wrong, the file is not a
  `.safetensors` model, or it is damaged. Files in `.ckpt`, `.pt` or `.bin` are never opened,
  because they can run code. A ComfyUI *fp8 scaled* file is refused on purpose: use the
  unscaled version of the model.
- **"The file is not an Anima model this version can use"**: the file is another model (Flux,
  SDXL...), a LoRA where a checkpoint is asked for or the other way round, or an incomplete
  file. The [Analysis](analysis.md) page shows what a file is.
- **"The LoRA cannot be read"**: only plain low-rank LoRAs made for Anima are supported.
  LoHa, LoKr, DoRA and OFT are not.
- **"The file changed or a value could not be read"**: the file was still being copied or
  downloaded, or it is damaged. Wait until the copy ends, or download it again.

## The files do not fit together

- **Different generations**: checkpoints and LoRAs must be of the same generation of Anima
  (28, 40 or 52 blocks). A LoRA can be moved to a larger generation with
  [Convert and remap](convert.md), never to a smaller one. A checkpoint gets more blocks only
  by a merge with a larger checkpoint.
- **Block weights**: a weight that is not a number, a block the model does not have, or weights
  saved for another generation. Look at the value the message names: it is nearly always a typo.

## The output cannot be written

- No free space, a folder you cannot write in, or a file name that is too long. Choose another
  folder or a shorter name. Your source files are never overwritten: choose a new name for the
  output.

## The previews do not start

- Open [Runtime and models](runtime.md): the runtime, the text encoder or the VAE may be
  missing, or torch may not see the graphics card (**GPU check**).
- Not enough video memory: other programs may hold the graphics card. Close them, choose a
  smaller image, or use the low-memory profile.
- The [Queue](queue.md) page shows the log of the job: its last lines say why the script stopped.

## A job does not stop

- Cancelling takes a moment while the job cleans up. If the window says a job is still
  stopping, wait a minute. If a job never ends, end the `anima-merger` process from the task
  manager; a file ending in `.partial` is unfinished and can be deleted.

## The settings, the Library or the History cannot be read

- A damaged settings, Library or History file is never overwritten, because your notes and
  choices are in it. The message names the file: fix it by hand, or rename it to start again
  from empty.
