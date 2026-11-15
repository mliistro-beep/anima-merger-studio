"""The help of the `models` command. No imports: building the parser must stay instant."""

MODELS_SUMMARY = "show and link the model files the previews need (text encoder, VAE)"

MODELS_DESCRIPTION = """\
A preview needs, besides the checkpoint you are working on, two files that are always the same:
the text encoder Qwen3 0.6B (1.2 GB) and the VAE (254 MB). If you already have them (ComfyUI,
Krita AI Diffusion and Anima LoRA Studio use the same files) link them: the app uses them from
where they are, without copying or changing them.

  anima-merger models                  show the state of each model and the files found in the
                                       usual folders, with the command that links each one
  anima-merger models link NAME FILE   check that FILE is the model NAME and remember it
  anima-merger models unlink NAME      forget the link (the file is not touched)
  anima-merger models verify           read the linked files again and check their content

A file is linked only if it is exactly the published one: the size is compared first, then the
SHA-256 of the whole content (a few seconds per GB). A file with another content is refused
whatever its name, because previews made with different text encoders or VAEs cannot be
compared. Only .safetensors files are accepted.

Afterwards the link is trusted while the file keeps its size and its modification time. If they
change, the model is shown as "to check again": run 'anima-merger models verify'. A file
replaced by another one of the same size and with the same modification time is not noticed
until the next verify.

Reliability: certain.
"""

MODELS_EXIT_CODES = """\
exit codes:
  0    the state was shown; the file was linked; the link was removed (or there was none); every
       linked file is the expected one
  1    the settings file or the data folder cannot be used, the name is not a model, the file
       is not the expected one or cannot be read; with verify, at least one linked file is not
       the expected one (the links are kept)
  2    wrong command line
  130  cancelled with Ctrl+C; nothing was saved
"""
