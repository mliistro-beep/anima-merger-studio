"""The help of the `models` command. No imports: building the parser must stay instant."""

MODELS_SUMMARY = "show, link or download the model files the previews need (text encoder, VAE)"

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
  anima-merger models download NAME    download the model NAME, for those who do not have it

A file is linked only if it is exactly the published one: the size is compared first, then the
SHA-256 of the whole content (a few seconds per GB). A file with another content is refused
whatever its name, because previews made with different text encoders or VAEs cannot be
compared. Only .safetensors files are accepted.

Afterwards the link is trusted while the file keeps its size and its modification time. If they
change, the model is shown as "to check again": run 'anima-merger models verify'. A file
replaced by another one of the same size and with the same modification time is not noticed
until the next verify.

Download. The app never downloads anything by itself: neither the setup nor a preview does.
'anima-merger models download NAME' fetches the file from huggingface.co (the repository
circlestone-labs/Anima, over https) into the folder models/ of the data folder, then links it.
The file gets its name only when its size and its SHA-256 are the expected ones; a file that
is already there is never replaced. If the download stops (the connection, Ctrl+C), run the
same command again: it goes on from where it stopped. It needs the free space of the file plus
a small margin. Use it only if you do not have the files: linking a copy costs no disk space.

Reliability: certain.
"""

MODELS_EXIT_CODES = """\
exit codes:
  0    the state was shown; the file was linked; the link was removed (or there was none); every
       linked file is the expected one; the model was downloaded and linked (or it was already
       linked)
  1    the settings file or the data folder cannot be used, the name is not a model, the file
       is not the expected one or cannot be read; with verify, at least one linked file is not
       the expected one (the links are kept); with download, the file could not be had (no
       connection, no space, a file of that name already there, not the expected content)
  2    wrong command line
  130  cancelled with Ctrl+C; nothing was saved (a download goes on at the next run)
"""
