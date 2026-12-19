# Runtime and models

What the previews need, and where to check it.

[User manual](index.md)

![The Runtime part of the window Runtime and models](../../images/runtime.png)

Merges, bakes, conversions and analyses need nothing more than the app. The previews also
need:

- **The runtime**: a Python environment with torch and sd-scripts, which the first start
  installs in `data`.
- **The text encoder and the VAE** of Anima (about 1.5 GB together).
- **An NVIDIA graphics card** with a driver of the 580 series or newer, and about 5.3 GB of
  video memory (1.3 GB with the low-memory profile, which uses more RAM instead).

## The window Runtime and models

Open it with **Runtime and models...** on the [Preview](preview.md) page or in
[Settings](settings.md), tab *Preview models*.

- **Runtime** shows the settings file, the data folder, the graphics card, the free space and
  whether a step of the installation is missing. **GPU check: passed** means torch sees the
  graphics card. If a step is missing, **Copy the command** copies the command that installs
  it, to paste into a terminal.
- **Models for the previews**: for the text encoder and the VAE, either **Download...** them
  from the Anima page on Hugging Face, or **Choose file...** if you already have them. Files
  found on the computer are proposed with **Use this**. A file is linked only after its
  SHA-256 is checked, so a wrong or damaged file is never used. **Unlink** forgets the link and
  leaves the file where it is.
- **Verify** checks the linked files again; **Read again** looks at the runtime and the files
  again after you changed something outside the app.
