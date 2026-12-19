# LoRA Library

Browse your LoRA with their trigger words, tags and previews.

[User manual](index.md)

![The LoRA Library with a training selected](../../images/library.png)

## What it is for

The Library reads the LoRA folders you give it and lists each training once, with its epochs,
generation, trigger words, tags, training data and pictures. You can add your own type, tags
and notes. Copies of the same file in other folders are shown, not listed twice.

## Getting started, step by step

1. **Folders...**: add the folders where you keep your LoRAs.
2. **Scan**: the Library reads the files; the progress is in the [Queue](queue.md). Press it
   again after you add new LoRAs.
3. Search by name, trigger word, tag or note, or filter by type, generation and format.
4. Select a training. The **Epoch** list shows its files; **Use this epoch** chooses the one
   the Library shows. The tabs hold your data (**Type**, **Trigger words**, **Your tags**,
   **Note**, then **Save**) and what the file says (**General**, **Training**, **Epochs**,
   **Tags**, **Pictures**, **Civitai**).

From here a LoRA goes straight to the other pages: **Analyze**, **Remap...**,
**Try in Preview**, **Add to Compatibility**. **Keep only this epoch...** and
**Move to the trash...** clean a training folder; both ask before doing anything, and files go
to the trash, not away for good.

Civitai lookups are off until you turn them on in [Settings](settings.md), tab
*Library and Civitai*. The Library then asks Civitai about a file by its hash: no account is
needed.

## Options

<!-- generated: the options of the page, from the guide cards; do not edit by hand -->

### LoRA Library

*Command line:* `argument ACTION`

**What it does.** The Library lists the LoRA files of the folders you choose, one entry per training: the epochs of one training (same folder, same output name) are together, with the last epoch shown, or the one you chose. Your type, trigger words, tags and note are kept with them.

**Typical effect.** Only the header of each file and its small alpha tensors are read: no LoRA file is ever changed, moved or deleted. What the Library knows is in library.json in the data folder. Without an action the command shows the folders, how many trainings and files there are, and the data waiting for a file that is gone.

**When to use it.** Add the folders where you keep LoRAs (your trainings, the loras folder of Krita or ComfyUI), scan them, then find a LoRA by name, trigger word, tag or type instead of opening each file.

**Reliability.** certo

**Values:**

- **folders** (certo): Lists the folders of the Library; add DIR and remove DIR change them. Sub-folders and links to folders are included. Removing a folder takes its files out of the Library; your data on them stay, waiting.
- **scan** (certo): Reads the new and changed files. The first scan of a few hundred LoRAs takes about one minute; later ones read only what changed (seconds). Ctrl+C stops it and keeps what was read.
- **list** (certo): One line per training: type, generation, format, number of epochs, trigger words and folder. On the page the Search box finds words in names, trigger words, tags, type and note; Type, Generation, Format and Folder filter; Waiting data lists the data waiting for a file that is gone.
- **show** (certo): A training with its epochs and everything one of its files says: real name, generation, format, rank and alpha, text encoder part, dataset, tags of the captions, declared training settings, SHA-256 when known.
- **set** (certo): Writes your data on the training of a file. On the page: the Epoch drop-down (or the Epochs tab) picks the file; the tab Your data, the first one (Type; Trigger words, which replace the proposed words, and Use the proposed words to go back to them; Your tags; Note; then Save), Use this epoch to make that file the chosen epoch, Show the last epoch to forget it. With Only this file the data go on that file alone and win over those of its training.
- **forget** (certo): Forgets the data waiting for a file that is gone: on the page Forget for those selected in Waiting data, Forget all for every one. Data whose file is there are never touched.
- **import-labels** (certo): Takes the types of a labels file (a CSV with path,type,note and one row per folder, the file of the block map) for the trainings that have no type yet; the types you chose are kept.

<!-- end of the generated options -->
