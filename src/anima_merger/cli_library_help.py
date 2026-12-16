"""The help of the `library` command. No imports: building the parser must stay instant."""

LIBRARY_SUMMARY = "the LoRA Library: your LoRA files with their trainings, epochs, types and notes"

LIBRARY_DESCRIPTION = """\
The Library lists the LoRA files in the folders you choose, grouped by training: the epochs of
one training (same folder, same output name) are one entry, with the last epoch shown, or the
one you chose. It reads only the header of each file and the small alpha tensors; it never
changes, moves or deletes a LoRA file. What it knows is kept in library.json in the data folder.

  anima-merger library                      the folders, how many trainings and files, and
                                            the data waiting for a file that moved
  anima-merger library folders              list the folders of the Library
  anima-merger library folders add DIR      add a folder (sub-folders and links to folders
                                            included)
  anima-merger library folders remove DIR   remove a folder (its files leave the Library, your
                                            data stay, waiting)
  anima-merger library scan                 read the new and changed files; the first scan of
                                            a few hundred files takes about a minute, later
                                            ones read only what changed. Ctrl+C stops it and
                                            keeps what was read
  anima-merger library list [filters]       one line per training
  anima-merger library show FILE            a training and the facts of one of its files
  anima-merger library set FILE [changes]   write your data on the training of FILE (or on
                                            FILE only, with --only-this-file)
  anima-merger library forget PLACE | --all forget data waiting for a file that is gone
  anima-merger library import-labels CSV    take the types of a labels file (path,type,note,
                                            one row per folder) for the trainings without one
  anima-merger library civitai-site [CHOICE] show or choose the Civitai sites (off, com, red,
                                            both); off until you choose
  anima-merger library civitai FILE | --all look the files up on Civitai by SHA-256

What the Library shows, and how sure it is:
- format (kohya or PEFT), ranks, alphas, text encoder part: read from the file (certain);
- generation (28, 40 or 52 blocks): given, or written by this app when it remapped the file
  (certain), else the smallest generation that holds the blocks of the file (to verify on
  Anima: a LoRA made for a larger model that touches only low blocks looks smaller);
- real name (modelspec.title), training name, epoch, settings, tags of the captions: what the
  training tool wrote in the file (probable: a tool can write anything, and the output name has
  been seen to be wrong);
- proposed trigger words: tags found in almost every caption that also appear in the name of
  the file, of the training or of a dataset folder (probable: nothing in a file says which word
  the author meant, and a LoRA can have none). Words you write replace them;
- type (character, style, concept, detail, other), your tags and your note: yours; the app
  never guesses a type.

Your data and moved files. When you first write something on a training (or on one file), the
app keeps the SHA-256 of one of its files. If you move or rename the folder, the next scan finds
that file again by its content and your data follow it (certain); only files of the same size
are read for this, and a file rewritten in place (same name, another date) is anchored again.
Data whose file is gone wait until it comes back or you forget them. An identical copy of a file
(a backup) has the same content: if the original is missing, the data can go to the copy.

A file whose name has control or invisible characters (often left by a bad unzip) cannot be
kept: the scan names it, and you rename it. A file made by this app (remapped, resized, merged,
fixed) is an entry of its own, not one more epoch of its source.
"""

LIBRARY_EXIT_CODES = """\
exit codes:
  0    done; also when some files could not be read as a LoRA (they are listed with their
       problem) or a folder of the Library is missing (it is named)
  1    the settings, the data folder or library.json cannot be used, a folder or a file you
       gave is not valid or not in the Library, a value you gave is not accepted
  2    wrong command line
  130  cancelled with Ctrl+C; a scan saves what it had read, other changes are not saved
"""

SET_DESCRIPTION = """\
Write your data on the training of FILE: every epoch of it shares them. With --only-this-file
they go on FILE alone and win over those of its training, field by field (for example a note
on the best epoch). A field you do not name is left as it is; an empty text clears it. The
chosen epoch and the cover always belong to the training.
"""
TYPE_HELP = "character, style, concept, detail or other; 'none' clears it"
TRIGGERS_HELP = (
    "the words that call the LoRA in a prompt, separated by commas; they replace the proposed "
    "ones (an empty text means: no trigger word)"
)
PROPOSED_HELP = "forget your trigger words and use those proposed from the file again"
TAGS_HELP = "your own tags, separated by commas, to find the training later; empty clears them"
NOTE_HELP = "a note of yours; empty clears it"
ONLY_FILE_HELP = "write on FILE only, not on its whole training"
CHOSEN_HELP = (
    "make FILE the chosen epoch of its training: the Library shows it and the other pages use it"
)
NO_CHOSEN_HELP = "forget the chosen epoch: the last epoch is shown again"
COVER_HELP = (
    "make PICTURE the cover of the training: one of the pictures 'show' lists for it (found by "
    "'scan')"
)
NO_COVER_HELP = "forget the cover chosen: the best picture found is shown again"

LIST_SEARCH_HELP = (
    "words to find (all of them, case ignored) in the names, trigger words, tags, type and note"
)
LIST_TYPE_HELP = "only trainings of this type; 'none' for those without a type"
LIST_BLOCKS_HELP = "only trainings for this generation: 28, 40 or 52 blocks"
LIST_FORMAT_HELP = "only trainings in this file format: kohya or peft"
LIST_FOLDER_HELP = "only trainings in this folder or below it"
LIST_MISSING_HELP = "list the data waiting for a file that is gone, instead of the trainings"

FORGET_HELP = (
    "forget the waiting data of the trainings and files in this folder (or of this file). "
    "Data whose file is there are never touched"
)
FORGET_ALL_HELP = (
    "forget every waiting record. A drive that is not connected makes all its trainings wait: "
    "connect it and scan before forgetting"
)
IMPORT_HELP = (
    "the labels file: a CSV with the header path,type,note and one row per folder (the file "
    "the block map uses). Types you already chose are kept"
)

CIVITAI_DESCRIPTION = """\
Looks the file up on Civitai by its SHA-256: the model and version that have this very file, its
creator, base model, trigger words and tags, and the link to its page (certain when found: the
same file). Only the SHA-256 is sent, to the sites chosen with 'library civitai-site'. Answers
are kept in the Library, a "not found" too (per site), so a file is not asked again unless
--refresh. Up to 4 images of a found file are downloaded, within the level chosen with 'library
civitai-images' (PG-13 at first), into the data folder of the app, never beside your models;
--no-images skips them this time. With --all, every LoRA of the Library (not those made by this
app) is looked up, one request a second; Ctrl+C stops and keeps the answers received.

civitai.red shows models that civitai.com may hide, not only adult ones: 'both' asks .com first,
then .red for the files .com does not have."""

CIVITAI_ALL_HELP = "every LoRA of the Library, not only one file"
CIVITAI_REFRESH_HELP = "ask again even the files already looked up"
CIVITAI_SITE_HELP = (
    "the sites to ask this time instead of the choice of 'library civitai-site' (Civitai "
    "must be on: this does not turn it on)"
)
CIVITAI_SITE_DESCRIPTION = """\
Shows the Civitai sites the Library may ask, or chooses them: off (nothing is ever sent, the
default), com (civitai.com), red (civitai.red, which shows models civitai.com may hide) or both
(.com first, then .red). The same choice is in the Settings of the window."""
CIVITAI_NO_IMAGES_HELP = "do not download the images of Civitai this time"
CIVITAI_IMAGES_DESCRIPTION = """\
Shows or chooses what 'library civitai' does with the images of Civitai: on (the default) or off,
and the highest level downloaded (PG, PG-13, R, X, XXX; PG-13 at first). The level is the one
Civitai gives each image. Up to 4 images of a found file are kept, at most 10 MB each, only PNG,
JPEG or WebP, in the data folder of the app. R, X and XXX show adult content: they need --adult,
only if you are an adult. Lowering the limit, or --no-adult, deletes at once the images above
it. The same choices are in the Settings of the window."""
CIVITAI_IMAGES_LIMIT_HELP = "the highest level of the images downloaded"
CIVITAI_ADULT_HELP = "unlock R, X and XXX (adult content: only if you are an adult)"
CIVITAI_NO_ADULT_HELP = "lock R, X and XXX again: a higher limit goes back to PG-13"
