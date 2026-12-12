"""The help of the `history` command. No imports: building the parser must stay instant."""

# The commands the History records (`cli_history_record`): the operations, analyses included.
# Not the window, nor the commands that only show or set things up (inspect, recipe, setup,
# models, library, history).
RECORDED_COMMANDS = (
    "merge",
    "bake",
    "lora-merge",
    "lora-resize",
    "extract",
    "convert",
    "remap",
    "compat",
    "compat-fix",
    "analyze",
    "compare",
    "blockmap",
    "generate",
    "grid",
    "blocks",
    "explore",
)

HISTORY_SUMMARY = "the History: the operations the app ran, how they ended and what they wrote"

HISTORY_DESCRIPTION = """\
The History lists the operations the app ran, from the window or from the terminal: merge,
bake, lora-merge, lora-resize, extract, convert, remap, compat, compat-fix, analyze, compare,
blockmap, generate, grid, blocks and explore. Each one is recorded when it ends, finished,
failed or cancelled, with its command line, the folder it ran in, when it started and how long
it took, the files it wrote and the models it read. A --check run (it writes nothing) and the
commands that only show or set things up (inspect, recipe, setup, models, library, history)
are not recorded.

  anima-merger history                     the newest 20 entries
  anima-merger history list [filters]      the entries, newest first (--limit 0: all of them)
  anima-merger history search TEXT         the entries that hold TEXT (case ignored) in the
                                           command line, a path, a hash or the error
  anima-merger history show ID             everything about one entry; the first characters
                                           of the id are enough when only one entry starts
                                           with them
  anima-merger history add FILE...         add files made before the History, or by other
                                           programs: a .safetensors with a recipe of this
                                           app, or a .png with the settings of this app or
                                           of A1111 / Forge

A file added is an entry marked "added": no command ran, its start is the time of the file and
its duration is not known. A model gives the operation of its recipe and the models it names,
found by SHA-256 (certain) or by name (probable) in the LoRA Library and in its own folder; a
picture is a 'generate' entry with the checkpoint and LoRAs it names, found the same way. A
model not found is left out. A file already in the History (same path and size) is not added
twice. A .safetensors without a recipe of this app (downloaded, or made by another program) is
refused: the History cannot say how it was made.

How sure it is:
- the command line, the outcome, the times and the files written: recorded by the command
  itself when it ended (certain);
- the SHA-256 of a model it read: taken from the recipe the app stored in the file it wrote
  (certain for that file); a run that wrote no model with a recipe (failed, cancelled, a
  preview, an analysis) lists its models by path only, with the SHA-256 "not known";
- the files themselves may have been moved or deleted since: the History never checks them
  and never touches them.

The History is kept in history.jsonl in the data folder, private to you: it holds full paths,
so it is never put into a file the app shares (models and images keep only file names). The
newest 10,000 entries are kept. If the file cannot be written the operation still runs and a
warning says so; lines that cannot be read are skipped and counted.
"""

HISTORY_EXIT_CODES = """\
exit codes:
  0    done (also when some lines of the History file could not be read: they are counted)
  1    the settings, the data folder or history.jsonl cannot be used, no entry has the id
       you gave, or a file given to 'add' could not be added (the others are added)
  2    wrong command line
  130  cancelled with Ctrl+C
"""

LIMIT_HELP = "how many entries to show, newest first (default 20; 0: all of them)"
OUTCOME_HELP = "only the entries that ended this way"
COMMAND_HELP = "only the entries of this command"
SEARCH_HELP = "only the entries that hold this text (case ignored)"
SEARCH_TEXT_HELP = "the text to look for in the command line, the paths, the hashes, the error"
SHOW_ID_HELP = "the id of the entry (from 'history list'), or its first characters"

ADD_SUMMARY = "add files made before the History, or by other programs"
ADD_FILES_HELP = "a .safetensors with a recipe of this app, or a .png with settings"
