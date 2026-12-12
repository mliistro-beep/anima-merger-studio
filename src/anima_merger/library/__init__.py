"""The LoRA Library: an index of the LoRA files in the folders the user chose (no Qt, no torch).

What a file says about itself is read from its header (`facts`), grouped into trainings with
their epochs (`runs`), and kept in `library.json` in the data folder (`index_file`) with what the
user wrote (type, trigger words, tags, note, chosen epoch). A scan never overwrites what the user
wrote; when a file moves, its data follow it by SHA-256 (`moves`).
"""
