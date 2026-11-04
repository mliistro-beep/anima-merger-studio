"""The file hashes of the block map: the streamed SHA-256 of `core.hashing`, under this name."""

# HashError is an AnimaMergerError, not a BlockMapError: the merge recipes hash files too, and
# the core must not import this package for it. Catch AnimaMergerError (or HashError) around it.
from anima_merger.core.hashing import CHUNK_BYTES, HashError, hash_files, sha256_of_file

__all__ = ["CHUNK_BYTES", "HashError", "hash_files", "sha256_of_file"]
