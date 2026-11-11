"""One progress line for the parts of a merge: hashes, the first pass of cosine, the writing.

All three count bytes, so one bar can span them and never goes back: the hashes count the size of
the source files, the first pass counts the bytes of A's tensors it reads, the writing counts the
data bytes of the output. The total is known before the first byte, so it never changes.
"""

from anima_merger.core.jobs import ProgressFn


class MergeProgress:
    """Maps the progress of each part onto one `(done, total)` line; holds only its offsets."""

    def __init__(
        self,
        progress: ProgressFn | None,
        hash_sizes: tuple[int, ...],
        scan_bytes: int,
        write_bytes: int,
    ) -> None:
        self._progress = progress
        self._hash_sizes = tuple(hash_sizes)
        self._scan_start = sum(self._hash_sizes)
        self._write_start = self._scan_start + scan_bytes
        self._write_span = write_bytes
        self.total = self._write_start + write_bytes

    def _report(self, done: int) -> None:
        if self._progress is not None:
            self._progress(done, self.total)

    def hashed(self, bytes_done: int, bytes_total: int) -> None:
        """Progress of `hash_files` (its `byte_progress`): the bytes hashed so far."""
        self._report(bytes_done)

    def scanned(self, bytes_done: int) -> None:
        self._report(self._scan_start + bytes_done)

    def written(self, bytes_done: int, bytes_total: int) -> None:
        """Progress of `write_safetensors`. The writer's total may be below the `write_bytes` the
        meter was made with (ranks chosen by a rule are known only after the scan): the writing
        is then spread over the span that was reserved for it."""
        self._report(self._write_start + bytes_done * self._write_span // max(bytes_total, 1))
