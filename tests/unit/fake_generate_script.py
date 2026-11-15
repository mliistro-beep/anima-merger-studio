"""A stand-in for the generation script: it prints the lines of the real one, with no torch.

Started as `python fake_generate_script.py MODE OUTPUT`; the mode says what it does.
"""

import os
import signal
import sys
import time
from pathlib import Path


def say(text: str) -> None:
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


def main() -> int:
    mode, output = sys.argv[1], Path(sys.argv[2])
    say("INFO: 11000 MiB of GPU memory free, 12000 MiB of RAM available")
    say("PROFILE: standard")
    if mode == "ok":
        sys.stderr.write("a line of stderr\n")
        sys.stderr.flush()
        for done in (1, 2):
            say(f"STEP: {done}/2")
        output.with_name(output.name + ".partial").write_bytes(b"png")
        output.with_name(output.name + ".partial").rename(output)
        say(f"IMAGE: {output}")
        return 0
    if mode == "kept":  # the image is finished and its name was taken meanwhile
        partial = output.with_name(output.name + ".partial")
        output.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        say("PARTIAL: created")
        os.write(descriptor, b"finished image")
        os.close(descriptor)
        output.write_bytes(b"theirs")
        say(f"KEPT: {partial}")
        say(f"ERROR: The image was made, but a file named {output} appeared meanwhile")
        return 1
    if mode == "error":
        say("ERROR: Out of GPU memory even with the lightest profile.")
        return 3
    if mode == "silent-death":
        say("not a protocol line")
        return 7
    if mode == "stubborn":  # ignores the request to end and waits for the kill
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        output.with_name(output.name + ".partial").write_bytes(b"half")
        say("STEP: 1/2")
        time.sleep(60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
