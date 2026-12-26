"""Cargo runner for the serial, process-isolated physical GPU checks."""

from __future__ import annotations

import re
import subprocess
import sys
from typing import BinaryIO


def run(args: list[str], log: BinaryIO) -> int:
    if len(args) < 3 or args[1] != "--isolated-checks":
        raise SystemExit("expected LIBTEST --isolated-checks NAME [NAME ...]")
    binary, _, *checks = args
    if len(set(checks)) != len(checks) or not all(
        re.fullmatch(r"\w+(?:::\w+)+", name) for name in checks
    ):
        raise SystemExit("expected unique, fully qualified Rust test names")

    for name in checks:
        log.write(f"running {name}\n".encode())
        log.flush()
        # Inherit the library paths Cargo set for this exact test executable.
        command = [
            binary,
            name,
            "--exact",
            "--nocapture",
            "--format",
            "pretty",
            "--color",
            "never",
        ]
        with subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
        ) as child:
            assert child.stdout is not None
            passed = 0
            for line in child.stdout:
                log.write(line)
                log.flush()
                if line.startswith(
                    b"test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured;"
                ):
                    passed += 1
            status = child.wait()
        if status:
            return status
        # libtest also exits successfully for an unknown or ignored name.
        if passed != 1:
            raise SystemExit(f"expected exactly one passing test for {name}")
    return 0


if __name__ == "__main__":
    sys.exit(run(sys.argv[1:], sys.stdout.buffer))
