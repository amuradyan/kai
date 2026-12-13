"""Shared definitions for the minimal ELF experiment (branch minelf).

One place for the file format, the token alphabet and the QEMU runner, so the
data generator, the scorer and the trainer cannot drift apart.

A minimal program is: 64-byte ELF header + one 56-byte program header + code.
No section headers. Verified on 2026-12-04 against all 10,000 programs of the
returns dataset (see scripts/dataset/test_elf_without_sections.py).
"""
import os
import re
import shutil
import struct
import subprocess
import tempfile
import time
from typing import NamedTuple, Optional

BASE = 0x10000                 # load address
EHDR_SIZE, PHDR_SIZE = 64, 56
HEADER_SIZE = EHDR_SIZE + PHDR_SIZE          # 120; code starts here
E_FLAGS = 0x5                  # RVC + double-float ABI, as in the zero datasets
ECALL = bytes.fromhex("73000000")
HEX_ALPHABET = "0123456789abcdef"            # the 16 output tokens, in id order
QEMU = "qemu-riscv64"
_EXIT_ARG = re.compile(r"exit(?:_group)?\((-?\d+)\)")


def build(code: bytes) -> bytes:
    """Whole runnable file for the given code bytes."""
    size = HEADER_SIZE + len(code)
    ehdr = struct.pack("<16sHHIQQQIHHHHHH",
                       b"\x7fELF\x02\x01\x01" + b"\0" * 9, 2, 0xF3, 1,
                       BASE + HEADER_SIZE, EHDR_SIZE, 0, E_FLAGS,
                       EHDR_SIZE, PHDR_SIZE, 1, 0, 0, 0)
    phdr = struct.pack("<IIQQQQQQ", 1, 5, 0, BASE, BASE, size, size, 0x1000)
    return ehdr + phdr + code


def to_hex(blob: bytes) -> str:
    """Target string: lowercase hex, two digits per byte, no separators."""
    return blob.hex()


def code_of(blob: bytes) -> bytes:
    return blob[HEADER_SIZE:]


def size_fields(blob: bytes) -> tuple:
    """(p_filesz, p_memsz) as written in the program header."""
    return struct.unpack_from("<QQ", blob, EHDR_SIZE + 32)


class Run(NamedTuple):
    exit_value: Optional[int]   # full value passed to exit(), None if no exit seen
    returncode: Optional[int]   # process exit code (value mod 256), None on timeout
    ms: float
    timed_out: bool


def qemu_available() -> bool:
    return shutil.which(QEMU) is not None


def run(blob: bytes, timeout: float = 5.0, workdir: Optional[str] = None) -> Run:
    """Run a file under qemu-riscv64 -strace and read the value given to exit().

    The process exit code alone is the value mod 256 and must not be used to
    judge correctness. Never raises on a bad file: a file QEMU rejects comes
    back with exit_value None.
    """
    fd, path = tempfile.mkstemp(suffix=".elf", dir=workdir)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(blob)
        os.chmod(path, 0o755)
        t = time.perf_counter()
        try:
            p = subprocess.run([QEMU, "-strace", path], capture_output=True,
                               text=True, errors="replace", timeout=timeout)
        except subprocess.TimeoutExpired:
            return Run(None, None, (time.perf_counter() - t) * 1000, True)
        ms = (time.perf_counter() - t) * 1000
        m = _EXIT_ARG.search(p.stderr)
        return Run(int(m.group(1)) if m else None, p.returncode, ms, False)
    finally:
        os.unlink(path)
