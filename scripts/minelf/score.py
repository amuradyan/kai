#!/usr/bin/env python3
"""Scorer for the minimal ELF experiment: run what the model wrote, check exit().

Reference rows : {"id", "task", "prompt", "value", "target_hex", "code_hex", "digits", "phrasing"}
Prediction rows: {"id", "output", "stopped", "gen_ms"}

Seven boolean verdicts per example:
  well_formed     non-empty lowercase even-length hex, stopped by itself, at least
                  HEADER_SIZE+1 bytes and at most MAX_BYTES, both size fields right
  runs            QEMU loaded the file and it reached exit() in time, no fault
  value_correct   the full value given to exit() equals ref["value"]  (headline)
  value_and_layout value_correct AND layout_exact for function rows; for the old
                  kinds, which have no layout, it is value_correct
  exact           output == ref["target_hex"]
  exact_but_size  output == ref["target_hex"] except the two size fields
  code_exact      bytes after the 120-byte header == reference code bytes

For answers that are well formed but give the wrong value, "first_wrong_digit"
tells where the code first leaves the reference: a histogram of the index, in
hex digits from the start of the code part, of the first digit that differs,
and how many such answers have another length than the reference.

Verdicts are independent: anything that is lowercase even-length hex of at most
MAX_BYTES bytes is executed, even when it is not well formed (no stop, wrong
size field, ...). Everything else is never handed to QEMU.

Aggregates also include `by_shape`, `by_combo` and `by_held_out_combo` when the
reference rows carry those columns (the four headline rates and the counts per
group), and `by_value_sign` (negative / zero / positive) when any value is
negative.

Function rows (`task` = `func`) additionally get a pure structural reading of
the answer's own layout: `size_ok`, `entry_ok`, `rets_ok`, `calls_ok`,
`targets_ok`, `callees_ok`, `structure_ok`, `blocks_ok`, `layout_exact`,
`collapsed_to_trained`, `call_class`, `value_and_structure` and
`value_no_call`. `blocks_ok` (and, in this run, `layout_exact`) means the
answer's main has the reference block layout: literal digits, operation signs
and jump distances are ignored. `value_and_layout` is value_correct AND
layout_exact; it is in the headline rates and every grouped report. Grouped
reports carry their rates and the call-class counts; `GROUP_FIELDS` also
covers `in_envelope`, `matched_call`, `entry_matched`, `wording`, `n_calls`,
`skeleton`, `form_class`, `tier`, `name_needed`, `control_matched` and
`old_family`. Rows with `pair` get the pair report, and rows with `control_of`
get the paired-control report (both right / only test / only control / both
wrong, on value and `layout_exact` jointly).

`exact_but_size` is true when the answer is the reference file except for the
two 8-byte size fields at bytes 96..111; `exact`, `exact_but_size` and
`code_exact` are reported side by side.

Control-flow rows (a function reference whose code has branches or loops) also
get a whole-code layout reader (`read_flow`, `flow_layout`): entry jump,
function bodies and main, with `BGE0`, `BLTs1`, `JF`, `JB`, home reads/writes
and every jump's target block index. The pure verdicts are `branches_ok`,
`flow_ok`, `value_and_flow` and `branch_class` (`undecodable`,
`branch_missing`, `branch_extra`, `branch_form`, `target_off`, `target_wrong`,
`ok`); a QEMU timeout is also reported as `no_halt`. Pair and triple reports
add the share of groups all right on value and flow, and rows tagged with a
`wording` (formal/natural) and a program id get a natural-twins report.

Import:  from score import score, score_one
Command: score.py --refs refs.jsonl --preds preds.jsonl [--out metrics.json]
                  [--append results/runs.jsonl --meta '<json>' | --meta-file f.json]
                  [--workers N] [--show-failures K] [--verdicts verdicts.jsonl]

Standard library only. Needs qemu-riscv64 on PATH (Ubuntu: package qemu-user).
"""
import argparse
import contextlib
import datetime
import json
import math
import os
import re
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import NamedTuple, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import elf  # noqa: E402

MAX_BYTES = 4096          # longer outputs are not well formed and never executed
TIMEOUT_S = 2.0           # control-flow references stop in under 2,000 steps
PROGRESS_AFTER_S = 2.0    # no progress lines for runs shorter than this
PROGRESS_EVERY_S = 1.0
VERDICTS = ("well_formed", "runs", "value_correct", "value_and_layout", "exact",
            "exact_but_size", "code_exact")
SIGILL, SIGSEGV = -4, -11
# p_filesz and p_memsz: two 8-byte fields at the start of the program header.
SIZE_FIELDS_START = elf.EHDR_SIZE + 32          # 96
SIZE_FIELDS_END = SIZE_FIELDS_START + 16        # 112

# Structural reader for function rows (task == "func"). All instructions are
# 4-byte words; the code starts after the 120-byte header.
RET_WORD = 0x00008067              # jalr x0, 0(ra)
LI_T0_10_WORD = 0x00A00293         # addi t0, x0, 10
JAL_OPCODE = 0x6F
CALL_CLASSES = ("undecodable", "no_entry", "ret_count", "call_missing",
                "call_extra", "target_off", "wrong_callee", "ok")
STRUCT_RATES = ("size_ok", "structure_ok", "blocks_ok", "layout_exact",
                "collapsed_to_trained", "value_and_structure", "value_no_call")
# Control flow: the branch word without its offset (instruction and registers).
BRANCH_MASK = 0x01FFF07F
BRANCH_F3 = {0: "BEQ", 1: "BNE", 4: "BLT", 5: "BGE"}
BRANCH_CLASSES = ("undecodable", "branch_missing", "branch_extra", "branch_form",
                  "target_off", "target_wrong", "ok")
FLOW_RATES = ("branches_ok", "flow_ok", "value_and_flow")

_LOWER_HEX = re.compile(r"[0-9a-f]+")
_ANY_HEX = re.compile(r"[0-9a-fA-F]+")


# --------------------------------------------------------------------------
# Reading one prediction
# --------------------------------------------------------------------------

class Parsed(NamedTuple):
    present: bool             # a prediction row exists for this id
    text: Optional[str]       # the raw output, None if absent or not a string
    stopped: bool
    blob: Optional[bytes]     # decoded bytes, only for lowercase even-length hex


def parse(pred) -> Parsed:
    text = pred.get("output") if isinstance(pred, dict) else None
    text = text if isinstance(text, str) else None
    is_bytes = text is not None and len(text) % 2 == 0 and _LOWER_HEX.fullmatch(text)
    return Parsed(present=isinstance(pred, dict),
                  text=text,
                  stopped=isinstance(pred, dict) and pred.get("stopped") is True,
                  blob=bytes.fromhex(text) if is_bytes else None)


def executable(o: Parsed) -> bool:
    return o.blob is not None and len(o.blob) <= MAX_BYTES


# --------------------------------------------------------------------------
# Structural reader for function rows (pure; no QEMU)
# --------------------------------------------------------------------------

def is_jal(word: int) -> bool:
    return word & 0x7F == JAL_OPCODE


def rd_of(word: int) -> int:
    return (word >> 7) & 0x1F


def j_imm(word: int) -> int:
    """Signed J-type immediate of a jal word, in bytes."""
    u = (((word >> 31) & 1) << 20) | (((word >> 12) & 0xFF) << 12) \
        | (((word >> 20) & 1) << 11) | (((word >> 21) & 0x3FF) << 1)
    return u - (1 << 21) if u & (1 << 20) else u


def code_words(blob: Optional[bytes]) -> Optional[list]:
    """Little-endian 32-bit words of the code, or None when undecodable.

    A function answer needs the 120-byte header and at least one whole word.
    """
    if blob is None or len(blob) < elf.HEADER_SIZE + 4:
        return None
    n_bytes = len(blob) - elf.HEADER_SIZE
    if n_bytes % 4:
        return None
    return list(struct.unpack(f"<{n_bytes // 4}I", blob[elf.HEADER_SIZE:]))


def _main_index(words: list) -> Optional[int]:
    """Index of main from the entry jump, or None when there is no valid one."""
    first = words[0]
    if not (is_jal(first) and rd_of(first) == 0):
        return None
    imm = j_imm(first)
    if imm <= 0 or imm % 4:
        return None
    main = imm // 4
    return main if main < len(words) else None


def _call_target(k: int, word: int):
    """Instruction index a jal at index k reaches (int, or float if unaligned)."""
    imm = j_imm(word)
    return k + imm // 4 if imm % 4 == 0 else k + imm / 4


def _size_ok(blob: Optional[bytes]) -> bool:
    return (blob is not None and len(blob) >= elf.HEADER_SIZE
            and elf.size_fields(blob) == (len(blob),) * 2)


# --------------------------------------------------------------------------
# Main block layout (pure; no QEMU)
#
# A block is one instruction of the main's *shape*: T0, a literal block at
# stack index i (L<i>), an operation at index i (OP<i>), CALL, SAVE, MVA1,
# REST, A7, ECALL. Literal digits, operation signs and jump distances are not
# part of the layout, so a main with the reference layout and wrong digits is
# still `blocks_ok`; a main with a different instruction order is not.
# --------------------------------------------------------------------------

LI_WORDS = {0x00000513: 0, 0x00000593: 1, 0x00000613: 2, 0x00000693: 3}
MUL_T0_WORDS = {0x02550533: 0, 0x025585B3: 1, 0x02560633: 2, 0x025686B3: 3}
OP_WORDS = {0x00B50533: 0, 0x40B50533: 0, 0x02B50533: 0,
            0x00C585B3: 1, 0x40C585B3: 1, 0x02C585B3: 1,
            0x00D60633: 2, 0x40D60633: 2, 0x02D60633: 2}
FIXED_WORDS = {0x00A00293: "T0", 0x05D00893: "A7", 0x00000073: "ECALL",
               0x00050413: "SAVE", 0x00050593: "MVA1", 0x00040513: "REST",
               RET_WORD: "RET"}


def _addi_digit(word: int, i: int) -> Optional[int]:
    """d when `word` is `addi a_i, a_i, d` with 0 <= d <= 9, else None."""
    op, rd, f3, rs1 = word & 0x7F, (word >> 7) & 31, (word >> 12) & 7, (word >> 15) & 31
    imm = word >> 20
    return imm if op == 0x13 and f3 == 0 and rd == rs1 == 10 + i and 0 <= imm <= 9 else None


def main_blocks(words: Optional[list], main: Optional[int] = None) -> Optional[tuple]:
    """Block layout of an answer's main as a tuple of block names.

    `words` are the code words (after the 120-byte header). When `main` is not
    given it is read from the entry jump, which must also land on `li t0, 10`.
    None means the answer has no readable main, so it has no block layout.
    """
    if words is None:
        return None
    if main is None:
        main = _main_index(words)
        if main is None or words[main] != LI_T0_10_WORD:
            return None
    out, k, n = [], main, len(words)
    while k < n:
        w = words[k]
        if w in LI_WORDS:
            i, j = LI_WORDS[w], k + 1
            while j + 1 < n and MUL_T0_WORDS.get(words[j]) == i \
                    and _addi_digit(words[j + 1], i) is not None:
                j += 2
            out.append(f"L{i}")
            k = j
            continue
        if w in OP_WORDS:
            out.append(f"OP{OP_WORDS[w]}")
        elif w in FIXED_WORDS:
            out.append(FIXED_WORDS[w])
        elif is_jal(w):
            out.append("CALL" if rd_of(w) == 1 else "J" if rd_of(w) == 0 else f"JAL{rd_of(w)}")
        else:
            out.append(f"X{w:08x}")
        k += 1
    return tuple(out)


def block_layout(blob: Optional[bytes]) -> Optional[tuple]:
    """Block layout of the main of a decoded answer (None when unreadable)."""
    return main_blocks(code_words(blob))


def _reference_blocks(ref: dict) -> Optional[tuple]:
    try:
        return block_layout(bytes.fromhex(ref["target_hex"]))
    except (KeyError, ValueError):
        return None


def _blocks_of(value) -> Optional[tuple]:
    """Blocks from a contract entry: a list, a string, or {"blocks": ...}."""
    if isinstance(value, dict):
        value = value.get("blocks") or value.get("layout") or value.get("block_layout")
    if isinstance(value, str):
        value = value.split()
    if not isinstance(value, (list, tuple)) or not value:
        return None
    return tuple(str(b) for b in value)


def load_trained_layouts(source) -> dict:
    """{skeleton name: block tuple} for the trained skeletons of a contract.

    `source` is a contract dict, a contract.json path, or a data directory
    holding contract.json. The contract may name its trained skeletons with a
    top-level "trained" list (the chair split), with per-skeleton
    `tier: "trained"` (the coverage contract), or be a plain mapping from
    skeleton name to blocks. A missing file gives an empty mapping.
    """
    if source is None:
        return {}
    if isinstance(source, (str, os.PathLike)):
        path = Path(source)
        if path.is_dir():
            path = path / "contract.json"
        if not path.exists():
            return {}
        try:
            source = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
    if not isinstance(source, dict):
        return {}
    if "skeletons" not in source:
        # Plain {name: blocks-or-entry} mapping.
        out = {}
        for name, value in source.items():
            blocks = _blocks_of(value)
            if blocks:
                out[str(name)] = blocks
        return out
    skeletons = source["skeletons"]
    if isinstance(skeletons, dict):
        items = list(skeletons.items())
    elif isinstance(skeletons, list):
        items = [(e.get("skeleton") or e.get("name"), e) for e in skeletons
                 if isinstance(e, dict)]
    else:
        return {}
    trained_names = set()
    for key in ("trained", "trained_skeletons"):
        value = source.get(key)
        if isinstance(value, (list, tuple, set)):
            trained_names.update(str(v) for v in value)
    split = source.get("split")
    if isinstance(split, dict):
        for key in ("trained", "trained_skeletons"):
            value = split.get(key)
            if isinstance(value, (list, tuple, set)):
                trained_names.update(str(v) for v in value)
    named, tiered = {}, {}
    for name, entry in items:
        if name is None:
            continue
        blocks = _blocks_of(entry)
        if not blocks:
            continue
        tier = entry.get("tier") if isinstance(entry, dict) else None
        if str(name) in trained_names:
            named[str(name)] = blocks
        if tier == "trained":
            tiered[str(name)] = blocks
    # An explicit trained list is the chair's split and wins; the per-skeleton
    # tier is the fallback for a contract without one. If the list matches no
    # skeleton (for example a list of counts), the tier still answers.
    return named or tiered


def _is_layout_map(value) -> bool:
    """True for an already-normalised {name: block tuple} mapping."""
    return isinstance(value, dict) and all(isinstance(v, tuple) for v in value.values())


def _collapsed_to(blocks: Optional[tuple], trained: dict) -> str:
    """Name of the trained skeleton with this block layout, or "" when none."""
    if blocks is None or not trained:
        return ""
    for name in sorted(trained):
        if trained[name] == blocks:
            return name
    return ""


def _layout_exact(words: list, ref: dict) -> bool:
    """Same code words as the reference, jump and branch distances ignored.

    Two jal words with the same rd count as equal whatever their distance, and
    two conditional branches with the same instruction and registers
    (`word & 0x01FFF07F`) count as equal whatever their offset, so a wrong
    distance is not a layout error; every other word must match.
    """
    ref_words = code_words(bytes.fromhex(ref["target_hex"])) or []
    return len(words) == len(ref_words) and all(
        a == b
        or (is_jal(a) and is_jal(b) and rd_of(a) == rd_of(b))
        or (is_cond_branch(a) and is_cond_branch(b) and branch_form(a) == branch_form(b))
        for a, b in zip(words, ref_words))


# --------------------------------------------------------------------------
# Whole-code layout for branches and loops (pure; no QEMU)
#
# The reader names every word of the code, functions included, and a control
# transfer carries the index of the block it lands on (`BGE0>9`, `JF>12`,
# `JB>6`). A target that is not the first word of a block reads `>?`, so an
# offset changed by one instruction is a different layout line. ENTRY and CALL
# carry no target, as in the proposal's example line.
# --------------------------------------------------------------------------

HOME_REGS = {"x": 6, "y": 7, "u": 28, "v": 29}


def _addi_word(rd: int, rs1: int, imm: int = 0) -> int:
    return (imm & 0xFFF) << 20 | rs1 << 15 | rd << 7 | 0x13


# Reads `mv a_i, home` and writes `mv home, a0`; PY is the two-parameter
# prologue's `mv t2, a1` (one hex digit from Wy).
HOME_READ_WORDS = {_addi_word(10 + i, reg): f"R{name}{i}"
                   for name, reg in HOME_REGS.items() for i in range(3)}
HOME_WRITE_WORDS = {_addi_word(reg, 10): f"W{name}"
                    for name, reg in HOME_REGS.items()}
HOME_WRITE_WORDS[_addi_word(7, 11)] = "PY"
FLOW_FIXED_WORDS = {**FIXED_WORDS, **HOME_READ_WORDS, **HOME_WRITE_WORDS}


def is_branch(word: int) -> bool:
    return word & 0x7F == 0x63


def is_cond_branch(word: int) -> bool:
    return is_branch(word) and (word >> 12) & 7 in BRANCH_F3


def b_imm(word: int) -> int:
    """Signed B-type immediate of a branch word, in bytes."""
    u = (((word >> 31) & 1) << 12) | (((word >> 25) & 0x3F) << 5) \
        | (((word >> 8) & 0xF) << 1) | (((word >> 7) & 1) << 11)
    return u - (1 << 13) if u & (1 << 12) else u


def branch_form(word: int) -> Optional[int]:
    """Instruction and registers of a conditional branch, offset removed."""
    return word & BRANCH_MASK if is_cond_branch(word) else None


def branch_block(word: int) -> Optional[str]:
    """Block name of a conditional branch, e.g. BGE0 or BLTs1."""
    if not is_cond_branch(word):
        return None
    stem = BRANCH_F3[(word >> 12) & 7]
    rs1, rs2 = (word >> 15) & 31, (word >> 20) & 31
    for i, (left, right) in enumerate(((10, 11), (11, 12))):
        if (rs1, rs2) == (left, right):
            return f"{stem}{i}"
        if (rs1, rs2) == (right, left):
            return f"{stem}s{i}"
    return f"X{word:08x}"


class Flow(NamedTuple):
    names: tuple                 # block names without targets
    line: str                    # layout line with >block index or >?
    branch_forms: tuple          # masked branch words in code order
    branch_targets: tuple        # target instruction index per branch
    branch_target_blocks: tuple  # target block index per branch, None if not a start
    start_blocks: dict           # first instruction index -> block index
    n_words: int
    has_control_flow: bool       # any branch, JF, JB or other jump


def read_flow(words: Optional[list]) -> Optional[Flow]:
    """Layout of a whole code: entry jump, function bodies, then main.

    `words` are the code words after the 120-byte header. None means the code
    is undecodable. Literal digits, operation signs and jump distances are not
    in the names; a jump's target block index is.
    """
    if words is None:
        return None
    units = []                   # [name, first word, length, target, kind]
    k, n = 0, len(words)
    while k < n:
        w = words[k]
        if w in LI_WORDS:
            i, j = LI_WORDS[w], k + 1
            while j + 1 < n and MUL_T0_WORDS.get(words[j]) == i \
                    and _addi_digit(words[j + 1], i) is not None:
                j += 2
            units.append([f"L{i}", k, j - k, None, None])
            k = j
            continue
        if is_cond_branch(w):
            imm = b_imm(w)
            target = k + imm // 4 if imm % 4 == 0 else None
            units.append([branch_block(w), k, 1, target, "branch"])
        elif is_jal(w):
            rd, imm = rd_of(w), j_imm(w)
            target = k + imm // 4 if imm % 4 == 0 else None
            if rd == 1:
                units.append(["CALL", k, 1, None, None])
            elif rd == 0 and k == 0 and imm > 0:
                units.append(["ENTRY", k, 1, None, None])
            elif rd == 0:
                units.append(["JF" if imm > 0 else "JB", k, 1, target, "jump"])
            else:
                units.append([f"JAL{rd}", k, 1, target, "jump"])
        elif w in OP_WORDS:
            units.append([f"OP{OP_WORDS[w]}", k, 1, None, None])
        elif w in FLOW_FIXED_WORDS:
            units.append([FLOW_FIXED_WORDS[w], k, 1, None, None])
        else:
            units.append([f"X{w:08x}", k, 1, None, None])
        k += 1
    start_blocks = {u[1]: i for i, u in enumerate(units)}
    names, forms, targets, target_blocks, tokens = [], [], [], [], []
    for name, _start, _length, target, kind in units:
        names.append(name)
        if kind is None:
            tokens.append(name)
            continue
        block = start_blocks.get(target)
        tokens.append(f"{name}>{block if block is not None else '?'}")
        if kind == "branch":
            forms.append(branch_form(words[_start]))
            targets.append(target)
            target_blocks.append(block)
    return Flow(tuple(names), " ".join(tokens), tuple(forms), tuple(targets),
                tuple(target_blocks), start_blocks, n,
                any(kind is not None for _, _, _, _, kind in units))


def flow_layout(blob: Optional[bytes]) -> Optional[str]:
    """The whole-code layout line of a decoded answer (None if undecodable)."""
    flow = read_flow(code_words(blob))
    return flow.line if flow is not None else None


def flow_blocks(blob: Optional[bytes]) -> Optional[tuple]:
    """Block names of the whole code, without jump targets."""
    flow = read_flow(code_words(blob))
    return flow.names if flow is not None else None


def _reference_flow(ref: dict) -> Optional[Flow]:
    try:
        return read_flow(code_words(bytes.fromhex(ref["target_hex"])))
    except (KeyError, ValueError):
        return None


def flow_verdicts(ref_flow: Optional[Flow], ans_flow: Optional[Flow]) -> dict:
    """branches_ok, flow_ok and branch_class for one answer against a reference."""
    if ref_flow is None:
        return {"branches_ok": False, "flow_ok": False, "branch_class": "undecodable"}
    forms_ok = ans_flow is not None and ans_flow.branch_forms == ref_flow.branch_forms
    return {"branches_ok": forms_ok,
            "flow_ok": ans_flow is not None and ans_flow.line == ref_flow.line,
            "branch_class": branch_class(ref_flow, ans_flow)}


def branch_class(ref_flow: Optional[Flow], ans_flow: Optional[Flow]) -> str:
    """First failed branch check: missing, extra, form, target_off, target_wrong."""
    if ans_flow is None:
        return "undecodable"
    if ref_flow is None:
        return "undecodable"
    if len(ans_flow.branch_forms) < len(ref_flow.branch_forms):
        return "branch_missing"
    if len(ans_flow.branch_forms) > len(ref_flow.branch_forms):
        return "branch_extra"
    if ans_flow.branch_forms != ref_flow.branch_forms:
        return "branch_form"
    for answer_target, ref_target in zip(ans_flow.branch_targets,
                                         ref_flow.branch_targets):
        if answer_target == ref_target:
            continue
        inside = (answer_target is not None and 0 <= answer_target < ans_flow.n_words
                  and answer_target not in ans_flow.start_blocks)
        return "target_off" if inside else "target_wrong"
    return "ok"


def structure(ref: dict, blob: Optional[bytes], trained=None) -> dict:
    """Structural verdicts for one function reference and decoded answer.

    Pure. `blob` is the decoded answer (None when it was not decodable hex).
    The reader uses the answer's own layout: the entry jump gives main, the
    rets before main give the function entries, and each `jal ra` in main is a
    call. `trained` is the contract (or its trained-layout mapping) used for
    `collapsed_to_trained`; see load_trained_layouts.

    `blocks_ok` and `layout_exact` compare the block layout of main with the
    reference's: literal digits, operation signs and jump distances are
    ignored. `collapsed_to_trained` names the trained skeleton whose block
    layout the answer's main has, or is empty.
    """
    out = {"size_ok": _size_ok(blob)}
    words = code_words(blob)
    layouts = trained if _is_layout_map(trained) else load_trained_layouts(trained)
    if words is None:
        return {**out, "entry_ok": False, "rets_ok": False, "calls_ok": False,
                "targets_ok": False, "callees_ok": False, "structure_ok": False,
                "blocks_ok": False, "layout_exact": False,
                "collapsed_to_trained": "", "call_class": "undecodable",
                "n_jal_ra": 0, "n_rets": 0}
    blocks = main_blocks(words)
    ref_blocks = _reference_blocks(ref)
    blocks_ok = blocks is not None and ref_blocks is not None and blocks == ref_blocks
    out.update(blocks_ok=blocks_ok, layout_exact=blocks_ok,
               collapsed_to_trained=_collapsed_to(blocks, layouts))
    n_jal_ra = sum(1 for w in words if is_jal(w) and rd_of(w) == 1)
    main = _main_index(words)
    if main is None or words[main] != LI_T0_10_WORD:
        return {**out, "entry_ok": False, "rets_ok": False, "calls_ok": False,
                "targets_ok": False, "callees_ok": False, "structure_ok": False,
                "call_class": "no_entry", "n_jal_ra": n_jal_ra,
                "n_rets": sum(1 for w in words if w == RET_WORD)}
    rets = [k for k in range(main) if words[k] == RET_WORD]
    entries = [1] + [k + 1 for k in rets[:-1]]
    calls = [(k, _call_target(k, words[k])) for k in range(main, len(words))
             if is_jal(words[k]) and rd_of(words[k]) == 1]
    rets_ok = len(rets) == ref["n_functions"] and bool(rets) and rets[-1] == main - 1
    calls_ok = len(calls) == ref["n_calls"]
    targets_ok = calls_ok and all(target in entries for _, target in calls)
    # Any order in call_orders counts: swapping the operands of + or * swaps
    # the calls and keeps the value (spec, "Changes to the scorer").
    orders = ref.get("call_orders") or [[c["position"] for c in ref["calls"]]]
    callees_ok = targets_ok and [entries.index(target) for _, target in calls] \
        in [list(o) for o in orders]
    facts = {"rets_ok": rets_ok, "n_calls": ref["n_calls"],
             "n_calls_found": len(calls), "targets_ok": targets_ok,
             "callees_ok": callees_ok}
    call_class = _first(CALL_CLASS_CHECKS, facts, None) or "ok"
    result = {**out, "entry_ok": True, "rets_ok": rets_ok, "calls_ok": calls_ok,
              "targets_ok": targets_ok, "callees_ok": callees_ok,
              "structure_ok": rets_ok and callees_ok,
              "call_class": call_class, "n_jal_ra": n_jal_ra, "n_rets": len(rets)}
    if call_class == "target_off":
        # Signed distance in instructions from where each call lands to the
        # nearest entry of the answer's own layout (negative = too early).
        result["off_by"] = [min((target - e for e in entries), key=abs)
                            for _, target in calls]
    return result


# First failing structural check names the call class; the order is the spec's.
CALL_CLASS_CHECKS = (
    ("ret_count",    lambda f, _: not f["rets_ok"]),
    ("call_missing", lambda f, _: f["n_calls_found"] < f["n_calls"]),
    ("call_extra",   lambda f, _: f["n_calls_found"] > f["n_calls"]),
    ("target_off",   lambda f, _: not f["targets_ok"]),
    ("wrong_callee", lambda f, _: not f["callees_ok"]),
)


def _squeezed(text: str) -> str:
    return "".join(text.split())


# --------------------------------------------------------------------------
# Failure categories: ordered tables, the first row that fires names the failure
# --------------------------------------------------------------------------

# (category, fires(o: Parsed, ref) -> bool). Rows after "not_hex" may assume
# lowercase hex text; rows after "odd_length" may assume o.blob is set.
FORM_CHECKS = (
    ("missing",    lambda o, ref: not o.present),
    ("not_text",   lambda o, ref: o.text is None),
    ("empty",      lambda o, ref: o.text == ""),
    ("whitespace", lambda o, ref: o.text != _squeezed(o.text)
                                  and bool(_ANY_HEX.fullmatch(_squeezed(o.text)))),
    ("uppercase",  lambda o, ref: bool(_ANY_HEX.fullmatch(o.text))
                                  and not _LOWER_HEX.fullmatch(o.text)),
    ("not_hex",    lambda o, ref: not _LOWER_HEX.fullmatch(o.text)),
    ("no_stop",    lambda o, ref: not o.stopped),
    ("odd_length", lambda o, ref: len(o.text) % 2 == 1),
    ("too_long",   lambda o, ref: len(o.blob) > MAX_BYTES),
    ("truncated",  lambda o, ref: o.text != ref["target_hex"]
                                  and ref["target_hex"].startswith(o.text)),
    ("too_short",  lambda o, ref: len(o.blob) < elf.HEADER_SIZE + 1),
    ("size_field", lambda o, ref: elf.size_fields(o.blob) != (len(o.blob),) * 2),
)

# (category, fires(r: elf.Run, ref) -> bool), only for outputs that were executed.
RUN_CHECKS = (
    ("timeout",       lambda r, ref: r.timed_out),
    ("fault_sigill",  lambda r, ref: r.returncode == SIGILL),
    ("fault_sigsegv", lambda r, ref: r.returncode == SIGSEGV),
    ("fault_other",   lambda r, ref: r.returncode is None or r.returncode < 0),
    ("qemu_rejected", lambda r, ref: r.exit_value is None),
    ("wrong_value",   lambda r, ref: r.exit_value != ref["value"]),
)
RAN_BUT = ("wrong_value",)    # run categories where the program still reached exit()

FAILURE_HELP = {
    "missing":       "no prediction row for this reference id",
    "not_text":      "prediction row has no string in \"output\"",
    "empty":         "output is the empty string",
    "whitespace":    "hex digits separated or surrounded by whitespace (decoding bug?)",
    "uppercase":     "valid hex but with uppercase digits",
    "not_hex":       "contains characters that are not hex digits",
    "no_stop":       "hex output, but the token limit was hit instead of end-of-sequence",
    "odd_length":    "odd number of hex digits, so not a whole number of bytes",
    "too_long":      f"more than {MAX_BYTES} bytes; not executed",
    "truncated":     "a proper prefix of the reference file (stopped too early)",
    "too_short":     f"fewer than {elf.HEADER_SIZE + 1} bytes: no room for header plus code",
    "size_field":    "p_filesz or p_memsz differs from the actual file length",
    "timeout":       "still running at the timeout (loop)",
    "fault_sigill":  "killed by SIGILL: illegal instruction, or ran past the code without exit",
    "fault_sigsegv": "killed by SIGSEGV: bad entry point, jump or memory access",
    "fault_other":   "killed by another signal",
    "qemu_rejected": "QEMU refused to load the file (broken ELF or program header)",
    "wrong_value":   "ran to exit() with a value other than the reference value",
}


def _first(checks, subject, ref) -> Optional[str]:
    return next((name for name, fires in checks if fires(subject, ref)), None)


# --------------------------------------------------------------------------
# Scoring one example
# --------------------------------------------------------------------------

def _exact_but_size(blob: Optional[bytes], ref: dict) -> bool:
    """The answer equals the reference file except in the two size fields."""
    if blob is None:
        return False
    try:
        ref_blob = bytes.fromhex(ref["target_hex"])
    except (KeyError, ValueError):
        return False
    return (len(blob) == len(ref_blob)
            and blob[:SIZE_FIELDS_START] == ref_blob[:SIZE_FIELDS_START]
            and blob[SIZE_FIELDS_END:] == ref_blob[SIZE_FIELDS_END:])


def judge(ref: dict, pred: Optional[dict], run: Optional[elf.Run], trained=None) -> dict:
    """Pure verdicts for one example, given the QEMU result (None = not executed)."""
    o = parse(pred)
    form_failure = _first(FORM_CHECKS, o, ref)
    run_failure = _first(RUN_CHECKS, run, ref) if run is not None else None
    gen_ms = pred.get("gen_ms") if isinstance(pred, dict) else None
    wrong = form_failure is None and (run is None or run_failure is not None)
    verdict = {
        "id": ref["id"],
        "well_formed": form_failure is None,
        "runs": run is not None and run_failure in (None, *RAN_BUT),
        "value_correct": run is not None and run_failure is None,
        "exact": o.text is not None and o.text == ref["target_hex"],
        "exact_but_size": _exact_but_size(o.blob, ref),
        "code_exact": o.blob is not None
                      and elf.to_hex(elf.code_of(o.blob)) == ref["code_hex"],
        "failure": form_failure or run_failure,
        # Only for well-formed answers without the right value; None when the code
        # parts are identical (then the header differs).
        "first_wrong_digit": _first_difference(o.text[2 * elf.HEADER_SIZE:], ref["code_hex"])
                             if wrong else None,
        "length_differs": wrong and len(o.text) != len(ref["target_hex"]),
        "executed": run is not None,
        "exit_value": run.exit_value if run else None,
        "returncode": run.returncode if run else None,
        "run_ms": round(run.ms, 2) if run else None,
        "no_halt": run is not None and run.timed_out,
        "n_bytes": len(o.blob) if o.blob is not None else None,
        "gen_ms": gen_ms if _is_number(gen_ms) else None,
    }
    if ref.get("task") in ("func", "ctrl"):
        verdict.update(structure(ref, o.blob, trained))
        verdict["value_and_layout"] = verdict["value_correct"] and verdict["layout_exact"]
        verdict["value_and_structure"] = verdict["value_correct"] and verdict["structure_ok"]
        verdict["value_no_call"] = verdict["value_correct"] and verdict["n_jal_ra"] == 0
        ref_flow = _reference_flow(ref)
        verdict.update(flow_verdicts(ref_flow, read_flow(code_words(o.blob))))
        verdict["value_and_flow"] = verdict["value_correct"] and verdict["flow_ok"]
        verdict["control_flow"] = bool(ref_flow and ref_flow.has_control_flow)
    else:
        # The old kinds have no layout, so the joint verdict is the value.
        verdict["value_and_layout"] = verdict["value_correct"]
    return verdict


def execute(pred: Optional[dict], timeout: float = TIMEOUT_S,
            workdir: Optional[str] = None) -> Optional[elf.Run]:
    """QEMU result for a prediction, or None when its output must not be executed."""
    o = parse(pred)
    return elf.run(o.blob, timeout=timeout, workdir=workdir) if executable(o) else None


def score_one(ref: dict, pred: Optional[dict], timeout: float = TIMEOUT_S,
              trained=None) -> dict:
    """Verdicts for one reference row and its prediction row (None = missing)."""
    with _no_core_dumps():
        return judge(ref, pred, execute(pred, timeout), trained)


# --------------------------------------------------------------------------
# Aggregates
# --------------------------------------------------------------------------

def _is_number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _rate(flags) -> float:
    return sum(flags) / len(flags) if flags else 0.0


def _rates(verdicts) -> dict:
    return {"n": len(verdicts),
            **{k: _rate([v[k] for v in verdicts]) for k in VERDICTS}}


def _flow_rates(verdicts) -> dict:
    return {k: _rate([bool(v.get(k)) for v in verdicts]) for k in FLOW_RATES}


def _branch_class_counts(verdicts) -> dict:
    """Counts of branch_class over the control-flow rows, in the spec's order."""
    counts = Counter(v.get("branch_class") for v in verdicts
                     if v.get("branch_class") is not None)
    return {k: counts[k] for k in BRANCH_CLASSES if counts[k]}


def _timeout_counts(verdicts) -> dict:
    return {"timeout": sum(v.get("failure") == "timeout" for v in verdicts),
            "no_halt": sum(bool(v.get("no_halt")) for v in verdicts)}


def _by(verdicts, keys, with_flow=False) -> dict:
    """Grouped report for the plain per-row fields (digits, code bytes).

    Keeps every headline verdict, as before, and adds the structural rates and
    call-class counts like every other grouped report. Control-flow rows add
    the flow rates, branch classes and timeout counts.
    """
    def rates(group):
        return {**_rates(group), **_structure_rates(group),
                **(_flow_rates(group) if with_flow else {}),
                "structure_counts": {k: sum(bool(v.get(k)) for v in group)
                                     for k in STRUCT_RATES},
                "call_class": _call_class_counts(group),
                **({"branch_class": _branch_class_counts(group),
                    **_timeout_counts(group)} if with_flow else {})}
    return {str(k): rates([v for v, key in zip(verdicts, keys) if key == k])
            for k in sorted(set(keys))}


# The four headline rates, as printed per evaluation; grouped reports also carry
# the counts, so a group can be read without recomputing it from the rates.
GROUP_RATES = ("value_correct", "exact", "runs", "well_formed", "value_and_layout")
GROUP_FIELDS = ("shape", "combo", "held_out_combo", "in_envelope", "matched_call",
                "entry_matched", "wording", "n_calls", "skeleton", "form_class",
                "tier", "name_needed", "control_matched", "old_family")


def _call_class_counts(verdicts) -> dict:
    """Counts of call_class over the function rows, in the spec's class order."""
    counts = Counter(v["call_class"] for v in verdicts if v.get("call_class") is not None)
    return {k: counts[k] for k in CALL_CLASSES if counts[k]}


def _structure_rates(verdicts) -> dict:
    """The function-structure rates; rows of the old kinds count as False.

    `collapsed_to_trained` is a skeleton name per row; its rate is the share
    of answers whose main has a trained skeleton's block layout.
    """
    return {k: _rate([bool(v.get(k)) for v in verdicts]) for k in STRUCT_RATES}


def _collapsed_counts(verdicts) -> dict:
    """Counts of the trained skeletons answers collapsed to, most frequent first."""
    counts = Counter(v.get("collapsed_to_trained") or "" for v in verdicts)
    counts.pop("", None)
    return dict(counts.most_common())


def _group_rates(verdicts, with_flow=False) -> dict:
    return {"n": len(verdicts),
            "counts": {k: sum(bool(v.get(k)) for v in verdicts) for k in GROUP_RATES},
            **{k: _rate([bool(v.get(k)) for v in verdicts]) for k in GROUP_RATES},
            **_structure_rates(verdicts),
            **(_flow_rates(verdicts) if with_flow else {}),
            "structure_counts": {k: sum(bool(v.get(k)) for v in verdicts)
                                 for k in STRUCT_RATES},
            "collapsed_to_trained_names": _collapsed_counts(verdicts),
            "call_class": _call_class_counts(verdicts),
            **({"branch_class": _branch_class_counts(verdicts),
                **_timeout_counts(verdicts)} if with_flow else {})}


def _grouped(verdicts, keys, with_flow=False) -> dict:
    return {str(k): _group_rates([v for v, key in zip(verdicts, keys) if key == k],
                                 with_flow)
            for k in sorted(set(keys), key=str)}


def value_sign(value: int) -> str:
    return "negative" if value < 0 else "zero" if value == 0 else "positive"


TWIN_PROGRAM_FIELDS = ("program_id", "program", "prog_id", "twin_id", "twin")


def _group_key(ref, field):
    """A pair or triple id; natural twins form their own group beside the formal one."""
    wording = ref.get("wording")
    return (ref[field], wording) if wording in ("formal", "natural") else ref[field]


def _pair_report(refs, verdicts, with_flow=False) -> Optional[dict]:
    """Shares of `pair` groups with both rows right and with exactly one right.

    Pairs are the two rows of a test_new_values pair: same program, different
    main literals. With control-flow rows the share of pairs whose two rows are
    both right on value and flow is added. None when no row carries `pair`.
    """
    groups = {}
    for ref, verdict in zip(refs, verdicts):
        if "pair" in ref:
            groups.setdefault(_group_key(ref, "pair"), []).append(verdict)
    if not groups:
        return None
    values = {key: [v["value_correct"] for v in group] for key, group in groups.items()}
    both = sum(1 for g in values.values() if len(g) == 2 and all(g))
    one = sum(1 for g in values.values() if sum(g) == 1)
    n = len(groups)
    out = {"n": n, "both_right": both / n, "exactly_one_right": one / n,
           "counts": {"both_right": both, "exactly_one_right": one,
                      "both_wrong": n - both - one}}
    if with_flow:
        both_flow = sum(1 for g in groups.values()
                        if len(g) == 2 and all(v.get("value_and_flow") for v in g))
        out["both_right_value_and_flow"] = both_flow / n
        out["counts"]["both_right_value_and_flow"] = both_flow
    return out


def _triple_report(refs, verdicts, with_flow=False) -> Optional[dict]:
    """Shares of `triple` groups whose three rows are all right.

    Boundary triples are the below/at/above rows of one threshold. None when no
    row carries `triple`.
    """
    groups = {}
    for ref, verdict in zip(refs, verdicts):
        if "triple" in ref:
            groups.setdefault(_group_key(ref, "triple"), []).append(verdict)
    if not groups:
        return None
    n = len(groups)
    all_value = sum(1 for g in groups.values() if all(v["value_correct"] for v in g))
    out = {"n": n, "all_right": all_value / n,
           "counts": {"all_right": all_value, "not_all_right": n - all_value}}
    if with_flow:
        all_flow = sum(1 for g in groups.values()
                       if all(v.get("value_and_flow") for v in g))
        out["all_right_value_and_flow"] = all_flow / n
        out["counts"]["all_right_value_and_flow"] = all_flow
    return out




def _twin_report(refs, verdicts, with_flow=False) -> Optional[dict]:
    """Natural twins: the same program in `formal` and `natural` wording.

    Reports each wording's value rate and the share of programs where both
    wordings are right. None when no program has both wordings.
    """
    groups = {}
    for ref, verdict in zip(refs, verdicts):
        wording = ref.get("wording")
        if wording not in ("formal", "natural"):
            continue
        program = next((ref[k] for k in TWIN_PROGRAM_FIELDS if k in ref), None)
        if program is not None:
            groups.setdefault(program, {})[wording] = verdict
    pairs = [g for g in groups.values() if "formal" in g and "natural" in g]
    if not pairs:
        return None
    n = len(pairs)
    both = sum(1 for g in pairs
               if g["formal"]["value_correct"] and g["natural"]["value_correct"])
    out = {"n": n, "both_right": both / n,
           "by_wording": {w: _rate([g[w]["value_correct"] for g in pairs])
                          for w in ("formal", "natural")},
           "counts": {"both_right": both, "not_both_right": n - both}}
    if with_flow:
        both_flow = sum(1 for g in pairs
                        if g["formal"].get("value_and_flow")
                        and g["natural"].get("value_and_flow"))
        out["both_right_value_and_flow"] = both_flow / n
        out["counts"]["both_right_value_and_flow"] = both_flow
        out["by_wording_value_and_flow"] = {
            w: _rate([bool(g[w].get("value_and_flow")) for g in pairs])
            for w in ("formal", "natural")}
    return out


def paired_control_report(refs, verdicts, control_refs=None, control_verdicts=None) -> Optional[dict]:
    """Paired report for test rows and their controls (`control_of`).

    A control row names the test row it controls in `control_of`. The two rows
    are compared on value and `layout_exact` jointly. `control_refs` and
    `control_verdicts` may be a second file (test_control) or omitted when the
    controls are in `refs` itself. Returns None when no pair resolves.
    """
    pool = list(zip(refs, verdicts))
    if control_refs is not None:
        pool += list(zip(control_refs, control_verdicts or []))
    by_id = {ref.get("id"): verdict for ref, verdict in pool}
    seen, pairs = set(), []
    for ref, verdict in pool:
        test_id = ref.get("control_of")
        if not test_id or test_id not in by_id:
            continue
        key = (test_id, ref.get("id"))
        if key in seen:
            continue
        seen.add(key)
        pairs.append((by_id[test_id], verdict))
    if not pairs:
        return None
    joint = lambda v: bool(v.get("value_correct") and v.get("layout_exact"))  # noqa: E731
    counts = {"both_right": 0, "only_test": 0, "only_control": 0, "both_wrong": 0}
    for test, control in pairs:
        t, c = joint(test), joint(control)
        counts["both_right" if t and c else "only_test" if t else
               "only_control" if c else "both_wrong"] += 1
    n = len(pairs)
    return {"n": n,
            **{k: counts[k] / n for k in counts},
            "test_joint": _rate([joint(t) for t, _ in pairs]),
            "control_joint": _rate([joint(c) for _, c in pairs]),
            "counts": counts}


def _first_wrong_digit(verdicts) -> dict:
    """Where well-formed answers with the wrong value first leave the reference code."""
    wrong = [v for v in verdicts if v["well_formed"] and not v["value_correct"]]
    at = Counter(v["first_wrong_digit"] for v in wrong if v["first_wrong_digit"] is not None)
    return {"n": len(wrong),
            "length_differs": sum(v["length_differs"] for v in wrong),
            "code_identical": len(wrong) - sum(at.values()),
            "histogram": {str(k): at[k] for k in sorted(at)}}


def aggregate(refs, verdicts) -> dict:
    """Aggregates over per-example verdicts (same order as refs).

    Rows that carry the expressions-run columns are also grouped by them
    (`by_shape`, `by_combo`, `by_held_out_combo`, and the functions-run fields
    `in_envelope`, `matched_call`, `wording`), and, when any value is negative,
    by the sign of the value (`by_value_sign`). Function rows add the
    structural rates, the call-class counts and, when rows carry `pair`, the
    pair report.
    """
    gen = [v["gen_ms"] for v in verdicts if v["gen_ms"] is not None]
    # Control-flow rows switch on the flow reports; without them the metrics of
    # the old runs stay exactly as they were.
    has_flow = any(v.get("control_flow") for v in verdicts)
    groups = {f"by_{field}": _grouped(verdicts, [r.get(field) for r in refs], has_flow)
              for field in GROUP_FIELDS if any(field in r for r in refs)}
    signs = [value_sign(r["value"]) for r in refs]
    if "negative" in signs:
        groups["by_value_sign"] = _grouped(verdicts, signs, has_flow)
    pairs = _pair_report(refs, verdicts, has_flow)
    triples = _triple_report(refs, verdicts, has_flow)
    twins = _twin_report(refs, verdicts, has_flow)
    paired = paired_control_report(refs, verdicts)
    has_structure = any(v.get("call_class") is not None for v in verdicts)
    return {
        **_rates(verdicts),
        "counts": {k: sum(v[k] for v in verdicts) for k in VERDICTS},
        "n_no_failure": sum(v["failure"] is None for v in verdicts),
        "failures": dict(Counter(v["failure"] for v in verdicts
                                 if v["failure"] is not None).most_common()),
        "by_digits": _by(verdicts, [r["digits"] for r in refs], has_flow),
        "by_code_bytes": _by(verdicts, [len(r["code_hex"]) // 2 for r in refs],
                             has_flow),
        **groups,
        # Top-level structural rates only when there are function rows, so the
        # metrics of the old kinds stay exactly as they were.
        **(_structure_rates(verdicts) if has_structure else {}),
        **({"structure_counts": {k: sum(bool(v.get(k)) for v in verdicts)
                                for k in STRUCT_RATES},
            "collapsed_to_trained_names": _collapsed_counts(verdicts),
            "call_class": _call_class_counts(verdicts)} if has_structure else {}),
        **({"branches_ok": _rate([bool(v.get("branches_ok")) for v in verdicts]),
            "flow_ok": _rate([bool(v.get("flow_ok")) for v in verdicts]),
            "value_and_flow": _rate([bool(v.get("value_and_flow")) for v in verdicts]),
            "branch_class": _branch_class_counts(verdicts),
            **_timeout_counts(verdicts)} if has_flow else {}),
        **({"pairs": pairs} if pairs else {}),
        **({"triples": triples} if triples else {}),
        **({"natural_twins": twins} if twins else {}),
        **({"paired_control": paired} if paired else {}),
        "first_wrong_digit": _first_wrong_digit(verdicts),
        "gen_ms": {"n": len(gen),
                   "mean": statistics.fmean(gen) if gen else None,
                   "median": statistics.median(gen) if gen else None},
    }


# --------------------------------------------------------------------------
# Scoring a whole set, in parallel
# --------------------------------------------------------------------------

@contextlib.contextmanager
def _no_core_dumps():
    """Faulting guest programs make QEMU die by signal; without this each one
    costs a core dump (about 180 ms instead of 45 ms here). Soft limit only,
    process-wide, restored on exit."""
    try:
        import resource
        soft, hard = resource.getrlimit(resource.RLIMIT_CORE)
        resource.setrlimit(resource.RLIMIT_CORE, (0, hard))
    except (ImportError, ValueError, OSError):
        yield
        return
    try:
        yield
    finally:
        resource.setrlimit(resource.RLIMIT_CORE, (soft, hard))


def _progress_line(done, total, t0, final=False):
    elapsed = time.perf_counter() - t0
    print(f"[score] {done}/{total} programs run, {elapsed:.1f}s elapsed, "
          f"{done / elapsed:.0f}/s{' (done)' if final else ''}",
          file=sys.stderr, flush=True)


def _run_all(blobs_by_text: dict, workers: int, timeout: float, progress: bool) -> dict:
    """{output text: elf.Run} for every distinct executable output."""
    if not blobs_by_text:
        return {}
    t0 = time.perf_counter()
    last, results = t0 + PROGRESS_AFTER_S - PROGRESS_EVERY_S, {}
    with tempfile.TemporaryDirectory(prefix="minelf-score-") as tmp, \
            _no_core_dumps(), ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(elf.run, blob, timeout, tmp): text
                   for text, blob in blobs_by_text.items()}
        try:
            for f in as_completed(futures):
                results[futures[f]] = f.result()
                now = time.perf_counter()
                if progress and now - last >= PROGRESS_EVERY_S:
                    last = now
                    _progress_line(len(results), len(futures), t0)
        except BaseException:
            pool.shutdown(wait=True, cancel_futures=True)
            raise
    if progress and time.perf_counter() - t0 >= PROGRESS_AFTER_S:
        _progress_line(len(results), len(futures), t0, final=True)
    return results


def score(refs, preds, workers=None, timeout: float = TIMEOUT_S,
          progress: bool = True, examples: bool = False, trained=None) -> dict:
    """Score predictions against references; returns the aggregates.

    refs and preds are iterables of row dicts. Identical outputs are executed
    once. With examples=True the per-example verdicts are added under
    "examples". `trained` is the func2 contract (or a trained-layout mapping)
    for `collapsed_to_trained`; see load_trained_layouts.
    """
    t0 = time.perf_counter()
    refs, preds = list(refs), list(preds)
    trained = trained if _is_layout_map(trained) else load_trained_layouts(trained)
    workers = max(1, workers or os.cpu_count() or 1)
    valid = [p for p in preds if isinstance(p, dict) and isinstance(p.get("id"), str)]
    by_id = {p["id"]: p for p in reversed(valid)}          # first row of an id wins
    ref_ids = {r["id"] for r in refs}
    extra = sorted(set(by_id) - ref_ids)
    mine = [by_id.get(r["id"]) for r in refs]

    parsed = [parse(p) for p in mine]
    blobs = {o.text: o.blob for o in parsed if executable(o)}
    runs = _run_all(blobs, workers, timeout, progress)
    verdicts = [judge(r, p, runs.get(o.text) if executable(o) else None, trained)
                for r, p, o in zip(refs, mine, parsed)]

    wall = time.perf_counter() - t0
    return {
        **aggregate(refs, verdicts),
        "n_missing": sum(p is None for p in mine),
        "n_extra_pred_ids": len(extra),
        "extra_pred_ids": extra[:20],
        "n_duplicate_pred_rows": len(valid) - len(by_id),
        "n_invalid_pred_rows": len(preds) - len(valid),
        "scoring": {"wall_s": wall,
                    "examples_per_s": len(refs) / wall if wall > 0 else None,
                    "workers": workers,
                    "timeout_s": timeout,
                    "n_executed": sum(v["executed"] for v in verdicts),
                    "n_distinct_executed": len(blobs)},
        **({"examples": verdicts} if examples else {}),
    }


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------

def read_refs(path) -> list:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _try_json(line):
    try:
        return json.loads(line)
    except ValueError:
        return None


def read_preds(path) -> list:
    """Prediction rows; a line that is not JSON becomes None (an invalid row)."""
    with open(path, encoding="utf-8", errors="replace") as f:
        return [_try_json(line) for line in f if line.strip()]


def git_commit() -> Optional[str]:
    try:
        p = subprocess.run(["git", "-C", os.path.dirname(os.path.abspath(__file__)),
                            "rev-parse", "HEAD"],
                           capture_output=True, text=True, timeout=10)
        return p.stdout.strip() if p.returncode == 0 and p.stdout.strip() else None
    except (OSError, subprocess.SubprocessError):
        return None


def _json_object(text: str, source: str) -> dict:
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError(f"{source} must be a JSON object, got {type(value).__name__}")
    return value


def load_meta(meta: Optional[str], meta_file: Optional[str]) -> dict:
    """--meta-file first, --meta on top. Keys are free-form and not validated."""
    from_file = (_json_object(open(meta_file, encoding="utf-8").read(), "--meta-file")
                 if meta_file else {})
    return {**from_file, **(_json_object(meta, "--meta") if meta else {})}


def run_record(meta: dict, refs_path: str, preds_path: str, metrics: dict) -> dict:
    return {**meta,
            "scored_at": datetime.datetime.now(datetime.timezone.utc)
                                 .isoformat(timespec="seconds"),
            "refs": refs_path,
            "preds": preds_path,
            "git_commit": git_commit(),
            "metrics": metrics}


def append_line(path: str, record: dict) -> None:
    """Add exactly one JSON line; existing lines are never rewritten."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "ab+") as f:
        f.seek(0, os.SEEK_END)
        needs_newline = f.tell() > 0 and (f.seek(-1, os.SEEK_END), f.read(1))[1] != b"\n"
        f.write((b"\n" if needs_newline else b"")
                + json.dumps(record, ensure_ascii=False).encode("utf-8") + b"\n")


def _pct(x: float) -> str:
    return f"{100 * x:6.2f}%"


def _group_lines(title: str, groups: dict) -> list:
    return [f"{title:>12} {'n':>6} " + " ".join(f"{k:>13}" for k in VERDICTS),
            *(f"{key:>12} {g['n']:>6} " + " ".join(f"{_pct(g[k]):>13}" for k in VERDICTS)
              for key, g in groups.items())]


def _headline_group_lines(title: str, groups: dict) -> list:
    """The four headline rates of a grouped report (shape, combo, value sign)."""
    return [f"{title:>12} {'n':>6} " + " ".join(f"{k:>13}" for k in GROUP_RATES),
            *(f"{key:>12} {g['n']:>6} " + " ".join(f"{_pct(g[k]):>13}" for k in GROUP_RATES)
              for key, g in groups.items())]


def _wrong_digit_line(w: dict, top: int = 8) -> str:
    most = sorted(w["histogram"].items(), key=lambda kv: -kv[1])[:top]
    return (f"first wrong code digit (well formed, wrong value; n={w['n']}): "
            f"length differs {w['length_differs']}, code identical {w['code_identical']}, "
            f"most frequent index=count: {', '.join(f'{k}={v}' for k, v in most) or 'none'}")


def summary(m: dict) -> str:
    s, g = m["scoring"], m["gen_ms"]
    return "\n".join([
        f"examples: {m['n']}   missing: {m['n_missing']}   "
        f"extra prediction ids (ignored): {m['n_extra_pred_ids']}   "
        f"duplicate rows: {m['n_duplicate_pred_rows']}   "
        f"invalid rows: {m['n_invalid_pred_rows']}",
        *(f"  {k:<14}{_pct(m[k])}  ({m['counts'][k]}/{m['n']})" for k in VERDICTS),
        *(["structure: " + " | ".join(f"{k} {_pct(m[k])}" for k in STRUCT_RATES),
           "call_class: " + ", ".join(f"{k}={v}" for k, v in m["call_class"].items())]
          if m.get("call_class") else []),
        *([f"pairs: n {m['pairs']['n']} | both right {_pct(m['pairs']['both_right'])} | "
           f"exactly one right {_pct(m['pairs']['exactly_one_right'])}"]
          if "pairs" in m else []),
        *([f"paired control: n {m['paired_control']['n']} | both right "
           f"{_pct(m['paired_control']['both_right'])} | only test "
           f"{_pct(m['paired_control']['only_test'])} | only control "
           f"{_pct(m['paired_control']['only_control'])} | both wrong "
           f"{_pct(m['paired_control']['both_wrong'])}"]
          if "paired_control" in m else []),
        *(["flow: " + " | ".join(f"{k} {_pct(m[k])}" for k in FLOW_RATES),
           "branch_class: " + ", ".join(f"{k}={v}" for k, v in m["branch_class"].items()),
           f"timeout: {m['timeout']}   no_halt: {m['no_halt']}"]
          if "flow_ok" in m else []),
        *([f"triples: n {m['triples']['n']} | all right "
           f"{_pct(m['triples']['all_right'])}" +
           (f" | all right value+flow {_pct(m['triples']['all_right_value_and_flow'])}"
            if "all_right_value_and_flow" in m["triples"] else "")]
          if "triples" in m else []),
        *([f"natural twins: n {m['natural_twins']['n']} | both right "
           f"{_pct(m['natural_twins']['both_right'])}" +
           (f" | both right value+flow {_pct(m['natural_twins']['both_right_value_and_flow'])}"
            if "both_right_value_and_flow" in m["natural_twins"] else "")]
          if "natural_twins" in m else []),
        "failures: " + (", ".join(f"{k}={v}" for k, v in m["failures"].items()) or "none"),
        *_group_lines("digits", m["by_digits"]),
        *_group_lines("code bytes", m["by_code_bytes"]),
        *(line for field, title in (("by_shape", "shape"), ("by_combo", "combo"),
                                    ("by_held_out_combo", "held out"),
                                    ("by_value_sign", "value sign"))
          if field in m for line in _headline_group_lines(title, m[field])),
        _wrong_digit_line(m["first_wrong_digit"]),
        "gen_ms: " + (f"mean {g['mean']:.2f}, median {g['median']:.2f} (n={g['n']})"
                      if g["n"] else "not reported"),
        f"scoring: {s['wall_s']:.2f}s, {s['examples_per_s']:.0f} examples/s, "
        f"{s['workers']} workers, {s['n_executed']} executed "
        f"({s['n_distinct_executed']} distinct)",
    ])


def _first_difference(a: str, b: str) -> Optional[int]:
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y),
                None if len(a) == len(b) else min(len(a), len(b)))


def failure_lines(refs, preds_by_id, verdicts, k: int) -> list:
    """Up to k failing examples, one line each, for a quick look at a model."""
    def line(ref, v):
        out = (preds_by_id.get(ref["id"]) or {}).get("output")
        diff = _first_difference(out, ref["target_hex"]) if isinstance(out, str) else None
        shown = repr(out if not isinstance(out, str) or len(out) <= 80 else out[:80] + "...")
        return (f"  {v['id']}: {v['failure']}  want exit({ref['value']})  "
                f"got exit_value={v['exit_value']} returncode={v['returncode']}  "
                f"first differing hex digit: {diff}  output={shown}")
    failing = [(r, v) for r, v in zip(refs, verdicts) if v["failure"] is not None]
    return [line(r, v) for r, v in failing[:k]]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--refs", required=True, help="reference rows (JSONL)")
    ap.add_argument("--preds", required=True, help="prediction rows (JSONL)")
    ap.add_argument("--out", help="write the aggregates to this JSON file")
    ap.add_argument("--append", help="add one JSON line with metadata + aggregates")
    ap.add_argument("--meta", help="free-form JSON object stored with --append")
    ap.add_argument("--meta-file", help="same, read from a file (--meta wins on clashes)")
    ap.add_argument("--workers", type=int, default=None, help="default: all CPU cores")
    ap.add_argument("--timeout", type=float, default=TIMEOUT_S, help="seconds per program")
    ap.add_argument("--show-failures", type=int, default=0, metavar="K")
    ap.add_argument("--verdicts", help="write per-example verdicts to this JSONL file")
    ap.add_argument("--contract", help="func2 contract.json, or a data directory holding it; "
                                       "default: contract.json beside --refs when present")
    ap.add_argument("--control-refs", help="reference rows of the paired control file")
    ap.add_argument("--control-preds", help="predictions for --control-refs")
    args = ap.parse_args(argv)

    if not elf.qemu_available():
        print(f"error: {elf.QEMU} not found on PATH (Ubuntu: apt install qemu-user)",
              file=sys.stderr)
        return 2
    try:
        meta = load_meta(args.meta, args.meta_file)      # fail before the work, not after
    except (OSError, ValueError) as e:
        print(f"error: bad metadata: {e}", file=sys.stderr)
        return 2

    if bool(args.control_refs) != bool(args.control_preds):
        print("error: --control-refs and --control-preds go together", file=sys.stderr)
        return 2
    contract = args.contract
    if contract is None:
        beside = Path(args.refs).resolve().parent / "contract.json"
        contract = beside if beside.exists() else None
    trained = load_trained_layouts(contract)
    refs, preds = read_refs(args.refs), read_preds(args.preds)
    result = score(refs, preds, workers=args.workers, timeout=args.timeout,
                   examples=True, trained=trained)
    verdicts = result.pop("examples")
    if args.control_refs:
        control_refs = read_refs(args.control_refs)
        control_preds = read_preds(args.control_preds)
        control = score(control_refs, control_preds, workers=args.workers,
                        timeout=args.timeout, examples=True, trained=trained)
        paired = paired_control_report(refs, verdicts, control_refs,
                                       control.pop("examples"))
        if paired:
            result["paired_control"] = paired
    print(summary(result))

    if args.show_failures > 0:
        by_id = {p["id"]: p for p in reversed(preds)
                 if isinstance(p, dict) and isinstance(p.get("id"), str)}
        print(f"first failures (up to {args.show_failures}):")
        print("\n".join(failure_lines(refs, by_id, verdicts, args.show_failures)) or "  none")
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
            f.write("\n")
    if args.verdicts:
        os.makedirs(os.path.dirname(os.path.abspath(args.verdicts)), exist_ok=True)
        with open(args.verdicts, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(v) + "\n" for v in verdicts)
    if args.append:
        append_line(args.append, run_record(meta, args.refs, args.preds, result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
