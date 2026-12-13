#!/usr/bin/env python3
"""Tests for score.py. Plain python3, no pytest:  python3 scripts/minelf/test_score.py

References are built here, with elf.build() around a small program per value
(one "multiply by 10, add the digit" block per decimal digit), so the tests
need no dataset file and run on any machine with qemu-riscv64.

Also writes a refs/preds pair for timing the command line:
  test_score.py --make-selftest <dir> <n> [--corrupt-every K]
"""
import glob
import json
import os
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import elf    # noqa: E402
import score  # noqa: E402

MUST_HAVE = (256, 512, 2048, 4096)             # exit codes mod 256 are all 0
TEST_VALUES = sorted({*range(1, 151), *range(151, 10001, 61), *MUST_HAVE, 9999, 10000})
# "li a7,93; c.li a0,0; ecall": a program for 0 that is shorter than any built
# by code_for(). test_environment() checks that it really exits 0.
CODE_ZERO = bytes.fromhex("9308d005" "0145" "73000000")
CODE_LOOP = bytes.fromhex("01a0")              # c.j 0: jumps to itself forever
CODE_ILLEGAL = bytes(4)                        # all-zero instruction: SIGILL


# --------------------------------------------------------------------------
# Building references and predictions
# --------------------------------------------------------------------------

LI_T0_10, LI_A0_0 = bytes.fromhex("9302a000"), bytes.fromhex("13050000")
MUL_A0_T0, LI_A7_93 = bytes.fromhex("33055502"), bytes.fromhex("9308d005")


def addi_a0(digit: int) -> bytes:
    return (digit << 20 | 0x50513).to_bytes(4, "little")


def code_for(value: int) -> bytes:
    """Code that exits with `value`: a0 = a0 * 10 + d for each decimal digit d."""
    blocks = b"".join(MUL_A0_T0 + addi_a0(int(d)) for d in str(value))
    return LI_T0_10 + LI_A0_0 + blocks + LI_A7_93 + elf.ECALL


def load_codes(wanted) -> dict:
    """{value: code bytes} for the wanted values."""
    return {n: code_for(n) for n in wanted}


DIGIT_AT = 2 * (len(LI_T0_10 + LI_A0_0 + MUL_A0_T0) + 2)   # hex index in the code of the first digit: 28


def make_ref(value: int, code: bytes, prefix: str = "returns", **extra) -> dict:
    return {"id": f"{prefix}-{value}", "task": "returns",
            "prompt": f"Write a program that returns {value}", "value": value,
            "target_hex": elf.to_hex(elf.build(code)), "code_hex": code.hex(),
            "digits": len(str(value)), "phrasing": 0, **extra}


def addi_a0_imm(imm: int) -> bytes:
    """addi a0, x0, imm (12-bit signed immediate)."""
    return ((imm & 0xFFF) << 20 | 0x50513).to_bytes(4, "little")


def code_for_signed(value: int) -> bytes:
    """Code that exits with a signed value that fits one addi (e.g. -2)."""
    return addi_a0_imm(value) + LI_A7_93 + elf.ECALL


def make_pred(ref: dict, output=None, stopped=True, gen_ms=12.5) -> dict:
    return {"id": ref["id"], "output": ref["target_hex"] if output is None else output,
            "stopped": stopped, "gen_ms": gen_ms}


def with_bytes(hex_text: str, offset: int, new: bytes) -> str:
    blob = bytes.fromhex(hex_text)
    return (blob[:offset] + new + blob[offset + len(new):]).hex()


def with_sizes(hex_text: str, filesz: int, memsz: int) -> str:
    return with_bytes(hex_text, elf.EHDR_SIZE + 32,
                      filesz.to_bytes(8, "little") + memsz.to_bytes(8, "little"))


def program(code: bytes) -> str:
    return elf.to_hex(elf.build(code))


def func_ref(example: tuple, number: int) -> dict:
    """A function reference row from one FUNC_EXAMPLES entry."""
    n_functions, n_calls, positions, value, prompt, target = example
    return {"id": f"func-example-{number}", "task": "func", "prompt": prompt,
            "value": value, "target_hex": target,
            "code_hex": target[2 * elf.HEADER_SIZE:], "digits": 2, "phrasing": 0,
            "shape": "C", "ops": "", "combo": "C:1:only", "operands": [],
            "expr": "", "held_out_combo": False, "n_functions": n_functions,
            "n_calls": n_calls,
            "calls": [{"target": "f", "position": p, "index": 0, "offset": 0}
                      for p in positions]}


def jal_word(rd: int, imm: int) -> bytes:
    """The spec's J-type encoder, for building mutated calls in tests."""
    u = imm & 0x1FFFFF
    word = (((u >> 20) & 1) << 31 | ((u >> 1) & 0x3FF) << 21
            | ((u >> 11) & 1) << 20 | ((u >> 12) & 0xFF) << 12 | rd << 7 | 0x6F)
    return word.to_bytes(4, "little")


def code_words_of(code: bytes) -> list:
    return [int.from_bytes(code[i:i + 4], "little") for i in range(0, len(code), 4)]


def jal_ra_sites(code: bytes) -> list:
    """Byte offsets of the `jal ra` words in a code string."""
    return [4 * i for i, w in enumerate(code_words_of(code))
            if score.is_jal(w) and score.rd_of(w) == 1]


# --------------------------------------------------------------------------
# Corruption cases: (name, reference value, output(ref, codes), stopped, expected)
# expected = (well_formed, runs, value_correct, exact, code_exact, failure, executed)
# --------------------------------------------------------------------------

T, F = True, False
n_bytes = lambda ref: len(ref["target_hex"]) // 2   # noqa: E731

CASES = (
    ("perfect",            42,   lambda r, c: r["target_hex"],                   T, (T, T, T, T, T, None, T)),
    ("256_answered_0",     256,  lambda r, c: program(CODE_ZERO),                T, (T, T, F, F, F, "wrong_value", T)),
    ("256_answered_512",   256,  lambda r, c: program(c[512]),                   T, (T, T, F, F, F, "wrong_value", T)),
    ("4096_answered_2048", 4096, lambda r, c: program(c[2048]),                  T, (T, T, F, F, F, "wrong_value", T)),
    ("2048_answered_4096", 2048, lambda r, c: program(c[4096]),                  T, (T, T, F, F, F, "wrong_value", T)),
    ("wrong_value_plain",  7,    lambda r, c: program(c[8]),                     T, (T, T, F, F, F, "wrong_value", T)),
    ("truncated_no_ecall", 300,  lambda r, c: r["target_hex"][:-8],              T, (F, F, F, F, F, "truncated", T)),
    ("truncated_header",   301,  lambda r, c: r["target_hex"][:100],             T, (F, F, F, F, F, "truncated", T)),
    ("too_short_garbage",  302,  lambda r, c: "ab" * 50,                         T, (F, F, F, F, F, "too_short", T)),
    ("odd_length",         303,  lambda r, c: r["target_hex"][:-1],              T, (F, F, F, F, F, "odd_length", F)),
    ("uppercase",          304,  lambda r, c: r["target_hex"].upper(),           T, (F, F, F, F, F, "uppercase", F)),
    ("not_hex",            42,   lambda r, c: 'print("42")',                     T, (F, F, F, F, F, "not_hex", F)),
    ("hex_then_text",      305,  lambda r, c: r["target_hex"] + "<eos>",         T, (F, F, F, F, F, "not_hex", F)),
    ("whitespace",         306,  lambda r, c: " ".join(r["target_hex"]),         T, (F, F, F, F, F, "whitespace", F)),
    ("trailing_newline",   307,  lambda r, c: r["target_hex"] + "\n",            T, (F, F, F, F, F, "whitespace", F)),
    ("empty",              308,  lambda r, c: "",                                T, (F, F, F, F, F, "empty", F)),
    ("no_stop_perfect",    309,  lambda r, c: r["target_hex"],                   F, (F, T, T, T, T, "no_stop", T)),
    ("no_stop_runs_on",    310,  lambda r, c: r["target_hex"] + "00" * 40,       F, (F, T, T, F, F, "no_stop", T)),
    ("size_field_both",    311,  lambda r, c: with_sizes(r["target_hex"], n_bytes(r) + 1, n_bytes(r) + 1),
                                                                                 T, (F, T, T, F, T, "size_field", T)),
    # QEMU refuses memsz > filesz in this read+execute segment ("PT_LOAD with non-writable bss").
    ("size_field_memsz",   312,  lambda r, c: with_sizes(r["target_hex"], n_bytes(r), n_bytes(r) + 8),
                                                                                 T, (F, F, F, F, T, "size_field", T)),
    ("size_field_small",   320,  lambda r, c: with_sizes(r["target_hex"], n_bytes(r) - 4, n_bytes(r) - 4),
                                                                                 T, (F, T, T, F, T, "size_field", T)),
    ("header_class_byte",  313,  lambda r, c: with_bytes(r["target_hex"], 4, b"\x01"),
                                                                                 T, (T, F, F, F, T, "qemu_rejected", T)),
    ("header_magic_byte",  314,  lambda r, c: with_bytes(r["target_hex"], 0, b"\x00"),
                                                                                 T, (T, F, F, F, T, "qemu_rejected", T)),
    ("megabyte_of_zeros",  315,  lambda r, c: "0" * (1 << 20),                   T, (F, F, F, F, F, "too_long", F)),
    ("megabyte_no_stop",   316,  lambda r, c: "0" * (1 << 20),                   F, (F, F, F, F, F, "no_stop", F)),
    ("illegal_instruction", 317, lambda r, c: program(CODE_ILLEGAL),             T, (T, F, F, F, F, "fault_sigill", T)),
    ("bad_entry_point",    318,  lambda r, c: with_bytes(r["target_hex"], 26, b"\x02"),
                                                                                 T, (T, F, F, F, T, "fault_sigsegv", T)),
    ("output_not_string",  319,  lambda r, c: 42,                                T, (F, F, F, F, F, "not_text", F)),
)
CASE_VALUES = {v for _, v, *_ in CASES} | {8, 512}
FIELDS = ("well_formed", "runs", "value_correct", "exact", "code_exact", "failure", "executed")


# The fourteen verified examples of the functions-run specification: the
# reference compiler's target, checked against the assembler and QEMU. Fields:
# (n_functions, n_calls, call positions in code order, value, prompt, target_hex).
FUNC_EXAMPLES = [
    # 1. train, shape C
    (1, 1, [0], 54, 'Define f(x) as x plus x. Write a program that returns f(27)',
     '7f454c460201010000000000000000000200f30001000000780001000000000040000000000000000000000000000000050000004000380001000000000000000100000005000000000000000000000000000100000000000000010000000000b400000000000000b40000000000000000100000000000006f0080011303050013050300930503003305b500678000009302a0001305000033055502130525003305550213057500eff05ffd9308d00573000000'),
    # 2. train, shape CL
    (2, 1, [0], 26, 'Let g(x, y) be (x + y) * 3. Let f(x) be x - 4. What is g(4 + 2, 5) - 7?',
     '7f454c460201010000000000000000000200f300010000007800010000000000400000000000000000000000000000000500000040003800010000000000000001000000050000000000000000000000000001000000000000000100000000000801000000000000080100000000000000100000000000006f008004130305009383050013050300938503003305b50093050000b3855502938535003305b50267800000130305001305030093050000b3855502938545003305b540678000009302a00013050000330555021305450093050000b3855502938525003305b50093050000b385550293855500eff01ff993050000b3855502938575003305b5409308d00573000000'),
    # 3. train, shape LC, s0 saves the left operand
    (2, 1, [1], 47, 'g(x) = x * x. f(x, y) = x - (y + 2). Compute 50 - f(9, 4)',
     '7f454c460201010000000000000000000200f300010000007800010000000000400000000000000000000000000000000500000040003800010000000000000001000000050000000000000000000000000001000000000000000100000000000401000000000000040100000000000000100000000000006f0000041303050013050300930503003305b5026780000013030500938305001305030093850300130600003306560213062600b385c5003305b540678000009302a00013050000330555021305550033055502130505001304050013050000330555021305950093050000b385550293854500eff05ffa93050500130504003305b5409308d00573000000'),
    # 4. test_new_values, shape LC
    (1, 1, [0], 838, 'The function f(x) is (x plus 3) times 25. Calculate 13 plus f(30)',
     '7f454c460201010000000000000000000200f30001000000780001000000000040000000000000000000000000000000050000004000380001000000000000000100000005000000000000000000000000000100000000000000010000000000f800000000000000f80000000000000000100000000000006f008003130305001305030093050000b3855502938535003305b50093050000b385550293852500b3855502938555003305b502678000009302a0001305000033055502130515003305550213053500130405001305000033055502130535003305550213050500eff0dff993050500130504003305b5009308d00573000000'),
    # 5. test_new_combinations, P:diff
    (2, 2, [0, 1], 26, 'Define f(x) as x + x. Define g(x, y) as x * y. What is f(3) + g(4, 5)?',
     '7f454c460201010000000000000000000200f30001000000780001000000000040000000000000000000000000000000050000004000380001000000000000000100000005000000000000000000000000000100000000000000010000000000f000000000000000f00000000000000000100000000000006f0000031303050013050300930503003305b50067800000130305009383050013050300938503003305b502678000009302a000130500003305550213053500eff05ffc1304050013050000330555021305450093050000b385550293855500eff09ffb93050500130504003305b5009308d00573000000'),
    # 6. test_new_combinations, P:same
    (1, 2, [0, 0], 1598, 'Take g(x) to be (x times x) minus 2. Evaluate g(6) times g(7)',
     '7f454c460201010000000000000000000200f30001000000780001000000000040000000000000000000000000000000050000004000380001000000000000000100000005000000000000000000000000000100000000000000010000000000dc00000000000000dc0000000000000000100000000000006f0080021303050013050300930503003305b50293050000b3855502938525003305b540678000009302a000130500003305550213056500eff0dffc13040500130500003305550213057500eff09ffb93050500130504003305b5029308d00573000000'),
    # 7. test_new_combinations, N1:diff
    (2, 2, [0, 1], 77, 'Suppose g(x) = x + 6. Suppose f(x, y) = x * (y - 2). A program that returns f(g(5), 9)',
     '7f454c460201010000000000000000000200f30001000000780001000000000040000000000000000000000000000000050000004000380001000000000000000100000005000000000000000000000000000100000000000000010000000000ec00000000000000ec0000000000000000100000000000006f008004130305001305030093050000b3855502938565003305b5006780000013030500938305001305030093850300130600003306560213062600b385c5403305b502678000009302a000130500003305550213055500eff0dffa93050000b385550293859500eff09ffb9308d00573000000'),
    # 8. test_new_combinations, N1:same
    (1, 2, [0, 0], 32746, 'Given f(x) = (x * x) - 15. What does f(f(14)) equal?',
     '7f454c460201010000000000000000000200f30001000000780001000000000040000000000000000000000000000000050000004000380001000000000000000100000005000000000000000000000000000100000000000000010000000000d000000000000000d00000000000000000100000000000006f0000031303050013050300930503003305b50293050000b385550293851500b3855502938555003305b540678000009302a0001305000033055502130515003305550213054500eff0dffbeff09ffb9308d00573000000'),
    # 9. test_new_combinations, N2:diff
    (2, 2, [1, 0], 32, 'f(x, y) := x - y. g(x) := x * 4. Write a program that computes f(40, g(2))',
     '7f454c460201010000000000000000000200f30001000000780001000000000040000000000000000000000000000000050000004000380001000000000000000100000005000000000000000000000000000100000000000000010000000000f000000000000000f00000000000000000100000000000006f008003130305009383050013050300938503003305b54067800000130305001305030093050000b3855502938545003305b502678000009302a000130500003305550213054500330555021305050013040500130500003305550213052500eff0dffb9305050013050400eff09ff99308d00573000000'),
    # 10. test_new_combinations, N2:same
    (1, 2, [0, 0], 150, 'Let g(x, y) be (x plus 2) times y. The result of g(3, g(4, 5))',
     '7f454c460201010000000000000000000200f30001000000780001000000000040000000000000000000000000000000050000004000380001000000000000000100000005000000000000000000000000000100000000000000010000000000e800000000000000e80000000000000000100000000000006f00c00213030500938305001305030093050000b3855502938525003305b500938503003305b502678000009302a0001305000033055502130535001304050013050000330555021305450093050000b385550293855500eff0dffa9305050013050400eff01ffa9308d00573000000'),
    # 11. test_deeper, N3
    (2, 3, [0, 1, 0], 28, 'Define f(x) as x + 3. Define g(x) as x * x. Give me a program that returns f(g(f(2)))',
     '7f454c460201010000000000000000000200f30001000000780001000000000040000000000000000000000000000000050000004000380001000000000000000100000005000000000000000000000000000100000000000000010000000000d000000000000000d00000000000000000100000000000006f004003130305001305030093050000b3855502938535003305b500678000001303050013050300930503003305b502678000009302a000130500003305550213052500eff01ffceff09ffdeff09ffb9308d00573000000'),
    # 12. test_deeper, P3
    (2, 3, [1, 0, 1], 133, 'g(x) = x * 5. f(x) = x - 2. Please compute (f(6) + g(3)) * f(9)',
     '7f454c460201010000000000000000000200f300010000007800010000000000400000000000000000000000000000000500000040003800010000000000000001000000050000000000000000000000000001000000000000000100000000001001000000000000100100000000000000100000000000006f00c003130305001305030093050000b3855502938555003305b50267800000130305001305030093050000b3855502938525003305b540678000009302a000130500003305550213056500eff05ffd13040500130500003305550213053500eff05ffa93050500130504003305b50013040500130500003305550213059500eff01ffa93050500130504003305b5029308d00573000000'),
    # 13. test_deeper, N1P
    (2, 3, [1, 0, 1], 10, 'The function f(x) is x times x. The function g(x, y) is x plus y. A program computing f(g(2, 3)) minus g(7, 8)',
     '7f454c460201010000000000000000000200f300010000007800010000000000400000000000000000000000000000000500000040003800010000000000000001000000050000000000000000000000000001000000000000000100000000000001000000000000000100000000000000100000000000006f0000031303050013050300930503003305b50267800000130305009383050013050300938503003305b500678000009302a00013050000330555021305250093050000b385550293853500eff0dffceff05ffb1304050013050000330555021305750093050000b385550293858500eff09ffa93050500130504003305b5409308d00573000000'),
    # 14. test_deeper, PN1
    (2, 3, [1, 1, 0], 34, 'Take g(x) to be x + 7. Take f(x) to be x * 3. Write a program that returns f(5) + g(f(4))',
     '7f454c460201010000000000000000000200f30001000000780001000000000040000000000000000000000000000000050000004000380001000000000000000100000005000000000000000000000000000100000000000000010000000000f400000000000000f40000000000000000100000000000006f00c003130305001305030093050000b3855502938575003305b50067800000130305001305030093050000b3855502938535003305b502678000009302a000130500003305550213055500eff05ffd13040500130500003305550213054500eff01ffceff01ffa93050500130504003305b5009308d00573000000'),
]


# Control-flow references built with the prototype compiler
# (design/control-flow/codegen-tmp/proto.py, copied into scorer-tmp).
# (id, value, code_hex, layout, n_functions, n_calls, [(target, position)])
CF_VECTORS = [
    ('cf-cmp-<-i0', 25, '6f004005130305001305030093050000b385550293851500b385550293850500635eb5001305030093050000b3855502938525003305b5026f0080011305030093050000b3855502938535003305b540678000009302a000130500003305550213054500eff01ffa130405001305000033055502130525003305550213050500eff05ff893050500130504003305b5009308d00573000000', 'ENTRY Wx Rx0 L1 BGE0>9 Rx0 L1 OP0 JF>12 Rx0 L1 OP0 RET T0 L0 CALL SAVE L0 CALL MVA1 REST OP0 A7 ECALL', 1, 2, [('f', 0), ('f', 0)]),
    ('cf-cmp->=-i0', 41, '6f004005130305001305030093050000b385550293851500b385550293850500634eb5001305030093050000b3855502938525003305b5026f0080011305030093050000b3855502938535003305b540678000009302a000130500003305550213054500eff01ffa130405001305000033055502130525003305550213050500eff05ff893050500130504003305b5009308d00573000000', 'ENTRY Wx Rx0 L1 BLT0>9 Rx0 L1 OP0 JF>12 Rx0 L1 OP0 RET T0 L0 CALL SAVE L0 CALL MVA1 REST OP0 A7 ECALL', 1, 2, [('f', 0), ('f', 0)]),
    ('cf-cmp->-i0', 41, '6f004005130305001305030093050000b385550293851500b38555029385050063dea5001305030093050000b3855502938525003305b5026f0080011305030093050000b3855502938535003305b540678000009302a000130500003305550213054500eff01ffa130405001305000033055502130525003305550213050500eff05ff893050500130504003305b5009308d00573000000', 'ENTRY Wx Rx0 L1 BGEs0>9 Rx0 L1 OP0 JF>12 Rx0 L1 OP0 RET T0 L0 CALL SAVE L0 CALL MVA1 REST OP0 A7 ECALL', 1, 2, [('f', 0), ('f', 0)]),
    ('cf-cmp-<=-i0', 25, '6f004005130305001305030093050000b385550293851500b38555029385050063cea5001305030093050000b3855502938525003305b5026f0080011305030093050000b3855502938535003305b540678000009302a000130500003305550213054500eff01ffa130405001305000033055502130525003305550213050500eff05ff893050500130504003305b5009308d00573000000', 'ENTRY Wx Rx0 L1 BLTs0>9 Rx0 L1 OP0 JF>12 Rx0 L1 OP0 RET T0 L0 CALL SAVE L0 CALL MVA1 REST OP0 A7 ECALL', 1, 2, [('f', 0), ('f', 0)]),
    ('cf-cmp-=-i0', 18, '6f004005130305001305030093050000b385550293851500b385550293850500631eb5001305030093050000b3855502938525003305b5026f0080011305030093050000b3855502938535003305b540678000009302a000130500003305550213054500eff01ffa130405001305000033055502130525003305550213050500eff05ff893050500130504003305b5009308d00573000000', 'ENTRY Wx Rx0 L1 BNE0>9 Rx0 L1 OP0 JF>12 Rx0 L1 OP0 RET T0 L0 CALL SAVE L0 CALL MVA1 REST OP0 A7 ECALL', 1, 2, [('f', 0), ('f', 0)]),
    ('cf-cmp-!=-i0', 48, '6f004005130305001305030093050000b385550293851500b385550293850500630eb5001305030093050000b3855502938525003305b5026f0080011305030093050000b3855502938535003305b540678000009302a000130500003305550213054500eff01ffa130405001305000033055502130525003305550213050500eff05ff893050500130504003305b5009308d00573000000', 'ENTRY Wx Rx0 L1 BEQ0>9 Rx0 L1 OP0 JF>12 Rx0 L1 OP0 RET T0 L0 CALL SAVE L0 CALL MVA1 REST OP0 A7 ECALL', 1, 2, [('f', 0), ('f', 0)]),
    ('cf-cmp-<-i1', 35, '6f0040061303050013050000330555021305550093050300130600003306560213061600330656021306060063dec50093050300130600003306560213062600b385c5026f00800193050300130600003306560213063600b385c5403305b500678000009302a000130500003305550213054500eff01ff9130405001305000033055502130525003305550213050500eff05ff793050500130504003305b5009308d00573000000', 'ENTRY Wx L0 Rx1 L2 BGE1>10 Rx1 L2 OP1 JF>13 Rx1 L2 OP1 OP0 RET T0 L0 CALL SAVE L0 CALL MVA1 REST OP0 A7 ECALL', 1, 2, [('f', 0), ('f', 0)]),
    ('cf-cmp->=-i1', 51, '6f0040061303050013050000330555021305550093050300130600003306560213061600330656021306060063cec50093050300130600003306560213062600b385c5026f00800193050300130600003306560213063600b385c5403305b500678000009302a000130500003305550213054500eff01ff9130405001305000033055502130525003305550213050500eff05ff793050500130504003305b5009308d00573000000', 'ENTRY Wx L0 Rx1 L2 BLT1>10 Rx1 L2 OP1 JF>13 Rx1 L2 OP1 OP0 RET T0 L0 CALL SAVE L0 CALL MVA1 REST OP0 A7 ECALL', 1, 2, [('f', 0), ('f', 0)]),
    ('cf-cmp->-i1', 51, '6f00400613030500130500003305550213055500930503001306000033065602130616003306560213060600635eb60093050300130600003306560213062600b385c5026f00800193050300130600003306560213063600b385c5403305b500678000009302a000130500003305550213054500eff01ff9130405001305000033055502130525003305550213050500eff05ff793050500130504003305b5009308d00573000000', 'ENTRY Wx L0 Rx1 L2 BGEs1>10 Rx1 L2 OP1 JF>13 Rx1 L2 OP1 OP0 RET T0 L0 CALL SAVE L0 CALL MVA1 REST OP0 A7 ECALL', 1, 2, [('f', 0), ('f', 0)]),
    ('cf-cmp-<=-i1', 35, '6f00400613030500130500003305550213055500930503001306000033065602130616003306560213060600634eb60093050300130600003306560213062600b385c5026f00800193050300130600003306560213063600b385c5403305b500678000009302a000130500003305550213054500eff01ff9130405001305000033055502130525003305550213050500eff05ff793050500130504003305b5009308d00573000000', 'ENTRY Wx L0 Rx1 L2 BLTs1>10 Rx1 L2 OP1 JF>13 Rx1 L2 OP1 OP0 RET T0 L0 CALL SAVE L0 CALL MVA1 REST OP0 A7 ECALL', 1, 2, [('f', 0), ('f', 0)]),
    ('cf-cmp-=-i1', 28, '6f00400613030500130500003305550213055500930503001306000033065602130616003306560213060600639ec50093050300130600003306560213062600b385c5026f00800193050300130600003306560213063600b385c5403305b500678000009302a000130500003305550213054500eff01ff9130405001305000033055502130525003305550213050500eff05ff793050500130504003305b5009308d00573000000', 'ENTRY Wx L0 Rx1 L2 BNE1>10 Rx1 L2 OP1 JF>13 Rx1 L2 OP1 OP0 RET T0 L0 CALL SAVE L0 CALL MVA1 REST OP0 A7 ECALL', 1, 2, [('f', 0), ('f', 0)]),
    ('cf-cmp-!=-i1', 58, '6f00400613030500130500003305550213055500930503001306000033065602130616003306560213060600638ec50093050300130600003306560213062600b385c5026f00800193050300130600003306560213063600b385c5403305b500678000009302a000130500003305550213054500eff01ff9130405001305000033055502130525003305550213050500eff05ff793050500130504003305b5009308d00573000000', 'ENTRY Wx L0 Rx1 L2 BEQ1>10 Rx1 L2 OP1 JF>13 Rx1 L2 OP1 OP0 RET T0 L0 CALL SAVE L0 CALL MVA1 REST OP0 A7 ECALL', 1, 2, [('f', 0), ('f', 0)]),
    ('cf-main-if-call-condition', 90, '6f0080011303050013050300930503003305b500678000009302a000130500003305550213057500eff0dffd93050000b385550293851500b385550293854500630eb50013050000330555021305350033055502130505006f00c0011305000033055502130545003305550213055500eff05ff99308d00573000000', 'ENTRY Wx Rx0 Rx1 OP0 RET T0 L0 CALL L1 BEQ0>13 L0 JF>15 L0 CALL A7 ECALL', 1, 2, [('d', 0), ('d', 0)]),
    ('cf-if-else-literal', 13, '6f00c004130305001305030093050000b385550293851500b385550293850500635eb5001305030093050000b3855502938525003305b5026f000001130500003305550213055500678000009302a000130500003305550213054500eff09ffa130405001305000033055502130525003305550213050500eff0dff893050500130504003305b5009308d00573000000', 'ENTRY Wx Rx0 L1 BGE0>9 Rx0 L1 OP0 JF>10 L0 RET T0 L0 CALL SAVE L0 CALL MVA1 REST OP0 A7 ECALL', 1, 2, [('f', 0), ('f', 0)]),
    ('cf-nested-arm', 25, '6f008007130305001305030093050000b385550293851500b3855502938505006350b5041305030093050000b38555029385050063dea5001305030093050000b3855502938525003305b5026f0000011305000033055502130575006f0080011305030093050000b3855502938535003305b540678000009302a000130500003305550213054500eff0dff7130405001305000033055502130525003305550213050500eff01ff693050500130504003305b5009308d00573000000', 'ENTRY Wx Rx0 L1 BGE0>14 Rx0 L1 BGEs0>12 Rx0 L1 OP0 JF>13 L0 JF>17 Rx0 L1 OP0 RET T0 L0 CALL SAVE L0 CALL MVA1 REST OP0 A7 ECALL', 1, 2, [('f', 0), ('f', 0)]),
    ('cf-two-functions', 22, '6f008008130305001305030093050000b385550293851500b385550293850500635eb5001305030093050000b3855502938525003305b5026f0080011305030093050000b3855502938535003305b5406780000013030500938305001305030093850300634ab50013050300938503003305b5006f00000113050300938503003305b540678000009302a000130500003305550213054500eff0dff61304050013050000330555021305950093050000b385550293855500eff0dff993050500130504003305b5009308d00573000000', 'ENTRY Wx Rx0 L1 BGE0>9 Rx0 L1 OP0 JF>12 Rx0 L1 OP0 RET Wx PY Rx0 Ry1 BLT0>22 Rx0 Ry1 OP0 JF>25 Rx0 Ry1 OP0 RET T0 L0 CALL SAVE L0 L1 CALL MVA1 REST OP0 A7 ECALL', 2, 2, [('f', 0), ('g', 1)]),
    ('cf-loop-counted-sum', 385, '6f00000713030500130500003305550213050500130e0500130500003305550213051500930e050013850e009305030063cca50213050e0093850e0013860e00b385c5023305b500130e050013850e0093050000b3855502938515003305b500930e05006ff05ffc13050e00678000009302a0001305000033055502130515003305550213050500eff0dff79308d00573000000', 'ENTRY Wx L0 Wu L0 Wv Rv0 Rx1 BLTs0>20 Ru0 Rv1 Rv2 OP1 OP0 Wu Rv0 L1 OP0 Wv JB>6 Ru0 RET T0 L0 CALL A7 ECALL', 1, 1, [('s', 0)]),
    ('cf-loop-repeat-product', 243, '6f00c0061303050093830500130500003305550213051500130e0500130500003305550213051500930e050013850e009385030063c8a50213050e00930503003305b502130e050013850e0093050000b3855502938515003305b500930e05006ff0dffc13050e00678000009302a00013050000330555021305350093050000b385550293855500eff0dff79308d00573000000', 'ENTRY Wx PY L0 Wu L0 Wv Rv0 Ry1 BLTs0>19 Ru0 Rx1 OP0 Wu Rv0 L1 OP0 Wv JB>7 Ru0 RET T0 L0 L1 CALL A7 ECALL', 1, 1, [('p', 0)]),
    ('cf-loop-while-doubling', 6, '6f00c0051303050093830500130500003305550213050500130e050013050300938503006358b50213050300930503003305b5001303050013050e0093050000b3855502938515003305b500130e05006ff0dffc13050e00678000009302a00013050000330555021305350093050000b385550293851500b385550293850500b385550293850500eff0dff79308d00573000000', 'ENTRY Wx PY L0 Wu Rx0 Ry1 BGE0>17 Rx0 Rx1 OP0 Wx Ru0 L1 OP0 Wu JB>5 Ru0 RET T0 L0 L1 CALL A7 ECALL', 1, 1, [('c', 0)]),
    ('cf-loop-gcd-if-inside', 12, '6f00400513030500938305001305030093850300630cb502130503009385030063dca50013050300938503003305b540130305006f00400113850300930503003305b540930305006ff05ffc13050300678000009302a000130500003305550213058500330555021305450093050000b385550293853500b385550293856500eff05ff89308d00573000000', 'ENTRY Wx PY Rx0 Ry1 BEQ0>19 Rx0 Ry1 BGEs0>14 Rx0 Ry1 OP0 Wx JF>18 Ry0 Rx1 OP0 Wy JB>3 Rx0 RET T0 L0 L1 CALL A7 ECALL', 1, 1, [('g', 0)]),
]


# --------------------------------------------------------------------------
# Tiny test harness
# --------------------------------------------------------------------------

FAILED = []


def check(name: str, condition: bool, detail: str = "") -> None:
    if not condition:
        FAILED.append(name)
    print(f"  {'ok  ' if condition else 'FAIL'} {name}" + (f"  -- {detail}" if not condition else ""))


def leftovers() -> set:
    tmp = tempfile.gettempdir()
    return {*glob.glob(os.path.join(tmp, "*.elf")), *glob.glob(os.path.join(tmp, "minelf-score-*"))}


# --------------------------------------------------------------------------
# Tests
# --------------------------------------------------------------------------

def test_environment(codes):
    check("qemu-riscv64 is on PATH", elf.qemu_available())
    check("at least 300 reference values", len(TEST_VALUES) >= 300, str(len(TEST_VALUES)))
    check("a program was built for every value", set(TEST_VALUES) <= set(codes),
          str(sorted(set(TEST_VALUES) - set(codes))[:5]))
    check("256, 2048 and 4096 are included", {256, 2048, 4096} <= set(TEST_VALUES))
    check("small and large values are included", TEST_VALUES[0] <= 1 and TEST_VALUES[-1] >= 10000)
    run = elf.run(elf.build(CODE_ZERO))
    check("handmade program for 0 exits with 0", run.exit_value == 0 and run.returncode == 0, str(run))


def test_perfect(refs):
    m = score.score(refs, [make_pred(r) for r in refs], examples=True)
    check("perfect: n is the number of references", m["n"] == len(refs))
    for k in score.VERDICTS:
        check(f"perfect: {k} is 100%", m[k] == 1.0 and m["counts"][k] == len(refs), str(m[k]))
    check("perfect: no failure categories", m["failures"] == {} and m["n_no_failure"] == len(refs),
          str(m["failures"]))
    check("perfect: every example executed", m["scoring"]["n_executed"] == len(refs))
    check("perfect: exit values are the full values (256, 2048, 4096 not 0)",
          all(v["exit_value"] == r["value"] for r, v in zip(refs, m["examples"])))
    check("perfect: gen_ms mean and median", m["gen_ms"] == {"n": len(refs), "mean": 12.5, "median": 12.5},
          str(m["gen_ms"]))
    check("perfect: by_digits covers 1 to 5 digits", set(m["by_digits"]) == {"1", "2", "3", "4", "5"},
          str(sorted(m["by_digits"])))
    check("perfect: by_code_bytes keys are the code lengths",
          set(m["by_code_bytes"]) == {str(len(r["code_hex"]) // 2) for r in refs})
    check("perfect: first_wrong_digit is empty",
          m["first_wrong_digit"] == {"n": 0, "length_differs": 0, "code_identical": 0, "histogram": {}},
          str(m["first_wrong_digit"]))
    check("perfect: no example carries a first wrong digit",
          all(v["first_wrong_digit"] is None and v["length_differs"] is False for v in m["examples"]))
    check("perfect: metrics are JSON serialisable", bool(json.dumps(m)))


def test_negative_value():
    """A program that exits with -2 against a reference of -2 is value_correct."""
    ref = make_ref(-2, code_for_signed(-2), prefix="negative", shape="B", ops="-",
                   combo="B:-", operands=[1, 3], expr="1 - 3", held_out_combo=False)
    m = score.score([ref], [make_pred(ref)], examples=True)
    v = m["examples"][0]
    check("negative: exit(-2) is read back in full", v["exit_value"] == -2, str(v))
    check("negative: value_correct", v["value_correct"] and m["value_correct"] == 1.0)
    check("negative: runs, well formed and exact", v["runs"] and v["well_formed"] and v["exact"])
    check("negative: by_value_sign has the negative group",
          m["by_value_sign"]["negative"]["n"] == 1
          and m["by_value_sign"]["negative"]["counts"]["value_correct"] == 1
          and m["by_value_sign"]["negative"]["value_correct"] == 1.0,
          str(m.get("by_value_sign")))
    refs = [ref, make_ref(0, code_for(0), prefix="zero"), make_ref(5, code_for(5), prefix="pos")]
    m = score.score(refs, [make_pred(r) for r in refs])
    check("negative: sign groups are negative, zero, positive",
          set(m["by_value_sign"]) == {"negative", "zero", "positive"}, str(m["by_value_sign"]))
    positive_only = score.score(refs[2:], [make_pred(r) for r in refs[2:]])
    check("negative: no sign groups when no value is negative",
          "by_value_sign" not in positive_only, str(sorted(positive_only)))


def test_cases(codes):
    refs = [make_ref(value, codes[value], prefix=f"case-{name}") for name, value, *_ in CASES]
    preds = [make_pred(ref, out(ref, codes), stopped) for ref, (_, _, out, stopped, _) in zip(refs, CASES)]
    m = score.score(refs, preds, examples=True)
    for (name, *_, expected), ref, pred, v in zip(CASES, refs, preds, m["examples"]):
        got = tuple(v[k] for k in FIELDS)
        check(f"case {name}: {expected[5]}", got == expected, f"expected {expected}, got {got}")
        if name in ("256_answered_0", "4096_answered_2048", "megabyte_of_zeros", "header_class_byte"):
            one = score.score_one(ref, pred)
            check(f"case {name}: score_one agrees with score",
                  tuple(one[k] for k in FIELDS) == expected, str(one))
    by_name = {name: v for (name, *_), v in zip(CASES, m["examples"])}
    check("case 256_answered_0: process exit code alone would have passed",
          by_name["256_answered_0"]["returncode"] == 256 % 256 and by_name["256_answered_0"]["exit_value"] == 0,
          str(by_name["256_answered_0"]))
    check("case 4096_answered_2048: exit value seen is 2048",
          by_name["4096_answered_2048"]["exit_value"] == 2048)
    # Well formed with the wrong value: 5 x wrong_value, 2 x qemu_rejected, sigill, sigsegv.
    wrong_at = {name: (v["first_wrong_digit"], v["length_differs"]) for name, v in by_name.items()
                if v["well_formed"] and not v["value_correct"]}
    expected_at = {"256_answered_0": (3, T), "256_answered_512": (DIGIT_AT, F),
                   "4096_answered_2048": (DIGIT_AT, F), "2048_answered_4096": (DIGIT_AT, F),
                   "wrong_value_plain": (DIGIT_AT, F), "header_class_byte": (None, F),
                   "header_magic_byte": (None, F), "illegal_instruction": (0, T),
                   "bad_entry_point": (None, F)}
    check("first_wrong_digit: per example, index within the code part and length flag",
          wrong_at == expected_at, str(wrong_at))
    check("first_wrong_digit: only well-formed wrong answers carry one",
          all(v["first_wrong_digit"] is None and v["length_differs"] is False
              for v in m["examples"] if not v["well_formed"] or v["value_correct"]))
    check("first_wrong_digit: aggregate",
          m["first_wrong_digit"] == {"n": 9, "length_differs": 2, "code_identical": 3,
                                     "histogram": {"0": 1, "3": 1, str(DIGIT_AT): 4}},
          str(m["first_wrong_digit"]))
    later = make_ref(4317, code_for(4317), prefix="case-later")
    v = score.score_one(later, make_pred(later, program(code_for(4397))))
    check("first_wrong_digit: third digit of four is 32 hex digits after the first",
          (v["first_wrong_digit"], v["length_differs"], v["failure"]) == (DIGIT_AT + 32, F, "wrong_value"), str(v))
    v = score.score_one(later, make_pred(later, program(code_for(43170))))
    check("first_wrong_digit: an extra digit block differs where the reference ends its blocks",
          (v["first_wrong_digit"], v["length_differs"]) == (16 + 4 * 16, T), str(v))
    check("every failure category used has a description",
          set(m["failures"]) <= set(score.FAILURE_HELP), str(set(m["failures"]) - set(score.FAILURE_HELP)))
    check("every category in the tables has a description",
          {n for n, _ in score.FORM_CHECKS + score.RUN_CHECKS} == set(score.FAILURE_HELP))


def test_timeout(codes):
    ref = make_ref(42, codes[42], prefix="case-timeout")
    t = time.perf_counter()
    v = score.score_one(ref, make_pred(ref, program(CODE_LOOP)), timeout=1.0)
    check("case infinite_loop: timeout", tuple(v[k] for k in FIELDS) == (T, F, F, F, F, "timeout", T), str(v))
    check("case infinite_loop: stopped near the 1 s timeout", time.perf_counter() - t < 4)


def test_missing_and_extra(refs):
    refs = refs[:20]
    preds = [make_pred(r, gen_ms=g) for r, g in zip(refs[1:], range(10, 200, 10))]
    ghost = {"id": "not-a-reference", "output": "00", "stopped": True, "gen_ms": 1.0}
    duplicate = make_pred(refs[1], output="zz")          # later row of an id is ignored
    junk = [None, "text", {"output": "00"}, {"id": 7, "output": "00"}]
    m = score.score(refs, preds + [ghost, duplicate] + junk, examples=True)
    first = m["examples"][0]
    check("missing id: counted as failure 'missing'",
          tuple(first[k] for k in FIELDS) == (F, F, F, F, F, "missing", F), str(first))
    check("missing id: aggregates", m["n"] == 20 and m["n_missing"] == 1 and m["failures"] == {"missing": 1}
          and m["counts"]["value_correct"] == 19 and m["value_correct"] == 19 / 20, str(m["failures"]))
    check("extra prediction id reported and ignored",
          m["n_extra_pred_ids"] == 1 and m["extra_pred_ids"] == ["not-a-reference"])
    check("duplicate and invalid prediction rows counted, not scored",
          m["n_duplicate_pred_rows"] == 1 and m["n_invalid_pred_rows"] == 4,
          f"{m['n_duplicate_pred_rows']} {m['n_invalid_pred_rows']}")
    check("gen_ms ignores the missing row", m["gen_ms"] == {"n": 19, "mean": 100.0, "median": 100.0},
          str(m["gen_ms"]))
    empty = score.score(refs, [])
    check("no predictions at all: everything missing, nothing crashes",
          empty["n_missing"] == 20 and empty["value_correct"] == 0.0 and empty["gen_ms"]["mean"] is None)
    check("no references: n is 0, nothing crashes", score.score([], preds)["n"] == 0)


def mixed_preds(refs, every: int = 7) -> list:
    """Perfect predictions, with every `every`-th one corrupted by the next case."""
    needs_codes = ("256_answered_512", "4096_answered_2048", "2048_answered_4096", "wrong_value_plain")
    corruptions = [(out, stopped) for name, _, out, stopped, _ in CASES
                   if name != "perfect" and name not in needs_codes]

    def corrupted(ref, k):
        out, stopped = corruptions[k % len(corruptions)]
        return make_pred(ref, out(ref, None), stopped)

    return [make_pred(r) if i % every else corrupted(r, i // every) for i, r in enumerate(refs)]


def test_aggregates(refs):
    preds = [p for i, p in enumerate(mixed_preds(refs)) if i % 50 != 3]     # some ids missing
    m = score.score(refs, preds, examples=True)
    ex, n = m["examples"], len(refs)
    check("aggregates: n", m["n"] == n == len(ex))
    check("aggregates: failures + no-failure = n", sum(m["failures"].values()) + m["n_no_failure"] == n,
          f"{sum(m['failures'].values())} + {m['n_no_failure']} != {n}")
    check("aggregates: several failure categories present", len(m["failures"]) >= 8, str(m["failures"]))
    check("aggregates: counts match the per-example verdicts",
          all(m["counts"][k] == sum(v[k] for v in ex) for k in score.VERDICTS))
    check("aggregates: rate = count / n", all(m[k] == m["counts"][k] / n for k in score.VERDICTS))
    check("aggregates: failure counts match the per-example categories",
          all(c == sum(v["failure"] == k for v in ex) for k, c in m["failures"].items()))
    check("aggregates: missing count", m["n_missing"] == m["failures"]["missing"] == sum(i % 50 == 3 for i in range(n)))
    for group, key in (("by_digits", lambda r: r["digits"]), ("by_code_bytes", lambda r: len(r["code_hex"]) // 2)):
        g = m[group]
        check(f"aggregates: {group} group sizes sum to n", sum(x["n"] for x in g.values()) == n)
        check(f"aggregates: {group} group sizes match the references",
              all(x["n"] == sum(str(key(r)) == k for r in refs) for k, x in g.items()))
        for k in score.VERDICTS:
            check(f"aggregates: {group} {k} adds up to the total",
                  round(sum(x[k] * x["n"] for x in g.values())) == m["counts"][k])
    check("aggregates: value_correct implies runs", all(v["runs"] for v in ex if v["value_correct"]))
    check("aggregates: exact implies code_exact", all(v["code_exact"] for v in ex if v["exact"]))
    check("aggregates: never executed means never runs", not any(v["runs"] for v in ex if not v["executed"]))
    check("aggregates: scoring speed reported",
          m["scoring"]["wall_s"] > 0 and m["scoring"]["examples_per_s"] > 0 and m["scoring"]["workers"] >= 1)
    one = score.score(refs[:40], mixed_preds(refs[:40]), workers=1, examples=True)
    many = score.score(refs[:40], mixed_preds(refs[:40]), workers=8, examples=True)
    check("aggregates: 1 worker and 8 workers give the same verdicts",
          [[v[k] for k in FIELDS] for v in one["examples"]] == [[v[k] for k in FIELDS] for v in many["examples"]])


def test_groupings(refs):
    rows = []
    for i, r in enumerate(refs[:16]):
        shape = ("L", "B", "LN", "RN")[i % 4]
        rows.append({**r, "shape": shape, "ops": "+", "combo": f"{shape}:+",
                     "held_out_combo": i % 3 == 0})
    m = score.score(rows, mixed_preds(rows, every=4), examples=True)
    for field in ("shape", "combo", "held_out_combo"):
        groups = m[f"by_{field}"]
        check(f"groupings: by_{field} keys",
              set(groups) == {str(r[field]) for r in rows}, str(sorted(groups)))
        check(f"groupings: by_{field} sizes sum to n",
              sum(g["n"] for g in groups.values()) == len(rows))
        for key, group in groups.items():
            members = [v for v, r in zip(m["examples"], rows) if str(r[field]) == key]
            check(f"groupings: by_{field} {key} n",
                  group["n"] == len(members), f"{group['n']} != {len(members)}")
            for rate in score.GROUP_RATES:
                count = sum(v[rate] for v in members)
                check(f"groupings: by_{field} {key} {rate}",
                      group["counts"][rate] == count and group[rate] == count / len(members),
                      f"{group['counts'][rate]} {group[rate]} vs {count}/{len(members)}")
    plain = score.score(refs[:5], [make_pred(r) for r in refs[:5]])
    check("groupings: no expression groups without the columns",
          not any(k in plain for k in ("by_shape", "by_combo", "by_held_out_combo",
                                       "by_value_sign")), str(sorted(plain)))
    text = score.summary(m)
    check("groupings: summary prints shape and held-out groups",
          "shape" in text and "held out" in text)


def test_func_examples():
    """Every verified example of the spec is structurally exact and runs."""
    for number, example in enumerate(FUNC_EXAMPLES, 1):
        ref = func_ref(example, number)
        s = score.structure(ref, bytes.fromhex(ref["target_hex"]))
        check(f"example {number}: structure_ok and call_class ok",
              s["structure_ok"] and s["call_class"] == "ok", str(s))
        check(f"example {number}: size_ok, entry_ok, rets_ok, calls_ok, targets_ok, callees_ok",
              all(s[k] for k in ("size_ok", "entry_ok", "rets_ok", "calls_ok",
                                 "targets_ok", "callees_ok")), str(s))
        check(f"example {number}: layout_exact", s["layout_exact"], str(s))
        verdict = score.score_one(ref, make_pred(ref))
        check(f"example {number}: the value under QEMU is the reference value",
              verdict["value_correct"] and verdict["runs"], str(verdict["failure"]))
        check(f"example {number}: verdict carries structure and value_and_structure",
              verdict["structure_ok"] and verdict["layout_exact"]
              and verdict["value_and_structure"] and not verdict["value_no_call"], str(verdict))


def test_func_mutations():
    """The spec's mutations: distance +4, a call removed, a ret removed, s0 removed."""
    ref = func_ref(FUNC_EXAMPLES[4], 5)          # P:diff: calls f then g
    code = bytearray.fromhex(ref["code_hex"])
    sites = jal_ra_sites(code)
    check("mutation setup: example 5 has two jal ra", len(sites) == 2, str(sites))

    last = sites[-1]
    word = int.from_bytes(code[last:last + 4], "little")
    moved = bytearray(code)
    moved[last:last + 4] = jal_word(1, score.j_imm(word) + 4)
    s = score.structure(ref, elf.build(bytes(moved)))
    check("distance +4: target_off", s["call_class"] == "target_off", str(s))
    check("distance +4: off_by is [0, 1]", s.get("off_by") == [0, 1], str(s.get("off_by")))
    check("distance +4: layout_exact is kept", s["layout_exact"] and not s["structure_ok"], str(s))

    removed = bytearray(code)
    del removed[last:last + 4]
    s = score.structure(ref, elf.build(bytes(removed)))
    check("second call removed: call_missing", s["call_class"] == "call_missing", str(s))
    check("second call removed: layout_exact is lost", not s["layout_exact"], str(s))

    ret_at = next(4 * i for i, w in enumerate(code_words_of(code)) if w == score.RET_WORD)
    no_ret = bytearray(code)
    no_ret[ret_at:ret_at + 4] = (0x00000013).to_bytes(4, "little")   # addi x0, x0, 0
    s = score.structure(ref, elf.build(bytes(no_ret)))
    check("ret removed: ret_count", s["call_class"] == "ret_count", str(s))
    check("ret removed: rets_ok false", not s["rets_ok"], str(s))
    # Deleting the word itself also moves main, so the entry check fires first.
    deleted_ret = bytearray(code)
    del deleted_ret[ret_at:ret_at + 4]
    s = score.structure(ref, elf.build(bytes(deleted_ret)))
    check("ret deleted with its bytes: no_entry", s["call_class"] == "no_entry", str(s))

    # The s0 save replaced by a same-length no-op: the reader does not look at
    # s0, so the structure stays "ok" and only layout_exact sees the change.
    lc = func_ref(FUNC_EXAMPLES[2], 3)
    no_save = bytearray.fromhex(lc["code_hex"])
    save_at = next(4 * i for i, w in enumerate(code_words_of(no_save)) if w == 0x00050413)
    no_save[save_at:save_at + 4] = (0x00000013).to_bytes(4, "little")   # addi x0, x0, 0
    s = score.structure(lc, elf.build(bytes(no_save)))
    check("s0 save removed: structure_ok is blind to it",
          s["structure_ok"] and s["call_class"] == "ok", str(s))
    check("s0 save removed: layout_exact sees it", not s["layout_exact"], str(s))

    # Size fields are scored on their own, not as structure.
    one = func_ref(FUNC_EXAMPLES[0], 1)
    n = len(one["target_hex"]) // 2
    wrong_size = bytes.fromhex(with_sizes(one["target_hex"], n + 8, n + 8))
    s = score.structure(one, wrong_size)
    check("size fields wrong: size_ok false", not s["size_ok"], str(s))
    check("size fields wrong: structure and layout unaffected",
          s["structure_ok"] and s["layout_exact"], str(s))

    # A right value with no call at all is a separate, visible outcome.
    no_call = score.score_one(one, make_pred(one, program(code_for(one["value"]))))
    check("no call: value_correct", no_call["value_correct"], str(no_call))
    check("no call: value_no_call and no jal ra",
          no_call["value_no_call"] and no_call["n_jal_ra"] == 0, str(no_call))
    check("no call: no_entry", no_call["call_class"] == "no_entry"
          and not no_call["structure_ok"], str(no_call))


def test_func_call_classes():
    """The remaining call classes: undecodable, no_entry, call_extra, wrong_callee."""
    ref = func_ref(FUNC_EXAMPLES[0], 1)
    check("undecodable: no blob", score.structure(ref, None)["call_class"] == "undecodable")
    check("undecodable: a partial word", score.structure(ref, b"\0" * 121)["call_class"]
          == "undecodable")
    check("no_entry: code without the entry jump",
          score.structure(ref, elf.build(code_for(54)))["call_class"] == "no_entry")

    extra = bytearray.fromhex(ref["code_hex"])
    li_a7 = next(4 * i for i, w in enumerate(code_words_of(extra)) if w == 0x05D00893)
    extra[li_a7:li_a7 + 4] = jal_word(1, -44)
    s = score.structure(ref, elf.build(bytes(extra)))
    check("call_extra: a second jal ra", s["call_class"] == "call_extra", str(s))

    # Example 5: send the first call (f, position 0) to g's entry (position 1).
    two = func_ref(FUNC_EXAMPLES[4], 5)
    redirected = bytearray.fromhex(two["code_hex"])
    first = jal_ra_sites(redirected)[0]
    main = score.j_imm(int.from_bytes(redirected[:4], "little")) // 4
    g_entry = 1 + 20 // 4                     # f is 20 bytes: g starts after its ret
    redirected[first:first + 4] = jal_word(1, (g_entry - (main + 4)) * 4)
    s = score.structure(two, elf.build(bytes(redirected)))
    check("wrong_callee: both calls land on entries", s["targets_ok"], str(s))
    check("wrong_callee: the order of positions differs", s["call_class"] == "wrong_callee", str(s))

    # Example 5 compiled as g(4, 5) + f(3): calls swapped, same value (26).
    swapped_hex = (
        "7f454c460201010000000000000000000200f300010000007800010000000000400000000000"
        "0000000000000000000005000000400038000100000000000000010000000500000000000000"
        "0000000000000100000000000000010000000000f000000000000000f0000000000000000010"
        "0000000000006f0000031303050013050300930503003305b500678000001303050093830500"
        "13050300938503003305b502678000009302a00013050000330555021305450093050000b385"
        "550293855500eff0dffc13040500130500003305550213053500eff05ffa9305050013050400"
        "3305b5009308d00573000000")
    with_orders = {**func_ref(FUNC_EXAMPLES[4], 5), "call_orders": [[0, 1], [1, 0]]}
    s = score.structure(with_orders, bytes.fromhex(swapped_hex))
    check("swapped calls: structure_ok with call_orders", s["structure_ok"], str(s))
    check("swapped calls: not layout_exact", not s["layout_exact"], str(s))
    s = score.structure(func_ref(FUNC_EXAMPLES[4], 5), bytes.fromhex(swapped_hex))
    check("swapped calls: wrong_callee without call_orders",
          s["call_class"] == "wrong_callee", str(s))
    verdict = score.score_one(with_orders, make_pred(with_orders, swapped_hex))
    check("swapped calls: the value under QEMU is 26",
          verdict["value_correct"] and verdict["value_and_structure"], str(verdict))


def test_func_groupings_and_pairs():
    refs = []
    for i, example in enumerate(FUNC_EXAMPLES[:4], 1):
        ref = func_ref(example, i)
        ref.update(shape=("C", "CL", "LC", "LC")[i - 1],
                   combo=("C:1:only", "CL:2:first", "LC:2:second", "LC:1:only")[i - 1],
                   in_envelope=True, matched_call=2,
                   wording=("definition", "definition", "use", "use")[i - 1],
                   pair=(i - 1) // 2)
        refs.append(ref)
    preds = [make_pred(r) for r in refs[:3]]
    preds.append(make_pred(refs[3], program(code_for(refs[3]["value"] + 1))))
    m = score.score(refs, preds, examples=True)

    for field in ("shape", "combo", "held_out_combo", "in_envelope", "matched_call", "wording"):
        check(f"func groupings: by_{field} present", f"by_{field}" in m, str(sorted(m)))
    lc = m["by_shape"]["LC"]
    check("func groupings: LC n and value rate", lc["n"] == 2 and lc["value_correct"] == 0.5, str(lc))
    check("func groupings: LC structure rates",
          lc["structure_ok"] == 0.5 and lc["layout_exact"] == 0.5
          and lc["value_and_structure"] == 0.5 and lc["value_no_call"] == 0.0, str(lc))
    check("func groupings: LC call_class counts", lc["call_class"] == {"no_entry": 1, "ok": 1}, str(lc))
    check("func groupings: by_in_envelope key", set(m["by_in_envelope"]) == {"True"}, str(m["by_in_envelope"]))
    check("func groupings: by_matched_call key", set(m["by_matched_call"]) == {"2"},
          str(m["by_matched_call"]))
    check("func groupings: by_wording keys", set(m["by_wording"]) == {"definition", "use"},
          str(m["by_wording"]))
    check("func groupings: top-level call_class", m["call_class"] == {"no_entry": 1, "ok": 3},
          str(m["call_class"]))
    check("pairs: one pair both right, one pair split",
          m["pairs"] == {"n": 2, "both_right": 0.5, "exactly_one_right": 0.5,
                         "counts": {"both_right": 1, "exactly_one_right": 1, "both_wrong": 0}},
          str(m["pairs"]))
    check("pairs: summary prints them", "pairs:" in score.summary(m))


# --------------------------------------------------------------------------
# The second functions run: worked examples built with the generator's
# compiler (never typed hex), block layout, collapse and the paired control.
# --------------------------------------------------------------------------

def func2_build(functions, main, number):
    """One func2 reference row, built with generate_func_dataset's compiler."""
    import generate_func_dataset as G

    built = G.build(functions, main)
    target = elf.to_hex(elf.build(built["code"]))
    position = {fn["name"]: i for i, fn in enumerate(functions)}
    calls = [{"target": c["target"], "position": position[c["target"]],
              "index": c["index"], "offset": c["offset"]} for c in built["calls"]]
    ref = {"id": f"func2-example-{number}", "task": "func", "prompt": "",
           "value": G.value(functions, main), "target_hex": target,
           "code_hex": target[2 * elf.HEADER_SIZE:], "digits": 1,
           "phrasing": 0, "shape": str(len(calls)), "ops": G.main_ops(main),
           "combo": "", "operands": G.literals(main), "expr": "",
           "held_out_combo": False, "n_functions": len(functions),
           "n_calls": len(calls), "calls": calls,
           "call_orders": [list(o) for o in G.call_orders(main, position)]}
    return ref, target


def func2_examples():
    """The two worked examples of the second-functions proposal, section 2.

    Built with generate_func_dataset (the generator's compiler), not typed.
    Returns (ref, target_hex) pairs: example 1 is trained `F(n) o F(n, n)`;
    example 2 is held-out `F(n o F(n)) o n`.
    """
    g = {"name": "g", "params": ["x"], "body": ("+", "x", "x")}
    f = {"name": "f", "params": ["x", "y"],
         "body": ("+", "y", ("*", "x", "y"))}
    ex1 = func2_build([g, f], ("+", ("call", "g", (7,)), ("call", "f", (8, 5))), 1)

    f2 = {"name": "f", "params": ["x", "y"], "body": ("-", "x", "y")}
    g2 = {"name": "g", "params": ["x"], "body": ("+", "x", "x")}
    main2 = ("-", ("call", "g", (("*", 2, ("call", "g", (9,))),)), 3)
    ex2 = func2_build([f2, g2], main2, 2)
    return ex1, ex2


def test_func2_worked_examples_are_layout_exact():
    for number, (ref, target) in enumerate(func2_examples(), 1):
        s = score.structure(ref, bytes.fromhex(target))
        check(f"func2 example {number}: built value is the proposal's",
              ref["value"] == (59, 69)[number - 1], str(ref["value"]))
        check(f"func2 example {number}: structure_ok and call_class ok",
              s["structure_ok"] and s["call_class"] == "ok", str(s))
        check(f"func2 example {number}: blocks_ok and layout_exact against itself",
              s["blocks_ok"] and s["layout_exact"], str(s))
        verdict = score.score_one(ref, make_pred(ref))
        check(f"func2 example {number}: self-score is exact and value correct",
              verdict["value_correct"] and verdict["exact"]
              and verdict["exact_but_size"] and verdict["code_exact"]
              and verdict["layout_exact"], str(verdict))


def test_func2_held_out_answered_with_a_trained_main():
    """A held-out main answered with a trained main is collapsed_to_trained,
    and its block layout is not the reference layout."""
    (trained_ref, trained_target), (held_ref, _) = func2_examples()
    trained = {"F(n) o F(n, n)": score.block_layout(bytes.fromhex(trained_target))}
    s = score.structure(held_ref, bytes.fromhex(trained_target), trained)
    check("func2 collapse: names the trained skeleton",
          s["collapsed_to_trained"] == "F(n) o F(n, n)", str(s))
    check("func2 collapse: not layout_exact and not blocks_ok",
          not s["layout_exact"] and not s["blocks_ok"], str(s))
    check("func2 collapse: the trained layout itself is still layout_exact for its own row",
          score.structure(trained_ref, bytes.fromhex(trained_target), trained)["layout_exact"])
    # The trained main computes its own value (59), not the held-out value (69):
    # the collapse name is reported for a wrong answer too.
    wrong = score.score_one(held_ref, make_pred(held_ref, trained_target), trained=trained)
    check("func2 collapse: a wrong answer still names the trained skeleton",
          not wrong["value_correct"]
          and wrong["collapsed_to_trained"] == "F(n) o F(n, n)"
          and not wrong["layout_exact"], str(wrong))
    # Same held-out skeleton with a literal that makes its value 59: a right
    # value from a different block layout is still not layout_exact.
    f2 = {"name": "f", "params": ["x", "y"], "body": ("-", "x", "y")}
    g2 = {"name": "g", "params": ["x"], "body": ("+", "x", "x")}
    same_value_ref, _ = func2_build(
        [f2, g2], ("-", ("call", "g", (("*", 2, ("call", "g", (9,))),)), 13), 3)
    right = score.score_one(same_value_ref, make_pred(same_value_ref, trained_target),
                            trained=trained)
    check("func2 collapse: a right value with a trained layout is not layout_exact",
          same_value_ref["value"] == 59 and right["value_correct"]
          and right["collapsed_to_trained"] == "F(n) o F(n, n)"
          and not right["layout_exact"], str(right))


def test_func2_missing_second_call_loses_layout():
    (ref, target), _ = func2_examples()
    code = bytearray.fromhex(ref["code_hex"])
    sites = jal_ra_sites(code)
    check("func2 missing call: two call sites before the mutation", len(sites) == 2, str(sites))
    del code[sites[-1]:sites[-1] + 4]
    s = score.structure(ref, elf.build(bytes(code)))
    check("func2 missing call: call_missing", s["call_class"] == "call_missing", str(s))
    check("func2 missing call: not layout_exact", not s["layout_exact"], str(s))


def test_func2_exact_but_size():
    (ref, target), _ = func2_examples()
    n = len(target) // 2
    size_only = with_sizes(target, n + 8, n + 8)
    v = score.score_one(ref, make_pred(ref, size_only))
    check("func2 size: not exact", not v["exact"], str(v))
    check("func2 size: exact_but_size and code_exact", v["exact_but_size"]
          and v["code_exact"], str(v))
    check("func2 size: size_ok is false", not v["size_ok"], str(v))
    check("func2 size: the value is unchanged", v["value_correct"], str(v["failure"]))
    # A difference outside the size fields is not exact_but_size.
    blob = bytearray.fromhex(target)
    blob[elf.HEADER_SIZE + 1] ^= 1
    other = score.score_one(ref, make_pred(ref, blob.hex()))
    check("func2 size: a code difference is not exact_but_size",
          not other["exact_but_size"] and not other["code_exact"], str(other))
    m = score.score([ref], [make_pred(ref, size_only)])
    check("func2 size: exact, exact_but_size and code_exact side by side",
          m["exact"] == 0.0 and m["exact_but_size"] == 1.0
          and m["code_exact"] == 1.0, str({k: m[k] for k in score.VERDICTS}))


def test_func2_contract_layouts_and_group_fields():
    (r1, _), (r2, _) = func2_examples()
    contract = {"skeletons": {
        "F(n) o F(n, n)": {"tier": "trained", "blocks": ["T0", "L0", "CALL"]},
        "F(n o F(n)) o n": {"tier": "tier_b", "blocks": ["T0", "L0", "SAVE"]},
        "F(F(n))": {"tier": "middle", "blocks": ["T0", "L0", "CALL", "CALL"]}}}
    layouts = score.load_trained_layouts(contract)
    check("func2 contract: only trained tiers are trained layouts",
          set(layouts) == {"F(n) o F(n, n)"}, str(layouts))
    split_contract = {"trained": ["F(n o F(n)) o n"],
                      "skeletons": contract["skeletons"]}
    check("func2 contract: an explicit trained list wins",
          set(score.load_trained_layouts(split_contract)) == {"F(n o F(n)) o n"},
          str(score.load_trained_layouts(split_contract)))
    check("func2 contract: a missing file gives no layouts",
          score.load_trained_layouts("/tmp/does-not-exist-func2") == {})

    for ref, skeleton, tier in ((r1, "F(n) o F(n, n)", "trained"),
                                (r2, "F(n o F(n)) o n", "tier_b")):
        ref.update(skeleton=skeleton, form_class="anchor2", tier=tier,
                   name_needed=True, n_calls=2)
    m = score.score([r1, r2], [make_pred(r1), make_pred(r2)])
    for field in ("n_calls", "skeleton", "form_class", "tier", "name_needed"):
        check(f"func2 groups: by_{field} present", f"by_{field}" in m, str(sorted(m)))
    check("func2 groups: by_n_calls key", set(m["by_n_calls"]) == {"2"},
          str(m["by_n_calls"]))
    check("func2 groups: by_skeleton keys", set(m["by_skeleton"]) ==
          {"F(n) o F(n, n)", "F(n o F(n)) o n"}, str(m["by_skeleton"]))
    check("func2 groups: by_tier keys", set(m["by_tier"]) == {"trained", "tier_b"},
          str(m["by_tier"]))
    check("func2 groups: by_name_needed key", set(m["by_name_needed"]) == {"True"},
          str(m["by_name_needed"]))


def test_func2_value_and_layout_joint():
    """The joint verdict is value_correct AND layout_exact, overall and grouped."""
    (trained_ref, trained_target), _ = func2_examples()
    f2 = {"name": "f", "params": ["x", "y"], "body": ("-", "x", "y")}
    g2 = {"name": "g", "params": ["x"], "body": ("+", "x", "x")}
    same_value_ref, _ = func2_build(
        [f2, g2], ("-", ("call", "g", (("*", 2, ("call", "g", (9,))),)), 13), 3)
    trained_ref = {**trained_ref, "shape": "2", "name_needed": True}
    same_value_ref = {**same_value_ref, "shape": "2", "name_needed": True}
    trained = {"F(n) o F(n, n)": score.block_layout(bytes.fromhex(trained_target))}
    m = score.score([trained_ref, same_value_ref],
                    [make_pred(trained_ref), make_pred(same_value_ref, trained_target)],
                    trained=trained, examples=True)
    perfect, other_layout = m["examples"]
    check("func2 joint: perfect row has value_and_layout",
          perfect["value_correct"] and perfect["layout_exact"]
          and perfect["value_and_layout"], str(perfect))
    check("func2 joint: right value with another layout is not value_and_layout",
          other_layout["value_correct"] and not other_layout["layout_exact"]
          and not other_layout["value_and_layout"], str(other_layout))
    check("func2 joint: top-level rates",
          m["value_correct"] == 1.0 and m["layout_exact"] == 0.5
          and m["value_and_layout"] == 0.5,
          str({k: m[k] for k in ("value_correct", "layout_exact", "value_and_layout")}))
    for title, group in (("by_shape", m["by_shape"]["2"]),
                         ("by_name_needed", m["by_name_needed"]["True"])):
        check(f"func2 joint: {title} rate and count",
              group["value_and_layout"] == 0.5
              and group["counts"]["value_and_layout"] == 1, str(group))
    check("func2 joint: summary prints it", "value_and_layout" in score.summary(m))


def test_func2_paired_control_report():
    """Per pair: both right / only test / only control / both wrong, on value
    and layout_exact jointly."""
    tests = [{"id": f"t{i}"} for i in range(4)]
    controls = [{"id": f"c{i}", "control_of": f"t{i}"} for i in range(4)]
    test_verdicts = [{"value_correct": True, "layout_exact": True},
                     {"value_correct": True, "layout_exact": True},
                     {"value_correct": False, "layout_exact": True},
                     {"value_correct": False, "layout_exact": False}]
    control_verdicts = [{"value_correct": True, "layout_exact": True},
                        {"value_correct": True, "layout_exact": False},
                        {"value_correct": True, "layout_exact": True},
                        {"value_correct": False, "layout_exact": False}]
    report = score.paired_control_report(tests, test_verdicts, controls, control_verdicts)
    check("func2 paired: four pairs", report["n"] == 4, str(report))
    check("func2 paired: categories",
          report["counts"] == {"both_right": 1, "only_test": 1,
                               "only_control": 1, "both_wrong": 1}, str(report))
    check("func2 paired: joint rates", report["test_joint"] == 0.5
          and report["control_joint"] == 0.5, str(report))
    within = score.paired_control_report(tests + controls,
                                         test_verdicts + control_verdicts)
    check("func2 paired: controls in the same file", within == report, str(within))
    check("func2 paired: no controls gives None",
          score.paired_control_report(tests, test_verdicts) is None)


# --------------------------------------------------------------------------
# Control flow: the whole-code reader, verdicts, mutations and group reports
# --------------------------------------------------------------------------

def cf_ref(vector: tuple) -> tuple:
    """(reference row, prototype layout line) for one CF_VECTORS entry."""
    vid, value, code_hex, layout, n_functions, n_calls, calls = vector
    code = bytes.fromhex(code_hex)
    ref = {"id": vid, "task": "func", "prompt": "", "value": value,
           "target_hex": elf.to_hex(elf.build(code)), "code_hex": code_hex,
           "digits": len(str(abs(value))), "phrasing": 0,
           "n_functions": n_functions, "n_calls": n_calls,
           "calls": [{"target": t, "position": p, "index": i, "offset": 0}
                     for i, (t, p) in enumerate(calls)]}
    return ref, layout


def first_branch_index(code: bytes) -> int:
    return next(i for i, w in enumerate(code_words_of(code)) if score.is_cond_branch(w))


def branch_word_with_imm(word: int, imm: int) -> int:
    """The same B-type instruction with a new byte offset."""
    u = imm & 0x1FFF
    return (((u >> 12) & 1) << 31 | ((u >> 5) & 0x3F) << 25
            | (word & (0x1F << 20)) | (word & (0x1F << 15))
            | (word & (7 << 12)) | ((u >> 1) & 0xF) << 8
            | ((u >> 11) & 1) << 7 | 0x63)


def mutated_branch(ref: dict, delta: int) -> str:
    code = bytearray.fromhex(ref["code_hex"])
    k = first_branch_index(code)
    word = int.from_bytes(code[4 * k:4 * k + 4], "little")
    code[4 * k:4 * k + 4] = branch_word_with_imm(
        word, score.b_imm(word) + delta).to_bytes(4, "little")
    return elf.to_hex(elf.build(bytes(code)))


def test_control_flow_references():
    for vector in CF_VECTORS:
        ref, layout = cf_ref(vector)
        check(f"{ref['id']}: reader reproduces the prototype layout",
              score.flow_layout(bytes.fromhex(ref["target_hex"])) == layout)
        v = score.score_one(ref, make_pred(ref))
        check(f"{ref['id']}: reference scores flow_ok",
              v["flow_ok"] and v["branches_ok"] and v["branch_class"] == "ok"
              and v["value_and_flow"], str(v))
        check(f"{ref['id']}: reference value under QEMU",
              v["value_correct"] and v["runs"], str(v["failure"]))
    ref, _ = cf_ref(CF_VECTORS[0])
    check("old main layout is unchanged by the new reader",
          score.block_layout(bytes.fromhex(ref["target_hex"]))
          == ("T0", "L0", "CALL", "SAVE", "L0", "CALL", "MVA1", "REST",
              "OP0", "A7", "ECALL"))


def test_control_flow_mutations():
    by_id = {v[0]: v for v in CF_VECTORS}
    # The else arm is a three-word literal, so +4 lands inside that block.
    ref, _ = cf_ref(by_id["cf-if-else-literal"])
    v = score.score_one(ref, make_pred(ref, mutated_branch(ref, 4)))
    check("offset +4 into a block: target_off", v["branch_class"] == "target_off", str(v))
    check("offset +4 into a block: branch form kept, flow lost",
          v["branches_ok"] and not v["flow_ok"], str(v))
    check("offset +4 into a block: layout_exact ignores branch distance",
          score._layout_exact(score.code_words(bytes.fromhex(mutated_branch(ref, 4))), ref))

    # In the plain if/else the else arm starts with a one-word read, so +4
    # lands on the first word of the next block.
    ref, _ = cf_ref(by_id["cf-cmp-<-i0"])
    v = score.score_one(ref, make_pred(ref, mutated_branch(ref, 4)))
    check("offset +4 onto another block: target_wrong",
          v["branch_class"] == "target_wrong", str(v))

    code = bytearray.fromhex(ref["code_hex"])
    k = first_branch_index(code)
    word = int.from_bytes(code[4 * k:4 * k + 4], "little")
    code[4 * k:4 * k + 4] = (word ^ (1 << 12)).to_bytes(4, "little")  # bge -> blt
    v = score.score_one(ref, make_pred(ref, elf.to_hex(elf.build(bytes(code)))))
    check("another comparison: branch_form", v["branch_class"] == "branch_form", str(v))
    check("another comparison: branches_ok is false", not v["branches_ok"], str(v))

    other, _ = cf_ref(by_id["cf-nested-arm"])
    v = score.score_one(ref, make_pred(ref, other["target_hex"]))
    check("an answer with more branches: branch_extra",
          v["branch_class"] == "branch_extra", str(v))
    check("an undecodable answer: branch_class undecodable",
          score.branch_class(score._reference_flow(ref), None) == "undecodable")

    # The skip jump removed: the layout line is different.
    words = code_words_of(bytes.fromhex(ref["code_hex"]))
    jf = next(4 * i for i, w in enumerate(words)
              if score.is_jal(w) and score.rd_of(w) == 0 and score.j_imm(w) > 0
              and i > 0)
    code = bytearray.fromhex(ref["code_hex"])
    del code[jf:jf + 4]
    shortened = elf.to_hex(elf.build(bytes(code)))
    v = score.score_one(ref, make_pred(ref, shortened))
    check("missing skip jump: not flow_ok", not v["flow_ok"], str(v))
    check("missing skip jump: layout differs",
          score.flow_layout(bytes.fromhex(shortened)) != cf_ref(by_id["cf-cmp-<-i0"])[1],
          str(score.flow_layout(bytes.fromhex(shortened))))


def test_control_flow_timeout():
    ref, _ = cf_ref(CF_VECTORS[0])
    loop = elf.to_hex(elf.build((0x0000006F).to_bytes(4, "little")))  # jal x0, 0
    check("self-loop reads as JB>0", score.flow_layout(bytes.fromhex(loop)) == "JB>0")
    t = time.perf_counter()
    v = score.score_one(ref, make_pred(ref, loop), timeout=0.5)
    elapsed = time.perf_counter() - t
    check("never-ending answer: timeout and no_halt",
          v["failure"] == "timeout" and v["no_halt"] and not v["runs"], str(v))
    check("never-ending answer: returns within the timeout", elapsed < 3.0, str(elapsed))
    check("TIMEOUT_S is 2.0", score.TIMEOUT_S == 2.0)


def test_ctrl_rows_and_twin_groups():
    """Regression (Kai, 2026-12-13): rows of task "ctrl" get the flow verdicts,
    and a natural twin is not counted into its formal pair or triple."""
    base = [cf_ref(v)[0] for v in CF_VECTORS[:4]]
    refs = [{**r, "task": "ctrl"} for r in base]
    m = score.score(refs, [make_pred(r) for r in refs])
    check("ctrl rows: flow verdicts present and perfect",
          m.get("flow_ok") == 1.0 and m.get("value_and_flow") == 1.0, str({k: m.get(k) for k in ("flow_ok", "value_and_flow")}))
    twins = []
    for i, r in enumerate(refs[:2]):
        for wording in ("formal", "natural"):
            twins.append({**r, "id": f"{r['id']}-{wording}", "pair": 0, "triple": 0,
                          "wording": wording, "program_id": f"p{i}"})
    m = score.score(twins, [make_pred(r) for r in twins])
    check("twins: two pair groups (formal, natural), both right",
          m["pairs"]["n"] == 2 and m["pairs"]["both_right"] == 1.0, str(m["pairs"]))
    check("twins: two triple groups, all right",
          m["triples"]["n"] == 2 and m["triples"]["all_right"] == 1.0, str(m["triples"]))
    check("twins: two programs with both wordings right",
          m["natural_twins"]["n"] == 2 and m["natural_twins"]["both_right"] == 1.0, str(m["natural_twins"]))


def test_control_flow_reports():
    base = [cf_ref(v)[0] for v in CF_VECTORS[:6]]
    other = cf_ref(CF_VECTORS[6])[0]
    refs, preds = [], []
    for i, base_ref in enumerate(base[:4]):
        ref = {**base_ref, "id": f"pair-{i}", "pair": i // 2}
        refs.append(ref)
        preds.append(make_pred(ref) if i != 3 else make_pred(ref, other["target_hex"]))
    m = score.score(refs, preds)
    check("flow rates: present for control-flow rows",
          m["flow_ok"] == 0.75 and m["branches_ok"] == 0.75
          and m["value_and_flow"] == 0.75 and m["branch_class"] == {"ok": 3, "branch_form": 1},
          str({k: m[k] for k in FLOW_KEYS}))
    check("pairs: value and value_and_flow shares",
          m["pairs"]["n"] == 2 and m["pairs"]["both_right"] == 0.5
          and m["pairs"]["both_right_value_and_flow"] == 0.5, str(m["pairs"]))

    refs = [{**ref, "id": f"triple-{i}", "triple": 0} for i, ref in enumerate(base[:3])]
    m = score.score(refs, [make_pred(r) for r in refs])
    check("triples: all right on value and flow",
          m["triples"]["n"] == 1 and m["triples"]["all_right"] == 1.0
          and m["triples"]["all_right_value_and_flow"] == 1.0, str(m["triples"]))

    refs = [{**ref, "id": f"twin-{i}", "wording": wording, "program_id": "p1"}
            for i, (wording, ref) in enumerate(zip(("formal", "natural"), base[:2]))]
    m = score.score(refs, [make_pred(r) for r in refs])
    twins = m["natural_twins"]
    check("twins: per wording and both right",
          twins["n"] == 1 and twins["both_right"] == 1.0
          and twins["by_wording"] == {"formal": 1.0, "natural": 1.0}, str(twins))
    check("twins: both right on value and flow",
          twins["both_right_value_and_flow"] == 1.0, str(twins))
    check("twins: by_wording groups", set(m["by_wording"]) == {"formal", "natural"},
          str(m.get("by_wording")))
    m = score.score(refs, [make_pred(refs[0]), make_pred(refs[1], other["target_hex"])])
    twins = m["natural_twins"]
    check("twins: one wording wrong",
          twins["both_right"] == 0.0 and twins["by_wording"]["formal"] == 1.0
          and twins["by_wording"]["natural"] == 0.0, str(twins))


FLOW_KEYS = ("flow_ok", "branches_ok", "value_and_flow", "branch_class")


def write_jsonl(path, rows):
    with open(path, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)


def cli(*args):
    return subprocess.run([sys.executable, os.path.join(HERE, "score.py"), *args],
                          capture_output=True, text=True, timeout=300)


def test_command_line(refs):
    refs = refs[:60]
    with tempfile.TemporaryDirectory(prefix="minelf-test-") as d:
        refs_path, preds_path = os.path.join(d, "refs.jsonl"), os.path.join(d, "preds.jsonl")
        runs_path, out_path = os.path.join(d, "results", "deep", "runs.jsonl"), os.path.join(d, "metrics.json")
        meta_path = os.path.join(d, "meta.json")
        write_jsonl(refs_path, refs)
        write_jsonl(preds_path, mixed_preds(refs))
        with open(preds_path, "a") as f:
            f.write("this line is not JSON\n")
        with open(meta_path, "w") as f:
            json.dump({"model": "from-file", "seed": 1}, f)

        p1 = cli("--refs", refs_path, "--preds", preds_path, "--append", runs_path, "--out", out_path,
                 "--meta", '{"model": "tiny", "params": 123456, "lr": 0.001, "note": "first"}',
                 "--show-failures", "3", "--workers", "4")
        check("cli: first run exits 0", p1.returncode == 0, p1.stderr[-400:])
        check("cli: prints the verdict rates and failures",
              "value_correct" in p1.stdout and "failures:" in p1.stdout and "examples/s" in p1.stdout)
        check("cli: prints the first wrong code digit line", "first wrong code digit" in p1.stdout)
        check("cli: --show-failures prints 3 examples",
              sum(line.startswith("  returns-") for line in p1.stdout.splitlines()) == 3, p1.stdout[-600:])
        lines1 = open(runs_path).read().splitlines() if os.path.exists(runs_path) else []
        check("cli: --append created directories and wrote exactly one line", len(lines1) == 1, str(len(lines1)))
        rec = json.loads(lines1[0]) if lines1 else {}
        check("cli: appended line has metadata and the fixed keys",
              rec.get("model") == "tiny" and rec.get("params") == 123456 and rec.get("lr") == 0.001
              and rec.get("refs") == refs_path and rec.get("preds") == preds_path
              and "scored_at" in rec and "git_commit" in rec and isinstance(rec.get("metrics"), dict), str(list(rec)))
        check("cli: scored_at is an ISO timestamp", "T" in rec.get("scored_at", "") and len(rec["scored_at"]) >= 19)
        check("cli: git_commit is a commit hash or null",
              rec.get("git_commit") is None or len(rec["git_commit"]) == 40, str(rec.get("git_commit")))
        check("cli: appended metrics equal --out metrics and hold no per-example list",
              os.path.exists(out_path) and json.load(open(out_path)) == rec.get("metrics")
              and "examples" not in rec.get("metrics", {}))
        check("cli: unparsable prediction line counted, not fatal",
              rec.get("metrics", {}).get("n_invalid_pred_rows") == 1 and rec["metrics"]["n"] == 60)

        p2 = cli("--refs", refs_path, "--preds", preds_path, "--append", runs_path,
                 "--meta-file", meta_path, "--meta", '{"model": "override"}')
        lines2 = open(runs_path).read().splitlines()
        check("cli: second run exits 0", p2.returncode == 0, p2.stderr[-400:])
        check("cli: second --append adds exactly one line", len(lines2) == 2, str(len(lines2)))
        check("cli: earlier line is kept byte for byte", lines2[:1] == lines1)
        rec2 = json.loads(lines2[-1])
        check("cli: --meta-file read, --meta wins on clashes", rec2.get("seed") == 1 and rec2.get("model") == "override")
        check("cli: same verdict rates on the second run",
              all(rec2["metrics"][k] == rec["metrics"][k] for k in (*score.VERDICTS, "failures", "n")))

        with open(runs_path, "a") as f:
            f.write('{"old": "line without newline"}')
        cli("--refs", refs_path, "--preds", preds_path, "--append", runs_path)
        lines3 = open(runs_path).read().splitlines()
        check("cli: a file without final newline still gets one valid line per run",
              len(lines3) == 4 and lines3[:2] == lines2 and all(isinstance(json.loads(x), dict) for x in lines3),
              str(len(lines3)))

        p4 = cli("--refs", refs_path, "--preds", preds_path, "--append", runs_path, "--meta", "[1, 2]")
        check("cli: metadata that is not an object is refused and nothing is appended",
              p4.returncode != 0 and len(open(runs_path).read().splitlines()) == 4)


def run_tests() -> int:
    """All temp files go to a private directory, so the leftover check sees only
    this run and not other jobs that use the system temp directory meanwhile."""
    with tempfile.TemporaryDirectory(prefix="minelf-tests-") as private:
        os.environ["TMPDIR"] = tempfile.tempdir = private
        try:
            return run_steps()
        finally:
            tempfile.tempdir = None
            del os.environ["TMPDIR"]


def run_steps() -> int:
    t0 = time.perf_counter()
    before = leftovers()
    codes = load_codes({*TEST_VALUES, *CASE_VALUES})
    refs = [make_ref(n, codes[n]) for n in TEST_VALUES if n in codes]
    steps = (("environment", lambda: test_environment(codes)),
             (f"perfect predictions ({len(refs)} references)", lambda: test_perfect(refs)),
             ("negative values", test_negative_value),
             ("corruption cases", lambda: test_cases(codes)),
             ("timeout", lambda: test_timeout(codes)),
             ("missing and extra ids", lambda: test_missing_and_extra(refs)),
             ("aggregates", lambda: test_aggregates(refs)),
             ("groupings", lambda: test_groupings(refs)),
             ("function examples", test_func_examples),
             ("function mutations", test_func_mutations),
             ("function call classes", test_func_call_classes),
             ("function groupings and pairs", test_func_groupings_and_pairs),
             ("func2 worked examples", test_func2_worked_examples_are_layout_exact),
             ("func2 collapse to a trained main", test_func2_held_out_answered_with_a_trained_main),
             ("func2 missing second call", test_func2_missing_second_call_loses_layout),
             ("func2 exact_but_size", test_func2_exact_but_size),
             ("func2 contract and group fields", test_func2_contract_layouts_and_group_fields),
             ("func2 value_and_layout joint", test_func2_value_and_layout_joint),
             ("func2 paired control", test_func2_paired_control_report),
             ("control-flow references", test_control_flow_references),
             ("control-flow mutations", test_control_flow_mutations),
             ("control-flow timeout", test_control_flow_timeout),
             ("control-flow reports", test_control_flow_reports),
             ("ctrl rows and twin groups", test_ctrl_rows_and_twin_groups),
             ("command line and --append", lambda: test_command_line(refs)))
    for i, (title, step) in enumerate(steps, 1):
        print(f"[{i}/{len(steps)}] {title}  ({time.perf_counter() - t0:.1f}s elapsed)")
        step()
    print("[end] temp files")
    check("no temp files left behind", leftovers() == before, str(sorted(leftovers() - before)[:5]))
    print(f"\n{'FAILED: ' + str(len(FAILED)) + ' check(s): ' + '; '.join(FAILED) if FAILED else 'all checks passed'}"
          f"  ({time.perf_counter() - t0:.1f}s)")
    return 1 if FAILED else 0


def make_selftest(directory: str, n: int, corrupt_every: int) -> int:
    t0 = time.perf_counter()
    codes = load_codes(range(1, n + 1))
    refs = [make_ref(v, codes[v]) for v in sorted(codes)]
    preds = mixed_preds(refs, corrupt_every) if corrupt_every else [make_pred(r) for r in refs]
    os.makedirs(directory, exist_ok=True)
    write_jsonl(os.path.join(directory, "refs.jsonl"), refs)
    write_jsonl(os.path.join(directory, "preds.jsonl"), preds)
    print(f"wrote {len(refs)} refs and {len(preds)} preds to {directory} "
          f"(corrupt every {corrupt_every or 'never'}) in {time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["--make-selftest"]:
        every = int(sys.argv[sys.argv.index("--corrupt-every") + 1]) if "--corrupt-every" in sys.argv else 0
        sys.exit(make_selftest(sys.argv[2], int(sys.argv[3]), every))
    sys.exit(run_tests())
