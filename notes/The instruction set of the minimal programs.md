# The instruction set of the minimal programs

To make this usable, we restrict ourselves to a fixed set of instructions. So far the set came out of the generator by accident; from now on it is a decision, and datasets extend it on purpose.

## What we use now

Measured on 2026-12-12 over every file in `dataset/processed/func2` (158,728 rows): 128 distinct 4-byte words, 7 instructions, all RV64IM.

| Instruction | Used for |
|---|---|
| `addi` | digits 0 to 9, 10 in `t0`, register copies (`mv`), 93 in `a7` |
| `add`, `sub`, `mul` | arithmetic; `mul` by 10 builds numbers digit by digit |
| `jal` | calls, and the jump over the function bodies |
| `jalr` | return from a function (`ret`) |
| `ecall` | exit |

`li`, `mv`, `j` and `ret` are only disassembler names for `addi`, `jal` and `jalr`.

Registers: `a0`, `a1`, `a2` (arguments, result), `t0`, `t1`, `t2` (scratch), `s0` (a value kept across a call), `a7`, `ra`, `zero`.

Not used: memory (no loads, stores or stack), branches, division, compressed instructions, any syscall but exit.

The labels in the layout view are these same instructions with fixed registers: `SAVE` is `mv s0, a0`, `REST` is `mv a0, s0`, `MVA1` is `mv a1, a0`, `T0` is `li t0, 10`, `A7` is `li a7, 93`, `CALL` is `jal ra`, `OPi` is one `add`, `sub` or `mul`, and `Li` loads a number digit by digit.

## What is missing

We need sequences, branches and loops. The 7 instructions give only sequences. A loop is a branch that jumps backwards, so both need a conditional jump, and nothing in the set can test a value.

## Proposed additions (not decided)

- Branches and loops: `beq`, `bne`, `blt`, `bge`. One encoding format.
- Comparison as a value: `slt`. Optional.
- Functions that call functions, recursion: `sd`, `ld` on `sp`, to keep the return address on the stack.

That makes 7 → 11 for sequences, branches and loops, and 13 with nested calls.

Next: branches and loops come before natural-language prompts (our colleague, 2026-12-12).
