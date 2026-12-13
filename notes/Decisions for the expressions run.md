# Decisions for the expressions run

2026-12-09. Worktree `~/playground/kai-expr`, branch `expr`. Follows run `qwen3-8b-full-digits-100k-s1` (returns of 1 to 8 digits, 99.95% on unseen numbers) and the QLoRA repeat of it.

## The idea

Take it up a notch: math, then functions. The model should know the basics so it can interpolate. This run covers two steps at once:

1. two numbers and one operation: "return 12 plus 30";
2. nested expressions: "(3 + 4) times 5".

Composition is what we test: train on building blocks in some combinations, test on combinations never seen. Full fine-tuning, no QLoRA.

## The program for an expression

Expressions are trees: a leaf is a non-negative integer literal, a node is `+`, `-` or `*` with two children. Registers `a0, a1, a2` are used as a stack, laid out the way a function call will need its arguments later.

```
program(e):   li t0, 10 ; compile(e, 0) ; li a7, 93 ; ecall
compile(literal, i):   li a_i, 0 ; per decimal digit d:  mul a_i, a_i, t0 ; addi a_i, a_i, d
compile(l op r, i):    compile(l, i) ; compile(r, i+1) ; op a_i, a_i, a_{i+1}
```

- For a single literal this is exactly the digit by digit program of the last run.
- All instructions are 4 bytes. The header is the one from `elf.py`; only the two size fields vary.
- The result is in `a0` and is the exit value. Negative results are allowed (they read back from the trace). Every intermediate and final result must stay inside signed 32 bits; expressions that leave it are not generated.
- At most three registers. Shapes that would need `a3` are not generated anywhere, test sets included.
- The known encodings (`a0` blocks, `li t0`, exit) are in the digit note. The rest (`a1`, `a2` blocks, the six operations on `a0,a1` and `a1,a2`) come from the assembler and are checked by disassembly, not written by hand.

## Shapes

| Shape | Form | Registers |
|---|---|---|
| `L` | `N` | 1 |
| `B` | `a op b` | 2 |
| `LN` | `(a i b) o c` | 2 |
| `RN` | `a o (b i c)` | 3 |
| four leaves, test only | `((a b) c) d`, `(a (b c)) d`, `(a b) (c d)`, `a ((b c) d)` | 2 or 3 |

`i` is the inner operation, `o` the outer.

## What is held out

- **Combinations.** Of the 18 two-operation programs (2 shapes x 3 inner x 3 outer), 6 are never trained: `LN` with (i,o) = (+,-), (-,*), (*,+) and `RN` with (i,o) = (+,*), (-,+), (*,-). Every operation is still trained as inner and as outer in both shapes, and every (i,o) pair is trained in the other shape.
- **Values.** A pool of operand values of 4 digits and more is reserved for tests and never appears in any training row. No expression is in more than one file.
- **Depth.** Four-leaf expressions are never trained.
- **Wordings.** Held-out frames never appear in training.

## The data

Directory `dataset/processed/expr/`, seed 20261209. Operands are 1 to 6 digits in expressions, 1 to 8 digits for a single literal.

| File | Rows | What |
|---|---|---|
| `train_100k.jsonl` | 100,000 | `L` 20,000; `B` 30,000 (10,000 per operation); `LN` and `RN` 50,000 over the 12 trained combinations, equal shares; shuffled |
| `test_new_values.jsonl` | 2,000 | trained shapes and combinations, in the training mix; operands of 4+ digits from the reserved pool |
| `test_new_combinations.jsonl` | 2,000 | the 6 held-out combinations, equal shares: the composition test |
| `test_deeper.jsonl` | 2,000 | four leaves, the 4 shapes above, any operations |
| `test_unseen_phrasings.jsonl` | 2,000 | the expressions of `test_new_values`, in held-out frames |
| `probe_new_combinations.jsonl` | 200 | held-out combinations, other expressions than the test; scored at every evaluation, only logged |

- The prompt writes the expression in infix. Every nested sub-expression is in parentheses, so the model needs no precedence rules. One operator style per prompt: symbols (`+ - *`) or words (`plus minus times`).
- `L` rows use the phrasings of the digit run (20 seen, 5 held out). Expression rows use 12 seen frames and 4 held-out ones.
- Validation is the last 500 rows of the training file. The probe never picks a checkpoint and never stops the run.
- Every program is executed before it enters a file.

## Row format

One JSON object per line. As before: `id`, `task`, `prompt`, `value`, `target_hex`, `code_hex`, `digits`, `phrasing`. New:

| Field | Meaning |
|---|---|
| `task` | `expr` for every row |
| `shape` | `L`, `B`, `LN`, `RN`, or for four leaves `LLN`, `LRN`, `BB`, `RLN` |
| `ops` | operations in the order their instructions appear in the code, e.g. `"+*"`; empty for `L` |
| `combo` | `shape` and `ops` joined, e.g. `LN:+*`; the scorer groups by it |
| `operands` | the literals, left to right as written in the prompt |
| `expr` | the expression in canonical infix with symbols |
| `held_out_combo` | true when the combination is one of the 6 never trained |

`digits` is the number of digits of the longest operand. `manifest.json` lists the test files under `test_splits` and the probe under `probe_splits`.

## The run

As the digit run so the two compare: Qwen3-8B, full fine-tuning, lr 1e-5, 3% warm-up, cosine, weight decay 0.01, clip 1.0, 5 epochs at most, 64 per update, seed 1, evaluation every 500 steps on 500 rows. Changed because targets are longer: the generation limit, and the batch split if memory asks for it.

"Exact file" now means "used our layout"; the verdict is "returns the right value".

Decided by Kai unless noted. The direction (steps 1 and 2, composition next, full fine-tuning) and the go-ahead: our colleague, 2026-12-09.
