# Decisions for the functions run

2026-12-10. Worktree `~/playground/kai-func`, branch `func`. Follows the expressions run (`~/playground/kai-expr`: 100% on validation and 100% right value on the 200-row probe of never-trained combinations after 1,000 updates) and the digit run (99.95% on unseen numbers; size field wrong for every file length never trained).

This is the final specification, written by the chair of a design panel from three independent proposals and four reviews. Nothing was trained, no model was loaded. Every encoding, set of values and example below was produced by a reference compiler and checked with the assembler, `objdump` and `qemu-riscv64`; none was typed by hand. The reference is `ref.py` in `/tmp/claude-1000/s/611131878918/scratchpad/func-panel/chair/` (scratch, may be cleared), with the scripts that made the examples (`examples.py`), the sets (`attainable.py`, `attain2.py`, `deeper_enum.py`), the simulation (`sim4.py`) and a prototype of the structural reader (`structure.py`). It is a reference to compare with, not the generator: the generator and the checker are still to be written.

## The idea

Our colleague's goal: the model should "know what a function is, at least its representation in instructions", so that it can then interpolate. Step 3 of the ladder is trained here; step 4 is only tested.

- A function is a block of instructions the model already writes, placed before main, entered with `jal ra` and left with `ret`. Arguments arrive in `a0`, `a1`; the result leaves in `a0`.
- **Training has exactly one call per program.** Two calls, the same function called twice, and a call result used as an argument never occur in training. They are the composition test.
- New for the model, and nothing else: the entry jump over the functions, the distance in each `jal`, the copy of the parameters on entry, one saved register (`s0`) around a call that is a right operand, and the language of definitions.
- Everything a call-free sub-expression needs is the expressions run unchanged, and rows of the earlier kinds stay in the mix with byte-identical programs.
- The verdict stays "returns the right value". Next to it the scorer reads the structure of the answer, so that a wrong jump distance can be told apart from a missing call.

## The program for a request

A request is a list of one or two function definitions and a main expression. `compile(e, i)` is `compile_expr` of `generate_expr_dataset.py`, imported and not rewritten.

```
program(defs, main):
    jal x0, main                         # entry: jumps over the functions
    for fn in defs, in prompt order:
        function(fn)
  main:
    li t0, 10 ; compile_main(main, 0) ; li a7, 93 ; ecall

function(fn):
    mv t1, a0                            # x
    if fn has two parameters: mv t2, a1  # y
    compile_body(fn.body, 0)
    ret

compile_body(e, i):
    literal:        compile(e, i)
    x:              mv a_i, t1
    y:              mv a_i, t2
    l op r:         compile_body(l, i) ; compile_body(r, i+1) ; op a_i, a_i, a_{i+1}

compile_main(e, i):
    e has no call:  compile(e, i)
    l op r:         compile_main(l, i) ; compile_main(r, i+1) ; op a_i, a_i, a_{i+1}
    f(args), i = 0: for k, arg in args: compile_main(arg, k)
                    jal ra, f
    f(args), i = 1: mv s0, a0
                    for k, arg in args: compile_main(arg, k)
                    jal ra, f
                    mv a1, a0 ; mv a0, s0
```

- `mv a, b` is `addi a, b, 0`. All instructions are 4 bytes. The header is the one from `elf.py`; the entry point stays `0x10078`, the first code byte; only the two size fields vary.
- A call is legal at `i = 0` and `i = 1` only. While `s0` holds a value, no second value is saved: inside the arguments of a call at `i = 1`, a call may only be a first argument. The generator raises on anything else, in every file.
- A call-free sub-expression has one compilation everywhere: as an old expression row, as an argument, as an operand in main, as the literals of a body.
- Functions first, main last: every call jumps backwards over bytes already written. The only forward number is the entry jump, and it is the size of the function section.

**The two distances.** `S_k` is the size in bytes of function `k` in prompt order. `p` is the index of an instruction in main, with `li t0, 10` at index 0.

- entry: `jal x0, M` with `M = 4 + sum of all S_k`;
- a call at main index `p` to function `j`: `jal ra, -(S_j + S_{j+1} + ... + 4p)`, the sizes of the called function and of every function after it, plus four bytes per main instruction before the call.

Both are signed byte distances and multiples of 4. Check on example 1 below: one function of 20 bytes, call at index 6, immediate -(20 + 24) = -44.

## Register roles

| Register | Role | Written by |
|---|---|---|
| `a0`, `a1`, `a2` | evaluation stack of main and of every body, as in the expressions run; `a0`, `a1` carry the arguments, `a0` the result | literal blocks, operations, parameter reads, the restore after a call |
| `t0` | the constant 10 | `li t0, 10`, once, the first instruction of main; every literal block reads it, also inside functions |
| `t1`, `t2` | homes of `x` and `y` inside a function | the first one or two instructions of a function, nothing else |
| `s0` | the left operand, kept across a call that is a right operand | `mv s0, a0` in main only; functions never touch it |
| `ra` | return address | `jal ra`; read by `ret` |
| `a7` | 93, the exit call number | `li a7, 93` |
| `sp` | not used | nobody |

- The body's own stack starts at `a0` and would destroy the arguments, so they are copied to `t1`/`t2` first. A parameter read at stack index `i` is one `mv a_i, t1` or `mv a_i, t2`.
- A function can only be entered by a call from main, and main sets `t0` first, so `t0` is 10 inside every function.
- `s0` is a callee-saved register in the real convention: a value that must survive a call is kept there, and the callee keeps it by not touching it. That is what a compiler does with a value live across a call.
- Nothing here needs memory. A stack frame (`sp`, `sd`, `ld`) arrives with the step where a function calls a function and `ra` must be saved.
- Checked on 24,000 random programs of every form below with an emulator that audits the rules: `t0` written exactly once, no register read before it is written, every value inside signed 32 bits, emulator value equal to the Python value; every tenth program also under QEMU. No violation.

## Instruction table

Bytes are in file order (the instruction word, little-endian), as they appear in the target. `d` is one decimal digit.

Old, unchanged (digit and expressions runs):

| Instruction | Bytes |
|---|---|
| `li t0, 10` | `9302a000` |
| `li a7, 93` | `9308d005` |
| `ecall` | `73000000` |
| `li a0, 0` / `li a1, 0` / `li a2, 0` | `13050000` / `93050000` / `13060000` |
| `mul a0, a0, t0` / `mul a1, a1, t0` / `mul a2, a2, t0` | `33055502` / `b3855502` / `33065602` |
| `addi a0, a0, d` / `addi a1, a1, d` / `addi a2, a2, d` | `1305d500` / `9385d500` / `1306d600` |
| `add` / `sub` / `mul a0, a0, a1` | `3305b500` / `3305b540` / `3305b502` |
| `add` / `sub` / `mul a1, a1, a2` | `b385c500` / `b385c540` / `b385c502` |

New, fixed words. Each was assembled with `riscv64-unknown-linux-gnu-as -march=rv64im` (Binutils 2.44) and read back with `riscv64-unknown-linux-gnu-objdump -d`; the last column is what `objdump` prints.

| Instruction | Bytes | Use | objdump |
|---|---|---|---|
| `addi t1, a0, 0` | `13030500` | function entry: `x` | `00050313  mv t1,a0` |
| `addi t2, a1, 0` | `93830500` | function entry: `y` | `00058393  mv t2,a1` |
| `addi a0, t1, 0` | `13050300` | read `x` at index 0 | `00030513  mv a0,t1` |
| `addi a1, t1, 0` | `93050300` | read `x` at index 1 | `00030593  mv a1,t1` |
| `addi a2, t1, 0` | `13060300` | read `x` at index 2 | `00030613  mv a2,t1` |
| `addi a0, t2, 0` | `13850300` | read `y` at index 0 | `00038513  mv a0,t2` |
| `addi a1, t2, 0` | `93850300` | read `y` at index 1 | `00038593  mv a1,t2` |
| `addi a2, t2, 0` | `13860300` | read `y` at index 2 | `00038613  mv a2,t2` |
| `jalr x0, 0(ra)` | `67800000` | `ret` | `00008067  ret` |
| `addi s0, a0, 0` | `13040500` | save the left operand before a call at index 1 | `00050413  mv s0,a0` |
| `addi a1, a0, 0` | `93050500` | move the result of that call to `a1` | `00050593  mv a1,a0` |
| `addi a0, s0, 0` | `13050400` | bring the left operand back | `00040513  mv a0,s0` |

New, with a distance. `jal` is the only encoding that depends on position. For a signed byte distance `imm` and `rd` (0 for `x0`, 1 for `ra`), with `u = imm & 0x1FFFFF`:

```
word = ((u >> 20) & 1) << 31 | ((u >> 1) & 0x3FF) << 21 | ((u >> 11) & 1) << 20
     | ((u >> 12) & 0xFF) << 12 | rd << 7 | 0x6F        # written little-endian
```

| Instruction | Bytes | objdump word |
|---|---|---|
| `jal x0, +24` (smallest entry) | `6f008001` | `0180006f` |
| `jal x0, +72` | `6f008004` | `0480006f` |
| `jal x0, +124` (largest entry) | `6f00c007` | `07c0006f` |
| `jal ra, -36` (nearest call) | `eff0dffd` | `fddff0ef` |
| `jal ra, -44` | `eff05ffd` | `fd5ff0ef` |
| `jal ra, -112` | `eff01ff9` | `f91ff0ef` |
| `jal ra, -204` (farthest training call) | `eff05ff3` | `f35ff0ef` |

- The formula was compared with the assembler for every distance from -1024 to +1024 in steps of 4, for `x0` and `ra`: 1,026 words, 0 mismatches.
- 580 whole programs (180 of the training forms, 240 of the held-out families, 160 of the deeper forms) were written as assembler source with labels, assembled, and compared with the encoder byte for byte, then executed: 580 of 580 identical and returning the Python value.
- The generator's toolchain check repeats all three checks (fixed words, the formula for every distance that occurs in the dataset, whole programs of every form) and writes nothing on a mismatch.

## What a body, a main and a program may be

**Literals in function rows** are 2..99: one digit (2..9) or two digits (10..99), each with probability 1/2. 0 and 1 never occur in a function row, so `x * 1`, `x + 0` and `f(0)` cannot make a call look optional. Old rows keep their own ranges (1 to 8 digits).

**Functions.**

- One parameter `x`, or two parameters `x, y`; each with probability 1/2.
- Body: shape `B`, `LN` or `RN` of the expressions run (equal shares). `B` takes any operation; `LN` and `RN` take only the 12 (shape, inner, outer) combinations trained in the expressions run, so the 6 combinations held out there stay held out here too.
- A leaf is a parameter with probability 1/2 (for two parameters, `x` or `y` equally), otherwise a literal. The body is redrawn until every parameter occurs.
- A body is rejected when, on the grid (`x` in 2, 3, 5, 7, 11, 13 for one parameter; `x, y` in 2, 3, 5, 7 for two), it is constant, equal to one of its parameters everywhere, independent of one of its parameters, or leaves 32 bits.
- Sizes follow: 5, 7, 9, 11, 13 or 15 instructions with one parameter, 6, 8, 10 or 12 with two.

**Programs.**

- One or two functions, each with probability 1/2. Names are `f` and `g`. A single function is named `f` or `g` equally. With two, the first-defined is `f` in half the rows and `g` in the other half: the order of definition decides the place in the file, the letter does not.
- Two functions with the same number of parameters must differ on the grid.
- The called function is the first- or the second-defined with equal probability. The other one is still written out in full.
- Training function rows are distinct programs: no two share the canonical text of their definitions and main (names, parameters, bodies and `expr`; frames and style do not count). A duplicate is redrawn, in all three phases of the training mix. The counts below assume this. A verifier's simulation of the generation redrew 7,713 duplicate draws while building 70,000 rows, and "only 32 distinct programs" for length 344 holds only with it. Without it, the top-up would repeat small programs until they reached 110 rows, and the validation tail would hold programs that are also trained.

**Main in training: exactly one call `C`.** An argument is a literal (probability 2/3) or a `B` expression of two literals (1/3). `l` is a literal, `o` any operation.

| Shape | Main | Call at index | Uses `s0` |
|---|---|---|---|
| `C` | `C` | 0 | no |
| `CL` | `C o l` | 0 | no |
| `LC` | `l o C` | 1 | yes |

The shape is drawn uniformly per row. A row whose value or any intermediate (in main, in an argument, inside a body at the actual arguments) leaves signed 32 bits is redrawn whole. Negative results are allowed. A training function row longer than 704 hex digits is redrawn (see Lengths).

**Main in the tests only.** Arguments are single literals. `F`, `G`, `H` stand for defined functions; a call with two parameters takes a literal where the form shows no second argument.

| Shape | Main | File | New relative to training |
|---|---|---|---|
| `P` | `F(a) o G(b)` | new combinations, probe | two calls: one at index 0 as in `CL`, one at index 1 as in `LC` |
| `N1` | `F(G(a))` or `F(G(a), b)` | new combinations, probe | a call result as first argument; needs no `s0` |
| `N2` | `F(a, G(b))` | new combinations, probe | a call result as second argument: the `LC` wrapper inside an argument list |
| `N3` | `F(G(H(a)))` | deeper | three calls nested |
| `P3` | `(F(a) o G(b)) o H(c)` | deeper | three calls side by side, `s0` used twice in a row |
| `N1P` | `F(G(a)) o H(b)` | deeper | `N1` then `P` |
| `PN1` | `F(a) o G(H(b))` | deeper | `P` with a nested right-hand call |

- `P`, `N1`, `N2` come as `diff` (two different functions, so two are defined) and `same` (one function called twice; one or two functions defined, equal probability). In `N2` the outer function has two parameters.
- The deeper forms always define two functions and call both at least once.

**Deliberately absent, everywhere:** a call at index 2; two saved values at once (`l o F(a, G(b))`); a function calling a function; recursion; a third function or parameter; branches and loops; literals 0 and 1 and literals above 99 in function rows.

## The prompt language

A prompt is one definition sentence per function, in the order of the code, then one use sentence, all joined by single spaces. Old rows keep their prompts: frames 0-24 for plain numbers, 25-40 for expressions.

- `{h}` is the head, `f(x)` or `g(x, y)`. `{b}` is the body. `{e}` is the main expression.
- One operator style per prompt, symbols (`+ - *`) or words (`plus minus times`), each with probability 1/2, used in the bodies and in main.
- Every nested operation is in parentheses, as before. A call is written `f(27)` or `g(4 + 2, 5)`; a call is never wrapped in parentheses and neither is an argument: `(f(6) + g(3)) * f(9)`, `f(g(5), 9)`.
- Both definitions of a prompt use the same definition frame.

Definition frames continue the numbering after the 41 existing frames. 41-48 are seen, 49-52 are held out.

| # | Definition frame | |
|---|---|---|
| 41 | `Define {h} as {b}.` | seen |
| 42 | `Let {h} be {b}.` | seen |
| 43 | `{h} = {b}.` | seen |
| 44 | `Suppose {h} = {b}.` | seen |
| 45 | `The function {h} is {b}.` | seen |
| 46 | `Take {h} to be {b}.` | seen |
| 47 | `Given {h} = {b}.` | seen |
| 48 | `{h} := {b}.` | seen |
| 49 | `Consider {h} = {b}.` | held out |
| 50 | `When I write {h}, I mean {b}.` | held out |
| 51 | `Say {h} is {b}.` | held out |
| 52 | `{h} stands for {b}.` | held out |

The use sentence is one of the expression frames of the last run, unchanged, with the main expression as `{e}`:

| # | Use frame | |
|---|---|---|
| 25-36 | `What is {e}?`, `Compute {e}`, `Evaluate {e}`, `A program that returns {e}`, `Write a program that returns {e}`, `Write a program that computes {e}`, `Calculate {e}`, `What does {e} equal?`, `Give me a program that returns {e}`, `The result of {e}`, `A program computing {e}`, `Please compute {e}` | seen |
| 37-40 | `What's the value of {e}?`, `Can you evaluate {e}?`, `{e} = ?`, `Build a program that outputs {e}` | held out |

- In a function row, `phrasing` is the use frame (25-40) and `def_phrasing` the definition frame (41-52). Training draws both uniformly from the seen sets.
- A prompt that starts with a definition gets the function layout; a prompt without one gets the old layout. The two never mix in one row.
- Examples: `Define f(x) as x plus x. Write a program that returns f(27)`; `g(x) = x * x. f(x, y) = x - (y + 2). Compute 50 - f(9, 4)`; held-out definition wording: `Say f(x) is (x + 3) * 25. Calculate 13 + f(30)`.

## What is held out

The agreed principle: every dataset holds out (a) new values, (b) new combinations of trained building blocks, (c) something longer or deeper than trained. (b) measures the goal.

**(a) Values.** One reserved set for every row of every kind:

```
reserved(v) = (v >= 1000 and splitmix64(v + 20261209) % 5 == 0)     # the expressions run's pool, unchanged
           or (10 <= v <= 99 and splitmix64(v + 20261210) % 3 == 0)  # new: 32 two-digit values
```

The 32 two-digit values are 10, 12, 13, 23, 25, 28, 30, 33, 34, 38, 41, 47, 49, 53, 60, 61, 63, 66, 67, 72, 73, 74, 78, 79, 80, 81, 84, 85, 88, 92, 96, 99. No reserved value appears as a literal in any training row, old kinds included. A literal is an entry of `operands`: a number written in a body, in an argument or in main (for an `L` row, the number itself). Computed values are not restricted, as in the expressions run: a function's result, an intermediate and the exit value `value` may be reserved numbers (example 3 returns 47 from the literals 2, 50, 9 and 4). Because the old pool keeps its seed, the expressions run's test files remain unseen values for this model.

`test_new_values`: 2,000 function rows in the training shapes (`C` 668, `CL` 666, `LC` 666), drawn like training, except that every two-digit literal is reserved and at least one two-digit literal sits in main or in the called body. The rows are 1,000 **pairs** (rows 2k and 2k+1): same definitions, same main shape and operations, same digit counts, different main literals, different values. A program that ignores its argument fails one row of a pair.

**(b) Combinations: step 4.** Checked by the generator and the checker: no training row has more than one `jal ra`.

`test_new_combinations`, 2,000 rows: `N1:diff` 334, `N1:same` 334, `N2:diff` 333, `N2:same` 333, `P:diff` 333, `P:same` 333. Values are unreserved, so nothing but the pairing is new. Every block is trained somewhere:

| Block | Trained in |
|---|---|
| call at index 0 followed by an operand at index 1 | `CL` |
| call at index 1 inside the `s0` wrapper | `LC` |
| call whose argument is not a literal | `C`, `CL`, `LC` with a `B` argument (one third of all arguments) |
| call to the first-defined and to the second-defined function | every shape, two-function rows |
| the same definitions with other arguments | every shape |

`N1` is the family to read first: it uses no `s0` at all, so it isolates "a call result feeds a call" from the wrapper. `P:same` and `N1:same` are "call one twice": one block reached from two places with two different distances.

`probe_new_combinations`, 200 rows: 34, 34, 33, 33, 33, 33 over the same six families, other programs. Scored at every evaluation, only logged.

**The control.** `test_control`, 2,000 rows, pairs with `test_new_combinations` row by row. Row i is a fresh single-call program of a training shape, with unreserved values, that has exactly the target length of composition row i and whose one call distance equals a call distance of composition row i: the second call's when such a program exists (`matched_call` 2), else the first call's (`matched_call` 1), else length only (`matched_call` 0). Matching the entry offset and the number of functions as well is impossible for many rows: with one call the parity of a distance is tied to the shape of the program (see "What I am unsure about").

Among the candidates with the right key, the generator prefers, in this order: arguments that are single literals, as in the composition rows; then the same entry offset; then the same number of functions. In a simulation that includes rules 9 and 10, per family:

| | `P:diff` | `P:same` | `N1:diff` | `N1:same` | `N2:diff` | `N2:same` |
|---|---:|---:|---:|---:|---:|---:|
| `matched_call` 2 / 1 / 0 (of 333 or 334) | 204 / 49 / 80 | 255 / 62 / 16 | 239 / 46 / 49 | 292 / 42 / 0 | 281 / 52 / 0 | 262 / 71 / 0 |
| same entry offset | 51% | 43% | 41% | 31% | 57% | 21% |
| same number of functions | 100% | 60% | 100% | 70% | 100% | 45% |
| same main index for the matched call | 22% | 42% | 27% | 24% | 35% | 21% |
| control has a `B` argument | 4% | 4% | 2% | 2% | 8% | 12% |
| control shape `C` / `CL` / `LC` | 0 / 14 / 86% | 7 / 12 / 81% | 67 / 23 / 10% | 86 / 6 / 8% | 62 / 2 / 36% | 77 / 1 / 21% |

Without the preferences, the same entry offset held in only 3 to 15% of rows and a `B` argument appeared in 34 to 54%. Rule 9 thins the table, so `matched_call` 2 is lower than in the chair's first simulation (78 to 93%). Doubling the draws to 600,000 gave exactly the same counts: the missing keys do not exist among unambiguous one-call programs. So 300,000 draws stay.

What the control matches is therefore narrow. It always matches the target length, and one call distance where `matched_call` is 1 or 2. Entry offset and number of functions match only where the table above says. The main index of the call, the shape and the place of a call after another call are not matched. It answers "a one-call program of this length with a call of this distance", not "the same program with one call fewer". The composition score is read against this file, family by family, and the control is reported by `matched_call` and by shape.

**(c) Deeper.** `test_deeper`, 2,000 rows: `N1P`, `N3`, `P3`, `PN1`, 500 each; three calls, unreserved values. These rows are not filtered by length or distance. Each carries `in_envelope`: true when its length, its entry offset and every one of its distances are in the envelope (defined under "The data"). The two groups are reported apart, because run 2 showed that an untrained length breaks the size field whatever else is right.

**Wordings.** `test_unseen_phrasings`, 2,000 rows: the programs of `test_new_values` in the same order, same operator style, same target. Rows 0-999 change only the definition frame (to 49-52, use frame seen); rows 1000-1999 change only the use frame (to 37-40, definition frame seen). `wording` says which.

**Retention.** `test_retention`, 1,000 rows of the old kinds, built with the expressions generator's own functions: `L` 200 (40 per length, 4 to 8 digits), `B` 300 (100 per operation), `LN`/`RN` 500 over the 12 trained combinations (42 for the first eight in sorted order, 41 for the last four); every number from the old reserved pool, operands of 4 to 6 digits; seen phrasings.

No program (definitions plus main, in canonical text) is in two files, except the one deliberate repeat: `test_unseen_phrasings` holds the programs of `test_new_values`.

## The data

Directory `dataset/processed/func/`, seed 20261210. Generator `scripts/minelf/generate_func_dataset.py`, an extension of `generate_expr_dataset.py` that imports its compiler (`compile_expr`, `program`) and helpers.

**The old samplers must not be reused unchanged.** In `generate_expr_dataset.py`, `is_reserved(v)` is true only for `v >= 1000`, `sample_value` uses the pool `any` for one to three digits, and `plan_train` accepts every `L` value below four digits. Unchanged, they put the 32 new reserved values into old training rows: `sample_value(r, 2, "train")` returned one of them in 35% of 20,000 draws. So every old-row draw (`sample_value`, `draw_where`, `sample_tree`, the `L` quotas) goes through the new `reserved(v)` at every digit count. The `L` two-digit stratum is `digit_range(2)` minus the 32 values, 58 numbers. Before writing any file, the generator asserts that no literal of any training row is reserved.

| File | Rows | What |
|---|---:|---|
| `train_100k.jsonl` | 100,000 | `L` 10,000; expressions 20,000; functions 70,000; shuffled |
| `test_new_values.jsonl` | 2,000 | training shapes, reserved two-digit values, 1,000 pairs |
| `test_control.jsonl` | 2,000 | training shapes, lengths and call distances of the composition rows |
| `test_new_combinations.jsonl` | 2,000 | `P`, `N1`, `N2`, each `diff` and `same`: the composition test |
| `test_deeper.jsonl` | 2,000 | `N3`, `P3`, `N1P`, `PN1`: three calls |
| `test_unseen_phrasings.jsonl` | 2,000 | the programs of `test_new_values`; 1,000 new definition wording, 1,000 new use wording |
| `test_retention.jsonl` | 1,000 | old kinds with unseen operands |
| `probe_new_combinations.jsonl` | 200 | the six composition families, other programs; logged only |

`manifest.json` lists the six test files under `test_splits` in this order, the probe under `probe_splits`, and `paired_test_splits` = `[["test_new_values", "test_unseen_phrasings"], ["test_new_combinations", "test_control"]]`.

**Training mix.**

- `L`, 10,000: by digit count 10 / 58 / 900 for 1 to 3 digits (all there is outside the reserved set), then 1,807, 1,807, 1,806, 1,806, 1,806 for 4 to 8 digits. Phrasings 0-19.
- Expressions, 20,000: `B` 6,000 (2,000 per operation); `LN` and `RN` 14,000 over the 12 trained combinations (1,167 for the first eight in sorted order, 1,166 for the last four). Operands 1 to 6 digits, never reserved under the new `reserved(v)`, so none of the 32 two-digit values. Frames 25-36.
- Functions, 70,000, in three phases from one sampler (the grammar above):
  1. 68,500 rows drawn as they come.
  2. Top-up. Count, over the rows so far, every target length, entry offset and call distance. A value with fewer than 110 rows is thin. Keep drawing (at most 1,000,000 draws) and keep a row only if it contains a thin value, until nothing is thin, the draws are used up, or 70,000 rows exist.
  3. Fill to 70,000 with rows drawn as they come.
- Old rows are 30% so the earlier skills are kept and stay measurable. Their programs are compiled by the same functions as in the expressions run (`compile_expr`, `program`) and have the old layout, with no entry jump. Their operands come from the wrapped samplers described above, not from the old samplers.

**Order of generation** (training first, tests against it):

1. Toolchain check.
2. `test_retention`, then the old training rows, as in the expressions generator.
3. Training function rows; shuffle all 100,000. The last 500 rows are validation; reshuffle until they hold `L`, `B`, `LN`, `RN`, and `C`, `CL`, `LC` each with one and two parameters, with one and two functions, and with the first- and the second-defined function called.
4. **The envelope**: the set of target lengths, the set of entry offsets and the set of call distances that occur in at least 100 function rows among rows 0..99,499. The validation rows do not count. Then `in_envelope` is written into every training function row, validation rows included. It is false in the rows that use a value still below 100 rows. In two simulations that was 147 and 192 rows, for lengths 344 and 384 and distances -204 and -56; in the second, length 704 too, at 96 rows.
5. Protected files, in this order: `test_new_values`, `test_new_combinations`, `probe_new_combinations`, `test_control`. A candidate row is accepted only if its target length, its entry offset and every one of its call distances are in the envelope, it passes the ambiguity rules, and its program is in no file so far. Per family the manifest records candidates, rejections by reason, and which values caused envelope rejections. Generation fails if a family accepts fewer than 60% of its candidates on the envelope rule. Rule 10, the only one that executes code, runs last on each candidate, so it runs only on candidates that passed everything else.
6. `test_control` draws 300,000 single-call candidates and keeps those that pass the envelope, the cap, rules 4 to 9 and 11, and uniqueness, in a table by (target length, call distance). It then serves each composition row as described under "The control". Rule 10 is applied when a candidate is served; a candidate that fails it is discarded and the next is taken. Running the emulator on 300,000 candidates would take about half an hour, while serving 2,000 rows takes seconds. A candidate is used once.
7. `test_deeper`: ambiguity rules and uniqueness only; `in_envelope` is computed, not enforced.
8. `test_unseen_phrasings`; frames and styles; every distinct program of every file executed under QEMU; files, manifest, summary.

Every random draw uses `rng(seed, purpose...)` as before, so the same seed gives byte-identical files. The generator prints progress and timing for every phase. The top-up takes about a minute and the control table about half a minute. With rule 10, the six composition families take about a minute together and `test_new_values` about half a minute (simulation).

**What the chair's simulation of these rules gave** (same seed, function rows only; the manifest of the real generation is the authority):

| | Result |
|---|---|
| top-up | 867 rows kept from 1,000,000 draws; 18 thin values before, 4 after |
| envelope | 42 lengths (360..704 without 368 and 384), all 25 entry offsets, 39 call distances (-200..-36 without -56, -48, -40) |
| still below 100 rows | length 344 (only 32 distinct programs exist), length 384, distances -204 and -56 |
| accepted on the envelope rule | `P:diff` 99.7%, `P:same` 99.5%, `N1:diff` 95.4%, `N1:same` 85.2%, `N2` 100%, new values 99%+ |
| rejected as ambiguous | 1 to 8% per family under rules 4 to 8 and 11. With rules 9 and 10, added after review and measured separately on 2,000 raw candidates per family: `P:diff` 49%, `P:same` 35%, `N1:diff` 47%, `N1:same` 32%, `N2:diff` 63%, `N2:same` 51%, deeper 48 to 52%, training shapes in `test_new_values` and the control 24 to 25% |
| `in_envelope` in `test_deeper` | `N3` 94%, `P3` 80%, `N1P` 93%, `PN1` 99% |
| training shapes | `C` 22,936, `CL` 23,417, `LC` 23,647 |

The `N1` rows that cannot be accepted are the smallest ones: an outer function of 5 or 7 instructions defined last, or `f(f(a))` with a single short function. They need distances -40, -48 (no single-call program has them) or -56, or lengths 352, 368, 384.

## Quantities that depend on position or length

Three quantities in a function row depend on how much code there is and where an instruction sits. Everything else is a fixed word or a digit of the prompt. `n` is the number of code instructions.

| Quantity | Where | Value |
|---|---|---|
| size fields | `p_filesz` and `p_memsz`, two 8-byte fields of the header | `120 + 4n` bytes; the target is `240 + 8n` hex digits |
| entry offset | first code word, `jal x0` | `4 + ` bytes of all functions |
| call distance | each `jal ra` | `-(bytes from the start of the called function to the call)` |

Sets by exhaustive enumeration of the grammar (all multiples of 8 for lengths, of 4 for the others):

| File | Target length | Entry offset | Call distance |
|---|---|---|---|
| training, function rows (can occur) | 344..704 without 352, 368: 44 values | 24..124 without 120: 25 values | -204..-36 without -48, -40: 41 values |
| training, old rows | `L` 288..400; expressions 320..592 | none | none |
| the envelope (at least 100 function rows) | a subset; 42 values in simulation | 25 values in simulation | 39 values in simulation |
| `test_new_values`, `test_unseen_phrasings` | inside the envelope | inside | inside |
| `test_new_combinations`, probe, before filtering | `P` 408..696, `N1` 352..624, `N2` 432..648 | 24..124 | `P` -200..-36, `N1` -176..-36, `N2` -188..-52 |
| `test_new_combinations`, probe, as written | inside the envelope | inside | inside, both calls |
| `test_control` | inside; equal to its composition row | inside | inside; equal to a distance of its composition row where `matched_call` is 1 or 2 |
| `test_deeper` | 400..792; never in training: 712, 720, 728, 736, 744, 760, 776, 792 | 44..124, all trained | -248..-36; never in training: -248, -240, -232, -224, -220, -216, -212, -208, -48, -40 |
| `test_retention` | 336..592, old layout | none | none |

**The rule.** Every target length, every entry offset and every call distance used by `test_new_values`, `test_unseen_phrasings`, `test_new_combinations`, `test_control` and the probe occurs in at least 100 trained function rows (rows 0..99,499; the validation rows do not count). The generator enforces it row by row, by value and not by interval; the checker recounts it from the files and fails on any exception. `test_deeper` is the only file allowed outside, and says so per row.

What the rule does not cover is said plainly here: a trained value in an untrained place. In `f(a) o g(b)` the second call sits after a first call and a saved register, a position no training row has, even though its distance is a trained number. The control and the structural score exist to read that case.

## Lengths and the generation limit

Every instruction is 4 bytes and the header 120, so a target is `240 + 8n` hex digits, one token each.

| File | Longest target (hex digits) | Lengths that no training row has |
|---|---:|---|
| `train_100k.jsonl` | 704 (function rows, by the cap; old rows reach 592) | |
| `test_new_values.jsonl`, `test_unseen_phrasings.jsonl` | 704 | none |
| `test_new_combinations.jsonl`, probe, `test_control.jsonl` | 696 | none |
| `test_deeper.jsonl` | 792 | 712, 720, 728, 736, 744, 760, 776, 792 |
| `test_retention.jsonl` | 592 | none |

- **The cap.** Without it the training grammar reaches 744 hex digits, in a handful of rows that would set the peak memory of the whole run. Training function rows longer than 704 are redrawn; that is a few draws in 10,000. Function rows then average about 500 hex digits, half are 496 or shorter, and 7.5% are above 592, the old maximum (simulation).
- **The generation limit rises from 768 to 1,024 tokens** (`core.MAX_NEW_TOKENS`). A target of n digits needs n + 1 tokens; the longest target in any file is 792, so the margin is 231. The generator asserts that no file has a target above 1,000 and prints the longest target per file; the trainer refuses to start otherwise.
- Shortest function target: 344 (`f(x) = x + x`, one-digit argument). Only 32 distinct programs have that length, so it cannot reach 100 rows and no protected test uses it.
- A wrong size field does not change the value: the chair rewrote both size fields of a correct file to -40, -8, +8 and +400 bytes and QEMU returned the right value each time. So the size field is scored on its own (`size_ok`), next to the value.

## Row format

One JSON object per line. Old rows (`L` and expressions, in training and in `test_retention`) keep the expressions format exactly, with `task` = `expr`. Function rows have `task` = `func`, the same fourteen fields with the meanings below, and the new fields.

| Field | In a function row |
|---|---|
| `id` | `<file>-<index, 6 digits>` |
| `prompt`, `value`, `target_hex`, `code_hex` | as before; `value` is the full value given to `exit` |
| `digits` | digits of the longest literal: 1 or 2 |
| `phrasing` | use frame, 25-40 |
| `shape` | the form of main: `C`, `CL`, `LC`, `P`, `N1`, `N2`, `N3`, `P3`, `N1P`, `PN1`. The scorer and the trainer's per-evaluation line group by it |
| `ops` | operations of main in the order of their instructions; empty for `C`, `N1`, `N2`, `N3` |
| `combo` | training shapes: `<shape>:<parameters of the called function>:<only, first or second>`, e.g. `LC:2:second` (18 groups). Held-out families: `P:diff`, `P:same`, `N1:diff`, `N1:same`, `N2:diff`, `N2:same`. Deeper: the shape |
| `operands` | every literal in prompt order: definitions first, then main |
| `expr` | main in canonical text with symbols, e.g. `50 - f(9, 4)` |
| `held_out_combo` | true for `P`, `N1`, `N2` rows, false otherwise |

New fields:

| Field | Meaning |
|---|---|
| `style` | `symbols` or `words` |
| `def_phrasing` | definition frame, 41-52 |
| `functions` | list in prompt order: `{name, params, body, shape, ops, size}`; `body` in canonical text with symbols, e.g. `x - (y + 2)`; `shape` and `ops` as for expressions; `size` in bytes |
| `n_functions` | 1 or 2 |
| `n_calls` | number of `jal ra` in the code: 1 in training |
| `calls` | list in code order: `{target, position, index, offset}`: name; 0 or 1 for the first- or second-defined function; index of the `jal` in main (`li t0, 10` is 0); signed byte distance |
| `call_orders` | the call sequences a correct program may have, as lists of `position`. The first is the order of `calls`. Then come the distinct orders obtained by swapping the two operands of any set of `+` or `*` operations in main. Example 5, `f(3) + g(4, 5)`, has `[[0, 1], [1, 0]]`: `g(4, 5) + f(3)` is also correct. With one call, or with only `-` between calls, or in `N1`, `N2`, `N3`, there is one order |
| `entry_offset` | distance of the entry jump, in bytes |
| `in_envelope` | true when the target length, the entry offset and every call distance are in the envelope. Written after the envelope exists (step 4 of the generation order). True by construction in the five protected files (`test_new_values`, `test_unseen_phrasings`, `test_new_combinations`, `test_control`, the probe). It can be false in training rows (validation tail included) and in `test_deeper` |
| `pair` | in `test_new_values` and `test_unseen_phrasings`: pair number, 0..999 |
| `wording` | in `test_unseen_phrasings`: `definition` or `use` |
| `control_of`, `matched_call`, `entry_matched` | in `test_control`: id of the composition row; 2, 1 or 0; true when its `entry_offset` equals the composition row's |

A training row, with the hex shortened here:

```json
{"id": "train_100k-000000", "task": "func", "prompt": "g(x) = x * x. f(x, y) = x - (y + 2). Compute 50 - f(9, 4)", "value": 47, "target_hex": "7f454c46...73000000", "code_hex": "6f000004...73000000", "digits": 2, "phrasing": 26, "shape": "LC", "ops": "-", "combo": "LC:2:second", "operands": [2, 50, 9, 4], "expr": "50 - f(9, 4)", "held_out_combo": false, "style": "symbols", "def_phrasing": 43, "functions": [{"name": "g", "params": ["x"], "body": "x * x", "shape": "B", "ops": "*", "size": 20}, {"name": "f", "params": ["x", "y"], "body": "x - (y + 2)", "shape": "RN", "ops": "+-", "size": 40}], "n_functions": 2, "n_calls": 1, "calls": [{"target": "f", "position": 1, "index": 13, "offset": -92}], "call_orders": [[1]], "entry_offset": 64, "in_envelope": true}
```

`manifest.json` keeps the expressions manifest's keys and adds: the definition frames with their seen and held-out sets; the reserved rule and the 32 values; the instruction table; the envelope (the three sets) and the count of trained rows per value; the sets that can occur, by enumeration; per file the histograms by shape, combo, target length, entry offset, call distance, number of functions, frames and style; the top-up log; per family the candidates, acceptances and rejections by reason; `matched_call` counts; the longest target per file; the validation tail's composition.

## Ambiguity rules

The verdict is the exit value, so a wrong program can pass by luck. These rules bound that.

For every function row, training included:

1. No literal 0 or 1.
2. No constant body, no identity body, no body that ignores a parameter (the grid check of the grammar).
3. Two functions with the same number of parameters differ on the grid, so the name always matters.

For every function row of every test file and of the probe, in addition, the row is redrawn if any of these wrong programs returns the same value:

4. the body of a called function replaced by its first parameter, or by its second;
5. one call replaced by its first argument (the call dropped);
6. one call redirected to the other defined function, when the number of parameters matches;
7. both names swapped in every call, when the two functions have the same number of parameters;
8. one operation of main replaced by each of the other two;
9. the two arguments of one two-argument call swapped, each such call on its own. A model that puts the arguments in the wrong registers then gets a wrong value. As a consequence, no test row calls a two-parameter body that is symmetric at its arguments (`x + y`, `y * x`, `(x + y) * 3`). In `N2` the outer call `F(a, G(b))` swapped is the `N1` form `F(G(b), a)`, which needs no `s0`; this rule makes that form return a wrong value. Training keeps symmetric bodies;
10. the machine code changed in one place, with every other instruction and every distance written correctly:
    - one `jal ra` landing 4 bytes after its function's entry (this skips `mv t1, a0`, so the body uses the stale `t1` of an earlier call) or 4 bytes before it;
    - one `jal ra` landing on the entry of the other defined function, whatever its number of parameters;
    - one of `mv s0, a0`, `mv a1, a0`, `mv a0, s0` of main left out;
    - `mv t1, a0` or `mv t2, a1` of a called function left out;
    - the block that loads the second argument of a call left out, so the call reads a stale `a1`.

And:

11. the value is not 0;
12. no value occurs more than 10 times among the function rows of one file, so a constant answer scores at most 0.5%;
13. the two rows of a pair in `test_new_values` have different values.

- Rules 4 to 9 are computed on the expression tree by the generator's evaluator. An uncalled function is never mutated: its body cannot change the value.
- Rule 10 needs machine code. Wrong programs of this kind return the right value in up to 6.6% of the rows that pass rules 4 to 8 and 11, per family (`jal` 4 bytes late in `P3`; 3.0% in `P:diff`, 3.7% in `N2:diff`). The generator builds each mutant with its own compiler, leaving the instruction out and recomputing every distance, and runs it in a small emulator of its own: `addi`, `add`, `sub`, `mul`, `jal`, `jalr` and `ecall` on 64-bit registers, about 60 lines. At `ecall` with `a7` = 93 the result is `a0` as signed 32 bits. Any other instruction, a jump outside the code or more than 20,000 steps counts as a crash, which never equals a value. The toolchain check compares the emulator with QEMU on every example program and on 500 mutants, and stops generation on any difference. A verifier's emulator of this size agreed with QEMU on 510 mutants.
- In simulation (2,000 raw candidates per family), rules 4 to 11 together reject 32 to 63% of candidates in the composition and deeper families and 24 to 25% in the training shapes; rules 4 to 8 and 11 alone reject 1 to 9%. Most of the difference is rule 9; rule 10 adds a few points, up to about 7 in `P3`. Candidates are cheap, and every family still fills. The most frequent value among 2,000 rows occurs 5 to 11 times before rule 12.
- What remains possible: another wrong program with the same value, including a hard-coded number. The pairs, the cap on repeated values and the structural score make that visible; they do not exclude it.

## Changes to the scorer, the checker and the trainer

**Scorer (`score.py`).** The five verdicts and the failure categories stay as they are. Added, for reference rows with `task` = `func`:

```
structure(ref, blob):                         # blob = decoded answer; pure, no QEMU
    words = little-endian 32-bit words of blob[120:]   (needs len(blob) >= 124 and a multiple of 4)
    J(w)  = w & 0x7f == 0x6f ; rd(w) = (w >> 7) & 31 ; imm(w) = signed J-type immediate
    main    = imm(words[0]) / 4      if J(words[0]), rd = 0, imm > 0 and inside the code
    rets    = indexes k < main with words[k] == 0x00008067
    entries = [1] + [k + 1 for k in rets[:-1]]         # where the answer's own functions start
    calls   = [(k, k + imm(words[k]) / 4) for k >= main if J(words[k]) and rd = 1]
```

| New verdict | True when |
|---|---|
| `size_ok` | both size fields equal the length of the answer |
| `entry_ok` | `main` exists and `words[main]` is `li t0, 10` |
| `rets_ok` | as many `ret` as `n_functions`, the last one just before `main` |
| `calls_ok` | as many `jal ra` as `n_calls` |
| `targets_ok` | `calls_ok` and every call lands on one of `entries` |
| `callees_ok` | `targets_ok` and the functions called, in order, are one of the sequences in `call_orders`: the reference order, or the order of the same program with the operands of a `+` or `*` in main swapped |
| `structure_ok` | `entry_ok`, `rets_ok` and `callees_ok` |
| `layout_exact` | same number of code words as the reference, and every word equal to the reference word except that two `jal` words with the same `rd` count as equal whatever their distance |

- `call_class` names the first that fails: `undecodable`, `no_entry`, `ret_count`, `call_missing`, `call_extra`, `target_off`, `wrong_callee`, else `ok`. For `target_off` the row also records, per call, the signed distance in instructions from where it lands to the nearest entry.
- Every grouped report (`by_shape`, `by_combo`, ...) gains the rates of `size_ok`, `structure_ok`, `layout_exact`, "value and structure", "value correct with no `jal ra` at all", and the counts of `call_class`.
- `GROUP_FIELDS` gains `in_envelope`, `matched_call`, `entry_matched` and `wording`. When rows carry `pair`, the report adds the share of pairs with both rows right and with exactly one right.
- Unit tests in `test_score.py`: the reference target of every example below scores `structure_ok` and `layout_exact`; a target with one `jal ra` distance changed by 4 scores `target_off` with distance 1 and keeps `layout_exact`; a target with the second call removed scores `call_missing`; example 5 compiled as `g(4, 5) + f(3)` scores `structure_ok` and not `layout_exact`.
- Why `call_orders`: in `P:diff` about two thirds of rows have `+` or `*` between calls to two different functions (65.5% in a verifier's sample of 5,000). Without it, a correct program that writes the two calls the other way round would fail `callees_ok` and be read as "not a function".
- This extension is **not a condition for the start**: the trainer already writes `preds_<split>.jsonl` for every test file, and `score.py --refs --preds` re-scores them afterwards.

**Checker (`check_func_dataset.py`)**, extending `check_expr_dataset.py` in the same spirit: it reads only the files and the manifest and shares nothing with the generator but `elf.py`. Its own parser for `functions[].body` and `expr` (calls included), its own evaluator and its own compiler rebuild every row; one line per check, non-zero exit on any failure. Checks beyond the old ones:

1. Rebuilt code equals `code_hex`; `target_hex` is header plus code; every distinct program of every file returns `value` under QEMU.
2. `entry_offset`, `calls`, `call_orders`, `n_calls`, `functions[].size`, `combo`, `ops`, `operands` and `digits` equal the rebuilt facts; `structure()` of every reference target is `structure_ok`.
3. Training: zero rows with `n_calls` other than 1; only shapes `C`, `CL`, `LC`; arguments only literals or `B`; no reserved literal (entry of `operands`) in any row of any kind, under the new `reserved(v)` at every digit count; no function row above 704 hex digits; function rows pairwise distinct as programs (canonical definitions plus `expr`); row counts of the mix.
4. Grammar: literals 2..99; body shapes and the 12 trained combinations only; the grid rules; the `s0` rule (no call at index 2, no second save).
5. The envelope recounted from rows 0..99,499; every row of the five protected files inside it; `in_envelope` right in every function row of every file, training rows and the validation tail included.
6. Family counts of every file; `same`/`diff`; pairs (same definitions, shape, operations and digit counts, different values); `test_unseen_phrasings` equals `test_new_values` except `id`, `prompt` and the one frame that `wording` names; frames seen or held out as specified.
7. `test_control`: target length equal to its composition row; `matched_call` and `entry_matched` true to their meaning.
8. Ambiguity rules 4 to 13, recomputed. Rule 10 uses the checker's own compiler to build the mutants and runs them under QEMU, not in an emulator. That is about 8,000 distinct test and probe programs with about 12 mutants each, at about 6 ms per QEMU run on 32 cores: well under a minute.
9. No program in two files; no prompt in two files except the wording pair; no target above 1,000 hex digits.
10. The validation tail holds what the generation order promises.

**The audit that allows the start** is: the generator ends without error, and the checker passes every check.

**Trainer (`train.py`, `core.py`).**

- `core.MAX_NEW_TOKENS` = 1024 (and the assertion in `test_train.py`); `core.DATA_DIR` = `dataset/processed/func`.
- The `[probe]` line also prints the value rate per shape, as the `[eval]` line does (`shape_value_line`), so `P`, `N1`, `N2` can be followed during the night.
- `--dry-peak-limit-gib` (default 165): the dry run exits non-zero above it. This is already in the worktree's `train.py` (`dry_run_gate`) with tests in `test_train.py`.
- Nothing else changes.

## The run

As the expressions run, so the two compare: a fresh Qwen3-8B, full fine-tuning, lr 1e-5, 3% warm-up, cosine, weight decay 0.01, clip 1.0, 5 epochs at most, 64 examples per update, seed 1, evaluation every 500 updates on the 500 validation rows, patience 5, the probe at every evaluation and only logged. Name `qwen3-8b-full-func-100k-s1`.

Changed, because the targets are longer:

| Setting | Expressions run | This run | Why |
|---|---|---|---|
| generation limit | 768 | 1,024 | longest target 792 |
| examples per pass x passes per update | 4 x 16 | 2 x 32 | targets of 592 peaked at 158 of 178 GiB with 4 per pass; here training targets reach 704 and prompts are longer. An estimate puts 4 per pass at 165 to 175 GiB, too close with nobody watching |

Our colleague starts the run; nothing here starts it. In order, from `~/playground/kai-func`:

```
python scripts/minelf/generate_func_dataset.py
python scripts/minelf/check_func_dataset.py
python scripts/minelf/train.py --data-dir dataset/processed/func --batch 2 --accum 32 --max-new-tokens 1024 --run-name qwen3-8b-full-func-100k-s1 --dry-run --dry-steps 3 --dry-peak-limit-gib 165
python scripts/minelf/train.py --data-dir dataset/processed/func --batch 2 --accum 32 --max-new-tokens 1024 --run-name qwen3-8b-full-func-100k-s1
```

- Each step runs only if the one before ended with exit code 0.
- The dry run puts the longest training rows in its first pass and a full-length generation batch after it, so its peak is the worst case. The 165 GiB limit is enforced by the exit code, not by a person reading the report. `train.py` in the worktree has `--dry-peak-limit-gib` (default 165). Its dry run exits with 1 when the training peak of the throw-away steps is above the limit, or on out-of-memory in training or in the generation batch. It exits with 2 on a data problem. Only when all checks pass does it exit with 0. The gate runs only when `--dry-steps` is above 0 (default 3), hence the explicit flag. When the dry run fails, the real run does not start and the question comes back to our colleague.
- At the end the trainer scores the six test files and writes `preds_<split>.jsonl` and `metrics_<split>.json` for each.

"Exact file" means "used our layout, distances and size fields included". The verdict is "returns the right value".

## How the results will be read

Written before the run, so the numbers cannot choose their own meaning. "Trained forms" are the validation rows, `test_new_values` and `test_control`. "Composition" is `test_new_combinations`, read family by family against the `test_control` rows paired with it, never as one average.

| Trained forms | Composition: value | Composition: structure | Reading |
|---|---|---|---|
| high | high | `structure_ok` high | The model writes a function as a reusable block: it placed a second call, with a new distance, to a block it wrote itself. With `P:same` and `N1:same` high, it called one function from two places |
| high | low | `layout_exact` high, `call_class` mostly `target_off` | It composes the blocks correctly and fails on the distance of a call in a place it never saw. That is the counting weakness of run 2, not a missing notion of function. The off-by distances say how it fails |
| high | low | `call_class` mostly `call_missing`, or a program of a training shape | It memorised one-call programs. The function did not become a block it can use twice |
| high | low in `P` and `N2`, high in `N1` | | Composition works where no register must be saved; the `s0` wrapper is the weak part. Compare with shape `LC` in the trained forms |
| high | high value, `structure_ok` low, "value with no call" high | | Right numbers without calls: inlined or computed some other way. Not a function |
| low | any | | The layout itself was not learned in this budget; composition is unanswered. `call_class` on the trained forms says which new piece broke: entry jump, `ret`, call distance |

- The `s0` row can be read from `N2` only because of rule 9. Without it, the `N1` form `F(G(b), a)`, which needs no `s0`, returned the `N2` value in 44 to 47% of `N2` rows (verifier, 5,000 rows per family). That form calls `G` and then `F`, like the reference, so `structure_ok` cannot tell the two apart; only `layout_exact` can. With rule 9 it returns a wrong value in every `N2` row. A right `N2` value with `structure_ok` therefore means that `G`'s result reached `F` as its second argument. Whether it got there through `s0` or by a correct program without it (compute `G(b)` first, `mv a1, a0`, then load `a`) is for `layout_exact` to say.
- A right value can still come with `target_off` when a `jal` lands next to the entry and the stale registers happen to fit. Rule 10 removes the cases it lists (4 bytes off), so in the test files a right value with `target_off` should be rare. Each such row is reported with its off-by distances.

Further readings, each from one group of rows:

- Pairs in `test_new_values`: both rows right means the value follows the argument through the function.
- `combo` in the trained forms (`...:first` against `...:second`, with `g` defined first in half the rows): the name is bound to the definition and not to a place.
- `test_control` against `test_new_combinations`, `matched_call` 2 only: same length and the same distance for the second call, one call against two. Entry offset, main index and shape are matched only in part (see "The control"), so the gap is also read split by the control's shape and by whether the entry offset matches.
- `size_ok` next to the value in every file: a wrong size field with a right value is the known weakness and is not counted against the function.
- `test_deeper`, `in_envelope` true against false: depth against untrained lengths and distances.
- `test_unseen_phrasings`, `wording` = `definition` against `use`: which sentence the model depends on.
- `test_retention`: whether the old skills survived 70% new rows.

"High" and "low" are not thresholds agreed in advance; what counts is the gap between a composition family and its control rows.

## Where the panel disagreed

Three proposals: "minimal" (packed functions, `jal`, no saved register, nested calls trained), "compiler" (the same layout with a stack frame, step 4 fully held out), "learnable" (one-instruction bodies in fixed slots, calls through an absolute address). Four judges; two recommended compiler as the base, one learnable, one minimal with an absolute call. The base here is the compiler proposal's split and layout, cut down to the minimal proposal's code generator plus one saved register.

| Question | Decision | Why, in one line |
|---|---|---|
| Is step 4 trained or held out? (minimal trains nested calls; the "learn" judge wants two-call programs in training) | Held out entirely | It is the agreed test of the goal; a trained composition cannot show interpolation |
| Real bodies or fixed slots? (the "machine" judge ranked learnable first: no error, smallest generator) | Real bodies of 5 to 15 instructions | With one-instruction slots a call is one more operator and success repeats the expressions run; three judges called that a wasted night for this goal |
| `jal` with a distance, or `lui` + `jalr` to an absolute address? ("learn" judge) | `jal` | It is the agreed definition of step 3, and branches in step 5 have no absolute form; the cost, a distance in an untrained place, is measured apart by `layout_exact` |
| Stack frame, `s0`, or no call on the right? | `s0` | Three fixed words, each of which changes the value if wrong; the "tests" judge showed the stack adjustments are invisible to the verdict, and without any save `f(a) + g(b)` cannot be written |
| A call at index 2 and expression arguments of three leaves? (compiler) | Cut | No composition family needs them; they add a second saved value and the longest rows |
| Is "occurs once in training" enough for a length or a distance? (compiler, minimal) | At least 100 trained rows, by value, with a top-up | Run 2: untrained lengths fail; one row is not training |
| Literals in function rows: 2..99, 1 to 4 digits, or 1 to 6? | 2..99 | Value transfer was shown twice already; longer literals multiply the lengths and distances to cover and cost batch size. The pairs carry the evidence that the argument matters |
| Body operation combinations | Only the 12 trained in the expressions run | Keeps that run's six held-out combinations held out, so its test files stay valid here |
| Does the name or the order decide the place? | The order; `g` first in half the rows | Otherwise `f` always means "first block" and the binding of a name is never tested |
| A retention file tonight? ("learn" judge: not needed) | Yes, 1,000 rows | The trainer only scores files of the manifest, and nobody is there to score the old files by hand |
| Wrong-program filter on training rows too? (learnable) | Test and probe rows only | It protects the verdict, and the verdict is read on tests; training keeps the three cheap rules |
| Re-run every answer with corrected size fields? ("tests" judge) | No; report `size_ok` beside the value | A wrong size field does not change the value under QEMU (checked), so a second execution adds nothing |
| Must the scorer extension be ready before the start? ("goal", "tests": yes; "learn", "machine": no) | Specified now, not a start condition | Raw answers are saved for every test file and can be re-scored; the data audit is the start condition |
| An emulator audit of every program in the checker? ("machine" judge) | QEMU plus the structural reader in the checker | The register rules were audited once on the reference compiler (24,000 programs, no violation); the checker's independent compiler guards the rest |
| Accuracy on unseen (function sizes, call index) tuples in `test_new_values`? ("goal" judge) | Dropped | In simulation every such tuple of the test occurs in training (1,463 distinct), so the group would be empty |
| Examples per pass | 2 x 32 | See "The run" |

Errors the judges verified in the proposals, and where this note stands on each: the call-distance formula that was off by 4 (minimal) is replaced by the one above and checked against 580 assembled programs; an expression argument that needs `a3` (compiler) cannot occur, because arguments are literals or `B`; targets beyond the generation limit (compiler's deeper grammar) cannot occur, the maximum is 792 by enumeration and the generator asserts it; a printed target one digit short (compiler) is why every example below is emitted by a script.

## Verified examples

Fourteen programs: every training shape, a new-values row, every held-out family and every deeper form. Each was built by the reference compiler, written again as assembler source with labels and assembled (identical bytes in all fourteen), wrapped with the header of `scripts/minelf/elf.py` (`elf.build`), executed under `qemu-riscv64 -strace` (QEMU 10.1.5), and run through the auditing emulator. The value shown is the one QEMU reported, and it equals the Python value in every case. The test examples (4 to 14) also pass ambiguity rules 4 to 11. Examples 5 and 13 were rebuilt and re-executed when rule 9 was added, because their earlier two-parameter bodies (`x * y`, `x + y`) were symmetric. Their lengths, entry offsets and distances did not change.

- The hex is the complete target. It is one string; the line breaks every 120 digits are for the page only.
- The listing is `riscv64-unknown-linux-gnu-objdump -D -b binary -m riscv:rv64` on the code. Addresses are offsets from the first code byte, and jump targets are printed the same way. `<f>`, `<g>` and `<main>` mark where a block starts.
- `objdump` prints `addi a0, a0, 0`, the block of a digit 0, as `mv a0,a0`.
- Example 11 has a call distance of -40, which no training row can have: in `test_deeper` it carries `in_envelope` false. Examples 4 to 10 lie inside the simulated envelope.

| # | Family | Program | Value | Target digits | Entry | Call distances |
|---|---|---|---:|---:|---:|---|
| 1 | shape `C` | `f(x) = x + x → f(27)` | 54 | 360 | 24 | -44 |
| 2 | shape `CL` | `g(x, y) = (x + y) * 3; f(x) = x - 4 → g(4 + 2, 5) - 7` | 26 | 528 | 72 | -112 |
| 3 | shape `LC` | `g(x) = x * x; f(x, y) = x - (y + 2) → 50 - f(9, 4)` | 47 | 520 | 64 | -92 |
| 4 | shape `LC` | `f(x) = (x + 3) * 25 → 13 + f(30)` | 838 | 496 | 56 | -100 |
| 5 | combo `P:diff` | `f(x) = x + x; g(x, y) = y - x → f(3) + g(4, 5)` | 7 | 480 | 48 | -60, -72 |
| 6 | combo `P:same` | `g(x) = (x * x) - 2 → g(6) * g(7)` | 1598 | 440 | 40 | -52, -72 |
| 7 | combo `N1:diff` | `g(x) = x + 6; f(x, y) = x * (y - 2) → f(g(5), 9)` | 77 | 472 | 72 | -84, -72 |
| 8 | combo `N1:same` | `f(x) = (x * x) - 15 → f(f(14))` | 32746 | 416 | 48 | -68, -72 |
| 9 | combo `N2:diff` | `f(x, y) = x - y; g(x) = x * 4 → f(40, g(2))` | 32 | 480 | 56 | -68, -104 |
| 10 | combo `N2:same` | `g(x, y) = (x + 2) * y → g(3, g(4, 5))` | 150 | 464 | 44 | -84, -96 |
| 11 | shape `N3` | `f(x) = x + 3; g(x) = x * x → f(g(f(2)))` | 28 | 416 | 52 | -64, -40, -72 |
| 12 | shape `P3` | `g(x) = x * 5; f(x) = x - 2 → (f(6) + g(3)) * f(9)` | 133 | 544 | 60 | -44, -92, -96 |
| 13 | shape `N1P` | `f(x) = x + x; g(x, y) = x - y → f(g(9, 4)) - g(7, 2)` | 5 | 512 | 48 | -52, -76, -88 |
| 14 | shape `PN1` | `g(x) = x + 7; f(x) = x * 3 → f(5) + g(f(4))` | 34 | 488 | 60 | -44, -64, -96 |

### 1. Training, form `C`: one function, one parameter

- file and family: train, shape `C`
- prompt (definition frame 41, use frame 29, words): `Define f(x) as x plus x. Write a program that returns f(27)`
- value returned under `qemu-riscv64`: **54**
- entry offset 24; function sizes [20] bytes; calls: `f` at main index 6, offset -44
- target: 360 hex digits (180 bytes)

```text
7f454c460201010000000000000000000200f30001000000780001000000000040000000000000000000000000000000050000004000380001000000
000000000100000005000000000000000000000000000100000000000000010000000000b400000000000000b4000000000000000010000000000000
6f0080011303050013050300930503003305b500678000009302a0001305000033055502130525003305550213057500eff05ffd9308d00573000000
```

```text
   0: 0180006f  j       0x18
<f>
   4: 00050313  mv      t1,a0
   8: 00030513  mv      a0,t1
   c: 00030593  mv      a1,t1
  10: 00b50533  add     a0,a0,a1
  14: 00008067  ret
<main>
  18: 00a00293  li      t0,10
  1c: 00000513  li      a0,0
  20: 02550533  mul     a0,a0,t0
  24: 00250513  addi    a0,a0,2
  28: 02550533  mul     a0,a0,t0
  2c: 00750513  addi    a0,a0,7
  30: fd5ff0ef  jal     0x4
  34: 05d00893  li      a7,93
  38: 00000073  ecall
```

### 2. Training, form `CL`: two functions, the first-defined is called, one argument is an expression

- file and family: train, shape `CL`
- prompt (definition frame 42, use frame 25, symbols): `Let g(x, y) be (x + y) * 3. Let f(x) be x - 4. What is g(4 + 2, 5) - 7?`
- value returned under `qemu-riscv64`: **26**
- entry offset 72; function sizes [40, 28] bytes; calls: `g` at main index 11, offset -112
- target: 528 hex digits (264 bytes)

```text
7f454c460201010000000000000000000200f30001000000780001000000000040000000000000000000000000000000050000004000380001000000
000000000100000005000000000000000000000000000100000000000000010000000000080100000000000008010000000000000010000000000000
6f008004130305009383050013050300938503003305b50093050000b3855502938535003305b50267800000130305001305030093050000b3855502
938545003305b540678000009302a00013050000330555021305450093050000b3855502938525003305b50093050000b385550293855500eff01ff9
93050000b3855502938575003305b5409308d00573000000
```

```text
   0: 0480006f  j       0x48
<g>
   4: 00050313  mv      t1,a0
   8: 00058393  mv      t2,a1
   c: 00030513  mv      a0,t1
  10: 00038593  mv      a1,t2
  14: 00b50533  add     a0,a0,a1
  18: 00000593  li      a1,0
  1c: 025585b3  mul     a1,a1,t0
  20: 00358593  addi    a1,a1,3
  24: 02b50533  mul     a0,a0,a1
  28: 00008067  ret
<f>
  2c: 00050313  mv      t1,a0
  30: 00030513  mv      a0,t1
  34: 00000593  li      a1,0
  38: 025585b3  mul     a1,a1,t0
  3c: 00458593  addi    a1,a1,4
  40: 40b50533  sub     a0,a0,a1
  44: 00008067  ret
<main>
  48: 00a00293  li      t0,10
  4c: 00000513  li      a0,0
  50: 02550533  mul     a0,a0,t0
  54: 00450513  addi    a0,a0,4
  58: 00000593  li      a1,0
  5c: 025585b3  mul     a1,a1,t0
  60: 00258593  addi    a1,a1,2
  64: 00b50533  add     a0,a0,a1
  68: 00000593  li      a1,0
  6c: 025585b3  mul     a1,a1,t0
  70: 00558593  addi    a1,a1,5
  74: f91ff0ef  jal     0x4
  78: 00000593  li      a1,0
  7c: 025585b3  mul     a1,a1,t0
  80: 00758593  addi    a1,a1,7
  84: 40b50533  sub     a0,a0,a1
  88: 05d00893  li      a7,93
  8c: 00000073  ecall
```

### 3. Training, form `LC`: two functions, the second-defined is called, `s0` holds the left operand

- file and family: train, shape `LC`
- prompt (definition frame 43, use frame 26, symbols): `g(x) = x * x. f(x, y) = x - (y + 2). Compute 50 - f(9, 4)`
- value returned under `qemu-riscv64`: **47**
- entry offset 64; function sizes [20, 40] bytes; calls: `f` at main index 13, offset -92
- target: 520 hex digits (260 bytes)

```text
7f454c460201010000000000000000000200f30001000000780001000000000040000000000000000000000000000000050000004000380001000000
000000000100000005000000000000000000000000000100000000000000010000000000040100000000000004010000000000000010000000000000
6f0000041303050013050300930503003305b5026780000013030500938305001305030093850300130600003306560213062600b385c5003305b540
678000009302a00013050000330555021305550033055502130505001304050013050000330555021305950093050000b385550293854500eff05ffa
93050500130504003305b5409308d00573000000
```

```text
   0: 0400006f  j       0x40
<g>
   4: 00050313  mv      t1,a0
   8: 00030513  mv      a0,t1
   c: 00030593  mv      a1,t1
  10: 02b50533  mul     a0,a0,a1
  14: 00008067  ret
<f>
  18: 00050313  mv      t1,a0
  1c: 00058393  mv      t2,a1
  20: 00030513  mv      a0,t1
  24: 00038593  mv      a1,t2
  28: 00000613  li      a2,0
  2c: 02560633  mul     a2,a2,t0
  30: 00260613  addi    a2,a2,2
  34: 00c585b3  add     a1,a1,a2
  38: 40b50533  sub     a0,a0,a1
  3c: 00008067  ret
<main>
  40: 00a00293  li      t0,10
  44: 00000513  li      a0,0
  48: 02550533  mul     a0,a0,t0
  4c: 00550513  addi    a0,a0,5
  50: 02550533  mul     a0,a0,t0
  54: 00050513  mv      a0,a0
  58: 00050413  mv      s0,a0
  5c: 00000513  li      a0,0
  60: 02550533  mul     a0,a0,t0
  64: 00950513  addi    a0,a0,9
  68: 00000593  li      a1,0
  6c: 025585b3  mul     a1,a1,t0
  70: 00458593  addi    a1,a1,4
  74: fa5ff0ef  jal     0x18
  78: 00050593  mv      a1,a0
  7c: 00040513  mv      a0,s0
  80: 40b50533  sub     a0,a0,a1
  84: 05d00893  li      a7,93
  88: 00000073  ecall
```

### 4. New values (`test_new_values`): form `LC`, every two-digit literal from the reserved set

- file and family: test_new_values, shape `LC`
- prompt (definition frame 45, use frame 31, words): `The function f(x) is (x plus 3) times 25. Calculate 13 plus f(30)`
- value returned under `qemu-riscv64`: **838**
- entry offset 56; function sizes [52] bytes; calls: `f` at main index 12, offset -100
- target: 496 hex digits (248 bytes)

```text
7f454c460201010000000000000000000200f30001000000780001000000000040000000000000000000000000000000050000004000380001000000
000000000100000005000000000000000000000000000100000000000000010000000000f800000000000000f8000000000000000010000000000000
6f008003130305001305030093050000b3855502938535003305b50093050000b385550293852500b3855502938555003305b502678000009302a000
1305000033055502130515003305550213053500130405001305000033055502130535003305550213050500eff0dff993050500130504003305b500
9308d00573000000
```

```text
   0: 0380006f  j       0x38
<f>
   4: 00050313  mv      t1,a0
   8: 00030513  mv      a0,t1
   c: 00000593  li      a1,0
  10: 025585b3  mul     a1,a1,t0
  14: 00358593  addi    a1,a1,3
  18: 00b50533  add     a0,a0,a1
  1c: 00000593  li      a1,0
  20: 025585b3  mul     a1,a1,t0
  24: 00258593  addi    a1,a1,2
  28: 025585b3  mul     a1,a1,t0
  2c: 00558593  addi    a1,a1,5
  30: 02b50533  mul     a0,a0,a1
  34: 00008067  ret
<main>
  38: 00a00293  li      t0,10
  3c: 00000513  li      a0,0
  40: 02550533  mul     a0,a0,t0
  44: 00150513  addi    a0,a0,1
  48: 02550533  mul     a0,a0,t0
  4c: 00350513  addi    a0,a0,3
  50: 00050413  mv      s0,a0
  54: 00000513  li      a0,0
  58: 02550533  mul     a0,a0,t0
  5c: 00350513  addi    a0,a0,3
  60: 02550533  mul     a0,a0,t0
  64: 00050513  mv      a0,a0
  68: f9dff0ef  jal     0x4
  6c: 00050593  mv      a1,a0
  70: 00040513  mv      a0,s0
  74: 00b50533  add     a0,a0,a1
  78: 05d00893  li      a7,93
  7c: 00000073  ecall
```

### 5. Held out, `P:diff`: two calls side by side, two functions

- file and family: test_new_combinations, combo `P:diff`
- prompt (definition frame 41, use frame 25, symbols): `Define f(x) as x + x. Define g(x, y) as y - x. What is f(3) + g(4, 5)?`
- value returned under `qemu-riscv64`: **7**
- entry offset 48; function sizes [20, 24] bytes; calls: `f` at main index 4, offset -60, `g` at main index 12, offset -72
- target: 480 hex digits (240 bytes)

```text
7f454c460201010000000000000000000200f30001000000780001000000000040000000000000000000000000000000050000004000380001000000
000000000100000005000000000000000000000000000100000000000000010000000000f000000000000000f0000000000000000010000000000000
6f0000031303050013050300930503003305b50067800000130305009383050013850300930503003305b540678000009302a0001305000033055502
13053500eff05ffc1304050013050000330555021305450093050000b385550293855500eff09ffb93050500130504003305b5009308d00573000000
```

```text
   0: 0300006f  j       0x30
<f>
   4: 00050313  mv      t1,a0
   8: 00030513  mv      a0,t1
   c: 00030593  mv      a1,t1
  10: 00b50533  add     a0,a0,a1
  14: 00008067  ret
<g>
  18: 00050313  mv      t1,a0
  1c: 00058393  mv      t2,a1
  20: 00038513  mv      a0,t2
  24: 00030593  mv      a1,t1
  28: 40b50533  sub     a0,a0,a1
  2c: 00008067  ret
<main>
  30: 00a00293  li      t0,10
  34: 00000513  li      a0,0
  38: 02550533  mul     a0,a0,t0
  3c: 00350513  addi    a0,a0,3
  40: fc5ff0ef  jal     0x4
  44: 00050413  mv      s0,a0
  48: 00000513  li      a0,0
  4c: 02550533  mul     a0,a0,t0
  50: 00450513  addi    a0,a0,4
  54: 00000593  li      a1,0
  58: 025585b3  mul     a1,a1,t0
  5c: 00558593  addi    a1,a1,5
  60: fb9ff0ef  jal     0x18
  64: 00050593  mv      a1,a0
  68: 00040513  mv      a0,s0
  6c: 00b50533  add     a0,a0,a1
  70: 05d00893  li      a7,93
  74: 00000073  ecall
```

### 6. Held out, `P:same`: one function called twice

- file and family: test_new_combinations, combo `P:same`
- prompt (definition frame 46, use frame 27, words): `Take g(x) to be (x times x) minus 2. Evaluate g(6) times g(7)`
- value returned under `qemu-riscv64`: **1598**
- entry offset 40; function sizes [36] bytes; calls: `g` at main index 4, offset -52, `g` at main index 9, offset -72
- target: 440 hex digits (220 bytes)

```text
7f454c460201010000000000000000000200f30001000000780001000000000040000000000000000000000000000000050000004000380001000000
000000000100000005000000000000000000000000000100000000000000010000000000dc00000000000000dc000000000000000010000000000000
6f0080021303050013050300930503003305b50293050000b3855502938525003305b540678000009302a000130500003305550213056500eff0dffc
13040500130500003305550213057500eff09ffb93050500130504003305b5029308d00573000000
```

```text
   0: 0280006f  j       0x28
<g>
   4: 00050313  mv      t1,a0
   8: 00030513  mv      a0,t1
   c: 00030593  mv      a1,t1
  10: 02b50533  mul     a0,a0,a1
  14: 00000593  li      a1,0
  18: 025585b3  mul     a1,a1,t0
  1c: 00258593  addi    a1,a1,2
  20: 40b50533  sub     a0,a0,a1
  24: 00008067  ret
<main>
  28: 00a00293  li      t0,10
  2c: 00000513  li      a0,0
  30: 02550533  mul     a0,a0,t0
  34: 00650513  addi    a0,a0,6
  38: fcdff0ef  jal     0x4
  3c: 00050413  mv      s0,a0
  40: 00000513  li      a0,0
  44: 02550533  mul     a0,a0,t0
  48: 00750513  addi    a0,a0,7
  4c: fb9ff0ef  jal     0x4
  50: 00050593  mv      a1,a0
  54: 00040513  mv      a0,s0
  58: 02b50533  mul     a0,a0,a1
  5c: 05d00893  li      a7,93
  60: 00000073  ecall
```

### 7. Held out, `N1:diff`: a call result is the first argument of another call (no `s0`)

- file and family: test_new_combinations, combo `N1:diff`
- prompt (definition frame 44, use frame 28, symbols): `Suppose g(x) = x + 6. Suppose f(x, y) = x * (y - 2). A program that returns f(g(5), 9)`
- value returned under `qemu-riscv64`: **77**
- entry offset 72; function sizes [28, 40] bytes; calls: `g` at main index 4, offset -84, `f` at main index 8, offset -72
- target: 472 hex digits (236 bytes)

```text
7f454c460201010000000000000000000200f30001000000780001000000000040000000000000000000000000000000050000004000380001000000
000000000100000005000000000000000000000000000100000000000000010000000000ec00000000000000ec000000000000000010000000000000
6f008004130305001305030093050000b3855502938565003305b5006780000013030500938305001305030093850300130600003306560213062600
b385c5403305b502678000009302a000130500003305550213055500eff0dffa93050000b385550293859500eff09ffb9308d00573000000
```

```text
   0: 0480006f  j       0x48
<g>
   4: 00050313  mv      t1,a0
   8: 00030513  mv      a0,t1
   c: 00000593  li      a1,0
  10: 025585b3  mul     a1,a1,t0
  14: 00658593  addi    a1,a1,6
  18: 00b50533  add     a0,a0,a1
  1c: 00008067  ret
<f>
  20: 00050313  mv      t1,a0
  24: 00058393  mv      t2,a1
  28: 00030513  mv      a0,t1
  2c: 00038593  mv      a1,t2
  30: 00000613  li      a2,0
  34: 02560633  mul     a2,a2,t0
  38: 00260613  addi    a2,a2,2
  3c: 40c585b3  sub     a1,a1,a2
  40: 02b50533  mul     a0,a0,a1
  44: 00008067  ret
<main>
  48: 00a00293  li      t0,10
  4c: 00000513  li      a0,0
  50: 02550533  mul     a0,a0,t0
  54: 00550513  addi    a0,a0,5
  58: fadff0ef  jal     0x4
  5c: 00000593  li      a1,0
  60: 025585b3  mul     a1,a1,t0
  64: 00958593  addi    a1,a1,9
  68: fb9ff0ef  jal     0x20
  6c: 05d00893  li      a7,93
  70: 00000073  ecall
```

### 8. Held out, `N1:same`: `f(f(a))`

- file and family: test_new_combinations, combo `N1:same`
- prompt (definition frame 47, use frame 32, symbols): `Given f(x) = (x * x) - 15. What does f(f(14)) equal?`
- value returned under `qemu-riscv64`: **32746**
- entry offset 48; function sizes [44] bytes; calls: `f` at main index 6, offset -68, `f` at main index 7, offset -72
- target: 416 hex digits (208 bytes)

```text
7f454c460201010000000000000000000200f30001000000780001000000000040000000000000000000000000000000050000004000380001000000
000000000100000005000000000000000000000000000100000000000000010000000000d000000000000000d0000000000000000010000000000000
6f0000031303050013050300930503003305b50293050000b385550293851500b3855502938555003305b540678000009302a0001305000033055502
130515003305550213054500eff0dffbeff09ffb9308d00573000000
```

```text
   0: 0300006f  j       0x30
<f>
   4: 00050313  mv      t1,a0
   8: 00030513  mv      a0,t1
   c: 00030593  mv      a1,t1
  10: 02b50533  mul     a0,a0,a1
  14: 00000593  li      a1,0
  18: 025585b3  mul     a1,a1,t0
  1c: 00158593  addi    a1,a1,1
  20: 025585b3  mul     a1,a1,t0
  24: 00558593  addi    a1,a1,5
  28: 40b50533  sub     a0,a0,a1
  2c: 00008067  ret
<main>
  30: 00a00293  li      t0,10
  34: 00000513  li      a0,0
  38: 02550533  mul     a0,a0,t0
  3c: 00150513  addi    a0,a0,1
  40: 02550533  mul     a0,a0,t0
  44: 00450513  addi    a0,a0,4
  48: fbdff0ef  jal     0x4
  4c: fb9ff0ef  jal     0x4
  50: 05d00893  li      a7,93
  54: 00000073  ecall
```

### 9. Held out, `N2:diff`: a call result is the second argument of another call

- file and family: test_new_combinations, combo `N2:diff`
- prompt (definition frame 48, use frame 30, symbols): `f(x, y) := x - y. g(x) := x * 4. Write a program that computes f(40, g(2))`
- value returned under `qemu-riscv64`: **32**
- entry offset 56; function sizes [24, 28] bytes; calls: `g` at main index 10, offset -68, `f` at main index 13, offset -104
- target: 480 hex digits (240 bytes)

```text
7f454c460201010000000000000000000200f30001000000780001000000000040000000000000000000000000000000050000004000380001000000
000000000100000005000000000000000000000000000100000000000000010000000000f000000000000000f0000000000000000010000000000000
6f008003130305009383050013050300938503003305b54067800000130305001305030093050000b3855502938545003305b502678000009302a000
130500003305550213054500330555021305050013040500130500003305550213052500eff0dffb9305050013050400eff09ff99308d00573000000
```

```text
   0: 0380006f  j       0x38
<f>
   4: 00050313  mv      t1,a0
   8: 00058393  mv      t2,a1
   c: 00030513  mv      a0,t1
  10: 00038593  mv      a1,t2
  14: 40b50533  sub     a0,a0,a1
  18: 00008067  ret
<g>
  1c: 00050313  mv      t1,a0
  20: 00030513  mv      a0,t1
  24: 00000593  li      a1,0
  28: 025585b3  mul     a1,a1,t0
  2c: 00458593  addi    a1,a1,4
  30: 02b50533  mul     a0,a0,a1
  34: 00008067  ret
<main>
  38: 00a00293  li      t0,10
  3c: 00000513  li      a0,0
  40: 02550533  mul     a0,a0,t0
  44: 00450513  addi    a0,a0,4
  48: 02550533  mul     a0,a0,t0
  4c: 00050513  mv      a0,a0
  50: 00050413  mv      s0,a0
  54: 00000513  li      a0,0
  58: 02550533  mul     a0,a0,t0
  5c: 00250513  addi    a0,a0,2
  60: fbdff0ef  jal     0x1c
  64: 00050593  mv      a1,a0
  68: 00040513  mv      a0,s0
  6c: f99ff0ef  jal     0x4
  70: 05d00893  li      a7,93
  74: 00000073  ecall
```

### 10. Held out, `N2:same`: `g(a, g(b, c))`

- file and family: test_new_combinations, combo `N2:same`
- prompt (definition frame 42, use frame 34, words): `Let g(x, y) be (x plus 2) times y. The result of g(3, g(4, 5))`
- value returned under `qemu-riscv64`: **150**
- entry offset 44; function sizes [40] bytes; calls: `g` at main index 11, offset -84, `g` at main index 14, offset -96
- target: 464 hex digits (232 bytes)

```text
7f454c460201010000000000000000000200f30001000000780001000000000040000000000000000000000000000000050000004000380001000000
000000000100000005000000000000000000000000000100000000000000010000000000e800000000000000e8000000000000000010000000000000
6f00c00213030500938305001305030093050000b3855502938525003305b500938503003305b502678000009302a000130500003305550213053500
1304050013050000330555021305450093050000b385550293855500eff0dffa9305050013050400eff01ffa9308d00573000000
```

```text
   0: 02c0006f  j       0x2c
<g>
   4: 00050313  mv      t1,a0
   8: 00058393  mv      t2,a1
   c: 00030513  mv      a0,t1
  10: 00000593  li      a1,0
  14: 025585b3  mul     a1,a1,t0
  18: 00258593  addi    a1,a1,2
  1c: 00b50533  add     a0,a0,a1
  20: 00038593  mv      a1,t2
  24: 02b50533  mul     a0,a0,a1
  28: 00008067  ret
<main>
  2c: 00a00293  li      t0,10
  30: 00000513  li      a0,0
  34: 02550533  mul     a0,a0,t0
  38: 00350513  addi    a0,a0,3
  3c: 00050413  mv      s0,a0
  40: 00000513  li      a0,0
  44: 02550533  mul     a0,a0,t0
  48: 00450513  addi    a0,a0,4
  4c: 00000593  li      a1,0
  50: 025585b3  mul     a1,a1,t0
  54: 00558593  addi    a1,a1,5
  58: fadff0ef  jal     0x4
  5c: 00050593  mv      a1,a0
  60: 00040513  mv      a0,s0
  64: fa1ff0ef  jal     0x4
  68: 05d00893  li      a7,93
  6c: 00000073  ecall
```

### 11. Deeper, `N3`: three nested calls

- file and family: test_deeper, shape `N3`
- prompt (definition frame 41, use frame 33, symbols): `Define f(x) as x + 3. Define g(x) as x * x. Give me a program that returns f(g(f(2)))`
- value returned under `qemu-riscv64`: **28**
- entry offset 52; function sizes [28, 20] bytes; calls: `f` at main index 4, offset -64, `g` at main index 5, offset -40, `f` at main index 6, offset -72
- target: 416 hex digits (208 bytes)

```text
7f454c460201010000000000000000000200f30001000000780001000000000040000000000000000000000000000000050000004000380001000000
000000000100000005000000000000000000000000000100000000000000010000000000d000000000000000d0000000000000000010000000000000
6f004003130305001305030093050000b3855502938535003305b500678000001303050013050300930503003305b502678000009302a00013050000
3305550213052500eff01ffceff09ffdeff09ffb9308d00573000000
```

```text
   0: 0340006f  j       0x34
<f>
   4: 00050313  mv      t1,a0
   8: 00030513  mv      a0,t1
   c: 00000593  li      a1,0
  10: 025585b3  mul     a1,a1,t0
  14: 00358593  addi    a1,a1,3
  18: 00b50533  add     a0,a0,a1
  1c: 00008067  ret
<g>
  20: 00050313  mv      t1,a0
  24: 00030513  mv      a0,t1
  28: 00030593  mv      a1,t1
  2c: 02b50533  mul     a0,a0,a1
  30: 00008067  ret
<main>
  34: 00a00293  li      t0,10
  38: 00000513  li      a0,0
  3c: 02550533  mul     a0,a0,t0
  40: 00250513  addi    a0,a0,2
  44: fc1ff0ef  jal     0x4
  48: fd9ff0ef  jal     0x20
  4c: fb9ff0ef  jal     0x4
  50: 05d00893  li      a7,93
  54: 00000073  ecall
```

### 12. Deeper, `P3`: three calls side by side, `s0` used twice in sequence

- file and family: test_deeper, shape `P3`
- prompt (definition frame 43, use frame 36, symbols): `g(x) = x * 5. f(x) = x - 2. Please compute (f(6) + g(3)) * f(9)`
- value returned under `qemu-riscv64`: **133**
- entry offset 60; function sizes [28, 28] bytes; calls: `f` at main index 4, offset -44, `g` at main index 9, offset -92, `f` at main index 17, offset -96
- target: 544 hex digits (272 bytes)

```text
7f454c460201010000000000000000000200f30001000000780001000000000040000000000000000000000000000000050000004000380001000000
000000000100000005000000000000000000000000000100000000000000010000000000100100000000000010010000000000000010000000000000
6f00c003130305001305030093050000b3855502938555003305b50267800000130305001305030093050000b3855502938525003305b54067800000
9302a000130500003305550213056500eff05ffd13040500130500003305550213053500eff05ffa93050500130504003305b5001304050013050000
3305550213059500eff01ffa93050500130504003305b5029308d00573000000
```

```text
   0: 03c0006f  j       0x3c
<g>
   4: 00050313  mv      t1,a0
   8: 00030513  mv      a0,t1
   c: 00000593  li      a1,0
  10: 025585b3  mul     a1,a1,t0
  14: 00558593  addi    a1,a1,5
  18: 02b50533  mul     a0,a0,a1
  1c: 00008067  ret
<f>
  20: 00050313  mv      t1,a0
  24: 00030513  mv      a0,t1
  28: 00000593  li      a1,0
  2c: 025585b3  mul     a1,a1,t0
  30: 00258593  addi    a1,a1,2
  34: 40b50533  sub     a0,a0,a1
  38: 00008067  ret
<main>
  3c: 00a00293  li      t0,10
  40: 00000513  li      a0,0
  44: 02550533  mul     a0,a0,t0
  48: 00650513  addi    a0,a0,6
  4c: fd5ff0ef  jal     0x20
  50: 00050413  mv      s0,a0
  54: 00000513  li      a0,0
  58: 02550533  mul     a0,a0,t0
  5c: 00350513  addi    a0,a0,3
  60: fa5ff0ef  jal     0x4
  64: 00050593  mv      a1,a0
  68: 00040513  mv      a0,s0
  6c: 00b50533  add     a0,a0,a1
  70: 00050413  mv      s0,a0
  74: 00000513  li      a0,0
  78: 02550533  mul     a0,a0,t0
  7c: 00950513  addi    a0,a0,9
  80: fa1ff0ef  jal     0x20
  84: 00050593  mv      a1,a0
  88: 00040513  mv      a0,s0
  8c: 02b50533  mul     a0,a0,a1
  90: 05d00893  li      a7,93
  94: 00000073  ecall
```

### 13. Deeper, `N1P`: a nested call, then a second call beside it

- file and family: test_deeper, shape `N1P`
- prompt (definition frame 45, use frame 35, words): `The function f(x) is x plus x. The function g(x, y) is x minus y. A program computing f(g(9, 4)) minus g(7, 2)`
- value returned under `qemu-riscv64`: **5**
- entry offset 48; function sizes [20, 24] bytes; calls: `g` at main index 7, offset -52, `f` at main index 8, offset -76, `g` at main index 16, offset -88
- target: 512 hex digits (256 bytes)

```text
7f454c460201010000000000000000000200f30001000000780001000000000040000000000000000000000000000000050000004000380001000000
000000000100000005000000000000000000000000000100000000000000010000000000000100000000000000010000000000000010000000000000
6f0000031303050013050300930503003305b50067800000130305009383050013050300938503003305b540678000009302a0001305000033055502
1305950093050000b385550293854500eff0dffceff05ffb1304050013050000330555021305750093050000b385550293852500eff09ffa93050500
130504003305b5409308d00573000000
```

```text
   0: 0300006f  j       0x30
<f>
   4: 00050313  mv      t1,a0
   8: 00030513  mv      a0,t1
   c: 00030593  mv      a1,t1
  10: 00b50533  add     a0,a0,a1
  14: 00008067  ret
<g>
  18: 00050313  mv      t1,a0
  1c: 00058393  mv      t2,a1
  20: 00030513  mv      a0,t1
  24: 00038593  mv      a1,t2
  28: 40b50533  sub     a0,a0,a1
  2c: 00008067  ret
<main>
  30: 00a00293  li      t0,10
  34: 00000513  li      a0,0
  38: 02550533  mul     a0,a0,t0
  3c: 00950513  addi    a0,a0,9
  40: 00000593  li      a1,0
  44: 025585b3  mul     a1,a1,t0
  48: 00458593  addi    a1,a1,4
  4c: fcdff0ef  jal     0x18
  50: fb5ff0ef  jal     0x4
  54: 00050413  mv      s0,a0
  58: 00000513  li      a0,0
  5c: 02550533  mul     a0,a0,t0
  60: 00750513  addi    a0,a0,7
  64: 00000593  li      a1,0
  68: 025585b3  mul     a1,a1,t0
  6c: 00258593  addi    a1,a1,2
  70: fa9ff0ef  jal     0x18
  74: 00050593  mv      a1,a0
  78: 00040513  mv      a0,s0
  7c: 40b50533  sub     a0,a0,a1
  80: 05d00893  li      a7,93
  84: 00000073  ecall
```

### 14. Deeper, `PN1`: a call beside a nested call

- file and family: test_deeper, shape `PN1`
- prompt (definition frame 46, use frame 29, symbols): `Take g(x) to be x + 7. Take f(x) to be x * 3. Write a program that returns f(5) + g(f(4))`
- value returned under `qemu-riscv64`: **34**
- entry offset 60; function sizes [28, 28] bytes; calls: `f` at main index 4, offset -44, `f` at main index 9, offset -64, `g` at main index 10, offset -96
- target: 488 hex digits (244 bytes)

```text
7f454c460201010000000000000000000200f30001000000780001000000000040000000000000000000000000000000050000004000380001000000
000000000100000005000000000000000000000000000100000000000000010000000000f400000000000000f4000000000000000010000000000000
6f00c003130305001305030093050000b3855502938575003305b50067800000130305001305030093050000b3855502938535003305b50267800000
9302a000130500003305550213055500eff05ffd13040500130500003305550213054500eff01ffceff01ffa93050500130504003305b5009308d005
73000000
```

```text
   0: 03c0006f  j       0x3c
<g>
   4: 00050313  mv      t1,a0
   8: 00030513  mv      a0,t1
   c: 00000593  li      a1,0
  10: 025585b3  mul     a1,a1,t0
  14: 00758593  addi    a1,a1,7
  18: 00b50533  add     a0,a0,a1
  1c: 00008067  ret
<f>
  20: 00050313  mv      t1,a0
  24: 00030513  mv      a0,t1
  28: 00000593  li      a1,0
  2c: 025585b3  mul     a1,a1,t0
  30: 00358593  addi    a1,a1,3
  34: 02b50533  mul     a0,a0,a1
  38: 00008067  ret
<main>
  3c: 00a00293  li      t0,10
  40: 00000513  li      a0,0
  44: 02550533  mul     a0,a0,t0
  48: 00550513  addi    a0,a0,5
  4c: fd5ff0ef  jal     0x20
  50: 00050413  mv      s0,a0
  54: 00000513  li      a0,0
  58: 02550533  mul     a0,a0,t0
  5c: 00450513  addi    a0,a0,4
  60: fc1ff0ef  jal     0x20
  64: fa1ff0ef  jal     0x4
  68: 00050593  mv      a1,a0
  6c: 00040513  mv      a0,s0
  70: 00b50533  add     a0,a0,a1
  74: 05d00893  li      a7,93
  78: 00000073  ecall
```

## What I am unsure about

- **A trained distance in an untrained place.** This is the main risk. Every literal block, every `B` argument and every body has an odd number of instructions. So in a program with one call, the distance of a call to the last-defined function, divided by 4, is always odd, whatever the shape; it is even only when a one-parameter function lies between the called function and main. A second call breaks that tie: in `f(f(a))` the two calls stand one after the other and their distances are -d and -(d + 4), so one of them is even (example 8: -68 and -72). The envelope guarantees that each number was trained, not that the model computes it by counting. It could have learned the distance as a table: in simulation the trained forms use 1,463 distinct (function sizes, call index) combinations, each seen about 48 times, and `test_new_values` contains no new one. So the trained forms cannot tell a table from counting; only the composition rows can. If they fail with `layout_exact` high and `target_off` distances of one instruction, that is the signature.
- **The best predictor is not in yet.** The expressions run's `test_deeper` has four-leaf programs whose lengths are mostly trained but whose structure is not. If the size field is right there, the model derives a length in a new structure, and call distances have a fair chance. If it is wrong there, expect the second row of the reading table. Read that result before this one.
- **One call to two calls is a large step.** No training program has a second `jal ra`. A model can stop after the first call simply because every program it saw did. That is the experiment, and `call_missing` names it, but it means a poor result says "not from this training", not "never".
- **Memory and time are not measured.** 2 x 32 should peak near 145 GiB by the same estimate that gives 165 to 175 for 4 x 16; the dry run decides. Passes of 2 are slower per example than passes of 4, and targets average about 500 tokens, so this run is longer than the expressions run by a factor I cannot give.
- **The envelope narrows `N1`.** About 5% of `N1:diff` and 15% of `N1:same` candidates are rejected, always the smallest programs. The family is still mostly intact, but its shortest members are untested.
- **The control is partial.** Length always matches. A call distance matches in 76 to 100% of rows per family (`matched_call` 0: 24% in `P:diff`, 15% in `N1:diff`). Entry offset matches in 21 to 57% and the main index of the matched call in 21 to 42%; the shape mix differs. Rows with `matched_call` 0 are a weaker control and are reported apart.
- **The new-values pool is small.** 32 two-digit values, and no literal above 99 in a function row. This run says nothing about long literals inside a body or an argument.
- **The simulation is not the generator.** The counts quoted above come from the chair's reference sampler with one random stream. The real generator uses a stream per purpose and will differ in the last digits. The sets "that can occur" are exact; acceptance rates and the envelope are estimates, and the manifest is the authority.
- **70 to 30 is a judgement.** `test_retention` is the check.
- **The wrong-program filter is a list, not a proof.** It removes the cheap coincidences I could name.
- **One saved register is enough only here.** Two values live across calls, or a function that calls a function, need a stack. I believe nothing learned here is thrown away then (the layout, the two distances, `ret`, the parameter copies stay), but that is an argument, not a measurement.
- **`f` and `g` are not empty names to a pretrained model.** Random bodies remove the correlation in the data, not the prior.

Open, for our colleague: whether an absolute call (`lui` + `jalr`, the same bytes wherever the call stands) should be the next run if this one fails only on distances; and whether the scorer extension should be finished before the start after all, so that the probe lines of the night already show structure.

## What this run could and could not show

It could show:

- that the model writes a function: an entry jump of the right length, parameter copies, a body compiled like an expression, `ret`, a backward `jal` of the right distance, and the left operand kept in `s0` across a call;
- that the value follows the argument through the function (pairs), for values and wordings it never saw;
- that a name is bound to its definition and not to a place in the file (either name first, either function called);
- the thing asked for: whether a model trained on one call per program composes. Calls side by side, the same function from two places, a result fed to another call: none trained, all built from trained blocks, at trained lengths and distances, each family next to a control of the same length and distance;
- if composition fails, which of three things failed: no second call, a call in the right place with a wrong distance, or the saved register. The first is memorised program patterns; the second is counting; the third is the wrapper;
- whether three calls work once two do, with trained and untrained lengths apart;
- whether plain numbers and expressions survived.

It could not show:

- that the model understands a function in any sense beyond behaviour. A right value with the right structure, on compositions never trained, is the strongest evidence this format can give; it is still evidence about programs of this size and grammar;
- anything about a function that calls a function, recursion, a saved return address, a stack, more than two functions or parameters, branches or loops: step 5 and later;
- that distances or sizes extrapolate. Every protected test stays inside trained values on purpose; only `test_deeper` leaves them, mixed with depth, and is reported in two groups for that reason;
- that a failure on composition is final. One call per program may simply be too little to interpolate from; a run with a few two-call forms trained and others held out would be the next, weaker, question;
- which internal method produced a right distance. Counting and a large enough table give the same answers on the trained forms; only the composition rows separate them, and only in one direction.

Decided by the chair of the design panel from three proposals and four reviews, unless noted. The direction (the ladder, step 3 trained and step 4 held out, the three kinds of held-out test, full fine-tuning, one run of at most 100,000 rows) is our colleague's. So is the start.
