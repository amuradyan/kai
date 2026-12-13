# A proposal for branches and loops

Chair of the control-flow design round, 2026-12-12. Design only: no model, GPU, training or commit. It merges `codegen.out.md`, `coverage.out.md` and `minimal.out.md`. The chair's own checks are in `design/control-flow/chair-tmp/` and are listed in section 8.

## 1. The proposal in 15 lines

1. Start with a **pilot of about 3 hours**: fresh Qwen3-8B, 32,000 rows, if/else in function bodies plus one counted-loop family. It answers "branches?" and "loops?" before any long run is paid for.
2. Then the full work. If the pilot passes both, **one combined run** (about 19 h) is cheaper than two (about 31 h), because every run starts from a fresh model and the loops run must contain the branch rows again. If loops do not pass, run 3 is branches only and loops get another design round. Our colleague decides (decision 1).
3. **One compile rule for if and loop**: evaluate the condition, branch forward when it is false; a loop goes back with `jal x0`. All conditional branches are forward and move 2 of 8 hex digits.
4. **Six comparisons, not four.** With <, >, =, ≠ alone `blt` is never written. Add ≤ and ≥.
5. **"Count halvings" is dropped**: the instruction set has no shift or division. While-loops are doubling, repeated subtraction and, as its own family, gcd.
6. **One exit value runs one arm.** Test rows come as pairs on opposite arms and triples below, at and above the threshold. The headline is value and flow layout together, per pair or triple.
7. **If/else in main is cut back** to mains whose condition contains a call, as a small family reported apart. A main condition is constant in every program, so its value proves nothing.
8. Run 3 trains a conditional in every place it will be needed: 47 body skeletons in 6 kinds; 10 are held out as new skeletons; one kind (a conditional inside a condition) is held out on purpose.
9. The two gaps of run 2 (double save, four calls) ride along as 11,000 straight-line rows, half of each pool trained and half tested.
10. Old skills: numbers 10,000, expressions 20,000, plain functions cut from 110,000 to 32,000.
11. The length cap rises from 704 to 896 hex digits for the full run, subject to the dry run. The pilot stays under 704.
12. Run 3 alone: about 145,000 rows, 3 epochs, about 15 h 30 with tests.
13. Loops: function bodies only, locals `u` (t3) and `v` (t4), assignments through `a0`, at most 100 iterations.
14. Before any GPU: compiler with assembler twin, emulator, scorer, pilot generator, independent checker, a hand-written set.
15. Nothing here was trained. Every expectation is an inference from runs 1 and 2, each one seed.

## 2. Decisions for our colleague

| # | Decision | Options | Recommendation | Evidence |
|---|---|---|---|---|
| 1 | Run plan | A: two full runs, no pilot (the basis). B: pilot, then two full runs. C: pilot, then one combined run | Pilot first. Then C if the pilot passes branches and loops, B if loops do not pass | Fresh model in every run, so run 4 contains run 3. Estimates: A 31 h, B 34 h, C 22 h. The pilot is the only step that tells about loops before a full run. Section 7, point 1 |
| 2 | Model of the pilot | Fresh 8B full fine-tune; continue from func2's weights; 0.6B side check | Fresh 8B | QLoRA scored 0.00% on `test_longer` where full fine-tuning scored 97.20% (README), so a cheap failure decides nothing. Whether func2's `final/` still exists is not confirmed |
| 3 | If/else in main | a: 179 trained main skeletons, 25,000 rows (coverage). b: only the 74 skeletons with a call in the condition, about 10,000 rows, reported apart. c: none in run 3 | b; none in the pilot | Measured: in the main-level example 5 of 10 wrong variants keep the value, among them the skip jump left out. 135 of 209 main skeletons compare two literals. Section 7, point 2 |
| 4 | ≤ and ≥ | Four comparisons (basis); six | Six, from the pilot on | With "branch when false", < and > use `bge`, = uses `bne`, ≠ uses `beq`. `blt` needs ≤ or ≥. All three designers found this |
| 5 | Halving | Drop it; add `srai` as a twelfth instruction | Drop it | Not expressible with the 11 instructions. Doubling and repeated subtraction need nothing new |
| 6 | Headline for control-flow rows | Value alone; value and flow layout together, per pair or triple | Together, with value alone reported next to it | One argument caught 50.0% of skip jumps off by one instruction; three arguments around the threshold caught 100% (re-run by the chair). Some wrong layouts are equivalent programs that no input separates |
| 7 | Length cap for training | 704; 896 | 896 for the full run, if the dry run stays under the 165 GiB gate. 704 for the pilot | The cap is a memory choice of run 1, not a limit of the model (section 8). Simulated: 28% to 42% of conditional rows are above 704, 4% above 896. func2 peaked at 149.9 GiB |
| 8 | Trained size and the held-out kind | Bodies to 3 nodes and 2 conditionals, kind K7 and the third conditional held out (coverage); one conditional only; train everything | As coverage | 3 nodes is the smallest size that holds every place a conditional can stand. A held-out kind repeats the test of our lesson at low cost |
| 9 | Riders in the branches dataset | 11,000 rows in run 3; their own run | In run 3 | Straight-line rows with their own files; about 7% of the rows. No trained conditional main needs two SAVE blocks |
| 10 | Plain function rows | 32,000; keep 110,000 | 32,000 | Skeletons with 30 rows scored 400 of 400 in run 2. Nobody has run this mix; run 2's test files are the check |
| 11 | Epochs of the full run | 3; 2 | 3 | Run 2 was at 100% from step 3,000 (1.4 epochs), but on one seed and an easier mix. Two epochs saves about 4 h |
| 12 | Loop conventions | codegen: test at the top, forward branch, `jal x0` back, assignments through `a0`. minimal: jump to a test at the bottom, backward branch on the homes, `addi t4,t4,1` | codegen's | One rule and one branch table for if and loop. Costs length: `v = v + 1` is 6 instructions instead of 1. Section 7, point 3 |
| 13 | Loop limits | Locals t3, t4; loops in function bodies only; at most 100 iterations and 5,000 steps per reference; scorer timeout 2 s (now 5 s) | Accept | Measured: sum of `i * i` to 99 takes 1,608 steps; QEMU runs about 4 billion loop instructions per second. Loops in main would need `s1`, `s2` |
| 14 | gcd | A trained family of the loops data; left as a "beyond" probe | Trained family | It is a conditional inside a loop with two changing variables: a composition, and the model does not build those unshown |
| 15 | Local variables without a loop in run 3 | About 5,000 rows; none | Only under plan B. Under C the loop rows carry them | Otherwise `u`, `v` and the backward jump are all new in run 4 |
| 16 | Hand-written set | Our colleague writes about 30 formal prompts with values worked out by hand; skip | Write it | It guards against an error shared by generator and checker, which are both ours |
| 17 | Size field | Unchanged; constant | Unchanged | Right in 15,500 of 17,448 answers and never changes a value. One change at a time |

## 3. Run 3: branches

### Instruction set and compile rules

Eleven instructions: the seven of today plus `beq`, `bne`, `blt`, `bge`. No `slt`, no stack. `compile(e, i)` leaves a value in `a_i`, as today.

```
if c then A else B, at index i:   compile(left, i) ; compile(right, i+1)
                                  branch to else when c is FALSE
                                  compile(A, i) ; jal x0, end
                          else:   compile(B, i)
                          end:
```

| Comparison | Branch when false | Operands | Block | Word at +16 |
|---|---|---|---|---|
| `l < r` | `bge` | `a_i, a_{i+1}` | `BGE0` | `6358b500` |
| `l ≥ r` | `blt` | `a_i, a_{i+1}` | `BLT0` | `6348b500` |
| `l > r` | `bge` | `a_{i+1}, a_i` | `BGEs0` | `63d8a500` |
| `l ≤ r` | `blt` | `a_{i+1}, a_i` | `BLTs0` | `63c8a500` |
| `l = r` | `bne` | `a_i, a_{i+1}` | `BNE0` | `6318b500` |
| `l ≠ r` | `beq` | `a_i, a_{i+1}` | `BEQ0` | `6308b500` |

- Offsets: the branch of an if is `4(T + 2)` bytes and the skip jump `4(E + 1)`, where `T` and `E` are the instruction counts of the arms. Each literal digit in an arm adds 8.
- A branch offset moves hex digits 3 and 7 of the word; the comparison and registers are in digits 2, 4 and 5. The spelling differs from `jal`: +28 is `e`,`0` in a branch and `c`,`1` in a `jal`. It is a new table.
- Fixed choices: the then-arm comes first; operands are compiled left then right, and > and ≤ swap registers inside the branch only; the tail (`ret` or the exit) is never copied into an arm; a comparison with 0 uses a literal block; no conditional move; no merging of equal arm tails.
- A conditional needs index 0 or 1. A condition whose right side is an operation is legal only at index 0.
- New blocks in the layout line: `BGE`, `BLT`, `BNE`, `BEQ` with `s` and the index, and `JF` (the skip jump). The reader names every word, functions included, and a jump carries the index of the block it lands on. Example for `f(x) is x * 2 if x < 10, otherwise x - 3. f(4) + f(20)`:

```
ENTRY Wx Rx0 L1 BGE0>9 Rx0 L1 OP0 JF>12 Rx0 L1 OP0 RET T0 L0 CALL SAVE L0 CALL MVA1 REST OP0 A7 ECALL
```

### Catalogue and split

Enumerated by coverage: 78 body skeletons up to 3 nodes and 2 conditionals.

| Kind | Skeletons | Run 3 |
|---|---:|---|
| K1 the conditional is the whole body | 18 | trained |
| K2 an operation follows the join | 7 | trained |
| K3 the conditional is a right operand | 7 | trained |
| K4, K5 a second conditional in the then-arm, in the else-arm | 12 + 12 | trained |
| K6 two conditionals side by side | 1 | trained |
| K7 a conditional inside a condition | 21 | held out as a kind |

Of the 57 skeletons in K1 to K6, 47 are trained and 10 are held out. The hold-out is closed under swapping the arms and under swapping the sides of a condition: `[x < 10 ? A | B]` and `[x ≥ 10 ? B | A]` are one function with two layouts.

| Part | Rows |
|---|---:|
| Numbers; expressions | 10,000; 20,000 |
| Plain functions, all 320 trained skeletons of run 2 (68 to 250 rows each) | 32,000 |
| Riders: 56 double-save skeletons (140 rows each), 32 four-call skeletons (100 each) | 11,000 |
| Body rows: 7 anchors (2,500 each), 40 others (850 each), 70 four-node skeletons (60 each), top-up | 62,000 |
| Main rows: about 62 of the 74 skeletons with a call in the condition (chair's cut, decision 3) | 10,000 |
| **Total** | **145,000** |

A body row has one or two functions, at least one with a conditional body, called from a trained plain main. Sampling rules, each closing a shortcut:

- Each arm is taken in half of the rows. A conditional function called twice gets arguments on both sides.
- In 20% of the evaluations the two sides are equal; by chance it would be about 1%, and < and ≤ would be one function.
- Six comparisons at index 0 and 1, sampled evenly, apart from held-out fillings.
- The envelope of run 2, plus: every branch offset and every skip offset of a protected test occurs in at least 100 training rows.
- The 59 skeletons held out in run 2 stay held out everywhere, so run 2's headline file can be scored again unchanged.

### Tests and expected outcomes

| File | Rows | What is new | Expected |
|---|---:|---|---|
| `test_trained_forms` | 2,000 | new programs, trained skeletons, reserved literals | 99% anchors, 95% others |
| `test_flip_pairs` | 1,600 | 800 pairs: one literal changed so that the other arm is taken | 98% of pairs |
| `test_boundary` | 999 | 333 triples: below, at and above the threshold | 98% of triples |
| `test_unseen_phrasings` | 1,600 | the flip pairs in held-out frames and comparison words | 98% value; size field wrong in some frames |
| `test_new_fillings` | 1,500 | held-out (comparison, place) and (comparison, arm operation) | 98% |
| `test_new_pairings` + control | 1,500 + 1,500 | a body kind with a main skeleton it never met | 98% |
| `test_new_skeletons` + control | about 900 + 900 | **headline**: 10 body skeletons and about 12 main skeletons; every block pair and triple trained | 90%, at most 5 points under control |
| `test_longer` | 1,500 | untrained four-node bodies | 80% to 100% |
| `test_new_kind` | 1,200 | K7; a third conditional; two conditionals in main | under 40% |
| Riders | 3,820 | other halves of both pools; a third save and a fifth call as "beyond" | 90% or more; beyond under 40% |
| Legacy | 3,947 | run 2's new skeletons, composition and retention files, unchanged | 99% |

- Verdicts, pure and without QEMU: `branches_ok` (same branch forms in the same order), `flow_ok` (layout line with targets equal to the reference's), `value_and_flow`. `branch_class` names the first failure: `branch_missing`, `branch_extra`, `branch_form`, `target_off`, `target_wrong`.
- A protected row, or its pair or triple taken together, must make every non-equivalent wrong variant change a value: condition negated, each other comparison, always one arm, sides swapped, the branch or the skip jump one instruction early or late, the skip jump left out.
- Main rows are reported apart and judged on `flow_ok`.

### Prompts

Formal and templated. One conditional frame and one style per prompt; the code order is always condition, then-arm, else-arm.

- Seen frames: `{A} if {C}, otherwise {B}`; `if {C} then {A} else {B}`; `{A} when {C} and {B} otherwise`; `{C} ? {A} : {B}`; `{A} if {C} else {B}`; `when {C}, {A}; otherwise {B}`.
- Held out: `{A} provided that {C}, and {B} if not`; `in case {C}, {A}; else {B}`; and, reported apart, `{B} unless {C}, in which case {A}`, an order never seen.
- Comparison words seen: is less than, is greater than, equals, is not equal to, is at most, is at least. Held out: is below, is above, is the same as, differs from, is no more than, is no less than. Equality in symbols is `==`, because `=` already defines.
- An arm or side that is an operation is in parentheses; a conditional used as an arm, operand or argument is in parentheses as a whole.
- A conditional body takes both arms on the grid and equals neither arm nor any conditional-free trained body on the grid. Rules 1 to 17 of run 2 hold unchanged.

### Size and wall-clock (all inferred from run 2: 4.23 s per update at about 568 tokens per row)

| Step | Arithmetic | Estimate |
|---|---|---:|
| Training, 3 epochs | 144,500 × 3 / 64 = 6,773 updates × 4.93 s | 9 h 15 |
| 14 evaluations | 900 rows × 0.70 s | 2 h 30 |
| Final tests | about 23,000 rows × 0.60 s | 3 h 50 |
| **Run 3, branches only** | | **about 15 h 30** |
| Combined with about 35,000 loop rows (plan C) | 8,414 updates, 17 evaluations, about 28,000 test rows | about 19 h |

Longest target: 896 hex digits in training, under 992 in tests; the generation limit of 1,024 tokens holds.

## 4. Run 4: loops, the sketch

Under plan C these rows are a stratum of the combined run; under plan B they are run 4 on top of a reduced run 3 mix (about 110,000 + 50,000 rows, about 16 h).

```
loop as a function body:   inits in prompt order, each "var = e":  compile(e, 0) ; mv home, a0
                   top:    condition, branch to end when FALSE
                           statements
                           jal x0, top
                   end:    compile(result, 0) ; ret
```

- Homes: `x` t1, `y` t2, `u` t3, `v` t4. A read is `mv a_i, home`. An assignment is the expression into `a0` and one `mv`; never an operation whose destination is a home. A counted loop is `u = 0; v = A; while v ≤ B: u = u + E; v = v + 1`. The bound is compiled again at every test.
- New for the model: the backward `jal x0` (`6ff.....`, one digit away from a call), code that runs more than once, assignments, and the loop wording. Offsets: branch `4(S + 2)`, back jump `-4(C + S)`.
- Trained: counted sum and product, "repeat k times", a while-loop with one variable (doubling until a bound, remainder by subtraction), a while-loop that counts, a conditional inside the loop body, gcd if decision 14 says so.
- Held out as kinds: a loop inside an arm of a conditional, two loops in a row, a loop in a loop.
- Trip counts are values, not structure: the code is the same for 3 and for 30 iterations. Train 0 to 12 with 0 and 1 over-sampled; test reserved counts and 13 to 40.
- Rules: "from A to B" includes both ends; A above B gives 0 (sum) or 1 (product); every intermediate fits signed 32 bits in every iteration; the evaluator raises above 100 iterations or 5,000 steps, which is also the proof that every reference stops.
- An answer that does not stop: the Python emulator gives `no_halt` above 100,000 steps, which is 20 times the bound; the QEMU timeout of 2 s stays as the backstop. The same pre-check sits in the trainer's evaluation.
- Not designed: loops in main, the loop wordings beyond coverage's table, the hold-out sets, the lengths of loop rows (prototype loops are 520 to 536 hex digits).

## 5. The pilot

| Part | Rows | Content |
|---|---:|---|
| Replay | 14,000 | 2,000 numbers, 3,000 expressions, 9,000 function rows from about 20 trained skeletons |
| If/else | 12,000 | one function `T if L c R, otherwise E`; `c` is one of the six comparisons; `L` a parameter; `R` a literal or the other parameter; `T`, `E` trained body forms with at most two operations; main is a trained main |
| Counted loop | 6,000 | `f(n)`: the sum of `B(i)` for `i` from 1 to `n` (≤, written `blt`) and for `i` from 0 below `n` (<, written `bge`); about five body forms; `n` from 0 to 99 |

Settings as func2: lr 1e-5, 64 examples per update, 3 epochs, final weights. 1,477 updates × 4.23 s is 1 h 44; with 3 evaluations, 4,100 test rows, model load and dry run, **about 3 h**. Targets stay under 704. Not in the pilot: if/else in main, nested conditionals, a conditional in a loop, while-loops, riders. The chair changed two things in minimal's pilot: the compile rules are codegen's, and all six comparisons are in.

Tests: `test_branch_pairs` (500 pairs on opposite arms), `test_branch_boundary` (600 rows at `R - 1`, `R`, `R + 1`), `test_branch_new_arms` (600, held-out pairs of arm forms, each form and offset trained), `test_loop_values` (600, new `n` and literals, `n` = 0 and 1 as their own groups), retention and trained forms (1,300).

| Verdict | Criterion, fixed before the run |
|---|---|
| The run is valid | retention at least 99% value and replayed function forms at least 95% |
| Branches pass | both rows right in at least 90% of pairs, no comparison under 80%, boundary at least 85% |
| Branches fail | under 50% of pairs in a valid run. Fallback to discuss: `slt` and arithmetic select |
| Between | learnable but under-dosed: more rows per form in the full run |
| Loops pass | `test_loop_values` at least 90% value and at most 1% of answers do not stop |
| Reported, not judged | new arms, exact files, `flow_ok`, each field of the branch word |

A model that ignores the condition scores about 50% per row and 0% per pair; that is why the criterion is on pairs. In func2 the fresh model was at 93.2% validation value at update 500 and 100% at 1,500 (read from `run.json`), so 1,477 updates should be readable.

## 6. GPU-free work, in order

| # | Piece | Done when |
|---|---|---|
| 1 | Decision note and convention note | our colleague has answered section 2 |
| 2 | Encoder and compiler with an assembler twin | every branch form at every offset of the envelope equals GNU `as`; every generated program returns its Python value under QEMU; a straight-line program compiles to today's bytes; the old row kinds come out byte-identical to `dataset/processed/func2` |
| 3 | Evaluator and emulator | `emu_run` knows the four branches, counts steps, returns `exit`, `crash` or `limit` and the executed words; agrees with QEMU on every generated program and on 500 wrong variants; raises above 100 iterations and on a 32-bit overflow inside a loop |
| 4 | Scorer | reader over the whole code with the new blocks and targets; the three verdicts and `branch_class`; pair and triple reports; `no_halt`; `TIMEOUT_S` 2.0. Tests: each reference scores `flow_ok`; an offset changed by 4 scores `target_off`; a never-ending answer returns within the timeout; the 18,448 saved answers of func2 score as before |
| 5 | Pilot generator | families, pairs, boundary rows, reserved literals, the other-arm rule, envelope floors of 100 rows per branch word, offset and length; manifest with the histograms |
| 6 | Independent checker | rebuilds and runs every row with its own compiler; proves pairs take opposite arms, every reference stops, caps hold, and no admitted wrong variant keeps a value |
| 7 | Hand-written set | about 30 prompts by our colleague; generator and scorer agree with the hand values |
| 8 | Token count and wall-clock | tokenizer only; the figures of sections 3 and 5 replaced by measured tokens |
| 9 | Dry run, then the pilot | started by our colleague; the gate is the peak memory |
| 10 | Full-run generator and checker | the catalogue; mirror-closed hold-outs; rule 17; riders; cap 896; each test file meets its support rule |

Steps 2 to 4 start from the prototypes in `codegen-tmp/`. Every script with a long loop prints progress and timing.

## 7. Disagreements and how they were resolved

1. **One run or two** (minimal: pilot and one combined run; coverage and codegen: the basis). Left to our colleague as decision 1. What is settled: minimal is right that a fresh run 4 contains run 3. Minimal is wrong that a branches run buys only what the pilot buys: the pilot shows that one conditional form can be learned, and the full run measures new skeletons, a new kind and the riders, which no pilot holds. Coverage's "pilot" is the first 500 updates of the real run; that reads branches at no extra cost, but says nothing about loops. So the pilot is worth 3 hours only because it also holds a loop family, and its result chooses between plans B and C.
2. **If/else in main** (the basis and coverage: yes, 179 skeletons; codegen: its value cannot be relied on; minimal: later). Put to our colleague as decision 3, with a narrower option. Arguments are literals, so every main condition has one outcome per program and one arm never runs in any row. Only the flow verdict tests it. The chair keeps the 74 skeletons with a call in the condition, because a call next to a branch in main is a kind of growth that must be shown before it can be asked for, and drops the 135 that compare two literals, which a model could fold without anyone seeing it in the value.
3. **Loop layout** (codegen: test at the top, forward branch, `jal x0` back; minimal: test at the bottom, backward branch on the homes, `add t3,t3,a0`). Resolved for codegen, as a recommendation under decision 12. One rule and one branch table then serve if and loop, and a while-loop with any condition and a conditional inside a loop reuse trained pieces. Minimal's form is shorter and its backward offset points over written code, but it fits only the counted loop. Neither was tested on a model.
4. **Answers that do not stop** (codegen: QEMU timeout 2 s; minimal: emulator pre-check). Both, see section 4. The pre-check keeps one bad evaluation from costing an hour; the timeout covers what the emulator cannot decode.
5. **The cap** (coverage: 896; codegen and minimal assumed 704). Both are right for their programs: single-function prototypes are 400 to 624 hex digits, and coverage's two-function, two-conditional rows are not. 896 for the full run, 704 for the pilot.
6. **Pilot comparisons and iteration counts.** Minimal's pilot had four comparisons and its own loop branch; it now follows codegen's table with six. Coverage trains 0 to 12 iterations and minimal 0 to 99; both stand, for the full run and the pilot, inside codegen's bound of 100.
7. **Headline.** Codegen and coverage: value and layout; minimal: value on pairs. Combined: value and flow, counted per pair or triple.

## 8. Measured, inferred, not confirmed

**Checked by the chair today** (`chair-tmp/entry.py`, `verify_codegen.py`, re-runs of the designers' scripts from copies):

| Claim | Result |
|---|---|
| minimal: the entry jump is right in 17,448 of 17,448 saved func2 answers | Confirmed with the chair's own counter over the 12 prediction files: 17,448 function rows, first code word equal to the reference in all, and it decodes to the row's `entry_offset` in all. Size field right in 15,500; whole code right in 16,562. It shows a forward jump over the definitions, which the prompt gives first; it does not show a jump from inside a body |
| coverage: 42% of conditional rows exceed the 704 cap | Reproduced as a simulation (42.2% bodies, 42.4% mains), not a count of real rows. The same simulation puts plain rows at 1.5% above 704, p95 680, where the real func2 rows have p95 648 and 24 redraws in all. Corrected for that, the share is 28% to 42%; with one conditional only, 16% to 30%. The cap still binds |
| Where 704 comes from | `CAP = 704` in `generate_func_dataset.py`, `generate_func2_dataset.py` and the checker. "Decisions for the functions run" set it so that a handful of 744-digit rows would not set the peak memory. It is not a model or generation limit: `--max-new-tokens 1024` allows targets of 1,023 digits, and tests already reach 760. func2's peak was 149.9 GiB (`run.json`) against a gate of 165 |
| coverage: the enumerator reproduces run 2's 395 skeletons | Confirmed: re-run gives 395, the same set as `build_universe()`. `bodies.json` and `mains.json` come out byte-identical |
| codegen: the prototype is byte-identical to the assembler and right under QEMU | Confirmed three ways. Re-run: 7 of 7 identical and right. The 7 hex lines of the report run under QEMU to 25, 90, 33, 385, 243, 6, 12, equal to values the chair computed separately. Assembler source the chair wrote by hand from the rules for E1, E4 and E7 assembles to the report's bytes. 27 further calls (thresholds, zero and one iterations, gcd) are right. 8,208 branch words: 0 mismatches |
| codegen and minimal: wrong variants that keep the value | Both re-run with the same figures: 5 of 10 for the main-level example; one argument 50.0%, three arguments 100% for skip jumps off by one |
| Timings and the func2 curve | 27,667.6 s / 6,539 updates is 4.23 s; validation 93.2%, 99.8%, 100% at updates 500, 1,000, 1,500 (`run.json`) |

**Inferred:** every expected score; every wall-clock figure; that branch offsets are as learnable as `jal` offsets; that 32,000 plain rows suffice; the chair's cut of the main rows to 10,000 and the combined-run size; that peak memory at cap 896 stays under the gate.

**Nobody could confirm:**

- Anything about how the model writes a branch. No model was run.
- Peak memory at 896, and QEMU speed and scorer workers on the rented machine.
- The exact hold-out sets: candidates were counted, the mirror-closed selection and rule 17 were not run. The chair did not re-derive the kind counts K1 to K7 or the 148 hold-out candidates.
- Which wrong variants are equivalent programs in general; two kinds were found by reading code.
- Whether the one-digit difference between `mv t2, a0` and `mv t2, a1` causes errors.
- Literature: one web search by the chair found no work on a model writing raw branch offsets; the nearest papers emit assembler text with labels (Armengol-Estapé and O'Boyle 2021, arXiv 2108.07639; a 2024 Findings of EMNLP paper on neural compilation). This is not a survey.
- One seed in every run we lean on.
