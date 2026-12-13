# The experiments so far

Each run asks one question and keeps what it learns. All runs fine-tune Qwen3-8B on one
NVIDIA B200 with seed 1. Numbers are read from `results/<run>/`. "Right" means the program
exits with the right value under QEMU. "Exact" means the file is byte-identical to the
reference.

## Run 1: return a number

`qwen3-8b-full-100k-s1`. 99,500 rows, 5 epochs, batch 8 × 8, learning rate 1e-5.

The program loads the requested number as a constant and returns it, so the model must encode the number's bits into instruction fields itself.

| Test | Right | Exact |
|---|---|---|
| unseen numbers | 73.95% | 73.95% |
| unseen phrasings | 73.70% | 73.70% |
| larger numbers | 0% | 0% |

**Learned:** the model gets the file's structure right but fails to encode values it has not
seen. Packing a number's bits into an instruction field is arithmetic, and the model should not
have to do arithmetic.

## Run 2: digit by digit

`qwen3-8b-full-digits-100k-s1`. It stopped by itself after 0.64 epoch: perfect validation twice.
Training took 44 min.

Every decimal digit of the prompt becomes one fixed code block (multiply by 10, add the
digit), so the program builds the number when it runs.

| Test | Right | Exact |
|---|---|---|
| random in range | 99.95% | 99.95% |
| by length | 99.85% | 98.95% |
| 9 digits (never trained) | 97.20% | 0% |
| unseen phrasings | 99.95% | 99.75% |

**Learned:** the model transduces digits into blocks and extends that to lengths it never saw.
On 9-digit numbers every block is right, but the size field in the header is wrong (200 or 192
instead of 208). From here on, the size field is the usual reason a right answer is not an
exact file.

**QLoRA arm** (`qwen3-8b-qlora-digits-100k-s1`, rank 16, 4-bit base): 100% in range, but 64.35% on
new wordings and 0% on 9 digits. We dropped QLoRA and kept full fine-tuning.

## Run 3: expressions

`qwen3-8b-full-expr-100k-s1`. It stopped after 0.96 epoch. Training took 1 h 21 min.

Trees of `+`, `-` and `*` over literals, compiled onto a small register stack. Six of the 18
two-operation combinations are never trained.

| Test | Right | Exact |
|---|---|---|
| new values | 100% | 96.95% |
| new combinations | 100% | 98.25% |
| unseen phrasings | 100% | 78.70% |
| deeper (four leaves) | 15.70% | 4.05% |

**Learned:** the model recombines trained operations freely, but not to a depth it never saw.

## Run 4: functions

`qwen3-8b-full-func-100k-s1`. It stopped after 2.57 epochs. Training took 5 h 42 min.

Functions sit before `main`, are called with `jal` and return with `ret`. Each training program
has one call. Programs with two calls appear only in the tests.

| Test | Right | Exact |
|---|---|---|
| new values | 100% | 99.05% |
| control (one call, same length) | 100% | 99.30% |
| unseen phrasings | 99.90% | 80.95% |
| retention (runs 2 and 3) | 100% | 99.90% |
| new combinations (two calls) | 0.05% | 0% |
| deeper | 0% | 0% |

**Learned:** everything trained is learned and retained, but nothing composes. For two calls,
the model defines both functions correctly, then writes a trained one-call `main`. It needs to
see how a structure grows.

## Run 5: functions, composed

`qwen3-8b-full-func2-140k-s1`. 139,500 rows, 3 fixed epochs, final weights kept. Training took
9 h 20 min.

It trains every main of one to three calls and at most four nodes that the compiler allows.
59 skeletons are held out entirely.

| Test | Right | Exact |
|---|---|---|
| new skeletons (59 held out) | 100% | 97.69% |
| control for the new skeletons | 100% | 92.76% |
| new fillings | 100% | 98.55% |
| new bodies | 100% | 100% |
| new values | 100% | 100% |
| unseen phrasings | 100% | 79.45% |
| trained forms | 100% | 99.96% |
| retention | 100% | 100% |
| legacy (run 4's composition tests) | 87.50% | 83.05% |
| beyond (five nodes, four calls) | 77.84% | 64.29% |
| new triples | 42.61% | 25.00% |

**Learned:** the model builds new arrangements of trained parts without loss. All held-out
skeletons are right in value and layout, and no answer copies a training target. It does not
produce a kind of structure it was never shown:
- **New triples:** of the 12 skeletons that need a register saved twice, it gets 93/396 right.
  The 4 that save it once are 132/132.
- **Four calls:** stacked directly on top of each other, it gets 22/110. When calls alternate
  with arguments, it gets 97.7%.
- **Size is not the limit:** five-node programs with one save are at 99.7%.

Details: [notes/The results of the second functions run.md](../notes/The%20results%20of%20the%20second%20functions%20run.md).

## Run 6: branches and loops (pilot)

A pilot of 32,000 rows, 3 fixed epochs, final weights kept:
- 14,000 replayed from run 5;
- 12,000 `if`/`else` rows with all six comparisons;
- 6,000 counted loops.

About 30% of the new programs appear twice, once in formal wording and once in natural
wording. Two arms run on the same data:
- **fresh:** starting from Qwen3-8B;
- **continued:** starting from run 5's model.

The design: [notes/A proposal for branches and loops.md](../notes/A%20proposal%20for%20branches%20and%20loops.md).
The plan: [notes/The plan for the next run.md](../notes/The%20plan%20for%20the%20next%20run.md).

### Fresh arm

`qwen3-8b-full-ctrlpilot-32k-s1`. Training took 1 h 57 min; with the final tests, the whole job
took 2 h 39 min. Validation was 96.0% at step 500, 99.8% at step 1,000 and 100% at the end.

| Test | Right, all | Formal | Natural |
|---|---|---|---|
| loop values (trip counts 3, 6, 11 never trained) | 100% | 100% | 100% |
| branches, new arm combinations | 99.49% | 99.5% | 99.4% |
| branches, flip pairs (one value each side of the test) | 91.85% | 89.5% | 99.7% |
| branches, boundary (just below, at and above the limit) | 89.87% | 86.8% | 100% |
| retention (numbers, expressions, functions) | 87.23% | 100% | 44.7% |
| trained forms of run 5 | 81.03% | 99.7% | 18.9% |

Pass criteria, fixed before the run:

| Criterion | Result | |
|---|---|---|
| retention ≥ 99% | 100% on the formal replay rows | pass |
| loops ≥ 90%, ≤ 1% never stop | 100%, none | pass |
| flip pairs both right ≥ 90% | 91.4% | pass |
| boundary triples all right ≥ 85% | 89.6% | pass |
| no comparison under 80% | `<` 76%, `≥` 76% | **fail** |

**Learned:**
- **Branches and loops are learned.** Loops reach trip counts never seen in training.
- **The comparison failure is one wording.** The held-out frame "f(x) is A unless x < 66, in which
  case B" is the only one that states the "otherwise" case first. The model chooses the right
  branch instruction, then takes the arms in text order:
  - It scores 1/52 and 5/54 on pairs, and 0/39 and 2/42 on boundary rows.
  - In the tests this frame occurs only with `<` and `≥`, which is why only those two comparisons fail.
  - Every other wording, held-out ones included, scores 98–100% for every comparison.
  - The natural-wording twins of the same programs score 99.7–100%.
- **Natural wording does not carry over to untrained kinds.** The pilot trained natural wording
  only for `if`/`else` and loops. Numbers, expressions and functions in natural wording score
  45% and 19%, mostly because of a wrong file-size field.

### Continued arm

`qwen3-8b-func2-cont-ctrlpilot-32k-s1`: the same data and settings, starting from run 5's final
weights, with its learned hex-token embeddings kept. Training took 1 h 57 min, the same as the
fresh arm. Validation was ahead early (99.4% at step 500 against 96.0%) and level from step 1,000.

| Outcome, all 5,330 test requests | Fresh | Continued |
|---|---:|---:|
| correct | 89.1% | 88.4% |
| correct, formal wording | 95.2% | 95.3% |
| correct, everyday wording | 68.8% | 65.5% |
| wrong value | 7.8% | 8.0% |
| wrong structure | 2.8% | 3.0% |
| does not run | 0.3% | 0.6% |
| byte-exact | 86.8% | 83.1% |

**Learned:**
- **Continuing gains nothing on the new skills.** It fails the same "unless" wording (13 of 187
  right, against 8 of 187 for the fresh arm).
- **It writes more wrong file-size fields on branches:** 219 right answers that are not
  byte-exact, against 13.
- **It does worse on everyday wording of the older kinds:** 86 of 300 on retention, against 134.

The results are the same, so the fresh model is the one to build on.
