# A proposal for the second functions dataset

Chair's proposal, 2026-12-11. Design and analysis only: nothing was trained, no model was loaded, no GPU was used, and nothing in `~/playground` was changed.

**Recommendation in one sentence.** Use the 395-skeleton compiler-checked grammar, protect every small form and every anchor, train 320 skeletons with an anchor/dose mix, and test on 59 new skeletons whose local block structure is trained, plus a new-triple tier and a beyond tier.

## 1. The idea in five lines

1. The model learns **templates with slots**. It generalises over literals, operators and wordings inside an instruction order it was shown. It does not build a new instruction order: held-out operator pairs scored 100% and one operator deeper scored 15.7%; one-call functions scored 100% and two calls scored 0.05%.
2. So training must show the structure growing. This run shows one, two and three calls, side by side and nested, in every compiler-legal main up to four nodes (a node is a call or an operation, including operations inside arguments). It does not ask the model to invent a size it never saw.
3. Breadth alone is not enough. All 89 skeletons of at most three nodes and 56 anchor forms are protected. Anchors get 1,000 to 1,500 rows each; 264 other trained skeletons form a dose ladder. This gives both delivery and a measurement of how many examples a form needs.
4. The tests separate three questions: new fillings of a trained skeleton; a new skeleton made of trained pairs and triples; a new triple. Four calls or five nodes are a separate limit, not the headline.
5. Start once from the base model, in one shuffled mix, for three epochs. The pilot is the first 500 updates of that same run. Keep the true size field and report code exactness apart from it.

**The claim is narrow on purpose.** A pass means "writes compiler-legal mains up to three calls and four nodes, including arrangements not shown". The surface grammar has 505 such mains; the compiler refuses 110, and those are outside this dataset. Functions still do not call functions. This is not a claim that the model "knows what a function is".

## 2. What is trained and what is held out

The split is a pure function of the seed. I computed it with `select_v4.py` in the chair folder, using the repository compiler through the coverage grammar. All 107 protected skeletons (89 small ones plus 18 further anchor forms) and all 56 anchors are trained. The 75 held-out skeletons are all four-node forms.

### Trained

| Part | Skeletons | Rows | Rows per skeleton | Examples of one skeleton after 3 epochs |
|---|---:|---:|---:|---:|
| Numbers | — | 10,000 | — | — |
| Expressions | — | 20,000 | — | — |
| `anchor1`: the 18 one-call forms of run 1 | 18 | 21,600 | 1,200 | 3,600 |
| `anchor2`: the ten literal two-call forms (`P`, `N1`, `N2`) | 10 | 15,000 | 1,500 | 4,500 |
| `anchor3`: 28 three-call forms in four arrangements | 28 | 28,000 | 1,000 | 3,000 |
| `bulk` | 204 | 40,800 | 200 | 600 |
| `d100` | 30 | 3,000 | 100 | 300 |
| `d30` | 30 | 900 | 30 | 90 |
| Top-up and fill | — | 700 | — | — |
| **Total** | **320 function skeletons** | **140,000** | | |

The last 500 rows are validation. Function rows are 110,000; old rows are 30,000, so replay is 21% of the file. The generator assigns bulk and dose forms inside each call count and writes the actual counts into the manifest. Validation must contain at least 50 rows of each call count and every old shape.

Same-arity calls get two same-arity functions with probability 1/2, so the function name matters more often. Every row carries `name_needed`; mixed-arity rows are reported separately because argument count can choose the callee there.

### Held out

| File | Rows | What is new, and what is not |
|---|---:|---|
| `test_trained_forms` | 2,400 | New programs in trained forms, 400 per class. Reserved two-digit literals. The dose ladder is read here |
| `test_new_values` + `test_unseen_phrasings` | 2,000 + 2,000 | New literals, then the same programs in held-out wordings. Wording is assigned by hash, not by row range |
| `test_new_fillings` | 2,000 | A held-out operator pair or caller-to-function pattern inside a trained skeleton |
| `test_new_bodies` | 600 | Called bodies with the six operator combinations held out since the expressions run |
| **`test_new_skeletons` + paired control** | **1,947 + 1,947** | **Headline.** 59 skeletons (5 one-call, 24 two-call, 30 three-call), 33 rows each. Every block pair and triple is trained; no mirror twin is trained |
| `test_new_triples` + paired control | 528 + 528 | 16 skeletons using `REST CALL SAVE`, `OP1 CALL SAVE` or `REST OP0 SAVE`. The triple is new, no pair is new |
| `test_beyond` | 1,498 | 750 five-node rows, including `P3`, and 748 four-call rows. Inside the length envelope, under the cap |
| `test_legacy` | 2,000 | Every second row of run 1's composition and deeper files, with programs excluded from training. Labelled repair: composition, `N3`, `N1P` and `PN1` skeletons are trained; `P3` is beyond |
| `test_retention` | 1,000 | Numbers and expressions with unseen operands |
| Two probes | 280 | `probe_new_skeletons` and `probe_beyond`, logged at every evaluation, never used to choose a checkpoint |

Final tests: 18,448 rows. For every protected row, the generator applies uniqueness under renaming, no repeated target across files, the envelope per call count and call ordinal, and ambiguity rules 1 to 16. Rules 14 to 16 reject the collapse answers run 1 actually wrote. For held-out and probe rows it also applies rule 17: reject if any trained skeleton filled with the row's own literals, signs and names returns its value. That closes the same-material shortcut that rules 1 to 15 miss. Tier B is also mirror-closed, so a trained `F(F(n)) o F(n)` cannot answer a held-out `F(n) o F(F(n))` by value. The middle tier is read on `code_exact`, and rule 17 removes any row a trained mirror could answer.

The paired control has the same function definitions, call count and operations, and the same target length where one exists. Controls come only from anchor or bulk forms. `test_new_skeletons` is scored on **value and `layout_exact` together**, never on value or `structure_ok` alone.

### Worked example 1: trained, two calls side by side

`F(n) o F(n, n)`, an `anchor2` form. Built by `generate_func_dataset.build`, assembled again with identical bytes, and run under `qemu-riscv64` (value 59). Prompt: `Define g(x) as x + x. Define f(x, y) as y + (x * y). Write a program that computes g(7) + f(8, 5)`.

```text
   0: 0380006f  j       0x38
<g>
   4: 00050313  mv      t1,a0
   8: 00030513  mv      a0,t1
   c: 00030593  mv      a1,t1
  10: 00b50533  add     a0,a0,a1
  14: 00008067  ret
<f>
  18: 00050313  mv      t1,a0
  1c: 00058393  mv      t2,a1
  20: 00038513  mv      a0,t2
  24: 00030593  mv      a1,t1
  28: 00038613  mv      a2,t2
  2c: 02c585b3  mul     a1,a1,a2
  30: 00b50533  add     a0,a0,a1
  34: 00008067  ret
<main>
  38: 00a00293  li      t0,10
  3c: 00000513  li      a0,0
  40: 02550533  mul     a0,a0,t0
  44: 00750513  addi    a0,a0,7
  48: fbdff0ef  jal     0x4
  4c: 00050413  mv      s0,a0
  50: 00000513  li      a0,0
  54: 02550533  mul     a0,a0,t0
  58: 00850513  addi    a0,a0,8
  5c: 00000593  li      a1,0
  60: 025585b3  mul     a1,a1,t0
  64: 00558593  addi    a1,a1,5
  68: fb1ff0ef  jal     0x18
  6c: 00050593  mv      a1,a0
  70: 00040513  mv      a0,s0
  74: 00b50533  add     a0,a0,a1
  78: 05d00893  li      a7,93
  7c: 00000073  ecall
```

### Worked example 2: held out, tier B

`F(n o F(n)) o n`. No training row has this skeleton. Every block pair and triple of its main occurs in at least 12 trained skeletons. Built, assembled and run the same way (value 69). Prompt: `f(x, y) = x minus y. g(x) = x plus x. Write a program that returns g(2 times g(9)) minus 3`.

```text
   0: 0300006f  j       0x30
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
  24: 00030593  mv      a1,t1
  28: 00b50533  add     a0,a0,a1
  2c: 00008067  ret
<main>
  30: 00a00293  li      t0,10
  34: 00000513  li      a0,0
  38: 02550533  mul     a0,a0,t0
  3c: 00250513  addi    a0,a0,2
  40: 00050413  mv      s0,a0
  44: 00000513  li      a0,0
  48: 02550533  mul     a0,a0,t0
  4c: 00950513  addi    a0,a0,9
  50: fcdff0ef  jal     0x1c
  54: 00050593  mv      a1,a0
  58: 00040513  mv      a0,s0
  5c: 02b50533  mul     a0,a0,a1
  60: fbdff0ef  jal     0x1c
  64: 00000593  li      a1,0
  68: 025585b3  mul     a1,a1,t0
  6c: 00358593  addi    a1,a1,3
  70: 40b50533  sub     a0,a0,a1
  74: 05d00893  li      a7,93
  78: 00000073  ecall
```

## 3. Length, memory and wall-clock

- **Length limit.** Cap 704 hex digits, as run 1. Generation limit 1,024 tokens. No test target is above 760 hex digits: that is the longest in run 1's deeper file, and `test_legacy` takes only half of it. Mean function target is estimated at 580 hex digits from the coverage simulation; the final mix must be measured by the generator.
- **Memory.** Run 1 peaked at **149.8 GiB**, not 160.8 GiB: `run.json` holds 160,829,250,048 bytes, which is 160.8 decimal GB. The trainer compares GiB against its 165 GiB gate. Headroom was 15.2 GiB. A dry run is still a gate.
- **Cost basis.** Measured in run 1: 7,697.5 tokens/s, 514.2 tokens per example, 426 s per 700-row evaluation. Estimated for this mix: 630.7 tokens per function row and 444 per old row, so 82.70 M tokens per epoch. Evaluation uses 0.73 s per row and final tests 0.56 s per row, both scaled from run 1 by target length.

| Step | Arithmetic | Estimate |
|---|---|---:|
| Pilot: first 500 updates of the real run | 18.97 M tokens, then one 780-row evaluation | 41 min + 9.5 min, about **55 min** with saving |
| Full training: 3 epochs, 6,539 updates | 82.70 M tokens per epoch at 7,697.5 tokens/s | **8.95 h** |
| 13 evaluations | 780 rows each | **2.06 h** |
| Final tests | 18,448 rows | **2.87 h** |
| **Full run, start to final report** | | **about 14 h**, plus start-up |

These are estimates, not tokenizer measurements. The dry run prints the real token count and the real update time. The 3-epoch ceiling is fixed before the start because the trainer cannot resume. The last checkpoint is kept; no test or probe selects a checkpoint.

## 4. Gates before and during the full run

Our colleague launches every step. A step starts only after the previous one exits 0.

| Gate | Go | Stop and what happens then |
|---|---|---|
| **Toolchain** | All 395 trained-size skeletons, 899 five-node programs and 136 four-call programs build, assemble to identical bytes, and return their Python value under QEMU and the emulator | Any difference. I measured 0 differences in 1,825 programs; rerun this after generator changes |
| **Generator + independent checker** | The checker reproduces the 320/59/16 split, all 107 protected forms are trained, no tier-B mirror or reserved triple leaks, tier-B pair/triple support is at least 5, controls and envelopes hold, and every file fills after rules 1 to 16, with held-out and probe rows also passing rule 17 | Any leak or empty file. Fix the generator or choose another seed; do not weaken rule 17 |
| **Dry run** | Peak at most 165 GiB, no target above 1,023 tokens, real tokens per row and update time printed | Above the gate. Check prompt lengths and batch first; then lower the cap to 688 and report how many rows it removes |
| **Pilot, first 500 updates** | Value at least **30% on two-call and on three-call validation rows**, and at least **50% on one-call rows** | Below either. Halve the number of bulk forms, keep every anchor and every family, regenerate, and repeat the 500-update pilot |
| **Full-run tripwire at updates 1,000 to 2,000** | Continue | At two consecutive evaluations, trained multi-call value is at least 90% while `probe_new_skeletons` has `layout_exact` at most 5%: the breadth bet is failing. Stop and decide whether delivery alone is worth the remaining hours |

The pilot is the head of the real run, not a separate short cosine schedule. At update 500 an anchor has been seen about 229 to 343 times and a bulk form about 46 times. Run 1 had 1,244 showings per form at that step and scored 73 to 82% on one-call forms, so the pilot thresholds are deliberately lower. The probe is read but does not stop the run: any `layout_exact` above zero is new information, not a pass.

The tripwire is reached after about 2.5 hours. It is the protection against spending the whole night on a lookup over 320 skeletons.

## 5. Success criteria, fixed before the run

Value is the exit value under QEMU. `layout_exact` means the answer's main has the reference block layout. Exact file match is reported as `exact`, `exact_but_size` and `code_exact`; it is not a pass criterion.

| Claim | Criterion |
|---|---|
| **A. It learned what it was shown** | Each anchor class: at least 99% value and 99% `layout_exact` in `test_trained_forms`. `bulk`: at least 95% on both. `test_new_values` and `test_unseen_phrasings`: at least 99% value in each call count. `test_new_fillings` and `test_new_bodies`: at least 98% value. `test_legacy` composition: at least 99% value. `test_retention`: at least 99.5% value |
| **B. It builds a new arrangement at a trained size** | `test_new_skeletons`: at least 90% of rows have the right value **and** `layout_exact`; no call count below 80%; at most 5 points below the paired control on the same joint measure. The `name_needed` subset is at least 80% |
| **C. Dose and limits are reported, not judged** | `d100`, `d30`, `test_new_triples`, `test_beyond`, and the deeper half of `test_legacy` have no pass threshold |

A and B together are the sentence "the model learned functions including composition". A alone means it writes the forms it was shown. B is a recombination claim at trained size, not a growth claim.

| Outcome | Reading and next step |
|---|---|
| A and B pass; beyond is low | The limited reading holds: show every size needed. Next data can buy four calls by showing them |
| A passes, B is far below control, `collapsed_to_trained` is high | Lookup over 320 mains. More rows of the same kind will not help; change the output or the task |
| A and B pass, new triples are low | The model uses local context up to triples. Train the missing triples next time |
| A and B and new triples pass | Strong recombination at trained size. Read beyond before claiming growth |
| Anchors pass, bulk or dose classes fail | The dose was too small. The ladder gives the dose; rerun with fewer forms or more rows |
| Trained multi-call forms fail | Budget or optimisation, not composition. Read the validation curve by call count before changing the grammar |
| Beyond is above 50% | Surprising against the literature. Repeat with another seed before believing it |
| Retention fails alone | Raise the 30,000-row replay share |

Wrong answers are classified as `collapsed_to_trained` (which trained skeleton), reference layout with wrong digits or operators, or other. This classification runs on right answers too, so a right value from a trained layout cannot hide.

## 6. Decisions for our colleague

| Decision | Recommendation and reason | Alternative |
|---|---|---|
| **Largest structure trained** | **Three calls and four nodes.** This covers `P`, `N1`, `N2`, `N3`, `N1P`, `PN1`, both argument-call forms and calls inside argument expressions. The evidence and the literature agree that a size must be shown to be claimed. Four calls and five nodes stay in `test_beyond` | Two calls only, as the minimal design: cheaper, and it would probably leave every three-call row near zero. Train four calls too: more delivery, but no clean growth test left and a larger run |
| **Fresh model or the functions checkpoint** | **Fresh base model, one shuffled mix.** The old checkpoint answered 99.5% of composition prompts with one call, and a warm start would need the `init_hex_embeddings` guard or it silently damages the hex rows | Continue from the functions checkpoint for a separate, guarded pilot. It may save about 1 to 1.5 hours, but it answers a different question and is not comparable with the three earlier runs |
| **Size of the run** | **140,000 rows, three full epochs, about 14 hours.** The anchors get 3,000 to 4,500 showings, above the 2,489 showings at which run 1 reached 96 to 99% on its forms. The dose classes make the run informative even if some bulk forms fail | 120,000 rows with 90,000 function rows, about 10.5 hours. Less delivery per anchor and less protection if forms do not share |
| **Header size field** | **H0: keep the true size.** `exact_but_size`, `size_ok` and `code_exact` make the field visible without letting it decide the functions result. Changing data and format together would also make the comparison with three runs ambiguous | H1: write `0x1000` in both fields. This removes the one source of inexact files on trained shapes, and the representation design and its reviewer ran 1,200 and 450 reference programs under QEMU with it. It drops the skill "writes its own size" and is not comparable on `exact`. I did not rerun those tests, and no RISC-V kernel was tested |
| **What is protected from the held-out draw** | **All 89 skeletons of at most three nodes, all 18 run-1 one-call forms, and all 56 anchors.** Our colleague asked that the model learn; the hash must not withhold plain forms such as `F(n, n o n)` | The original coverage hash: 60 held-out skeletons, including ten plain forms. Slightly more test material, but a model that passes tier B could still be weak on a plain form |
| **Stopping policy** | **Fixed three epochs, final checkpoint.** Probes and validation are read, but a test never picks the weights | The trainer's "validation 100% twice" early stop. It may save time, but with dose forms in validation it may also stop before the anchors are solid |

## 7. Implementation split

The work goes in a new worktree, `~/playground/kai-func2`. Run 1's generator, checker and data stay untouched and reproducible.

**The interface is fixed first.**

1. `contract.json`: the 395 skeletons, the 107 protected forms, the 56 anchors, the 59 tier-B and 16 middle skeletons, every mirror group, block layout, held-out operator pairs and caller patterns, and row quotas. Generator and checker each reproduce it independently.
2. Row fields: run 1's fields plus `skeleton`, `form_class`, `dose`, `n_calls`, `tier`, `pattern`, `novel_ngram`, `name_needed`, `len_rows`, `control_of`, `control_matched`, `old_family`. `shape` is the call count so the trainer's existing per-shape line works.
3. `manifest.json`: rows per skeleton and class, pair/triple support, the envelope by call count and call ordinal, acceptance counts by reason, source hashes for reused run-1 rows, test and probe lists, `size_field`, and `max_nodes`.

| Package | Work | Done means |
|---|---|---|
| **A. Generator** | Port the compiler-backed enumerator; quotas and dose classes; same-arity function sampling; wording by hash; rules 14 to 17; envelopes and top-up; paired controls; legacy files; probes; the 22 compiler examples | One command exits 0 and writes the data and manifest. The 320/59/16 split is exact. Every protected file fills. No target or program crosses files. Every skeleton and example assembles and runs |
| **B. Independent checker** | Own parser and compiler, sharing only `elf.py`; reads blocks back from machine code; reproduces the contract; checks mirror closure, novelty tiers, doses, names, envelopes, reuse hashes and uniqueness; runs every distinct program under QEMU | Every check passes on the real directory. In particular: zero held-out skeleton or reserved triple in training, zero untrained pair or triple in tier B, exactly one new triple in the middle tier |
| **C. Scorer and trainer** | Add `exact_but_size`, `size_ok`, `code_exact`, `blocks_ok`/`layout_exact`, `collapsed_to_trained`, `name_needed`, and the paired report. `shape` is call count. Add the fixed-length, save-final flag; no other trainer change | Unit tests pass: the two examples above are `layout_exact`; a held-out example answered with a trained main is `collapsed_to_trained`; a two-call answer missing its second call is not `layout_exact` |
| **D. Run and report** | Our colleague runs generator, checker, dry run, the 500-update pilot, then the full run. Metrics and predictions are read per call count, class, tier and name group | A report gives every criterion, the dose curve, the beyond arms, the legacy before/after, and the wrong-answer layout classes. No test file chooses the checkpoint |

## 8. Disagreement, verification and what remains open

**Where the panel disagreed.**

- The minimal design would train 27 two-call cells and leave three calls as a test. Its reviewer expected "the 27 shown mains, and little else". I chose breadth because the instruction is to make the model learn, but I took the minimal design's low-dose cells and before/after rows.
- Coverage spread rows equally over skeletons. Representation used anchors and a dose ladder. The reviews showed that equal thin rows can fail even on trained forms, so this proposal takes anchors and doses.
- Coverage's hash withheld ten plain forms. Both reviews objected. They are protected here.
- Representation proposed the constant size field; its reviewer preferred the true size and `code_exact`. I recommend the true size for a clean one-variable comparison.
- All three reviews said a new skeleton one block from training is recombination, not growth. The headline is therefore worded as recombination at trained size. Growth is read only from `test_beyond` and the deeper legacy rows.
- All three reviews found that a short separate pilot has a cosine schedule that falls to zero and a stop rule that cannot falsify the premise. The pilot is now the head of the real run, with a separate full-run tripwire.

**What I verified myself for this proposal.**

- 1,825 programs (790 trained-size, 899 five-node, 136 four-call) against assembler, QEMU and the emulator: 0 differences.
- Surface grammar 505 at one to three calls and at most four nodes; compiler accepts 395 and refuses 110. The accepted set matches the coverage catalogue exactly.
- `select_v4.py`: 107 protected forms all trained; 320 trained skeletons (38/130/152 by call count), 59 tier-B skeletons (5/24/30), 16 middle skeletons; every held-out skeleton has four nodes. Tier-B minimum support is 19 trained skeletons per pair and 5 per triple; no tier-B skeleton has a trained mirror. The middle tier has no unseen pair (minimum support 29). The two worked examples were compiled, assembled and run, and the held-out example has no unseen pair or triple.
- Reading run 1's rows through the checker's parser: every composition, `N3`, `N1P` and `PN1` skeleton is trained in the final split; `P3` is outside it. The longest target in run 1's deeper file is 760 hex digits.
- The cost table is arithmetic from run 1's measured throughput and the stated row mix. The memory figure is read from `run.json`.

**What remains unverified.**

- Whether breadth produces a rule. No model was trained. Every prediction and threshold is judgement anchored on two earlier runs and the literature.
- The final split was not simulated end to end. Test acceptance after all 17 rules, the exact per-call row counts, the length distribution, and the 700-row top-up are for the generator and checker to prove. The same-arity sampling change was not simulated.
- Token counts, update time, test time and peak memory are estimates until the dry run. One seed only.
- Disk space and the old checkpoint were not inspected. They do not block a fresh run, but our colleague must confirm room for checkpoints.
- Rule 17 is necessary but may not exclude every shortcut. `name_needed` and `collapsed_to_trained` are reported so a residual shortcut is visible.
- The 110 compiler-refused forms, functions calling functions, a third function or parameter, and a second saved register are outside this run. A high score says nothing about them.