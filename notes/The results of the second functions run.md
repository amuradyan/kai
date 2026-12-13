# The results of the second functions run

2026-12-11. Draft. Run `qwen3-8b-full-func2-140k-s1`: fresh Qwen3-8B, 139,500 rows, 3 epochs, final weights. The full analysis, with commands, is `design/analysis/An analysis of the second functions run.md`. Every figure below was re-scored with an independent QEMU run and the auditor's block reader.

**Both success criteria pass.**

- A, it learned what it was shown: every trained class, new values, unseen wordings, new fillings, new bodies, legacy composition and retention are at 100% on value.
- B, it builds new arrangements at a trained size: all 59 held-out skeletons, 1,947/1,947 on value and layout. The paired control is also 1,947/1,947, so the difference is 0 points. No answer copies a training target or uses a trained layout; the code is byte-identical to the compiler's in every row.
- Run 1 scored 0.05% on two-call composition. The same legacy rows are now at 100%, except P3.

**Where it stops.**

- `test_new_triples` is 225/528 (42.6%). The split is clean: the 4 skeletons that save `s0` once are at 132/132; the 12 that save it twice are at 93/396.
- No training program saves `s0` twice. P3 needs it and is 0/250. Over all held-out files, a second SAVE directly after the restore scores 104/780.
- The model decides this before writing code: every such answer declares a file size that is too small, mostly by the 12 bytes of the missing save and restore.
- Five-node programs with one SAVE are at 633/635 (99.7%), though longer than any trained program. Size is not the limit.
- Four calls: 509/748 (68.0%). 97.7% when calls alternate with arguments; 22/110 when three or four calls sit directly on top of each other. The wrong answers are one call short.

**The size field.** It is the only reason a right answer is not an exact file (1,201 of 17,563 right answers). Two unseen wordings add exactly 8 bytes, as in run 1: `What's the value of …?` (87.5% of its rows) and `When I write …, I mean ….` (75.2%). Otherwise the error is 4 bytes and follows how rare the file size is in training.

**The curve.** Held-out composition was at 89.4% at step 500 and 98.9% at step 1,000. Later steps brought the last two probe rows and exact files, and nothing on the beyond set.

**Bottom line.** The model recombines what it was shown into new arrangements without loss. It does not produce a kind of structure it was never shown: a second save, or a longer chain of calls. It needs examples of each kind of growth, not of each size.

**Open.** One seed. Not explained: the two wordings, and the differences inside the double-SAVE skeletons. Candidate next steps are in the analysis: train some double-SAVE forms and hold others out; add a few four-call chains; decide the size field.
