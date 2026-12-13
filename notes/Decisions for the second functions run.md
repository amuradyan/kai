# Decisions for the second functions run

2026-12-11. Worktree `~/playground/kai-func2`, branch `func2`, on top of `func`.

Run 1 of functions learned every one-call form and composed nothing (0.05%). Our colleague: "it seems the model fails generalizing when it has to grow the structure, so I suppose we should provide some examples of how the structure grows."

The specification is `A proposal for the second functions dataset.md` beside this note: the design panel's chair, checked by Kai. The panel's evidence, designs and reviews are in `design/`.

Decided by our colleague:

- Train every layout up to three calls and four operations, nested and side by side. Four calls and five operations are only tested.
- Fresh Qwen3-8B, numbers and expressions in the same mix, as every run so far.
- 140,000 rows, three fixed epochs, the final checkpoint is tested.
- Keep the real file size in the header; report exactness with and without it.
- Kai may launch the dry run and the run if every gate passes; a gate that fails may be fixed if the design stays the same; if the pilot or the tripwire fires, the run goes on and Kai reports.
