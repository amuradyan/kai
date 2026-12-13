# The plan for the next run

Draft of 2026-12-13, from "A proposal for branches and loops.md" and our colleague's calls since. Not decided until our colleague says so.

## Direction (our colleague)

- One model to build on: sequences, branches and loops. The run-2 model stays as it is, for comparison on similar questions. If the new model is as good, we build on it; if worse, we go back to the run-2 model and fine-tune it with branches and loops.
- Time is the constraint, not the GPU.
- Prompts must not be technical, mathematical or programming-like only. A user should be able to sit down and say what he needs in natural language. About 30% of the programs, in training and in tests, come in two wordings: the formal one we use now and a natural one. Then we see how the model does on both.

## Instruction set

Eleven: `addi`, `add`, `sub`, `mul`, `jal`, `jalr`, `ecall`, plus `beq`, `bne`, `blt`, `bge`. Loops jump back with `jal`. New registers `t3`, `t4` for loop variables. No `slt`, stack, shift or division.

## Training data, about 180,000 rows

| Part | Rows |
|---|---:|
| Branches in function bodies (47 shapes) | 62,000 |
| Branches in main, condition with a call | 10,000 |
| Loops: counted, while (doubling, repeated subtraction), gcd, an if inside a loop | 35,000 |
| Run-2 gaps: double save, four calls | 11,000 |
| Plain functions, 320 shapes of run 2 | 32,000 |
| Numbers and expressions | 30,000 |

About 30% of the programs appear twice, once in each wording, inside these 180,000 rows, so about 138,000 distinct programs. Natural prompts are about 90 tokens against 42 for formal ones (measured on one example and 4,000 rows); targets are about 560, so the time cost is about 2% of tokens.

## Natural wordings

- Two sources, used together:
  1. A controlled prose renderer we write: number words, "subtract B from A", "the result of applying g to ...", "keep doubling until ...", falling back to a formula when nesting gets deep. Correct by construction. Patterns from `design/research-nl/amb.out.md`.
  2. Free paraphrases written by a language model from the formal prompt, kept only if a second, different model turns the prose back into exactly the same program. Literature: without that check, accuracy dropped 18 points (AutoQA, verified).
- Decided (our colleague, 2026-12-13): ergo writes the natural wordings, for training and tests; a different open model, Qwen3-32B (8-bit) served with vLLM on the GPU machine, checks them before the pilot. Our prose renderer stays as the correct-by-construction part.

## Tests

- Every test file: about 30% of its rows get a natural twin. Reported: formal, natural, and both right per pair.
- Pairs and triples across the threshold for branches; a pair counts only if both rows are right.
- Headline: 10 held-out function shapes made of trained pieces, with controls.
- A held-out kind (an if inside a condition), expected low.
- Run 2's test files, unchanged, for the comparison with the run-2 model.
- Natural language held out: paraphrases in a style the training never saw, and about 30 prompts our colleague writes by hand in plain English.

## Run

Fresh Qwen3-8B, full fine-tuning, 2 epochs, final weights, leaner checks: about 8 h of training, about 11 to 12 h with tests (inferred from run 2). Pilot first (about 3 h), twice if wanted: fresh, and continued from run 2.

## Work before the GPU

1. Compiler for branches and loops, checked against the assembler and QEMU.
2. Emulator and scorer: new blocks, pair and triple reports, a verdict for programs that never stop.
3. Prose renderer; paraphrase and round-trip pipeline.
4. Pilot generator and independent checker.
5. Loops design pass (wordings, held-out sets, lengths), then full generator and checker.
6. Token count, dry run for memory (targets up to 896 hex digits).
