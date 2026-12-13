# Kai: prompt to program
Kai teaches a language model to answer a request in English with a complete, runnable program:
a minimal RISC-V ELF file, written out directly as hexadecimal. No source code, no compiler,
no assembler stands between the request and the binary.

```
"Here's a rule for a number: if it is 10 or less, double it; otherwise take away 3.
 Apply it to 12."
        │
        ▼  Qwen3-8B, fine-tuned
7f454c4602010100…73000000              ← every byte of the ELF file
        │
        ▼  qemu-riscv64
exit(9)                                    ← the program computes the answer itself
```

The model does not do the arithmetic. It writes a program that does it. An answer counts as
right only if the file runs and exits with the right value.

## The latest model

`qwen3-8b-full-ctrlpilot-32k-s1`: Qwen3-8B fully fine-tuned on 32,000 examples. It handles
numbers, arithmetic, functions that call each other, `if`/`else` branches with all six
comparisons, and counted loops. Requests are written either formally
("f(x) = x * 2 if x <= 10 else x - 3") or in everyday words, as above.

Every answer is run under QEMU. 5,330 test requests, none of them seen in training:

| Test | Correct | Error rate | Byte-exact | Wrong structure | Wrong value | Does not run |
|---|---:|---:|---:|---:|---:|---:|
| Loops (trip counts never trained) | 99.9% | 0.1% | 99.7% | 0.1% | 0% | 0% |
| Branches, new combinations of arms | 94.4% | 5.6% | 94.2% | 5.1% | 0.3% | 0.3% |
| Branches, values either side of the test | 86.8% | 13.2% | 86.3% | 5.1% | 7.9% | 0.2% |
| Branches, values at the limit | 84.5% | 15.5% | 83.6% | 5.4% | 10.1% | 0% |
| Earlier skills: numbers, expressions, functions | 87.2% | 12.8% | 80.1% | 0% | 12.8% | 0% |
| Function shapes from the previous model | 80.5% | 19.5% | 76.9% | 0.5% | 16.2% | 2.8% |
| **All requests** | **89.1%** | **10.9%** | **86.8%** | **2.8%** | **7.8%** | **0.3%** |
| Formal wording | 95.2% | 4.8% | 94.8% | 0.2% | 4.5% | 0.1% |
| Everyday wording | 68.8% | 31.2% | 60.4% | 11.6% | 18.6% | 1.0% |

The table is computed from the model's saved answers in
[`results/qwen3-8b-full-ctrlpilot-32k-s1/`](results/qwen3-8b-full-ctrlpilot-32k-s1/), without a GPU:

```bash
python scripts/minelf/generate_func_dataset.py              # needed by the next two, 5 min
python scripts/minelf/generate_func2_dataset.py             # 7 min
python scripts/minelf/generate_ctrl_dataset.py --pilot      # the test requests, 20 s
python scripts/minelf/outcomes.py --data dataset/processed/ctrl_pilot \
    --preds results/qwen3-8b-full-ctrlpilot-32k-s1
```

### What the columns mean

- **Correct.** The program runs, exits with the right value, and has the right structure.
- **Error rate.** Everything else: wrong structure + wrong value + does not run.
- **Byte-exact.** The file is identical, byte for byte, to the one our reference compiler
  produces. This is a subset of correct: a correct answer can still differ in a header field,
  such as the declared file size.
- **Wrong structure.** The value is right, but the program is not built the way the request
  says. Our scorer reads the program back into blocks (load a variable, an operation, a branch,
  a jump, a call, a return) and compares their order with the reference. Examples:
  - computing `2 * x` where the request built the result as `x + x`;
  - a branch that tests the opposite comparison and swaps the arms;
  - a call to the wrong function that happens to give the same number.

  The answer is right this time, but by a different route than the one asked for.
- **Wrong value.** The program runs and stops, but exits with a different number. Usually an
  arm of an `if` was swapped, or a step is missing. Sometimes the code is right but the header
  declares the wrong file size, so the program is not loaded as written.
- **Does not run.** The file is malformed, crashes, or never stops (cut off after 2 s).

### Where it goes wrong

- **One wording breaks branches.** "f(x) is A unless x < 66, in which case B" is the only phrasing that
  states the "otherwise" case first, and the model never saw it in training. It picks the right
  comparison, then takes the arms in the order of the text. Almost all of the wrong values on
  branches come from this one wording. Every other wording scores 98–100%.
- **Everyday words leave the formula open.** "Double it" can be built as `x * 2`, `2 * x` or
  `x + x`. All three give the right value, but only one matches the reference structure. This is most of
  the 11.6% wrong structure on everyday wording.
- **Everyday words were only trained for branches and loops.** Numbers, expressions and
  functions asked in everyday words are often wrong (45% and 17% correct). The next run trains
  everyday wording for every kind of program.

The same pilot continued from the previous model instead of starting fresh scored the same
(88.4% correct, 95.3% on formal wording) with more wrong file-size fields, so the fresh model
stays the one to build on.
How we got here, run by run: [docs/The experiments so far.md](docs/The%20experiments%20so%20far.md).

## How it works

- **Model.** Qwen3-8B, full fine-tuning, greedy decoding. The model writes only 16 new tokens,
  one per hex digit, plus an end token.
- **Program.** A 64-byte ELF header, a 56-byte program header, then the code. Eleven RV64
  instructions: `addi add sub mul jal jalr ecall beq bne blt bge`. See
  [notes/The instruction set of the minimal programs.md](notes/The%20instruction%20set%20of%20the%20minimal%20programs.md).
- **Ground truth.** Training targets come from our own small compiler in Python, which encodes
  each instruction word directly. It was checked against GNU `as` and QEMU.
- **Tests.** Every dataset holds out new values, new combinations, longer or deeper programs,
  and unseen wordings. An independent checker rebuilds every row before any training.

## Reproducing

Exact commands for every run: [docs/Reproducing the runs.md](docs/Reproducing%20the%20runs.md).
The generators rebuild every dataset of runs 2–6 byte for byte from its seed. Training needs one CUDA GPU
with about 150 GB free; we use an NVIDIA B200. Scoring needs `qemu-riscv64`.

```
scripts/minelf/   generators, checkers, compiler, scorer, trainer, tests
results/          settings and per-test metrics of every run
notes/            design decisions, one per run
docs/             the run history; reproducing the runs
```

The first approach (small models, programs compiled from C and hex-dumped) is on the `zero`
branch.
