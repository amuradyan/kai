# Kai: from English straight to machine code

Kai teaches a language model to answer a request in English with a complete, runnable program:
a minimal RISC-V ELF file, written out directly as hexadecimal. No source code, no compiler,
no assembler stands between the request and the binary.

```
"Take g(x) to be (x times 4) minus 3. Please compute g(16) plus 2."
        │
        ▼  Qwen3-8B, fine-tuned
7f454c4602010100…13050500…73000000      ← every byte of the ELF file
        │
        ▼  qemu-riscv64
exit(63)                                   ← the program computes the answer itself
```

The model does not do the arithmetic. It writes a program that does it. The answer counts as
right only if the file runs and exits with the right value.

This branch, `current`, shows the latest state of the project and how to reproduce it. The
first approach (small models, programs compiled from C and hex-dumped) is on the `zero` branch.

## Where we are

| | |
|---|---|
| **Works** | Numbers of any length, arithmetic expressions, and programs with functions that call each other in new combinations (run 5). |
| **Learned, pilot** | Branches (`if`/`else`) and counted loops (run 6, fresh pilot): loops 100%, branches 99.5% on new arm combinations, with formal and plain everyday wording. The continued arm, starting from run 5's model, is still running. |
| **Next** | A full run with branches and loops: more phrasings, including ones that state the "otherwise" case first, and natural wording for every kind of program. |

Run 5's model learned everything it was shown, including all 59 held-out program shapes built
from trained parts. On those shapes it scored 100% on value and on layout. It stops where a
program needs a kind of structure it never saw: a register saved twice, or four calls stacked
on top of each other. In short, it needs an example of each kind of growth, but not of each size.

## The approach

- **One model, one task.** Qwen3-8B, full fine-tuning, greedy decoding. The model writes only
  16 new tokens, one per hex digit, plus an end token. Generation is constrained to those tokens.
- **A minimal ELF.** A 64-byte ELF header, a 56-byte program header, then the code. The size
  field in the header must match the file, so the model also has to count.
- **A small instruction set.** The current set has seven RV64 instructions: `addi`, `add`, `sub`, `mul`, `jal`,
  `jalr`, `ecall`. Run 6 adds four branches: `beq`, `bne`, `blt`, `bge`. Everything else (calls,
  returns, saving a register, loops) is built from these. See
  [notes/The instruction set of the minimal programs.md](notes/The%20instruction%20set%20of%20the%20minimal%20programs.md).
- **Our own compiler as ground truth.** The training targets are produced by a small compiler in
  Python that encodes each instruction word directly. It was checked against GNU `as` and
  against QEMU.
- **Every answer is run.** The scorer runs each generated file under `qemu-riscv64 -strace` and
  reads the exit value. Verdicts:
  - `value_correct`: right exit value.
  - `exact`: byte-identical to the reference.
  - `layout_exact`: the same blocks in the same order.
  - Branch, flow and call-structure checks.
- **Tests are built to find the limits.** Every dataset holds out:
  - new values;
  - new combinations of trained parts;
  - something longer or deeper than anything trained;
  - unseen wordings.

  Independent checkers rebuild every row without the generator's code before any training.
- **Two wordings.** Formal prompts ("Suppose f(x) = …") and natural ones ("Here's a rule for a
  number: if it is the same as 91, take 1 away from it; otherwise double it"). See
  [notes/Prompting in natural language.md](notes/Prompting%20in%20natural%20language.md).

## The runs

All runs train Qwen3-8B on one NVIDIA B200. The figures are final test results, as right value / exact
file. The wall-clock covers training including evaluations; the final tests come on top.

| # | Run | What it learns | Headline result | Wall-clock |
|---|---|---|---|---|
| 1 | `qwen3-8b-full-100k-s1` | return a number, loaded as a constant | 74% on unseen numbers; 0% on larger numbers | 3 h 38 min |
| 2 | `qwen3-8b-full-digits-100k-s1` | numbers digit by digit, one code block per digit | 99.95%; 9-digit numbers (never trained) 97.2% right, header size wrong | 44 min |
| 2b | `qwen3-8b-qlora-digits-100k-s1` | the same with QLoRA (rank 16, 4-bit) | 100% in range, but 64% on new wordings and 0% on 9 digits; dropped | 2 h 22 min |
| 3 | `qwen3-8b-full-expr-100k-s1` | `+ - *` expressions, nested | 100% on new values and new combinations; 15.7% one level deeper | 1 h 21 min |
| 4 | `qwen3-8b-full-func-100k-s1` | functions, one call per program | everything trained 100%; two calls composed 0.05% | 5 h 42 min |
| 5 | `qwen3-8b-full-func2-140k-s1` | functions in up to three calls and four nodes | all 59 held-out shapes 100%; beyond the trained kinds 77.8% | 9 h 20 min |
| 6 | `qwen3-8b-full-ctrlpilot-32k-s1` | branches and loops (pilot, fresh), formal and natural wording | loops 100%; branches 91.4% of flip pairs both right; 0–9% on the one wording that puts the "otherwise" case first; formal retention 100% | 1 h 57 min |
| 6b | `qwen3-8b-func2-cont-ctrlpilot-32k-s1` | the same pilot, continued from run 5's model | running | |

The full story, with what each run taught us, is in
[docs/The experiments so far.md](docs/The%20experiments%20so%20far.md). Every number above comes
from [`results/`](results/): `run.json` (settings, timings, peak memory) and one
`metrics_*.json` per test file.

## Reproducing

[docs/Reproducing the runs.md](docs/Reproducing%20the%20runs.md) has the exact commands for each run.
In short:

```bash
# data: generate, then check with the independent checker
python scripts/minelf/generate_func2_dataset.py
python scripts/minelf/check_func2_dataset.py

# a dry run first: 3 steps, a memory gate, and a projected wall-clock
python scripts/minelf/train.py --method full --data-dir dataset/processed/func2 \
    --train-file train_140k.jsonl --batch 2 --accum 32 --epochs 3 --no-early-stop \
    --keep final --max-new-tokens 1024 --run-name qwen3-8b-full-func2-140k-s1 \
    --out runs/qwen3-8b-full-func2-140k-s1 --dry-run --dry-steps 3

# the run: it trains, then scores every test file under QEMU
python scripts/minelf/train.py …same flags without --dry-run…
```

You need:
- a CUDA GPU with about 150 GB free for full fine-tuning of the 8B model at batch 2 (LoRA needs
  far less);
- `qemu-riscv64` (user-mode);
- Python 3.12 with `torch` and `transformers` (see
  [`scripts/minelf/requirements-gpu.txt`](scripts/minelf/requirements-gpu.txt)).

The data generators need only the CPU and QEMU, and take seconds to minutes.

## Layout

```
scripts/minelf/   generators, independent checkers, compiler (ctrl.py), scorer, trainer, tests
results/          run.json and per-test metrics of every run
notes/            design decisions and proposals, one per run
docs/             the experiments so far; reproducing the runs
```
