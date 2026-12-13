# Reproducing the runs

Every run has three steps: build the data and check it, do a dry run, train. The trainer
scores every test file under QEMU at the end of the run and writes `run.json` and one
`metrics_<test>.json` per test file into `--out`. All commands below are run from the
repository root.

## What you need

- **For the data:** Python 3.12, `qemu-riscv64` (user mode), and the CPU. Each generator takes
  from seconds to a few minutes.
- **For training:**
  - a CUDA GPU;
  - `torch` and `transformers` (see `scripts/minelf/requirements-gpu.txt`);
  - about 16 GB of disk for the base model and about 31 GB per run directory while saving.

  Full fine-tuning of Qwen3-8B (fp32 weights, bf16 autocast, AdamW) at batch 2 peaked at
  about 150 GiB on our B200. LoRA and QLoRA need much less: the QLoRA run peaked at 57 GiB.
- **Setup:** `scripts/minelf/setup_gpu.sh` sets up a venv and checks the machine. It only adds
  what is missing. Point `HF_HOME` at a disk with room for the base model.

```bash
bash scripts/minelf/setup_gpu.sh
source ~/kai-venv/bin/activate
export HF_HOME=/path/with/space/hf
```

## The tests in this repository

They run on the CPU, without the base model:

```bash
cd scripts/minelf
python -m unittest test_ctrl test_generate_ctrl test_check_ctrl test_prose test_formula \
                   test_generate_func2 test_check_func2 test_train
python test_score.py
```

## Always a dry run first

`--dry-run --dry-steps 3` does three things:
- loads the model and runs three optimizer steps at full length;
- refuses to pass if the training peak exceeds `--dry-peak-limit-gib` (default 165);
- prints a projected wall-clock for the whole run.

Nothing is kept. Add the two flags to any training command below.

## Run 2: digit by digit

```bash
python scripts/minelf/generate_dataset.py                 # -> dataset/processed/digits
python scripts/minelf/check_dataset.py
python scripts/minelf/train.py --method full --data-dir dataset/processed/digits \
    --batch 4 --accum 16 --max-new-tokens 480 \
    --run-name qwen3-8b-full-digits-100k-s1 --out runs/qwen3-8b-full-digits-100k-s1
```

QLoRA arm:

```bash
python scripts/minelf/train.py --method qlora --data-dir dataset/processed/digits \
    --batch 16 --accum 4 --optim adamw8bit --gen-batch 256 --max-new-tokens 480 \
    --run-name qwen3-8b-qlora-digits-100k-s1 --out runs/qwen3-8b-qlora-digits-100k-s1
```

## Run 3: expressions

```bash
python scripts/minelf/generate_expr_dataset.py            # -> dataset/processed/expr
python scripts/minelf/check_expr_dataset.py
python scripts/minelf/train.py --method full --data-dir dataset/processed/expr \
    --batch 4 --accum 16 --max-new-tokens 768 \
    --run-name qwen3-8b-full-expr-100k-s1 --out runs/qwen3-8b-full-expr-100k-s1
```

## Run 4: functions

```bash
python scripts/minelf/generate_func_dataset.py            # -> dataset/processed/func
python scripts/minelf/check_func_dataset.py
python scripts/minelf/train.py --method full --data-dir dataset/processed/func \
    --batch 2 --accum 32 --max-new-tokens 1024 \
    --run-name qwen3-8b-full-func-100k-s1 --out runs/qwen3-8b-full-func-100k-s1
```

## Run 5: functions, composed

This run needs run 4's data: its legacy tests are drawn from it, and it is checked for leaks
against it.

```bash
python scripts/minelf/generate_func2_dataset.py           # -> dataset/processed/func2
python scripts/minelf/check_func2_dataset.py
python scripts/minelf/train.py --method full --data-dir dataset/processed/func2 \
    --train-file train_140k.jsonl --batch 2 --accum 32 --epochs 3 --no-early-stop \
    --keep final --max-new-tokens 1024 \
    --run-name qwen3-8b-full-func2-140k-s1 --out runs/qwen3-8b-full-func2-140k-s1
```

## Run 6: branches and loops, pilot

This run needs run 5's data, from which it replays 14,000 rows. It has two arms on the same
data. For the continued arm, `--model` is run 5's final weights. Those weights already carry
the hex tokens, so their learned embeddings are kept.

```bash
python scripts/minelf/generate_ctrl_dataset.py --pilot    # -> dataset/processed/ctrl_pilot
python scripts/minelf/check_ctrl_dataset.py
ARGS="--method full --data-dir dataset/processed/ctrl_pilot --train-file train_32k.jsonl \
      --batch 2 --accum 32 --epochs 3 --no-early-stop --keep final --max-new-tokens 1024"
python scripts/minelf/train.py $ARGS --model Qwen/Qwen3-8B \
    --run-name qwen3-8b-full-ctrlpilot-32k-s1 --out runs/qwen3-8b-full-ctrlpilot-32k-s1
python scripts/minelf/train.py $ARGS --model runs/qwen3-8b-full-func2-140k-s1/final \
    --run-name qwen3-8b-func2-cont-ctrlpilot-32k-s1 --out runs/qwen3-8b-func2-cont-ctrlpilot-32k-s1
```

The natural wordings in the pilot come from the controlled renderer in `prose.py`. For the
full run, a model writes extra wordings (`paraphrase.py`), and a second, different model must
read each one back to the same program before it is kept (`roundtrip.py`, set up with
`setup_vllm.sh`). The writer reads `ANTHROPIC_BASE_URL` and `ANTHROPIC_AUTH_TOKEN` from the
environment.

## Scoring saved answers again

```bash
python scripts/minelf/predict.py --checkpoint runs/<run>/final --refs dataset/processed/<data>/<test>.jsonl \
    --preds preds.jsonl
python scripts/minelf/score.py --refs dataset/processed/<data>/<test>.jsonl --preds preds.jsonl
```

## What has been checked

The results in `results/` were produced by earlier versions of this code, one per run, which
are not public. On this snapshot:
- the generators for runs 2 to 6 rebuild every data file byte for byte from the same seeds:

  | Run | Generation time on a laptop |
  |---|---|
  | 2 | 36 s |
  | 3 | 1 min |
  | 4 | 5 min |
  | 5 | 7 min |
  | 6 (pilot) | 20 s |

- the scorer reproduces all 18,448 of run 5's saved verdicts, with no differences.

The training runs themselves have not been repeated on this snapshot. Run 1's generator was
replaced by run 2's and is not included.
