# Decisions for the digit by digit run

2026-12-07. Worktree `~/playground/kai-digits`, branch `digits`. Follows run `qwen3-8b-full-100k-s1` (worktree `kai-minelf`), which got 74% on its stratified test, about 35% on a random number in range, and 0% on 7-digit numbers.

## The idea

Stop asking the model to do the arithmetic, and have it write a program that does it. One instruction block per decimal digit: multiply by 10, add the digit. The program builds the number when it runs. The model still emits the whole runnable file as hex, nothing else.

## The program for N

All instructions are 4 bytes, little-endian. `k` is the number of decimal digits of N.

| Instruction | Bytes (hex) |
|---|---|
| `li t0, 10` | `9302a000` |
| `li a0, 0` | `13050000` |
| per digit d: `mul a0, a0, t0` | `33055502` |
| per digit d: `addi a0, a0, d` | `1305d500` with d the digit, e.g. `13057500` for 7 |
| `li a7, 93` | `9308d005` |
| `ecall` | `73000000` |

- The first digit gets the same block as every other digit; multiplying 0 by 10 is harmless.
- Code is 16 + 8k bytes, the file 136 + 8k bytes, the target 272 + 16k hex digits.
- The header is the one from `elf.py`, unchanged; only the two size fields vary, and only with k.
- No leading zeros in the prompt. N = 0 is one block with d = 0.
- Checked by hand under `qemu-riscv64 -strace`: correct for 0, 7, 42, 4317, 1000000, 99999999, 123456789 and 2147483647. From 2147483648 up the value given to `exit` no longer reads back, so N stays below 2^31.

## The data

Directory `dataset/processed/digits/`, same row format as before, `task` is `returns_digits`.

| File | Rows | What |
|---|---|---|
| `train_100k.jsonl` | 100,000 | 1 to 8 digits, equal share per digit count where the count allows, 20 phrasings |
| `test_random_in_range.jsonl` | 2,000 | drawn uniformly from 0..99,999,999: the headline |
| `test_by_length.jsonl` | 2,000 | by digit count: 2 / 18 / 180 for 1 to 3 digits (a fifth of what exists), 360 each for 4 to 8 |
| `test_longer.jsonl` | 2,000 | 9 digits, 100,000,000..999,999,999: a length never trained |
| `test_unseen_phrasings.jsonl` | 2,000 | the 5 held-out phrasings, on the same numbers as `test_random_in_range` |

- Test numbers are set aside first; training is drawn from what remains. Seed 20261207.
- No test number is in training. Test files share no number, except that the phrasing test repeats the random test's numbers, so the two compare like for like.
- One row per number in training, written in a shuffled order.
- The random test is 90% 8-digit numbers by nature; it says nothing about short numbers. The by-length test does that.
- The 9-digit test also has a file size and a length never trained, so a failure there may be the size field and not the digit blocks; the failure categories tell which.
- Validation is the last 500 rows of the training file, as before. No test file is used to pick a checkpoint.
- `manifest.json` lists the test files under `test_splits`; the trainer reads them from there.
- Every program is executed before it enters a file.

## The run

Same model and settings as the first run so the two compare: Qwen3-8B, full fine-tuning, lr 1e-5, 5 epochs, seed 1. Changed because targets are longer: batch 4 with accumulation 16 (still 64 per update), generation limit 480 tokens.

Decided by Kai unless noted. The idea and the go-ahead for dataset and preparation: our colleague, 2026-12-07.
