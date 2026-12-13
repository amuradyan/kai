#!/usr/bin/env python3
"""Ask a fine-tuned model for a program, write it to disk and run it.

    kai generate                                      # interactive
    kai generate "Write a program that returns 42"    # one or more requests
    kai generate --checkpoint ~/kai-runs/<run>/best --prompt "Exit with code 7"

Each answer is written unchanged to <out>/NNN.elf (when the digits form whole
bytes) and run under qemu-riscv64. Nothing repairs or wraps the model's output.
The checkpoint defaults to $KAI_CHECKPOINT, then to the newest directory under
models/checkpoints that holds a model.safetensors.
"""
import argparse
import os
import sys
import time
from itertools import count
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core  # noqa: E402
import elf   # noqa: E402

GROUP = 32          # hex digits per printed line (16 bytes)


def dump(hex_digits: str) -> str:
    """Hex in lines of 16 bytes, header and code shown separately."""
    code_at = 2 * elf.HEADER_SIZE
    parts = (("header ", hex_digits[:code_at]), ("code   ", hex_digits[code_at:]))
    lines = [(label if at == 0 else " " * len(label)) + part[at:at + GROUP]
             for label, part in parts for at in range(0, len(part), GROUP)]
    return "\n".join(lines)


def to_bytes(hex_digits: str):
    return bytes.fromhex(hex_digits) if len(hex_digits) % 2 == 0 else None


def verdict(run: elf.Run) -> str:
    return ("timed out" if run.timed_out
            else f"exit({run.exit_value})" if run.exit_value is not None
            else f"no exit seen, process code {run.returncode}")


def answer(model, tokenizer, vocab, prompt: str, path: Path,
           max_new_tokens: int = core.MAX_NEW_TOKENS) -> None:
    pred = core.predict(model, tokenizer, vocab, [{"id": path.stem, "prompt": prompt}],
                        batch_size=1, max_new_tokens=max_new_tokens, label="generate",
                        progress_every_s=1e9)[0]
    digits, blob = pred["output"], to_bytes(pred["output"])
    core.say(f"[model] {len(digits)} hex digits in {pred['gen_ms'] / 1000:.1f}s | "
             f"{'stopped by itself' if pred['stopped'] else 'hit the token limit'}")
    core.say(dump(digits))
    if blob is None:
        core.say("[file] odd number of digits, not a whole number of bytes: nothing written")
        return
    path.write_bytes(blob)
    path.chmod(0o755)
    core.say(f"[file] {len(blob)} bytes -> {path}")
    if not elf.qemu_available():
        core.say(f"[run] {elf.QEMU} not found; run the file yourself")
        return
    run = elf.run(blob)
    core.say(f"[run] {elf.QEMU} -strace {path.name}: {verdict(run)} in {run.ms:.0f} ms")


def default_checkpoint():
    """$KAI_CHECKPOINT, else the newest saved checkpoint in the repository."""
    saved = sorted((core.REPO / "models" / "checkpoints").glob(f"*/{core.WEIGHTS_FILE}"),
                   key=lambda f: f.stat().st_mtime)
    return os.environ.get("KAI_CHECKPOINT") or (str(saved[-1].parent) if saved else None)


def prompts_from_terminal():
    core.say('Type a request, e.g. "Write a program that returns 42". Empty line or Ctrl-D quits.')
    while True:
        try:
            line = input("\nprompt> ").strip()
        except EOFError:
            return
        if not line:
            return
        yield line


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prompts", nargs="*", help="requests; none means interactive")
    ap.add_argument("--prompt", action="append", default=[], help="a request (repeatable)")
    ap.add_argument("--checkpoint", default=default_checkpoint(),
                    help="directory written by train.py (default: %(default)s)")
    ap.add_argument("--out", default="generated", help="where the .elf files go")
    ap.add_argument("--max-new-tokens", type=int, default=core.MAX_NEW_TOKENS,
                    help="generation length limit (default: %(default)s)")
    ap.add_argument("--dtype", choices=tuple(core.DTYPES), default="bf16")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)
    if not args.checkpoint:
        ap.error("no checkpoint: pass --checkpoint or set KAI_CHECKPOINT")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = core.pick_device(args.device)
    core.say(f"[load] {args.checkpoint} on {device} ...")
    t0 = time.perf_counter()
    model, tokenizer, vocab = core.load_checkpoint(args.checkpoint, device, core.DTYPES[args.dtype])
    core.say(f"[load] done in {time.perf_counter() - t0:.1f}s | {core.n_params(model):,} parameters")

    for n, prompt in zip(count(1), args.prompt + args.prompts or prompts_from_terminal()):
        core.say(f"\n[prompt {n}] {prompt}")
        answer(model, tokenizer, vocab, prompt, out / f"{n:03d}.elf", args.max_new_tokens)
    return 0


if __name__ == "__main__":
    sys.exit(main())
