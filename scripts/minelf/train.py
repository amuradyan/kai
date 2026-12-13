#!/usr/bin/env python3
"""Train a Qwen3 model to write minimal RISC-V ELF files as hex tokens.

--method full (the default) trains every weight; lora trains LoRA adapters on a
bf16 base; qlora trains them on a 4-bit NF4 base. The prompt goes through the
chat template with thinking disabled; the assistant turn is the file as hex
tokens (16 new tokens, see tokens.py) plus the end-of-turn token, and only those
carry loss. Decoding, evaluation and scoring are the same code for all methods.

    train.py --dry-run --model <path or id>     # checks, memory and speed; writes nothing
    train.py                                    # the real run (Qwen/Qwen3-8B, full)
    train.py --method qlora                     # the same run, 4-bit base + LoRA

The run directory (--out, default ~/kai-runs/<run-name>) receives the
checkpoint chosen by --keep (best/ selected by validation, the default, or
final/ with the end-of-run weights), run.json, preds_<split>.jsonl and
metrics_<split>.json; one line per test split is appended to
results/runs.jsonl.

Validation (checkpoint selection, early stopping) uses the last --eval-n rows
of the training file, which are not trained on. The test files, named by
"test_splits" in the data directory's manifest.json, are read once at start-up
to check their lengths and scored once, after training, with the best checkpoint.
Probe files, named by "probe_splits", are generated and scored after the
validation rows at every evaluation and only logged; they never select a
checkpoint, never count for patience and never stop the run (--no-probe).
"""
import argparse
import dataclasses
import itertools
import math
import random
import sys
import tempfile
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple, Optional

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core  # noqa: E402
import elf  # noqa: E402
import tokens as hex_tokens  # noqa: E402
from core import say  # noqa: E402


def flag(default, help, **kw):
    return field(default=default, metadata={"help": help, **kw})


@dataclass(frozen=True)
class Method:
    """What a --method changes. Everything else is one shared code path."""
    lr: float
    param_dtype: str
    adapter: bool
    quantization: Optional[str]


METHODS = {
    "full": Method(lr=1e-5, param_dtype="fp32", adapter=False, quantization=None),
    "lora": Method(lr=1e-4, param_dtype="bf16", adapter=True, quantization=None),
    "qlora": Method(lr=1e-4, param_dtype="bf16", adapter=True, quantization="nf4"),
}
DEFAULT_LORA_TARGETS = "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"


@dataclass(frozen=True)
class Config:
    model: str = flag("Qwen/Qwen3-8B", "Hugging Face id or local directory")
    method: str = flag("full", "what is trained: full fine-tuning, LoRA on a bf16 base, "
                       "or LoRA on a 4-bit NF4 base (qlora)", choices=tuple(METHODS))
    run_name: str = flag("", "default: <model>-<method>-<train file>-s<seed>-<date>-<time>")
    out: str = flag("", "run directory; default ~/kai-runs/<run-name>")
    data_dir: str = flag(str(core.DATA_DIR), "directory with the train and test JSONL files")
    train_file: str = flag("train_100k.jsonl", "file name inside --data-dir, or a path")
    results: str = flag(str(core.RESULTS), "one line per test split is appended here")
    lr: float = flag(None, "peak learning rate (default: 1e-5 for full, 1e-4 for lora and qlora); "
                     "an explicit value always wins")
    batch: int = flag(2, "examples per forward/backward pass")
    accum: int = flag(32, "passes per optimizer step (effective batch = batch x accum)")
    epochs: float = flag(5.0, "maximum epochs")
    seed: int = flag(1, "random seed")
    weight_decay: float = flag(0.01, "AdamW weight decay (not on biases, norms, embeddings)")
    warmup: float = flag(0.03, "fraction of all steps spent in linear warm-up")
    clip: float = flag(1.0, "gradient norm clipping")
    param_dtype: str = flag(None, "dtype of the base weights (default: fp32 for full, bf16 for "
                            "lora and qlora); fp32 uses bf16 autocast, bf16 halves memory",
                            choices=tuple(core.DTYPES))
    lora_rank: int = flag(16, "LoRA rank (methods lora and qlora)")
    lora_alpha: int = flag(16, "LoRA alpha (methods lora and qlora)")
    lora_dropout: float = flag(0.0, "LoRA dropout (methods lora and qlora)")
    lora_targets: str = flag(DEFAULT_LORA_TARGETS,
                             "comma-separated modules that get LoRA matrices (methods lora and qlora)")
    optim: str = flag("adamw", "optimizer: torch AdamW, or bitsandbytes 8-bit AdamW",
                      choices=("adamw", "adamw8bit"))
    grad_checkpointing: bool = flag(False, "trade speed for activation memory")
    fused: bool = flag(True, "fused AdamW on CUDA (optimizer adamw)")
    eval_every: int = flag(500, "optimizer steps between evaluations")
    eval_n: int = flag(500, "validation rows held out of the end of the training file, used per evaluation")
    patience: int = flag(5, "stop after this many evaluations without improvement")
    early_stop: bool = flag(True, "stop on two perfect evaluations or on --patience; "
                            "--no-early-stop trains exactly --epochs and only logs evaluations")
    keep: str = flag("best", "weights for the final tests: best (chosen by validation) "
                     "or final (the end of the run, saved to <out>/final)",
                     choices=("best", "final"))
    probe: bool = flag(True, "score the manifest's probe_splits at every evaluation; probes are "
                       "logged only, never select the checkpoint and never stop the run")
    gen_batch: int = flag(64, "prompts per generation batch")
    max_new_tokens: int = flag(core.MAX_NEW_TOKENS, "generation length limit; every target must be "
                               "at most this minus one (the end token) hex digits long")
    log_every: int = flag(10, "optimizer steps between progress lines")
    device: str = flag("auto", "auto, cuda or cpu")
    gpu_mem_cap_gib: float = flag(0.0, "refuse to use more GPU memory than this many GiB, as a "
                                  "smaller card would (0 = no cap); the run fails with out-of-memory beyond it")
    dry_run: bool = flag(False, "checks, then --dry-steps throw-away optimizer steps to measure "
                         "memory and speed, then exit; writes nothing")
    dry_steps: int = flag(3, "optimizer steps timed by --dry-run, in memory only "
                          "(0: inference only, no optimisation at all)")
    dry_peak_limit_gib: float = flag(165.0, "the dry run refuses to pass a training peak above "
                                     "this many GiB; the real run starts only after a passing dry run")

    def __post_init__(self):
        """Method defaults for lr and param dtype; an explicit value wins."""
        method = METHODS[self.method]
        if self.lr is None:
            object.__setattr__(self, "lr", method.lr)
        if self.param_dtype is None:
            object.__setattr__(self, "param_dtype", method.param_dtype)


def parse_args(argv=None) -> Config:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in dataclasses.fields(Config):
        name = "--" + f.name.replace("_", "-")
        meta = dict(f.metadata)
        help_text = meta.pop("help")
        text = help_text if f.default is None else f"{help_text} (default: {f.default!r})"
        if f.type is bool:
            ap.add_argument(name, action=argparse.BooleanOptionalAction, default=f.default, help=text)
        else:
            ap.add_argument(name, type=f.type, default=f.default, help=text, **meta)
    return Config(**vars(ap.parse_args(argv)))


def resolved(cfg: Config) -> Config:
    """Fill in the run name and output directory."""
    stem = Path(cfg.train_file).stem
    name = cfg.run_name or (f"{Path(cfg.model).name.lower()}-{cfg.method}-{stem}-s{cfg.seed}-"
                            + time.strftime("%Y%m%d-%H%M%S"))
    out = cfg.out or str(Path.home() / "kai-runs" / name)
    return dataclasses.replace(cfg, run_name=name, out=str(Path(out).expanduser()))


def lora_target_list(cfg: Config) -> list:
    return [t.strip() for t in cfg.lora_targets.split(",") if t.strip()]


def train_path(cfg: Config) -> Path:
    inside = Path(cfg.data_dir) / cfg.train_file
    return inside if inside.exists() else Path(cfg.train_file)


# --------------------------------------------------------------------------
# Data: training rows, validation rows (the tail of the training file), test files
# --------------------------------------------------------------------------

class Data(NamedTuple):
    train_rows: list     # what is trained on
    eval_rows: list      # validation: the last eval_n rows of the training file, never trained on
    tests: dict          # test split -> its file; scored once, after training
    probes: dict         # probe split -> its rows; scored at every evaluation, only logged


def split_rows(rows: list, eval_n: int) -> tuple:
    """(training rows, validation rows): validation is the last `eval_n` rows.

    The training file is shuffled and holds each number once, so the tail is a
    random sample of unseen numbers. This is the only source of the rows used
    for checkpoint selection and early stopping; no test file ever is.
    """
    cut = len(rows) - eval_n
    return rows[:cut], rows[cut:]


def split_files(cfg: Config) -> dict:
    return {split: Path(cfg.data_dir) / f"{split}.jsonl" for split in core.split_names(cfg.data_dir)}


def probe_files(cfg: Config) -> dict:
    """Probe split -> file, from "probe_splits" in the manifest; {} with --no-probe.

    Probes are logged at every evaluation only. They are not test files: they
    are never scored at the end and never reach the checkpoint/stopping logic.
    """
    if not cfg.probe:
        return {}
    return {split: Path(cfg.data_dir) / f"{split}.jsonl"
            for split in core.probe_split_names(cfg.data_dir)}


def length_problem(name, rows: list, max_new_tokens: int) -> Optional[str]:
    bad = core.over_limit(rows, max_new_tokens)
    longest = max((len(r["target_hex"]) for r in bad), default=0)
    return (f"{name}: {len(bad):,} of {len(rows):,} targets are longer than {max_new_tokens - 1} tokens "
            f"(longest {longest}) and could never be generated with --max-new-tokens {max_new_tokens}; "
            f"it must be at least {longest + 1}") if bad else None


def load_data(cfg: Config) -> tuple:
    """(Data, problems). Any problem (a list of messages) means: do not start."""
    tests, probes = split_files(cfg), probe_files(cfg)
    missing = [str(p) for p in (train_path(cfg), *tests.values(), *probes.values())
               if not p.exists()]
    if missing:
        return None, [f"missing dataset files: {missing}"]
    rows = core.read_jsonl(train_path(cfg))
    if not 0 < cfg.eval_n < len(rows):
        return None, [f"--eval-n {cfg.eval_n} must be between 1 and {len(rows) - 1} "
                      f"(rows in {train_path(cfg)}, minus one)"]
    files = {train_path(cfg): rows,
             **{p: core.read_jsonl(p) for p in (*tests.values(), *probes.values())}}
    problems = [length_problem(p, r, cfg.max_new_tokens) for p, r in files.items()]
    probe_rows = {split: files[p] for split, p in probes.items()}   # read once; a file changed mid-run cannot reach an evaluation
    return Data(*split_rows(rows, cfg.eval_n), tests, probe_rows), [p for p in problems if p]


def shape_counts(rows: list) -> dict:
    """Rows per `shape`, sorted; rows without a shape (the digits data) are ignored.

    In the second functions run `shape` is the call count of a function row
    (an integer or a numeric string) and the old shape name (`L`, `B`, `LN`,
    `RN`) of an old row. Call counts sort first, then the old shapes.
    """
    counts = Counter(r["shape"] for r in rows
                     if isinstance(r.get("shape"), (str, int))
                     and not isinstance(r.get("shape"), bool))

    def order(shape):
        text = str(shape)
        return (0, int(text)) if text.isdigit() else (1, text)

    return {shape: counts[shape] for shape in sorted(counts, key=order)}


def say_data(cfg: Config, data: Data) -> None:
    say(f"[data] {train_path(cfg)}: {len(data.train_rows):,} rows to train on, the last "
        f"{len(data.eval_rows)} held out for validation | test files, scored only after training: "
        f"{', '.join(data.tests)}")
    say(f"[data] every target fits the generation limit of {cfg.max_new_tokens} tokens")
    if data.probes:
        say(f"[data] probe files, scored at every evaluation and only logged: "
            f"{', '.join(data.probes)}")
    shapes = shape_counts(data.eval_rows)
    if shapes:
        say("[data] validation shapes: " + " | ".join(f"{k} {v:,}" for k, v in shapes.items()))


# --------------------------------------------------------------------------
# Pure pieces of the optimisation: schedule, parameter groups, stopping rule
# --------------------------------------------------------------------------

def lr_factor(step: int, total: int, warmup: int) -> float:
    """Multiplier for optimizer step `step` (0-based): linear warm-up, then cosine to 0."""
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))


def no_decay(name: str, param) -> bool:
    return param.ndim < 2 or any(k in name for k in ("embed_tokens", "lm_head", "norm"))


def param_groups(model, weight_decay: float) -> list:
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    return [{"params": [p for n, p in named if not no_decay(n, p)], "weight_decay": weight_decay},
            {"params": [p for n, p in named if no_decay(n, p)], "weight_decay": 0.0}]


def make_optimizer(cfg: Config, model, device):
    """The one optimizer factory: torch AdamW, or bitsandbytes 8-bit AdamW."""
    groups = param_groups(model, cfg.weight_decay)
    if cfg.optim == "adamw8bit":
        import bitsandbytes as bnb
        return bnb.optim.AdamW8bit(groups, lr=cfg.lr)
    return torch.optim.AdamW(groups, lr=cfg.lr, fused=cfg.fused and device.type == "cuda")


def checkpoint_info(cfg: Config, extra: dict) -> dict:
    """info.json of a checkpoint: what load_checkpoint needs to rebuild it."""
    method = METHODS[cfg.method]
    return {**extra, "method": cfg.method, "base_model": cfg.model,
            "quantization": method.quantization, "param_dtype": cfg.param_dtype,
            "lora_rank": cfg.lora_rank if method.adapter else None,
            "lora_alpha": cfg.lora_alpha if method.adapter else None,
            "lora_targets": lora_target_list(cfg) if method.adapter else None}


def plan_steps(n_rows: int, cfg: Config) -> dict:
    passes = math.ceil(n_rows * cfg.epochs / cfg.batch)
    total = passes // cfg.accum
    return {"passes_per_epoch": math.ceil(n_rows / cfg.batch), "total": total,
            "warmup": max(1, round(cfg.warmup * total))}


def eval_verdict(history: list, patience: int) -> tuple:
    """(is_best, stop_reason or None) after the latest value_correct in `history`."""
    best_at = max(range(len(history)), key=lambda i: (history[i], -i))   # first of the best
    is_best = best_at == len(history) - 1
    if len(history) >= 2 and history[-1] >= 1.0 and history[-2] >= 1.0:
        return is_best, "value_correct 1.0 on two consecutive evaluations"
    if history[best_at] > 0 and len(history) - 1 - best_at >= patience:   # never give up at zero
        return is_best, f"no improvement for {patience} evaluations"
    return is_best, None


def epoch_order(n: int, epoch: int, seed: int) -> list:
    return torch.randperm(n, generator=torch.Generator().manual_seed(seed * 1000 + epoch)).tolist()


def batches(examples: list, cfg: Config, pad_id: int):
    """Endless stream of (epoch, padded batch), reshuffled every epoch."""
    epoch = 0
    while True:
        order = epoch_order(len(examples), epoch, cfg.seed)
        for i in range(0, len(order), cfg.batch):
            yield epoch, core.collate([examples[j] for j in order[i:i + cfg.batch]], pad_id)
        epoch += 1


# --------------------------------------------------------------------------
# Setup shared by the dry run and the real run
# --------------------------------------------------------------------------

def setup(cfg: Config) -> dict:
    device = core.pick_device(cfg.device)
    method = METHODS[cfg.method]
    say(f"[setup] run {cfg.run_name} | method {cfg.method} | model {cfg.model} | device {device}"
        f"{' (' + core.gpu_name(device) + ')' if device.type == 'cuda' else ''} | "
        f"torch {torch.__version__} | param dtype {cfg.param_dtype}"
        f"{' | quantization ' + method.quantization if method.quantization else ''}")
    if cfg.gpu_mem_cap_gib and device.type == "cuda":
        total = torch.cuda.mem_get_info(device)[1]
        torch.cuda.set_per_process_memory_fraction(min(1.0, cfg.gpu_mem_cap_gib * 2**30 / total),
                                                   device.index or torch.cuda.current_device())
        say(f"[setup] GPU memory capped at {cfg.gpu_mem_cap_gib:g} GiB of {core.gib(total)} "
            f"(everything torch reserves counts, not only what is in use)")
    t0 = time.perf_counter()
    tokenizer = core.load_tokenizer(cfg.model)
    model = core.load_base_model(cfg.model, core.DTYPES[cfg.param_dtype], device, method.quantization)
    try:
        # A checkpoint of an earlier run already has the hex tokens and their
        # learned embeddings: keep them (continued training).
        vocab = hex_tokens.hex_vocab(tokenizer)
        rows = model.get_input_embeddings().weight.shape[0]
        report = {"tied": hex_tokens.embeddings_tied(model), "resized": False,
                  "rows_before": rows, "rows": rows, "existing": True}
    except ValueError:
        vocab = hex_tokens.add_hex_tokens(tokenizer)
        report = {**hex_tokens.init_hex_embeddings(model, tokenizer, vocab), "existing": False}
    if method.adapter:
        from peft import LoraConfig, get_peft_model
        targets = lora_target_list(cfg)
        model = get_peft_model(model, LoraConfig(
            r=cfg.lora_rank, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
            target_modules=targets, bias="none", task_type="CAUSAL_LM"))
        say(f"[setup] LoRA rank {cfg.lora_rank} alpha {cfg.lora_alpha} dropout {cfg.lora_dropout:g} "
            f"| targets {', '.join(targets)} | base quantization {method.quantization or 'none'}")
    if cfg.grad_checkpointing:
        model.gradient_checkpointing_enable()
        if method.adapter:
            model.enable_input_require_grads()   # frozen embeddings: let gradients reach the LoRA layers
    total, trainable = core.n_params(model), core.trainable_params(model)
    if not method.adapter:
        frozen = [n for n, p in model.named_parameters() if not p.requires_grad]
        if frozen:
            raise RuntimeError(f"full fine-tuning needs every weight trainable; frozen: {frozen[:5]}")
    share = "all trainable" if trainable == total else f"{trainable:,} trainable ({100 * trainable / total:.2f}%)"
    say(f"[setup] loaded in {time.perf_counter() - t0:.1f}s | {total:,} parameters, "
        f"{share} | input and output embeddings {'TIED' if report['tied'] else 'NOT tied'}")
    say(f"[setup] hex tokens {vocab.ids[0]}..{vocab.ids[-1]} "
        f"{'kept from the checkpoint' if report['existing'] else 'initialised from the digit characters'}"
        f" | embedding rows {report['rows_before']} -> {report['rows']}"
        f"{' (resized)' if report['resized'] else ' (spare rows used, no resize)'} | "
        f"end token {core.end_token_id(tokenizer)} "
        f"{tokenizer.convert_ids_to_tokens(core.end_token_id(tokenizer))!r}")
    mem = core.gpu_memory(device)
    if mem["total"]:
        say(f"[setup] GPU memory after load: {core.gib(mem['now'])} of {core.gib(mem['total'])}")
    return {"device": device, "tokenizer": tokenizer, "model": model, "vocab": vocab,
            "tied": report["tied"]}


def forward_loss(model, batch: dict, device) -> torch.Tensor:
    batch = {k: v.to(device) for k, v in batch.items()}
    with core.autocast(device):
        hidden = core.base_transformer(model)(input_ids=batch["input_ids"], use_cache=False,
                                              attention_mask=batch["attention_mask"]).last_hidden_state
        return core.loss_from_hidden(hidden, model.get_output_embeddings(), batch["labels"])


def trained_layouts(cfg: Config) -> dict:
    """Trained skeleton layouts of the data directory's contract.json (or {})."""
    return core.scorer().load_trained_layouts(Path(cfg.data_dir) / "contract.json")


def evaluate(model, tokenizer, vocab, rows: list, cfg: Config, label: str,
             with_examples: bool = False) -> tuple:
    preds = core.predict(model, tokenizer, vocab, rows, cfg.gen_batch, cfg.max_new_tokens, label)
    metrics = core.scorer().score(rows, preds, trained=trained_layouts(cfg),
                                  examples=with_examples)
    if with_examples:
        return preds, metrics, metrics.pop("examples")
    return preds, metrics


def shape_rate_line(metrics: dict, rate: str) -> Optional[str]:
    """One rate per shape for the compact line after [eval]/[probe]."""
    groups = metrics.get("by_shape")
    if not groups:
        return None
    return " | ".join(f"{shape} {g[rate]:.4f} (n={g['n']})"
                      for shape, g in groups.items())


def shape_value_line(metrics: dict) -> Optional[str]:
    """value_correct per shape for the compact line after [eval]; None without shapes."""
    return shape_rate_line(metrics, "value_correct")


def trained_multicall_value(metrics: dict) -> Optional[tuple]:
    """(value_correct, n, shapes) over validation rows with two or more calls.

    This is the trained multi-call rate of the full-run tripwire: the numeric
    shapes are call counts, the old shapes (L, B, LN, RN) are not calls.
    """
    groups = metrics.get("by_shape") or {}
    selected = [(shape, g) for shape, g in groups.items()
                if str(shape).isdigit() and int(shape) >= 2]
    n = sum(g["n"] for _, g in selected)
    if not n:
        return None
    value = sum(g["value_correct"] * g["n"] for _, g in selected) / n
    return value, n, [shape for shape, _ in selected]


# Probe records carry the structural rates as well as the four headline rates,
# so that the tripwire (layout_exact) and the collapse reading are in the log,
# in State.probes and in run.json.
PROBE_EXTRA_RATES = ("layout_exact", "blocks_ok", "structure_ok",
                     "collapsed_to_trained", "value_and_layout")


def compact_groups(metrics: dict, field: str) -> dict:
    """{group: {"n", "value_correct", "layout_exact", "value_and_layout"}}."""
    return {key: {"n": g["n"], "value_correct": g["value_correct"],
                  "layout_exact": g.get("layout_exact", 0.0),
                  "value_and_layout": g.get("value_and_layout", 0.0)}
            for key, g in (metrics.get(f"by_{field}") or {}).items()}


def evaluate_probes(model, tokenizer, vocab, probes: dict, cfg: Config, step: int) -> list:
    """Score every probe file at one evaluation; return records, touch no state.

    This function deliberately receives no State, history, checkpoint or
    stopping argument: a probe can only be logged. It is the caller that
    appends these records to State.probes, which no decision reads.
    Predictions go to <out>/probes/<split>_step<step>.jsonl; they are small.
    """
    records = []
    probe_dir = Path(cfg.out) / "probes"
    for split, rows in probes.items():
        preds, metrics = evaluate(model, tokenizer, vocab, rows, cfg,
                                  f"probe {split} @ {step}")
        probe_dir.mkdir(parents=True, exist_ok=True)
        core.write_jsonl(probe_dir / f"{split}_step{step}.jsonl", preds)
        records.append({"step": step, "split": split, "n": metrics["n"],
                        **{k: metrics[k] for k in core.RATES},
                        **{k: metrics.get(k, 0.0) for k in PROBE_EXTRA_RATES},
                        "by_shape": compact_groups(metrics, "shape"),
                        "by_combo": compact_groups(metrics, "combo")})
    return records


# --------------------------------------------------------------------------
# Dry run
# --------------------------------------------------------------------------

def describe_example(tokenizer, ex: core.Example, edge: int = 4) -> str:
    """Text of the example, then one line per token with its loss flag."""
    n, labelled = len(ex.input_ids), [l != core.IGNORE for l in ex.labels]
    first = labelled.index(True)
    shown = set(range(first + edge)) | set(range(n - edge, n))
    lines = [f"  {i:>4}  {ex.input_ids[i]:>7}  {'LOSS' if labelled[i] else '  - '}  "
             f"{tokenizer.convert_ids_to_tokens(ex.input_ids[i])!r}"
             if i in shown else None for i in range(n)]
    hidden = n - len(shown)
    lines[first + edge:n - edge] = [f"   ...  {hidden} more hex tokens, all LOSS: "
                                    f"{all(labelled[first + edge:n - edge])}"]
    return "\n".join([
        "text: " + repr(tokenizer.decode(ex.input_ids)),
        f"tokens: {n} total | {first} prompt tokens without loss | "
        f"{sum(labelled)} with loss ({sum(labelled) - 1} hex + 1 end)",
        "   pos       id  loss  token", *lines])


def token_stats(examples: list) -> dict:
    """Real prompt, target and prompt+target token counts of built examples.

    The target includes the end token, so a row of n hex digits has n + 1
    target tokens. Means and maxima are over the rows, not the padded batch.
    """
    prompt = [sum(label == core.IGNORE for label in e.labels) for e in examples]
    total = [len(e.input_ids) for e in examples]
    target = [t - p for t, p in zip(total, prompt)]

    def stats(values):
        return {"mean": sum(values) / len(values) if values else 0.0,
                "max": max(values, default=0)}
    return {"n": len(examples), "prompt": stats(prompt), "target": stats(target),
            "total": stats(total)}


def projection(total_steps: int, cfg: Config, step_s: float, gen_batch_s: float,
               n_eval: int, n_tests=(), n_probes=()) -> dict:
    """Projected wall-clock seconds of the real run from two measured durations:
    one optimizer step and one generation batch run to the token limit.

    `n_tests` and `n_probes` hold the row count of each file, so every file is
    padded to its own whole number of generation batches. Probes are generated
    at every evaluation, alongside the validation rows.
    """
    gen_batches = lambda n: math.ceil(n / cfg.gen_batch)  # noqa: E731
    per_eval = gen_batches(n_eval) + sum(gen_batches(n) for n in n_probes)
    parts = {"train_s": total_steps * step_s,
             "eval_s": math.ceil(total_steps / cfg.eval_every) * per_eval * gen_batch_s,
             "test_s": sum(gen_batches(n) for n in n_tests) * gen_batch_s}
    return {**parts, "total_s": sum(parts.values())}


def measure_training(cfg: Config, env: dict, data: Data) -> dict:
    """cfg.dry_steps optimizer steps and one generation batch, in memory only.

    Same passes, optimizer and clipping as run_training, without schedule,
    evaluation or saving. The very first pass holds the longest examples of the
    training file, so the peak is the worst case; the rest are rows in file
    order, so the speed is typical. Generation runs while the optimizer state
    is alive, as it does during a real evaluation.
    """
    model, tokenizer, vocab, device = env["model"], env["tokenizer"], env["vocab"], env["device"]
    # The memory pass must start with the longest examples by real token count,
    # so build every example first and choose by len(input_ids).
    all_examples = core.build_examples(tokenizer, vocab, data.train_rows)
    rows = dry_run_training_rows(cfg, data.train_rows, all_examples)
    examples = core.build_examples(tokenizer, vocab, rows)
    pad_id = core.pad_id_of(tokenizer)
    passes = itertools.cycle([core.collate(examples[i:i + cfg.batch], pad_id)
                              for i in range(0, len(examples), cfg.batch)])
    optimizer = make_optimizer(cfg, model, device)
    sync = lambda: torch.cuda.synchronize(device) if device.type == "cuda" else None  # noqa: E731
    reset = lambda: torch.cuda.reset_peak_memory_stats(device) if device.type == "cuda" else None  # noqa: E731
    model.train()
    reset()
    steps = []                                             # (seconds, non-padding tokens) per step
    for step in range(1, cfg.dry_steps + 1):
        t0, tokens = time.perf_counter(), 0
        optimizer.zero_grad(set_to_none=True)
        for batch in (next(passes) for _ in range(cfg.accum)):
            loss = forward_loss(model, batch, device)
            (loss / cfg.accum).backward()
            tokens += int(batch["attention_mask"].sum())
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
        optimizer.step()
        sync()
        steps.append((time.perf_counter() - t0, tokens))
        say(f"[dry-run] optimizer step {step}/{cfg.dry_steps} | loss {loss.item():.4f} | "
            f"grad norm {float(grad_norm):.2f} | {tokens:,} tokens in {steps[-1][0]:.1f}s | "
            f"GPU peak {core.gib(core.gpu_memory(device)['peak'])}")
    train_peak = core.gpu_memory(device)["peak"]
    timed = steps[1:] or steps                             # the first step also pays for warm-up
    step_s = sum(s for s, _ in timed) / len(timed)

    optimizer.zero_grad(set_to_none=True)                  # as before a real evaluation
    reset()
    gen_rows = sorted(data.eval_rows, key=lambda r: len(r["prompt"]))[-cfg.gen_batch:]
    t0 = time.perf_counter()
    # Measurement only: an untrained model emits the end token at once, which
    # would make the evaluation memory and the wall-clock projection far too
    # optimistic. Force the full token limit; real predictions never do this.
    preds = core.predict(model, tokenizer, vocab, gen_rows, cfg.gen_batch, cfg.max_new_tokens,
                         "dry-run eval batch", min_new_tokens=cfg.max_new_tokens)
    sync()
    gen_batch_s = time.perf_counter() - t0
    eval_peak = core.gpu_memory(device)["peak"]
    gen_tokens = max(p["n_tokens"] for p in preds)
    say(f"[dry-run] full-length generation: {len(gen_rows)} prompts x {gen_tokens} tokens "
        f"in {gen_batch_s:.1f}s (end token ignored for the measurement)")
    del optimizer
    return {"step_s": step_s, "tokens_per_s": sum(t for _, t in timed) / sum(s for s, _ in timed),
            "train_peak": train_peak, "eval_peak": eval_peak, "gen_batch_s": gen_batch_s,
            "gen_rows": len(gen_rows), "gen_tokens": gen_tokens}


def dry_run_gate(cfg: Config, train_peak: int) -> tuple:
    """(ok, line): the training peak must be at most the configured GiB limit."""
    ok = train_peak <= cfg.dry_peak_limit_gib * 2**30
    return ok, (f"training peak {core.gib(train_peak)} "
                f"{'<=' if ok else '>'} {cfg.dry_peak_limit_gib:g} GiB")


def dry_run_training_rows(cfg: Config, train_rows: list, examples: list) -> list:
    """Rows of the dry-run passes: the longest examples first, then file order.

    `examples` are the built examples of `train_rows` in the same order (see
    core.build_examples). The memory pass uses the real token count
    len(input_ids), not the number of characters in the prompt and target.
    """
    if len(examples) != len(train_rows):
        raise ValueError("dry_run_training_rows needs one built example per training row")
    longest = [train_rows[i] for i in sorted(
        range(len(train_rows)), key=lambda i: len(examples[i].input_ids))[-cfg.batch:]]
    return (longest + list(train_rows))[:cfg.dry_steps * cfg.accum * cfg.batch]


def measurement_report(cfg: Config, data: Data, m: dict, total_bytes: int, n_tests: list,
                       n_probes: list, env: dict) -> str:
    plan = plan_steps(len(data.train_rows), cfg)
    p = projection(plan["total"], cfg, m["step_s"], m["gen_batch_s"], len(data.eval_rows),
                   n_tests, n_probes)
    peak = max(m["train_peak"], m["eval_peak"])
    share = (f" = {100 * peak / total_bytes:.0f}% of {core.gib(total_bytes)}, "
             f"{core.gib(total_bytes - peak)} to spare") if total_bytes else " (no GPU: not measured)"
    gate_ok, gate_line = dry_run_gate(cfg, m["train_peak"])
    total, trainable = core.n_params(env["model"]), core.trainable_params(env["model"])
    test_batches = sum(math.ceil(n / cfg.gen_batch) for n in n_tests)
    probe_note = (f" (including {sum(n_probes):,} probe rows)"
                  if n_probes else "")
    bar = "=" * 78
    return "\n".join([
        bar,
        f" MEASURED WITH batch {cfg.batch} x accum {cfg.accum}, {cfg.dry_steps} optimizer steps",
        f" method                 {cfg.method} | {trainable:,} of {total:,} parameters trainable "
        f"| quantization {METHODS[cfg.method].quantization or 'none'}",
        f" peak GPU memory        {core.gib(peak)}{share}",
        f"   in training passes   {core.gib(m['train_peak'])} (first pass = the longest examples)",
        f"   in an evaluation     {core.gib(m['eval_peak'])} ({m['gen_rows']} prompts x "
        f"{m['gen_tokens']} generated tokens, optimizer state kept)",
        f" dry-run gate           {gate_line}: {'PASS' if gate_ok else 'FAIL'}",
        f" training speed         {m['tokens_per_s']:,.0f} tokens/s | {m['step_s']:.1f}s per optimizer step",
        f" projected wall-clock   {core.fmt_time(p['total_s'])} for all {plan['total']:,} steps "
        f"({cfg.epochs:g} epochs of {len(data.train_rows):,} rows)",
        f"   training {core.fmt_time(p['train_s'])} + {math.ceil(plan['total'] / cfg.eval_every)} evaluations "
        f"{core.fmt_time(p['eval_s'])}{probe_note} + final tests on {sum(n_tests):,} rows "
        f"in {test_batches} batches {core.fmt_time(p['test_s'])}",
        "   (generation counted at the full token limit; checkpoint saves and QEMU scoring",
        f"    not counted; keep {cfg.keep}; " +
        ("early stopping can only shorten it)" if cfg.early_stop else
         f"fixed {cfg.epochs:g} epochs, no early stop)"),
        bar])


def dry_run(cfg: Config) -> int:
    say("[dry-run] nothing is written" + (f"; {cfg.dry_steps} throw-away optimizer steps measure "
                                          "memory and speed" if cfg.dry_steps else "; no optimisation"))
    data, problems = load_data(cfg)
    if problems:
        say("\n".join(f"[refuse] {p}" for p in problems))
        return 2
    say_data(cfg, data)
    env = setup(cfg)
    model, tokenizer, vocab, device = env["model"], env["tokenizer"], env["vocab"], env["device"]
    say(f"[dry-run] {core.disk_check(cfg.out, model, cfg.method)}")
    say(f"[dry-run] qemu-riscv64 {'found' if elf.qemu_available() else 'NOT FOUND (needed to score)'}")

    t0 = time.perf_counter()
    all_examples = core.build_examples(tokenizer, vocab, data.train_rows)
    stats = token_stats(all_examples)
    say(f"[dry-run] tokens per row (prompt + target) over {stats['n']:,} training rows: "
        f"mean {stats['total']['mean']:.1f}, max {stats['total']['max']} | "
        f"prompt mean {stats['prompt']['mean']:.1f}, max {stats['prompt']['max']} | "
        f"target mean {stats['target']['mean']:.1f}, max {stats['target']['max']} "
        f"(tokenised in {time.perf_counter() - t0:.1f}s)")

    rows = data.train_rows[:cfg.batch]
    examples = all_examples[:cfg.batch]
    say(f"[dry-run] first example of {train_path(cfg)}:")
    say(describe_example(tokenizer, examples[0]))
    target = [t for t, l in zip(examples[0].input_ids, examples[0].labels) if l != core.IGNORE]
    assert vocab.decode(target[:-1]) == rows[0]["target_hex"], "labels do not spell target_hex"

    batch = core.collate(examples, core.pad_id_of(tokenizer))
    model.eval()
    t0 = time.perf_counter()
    with torch.no_grad():
        loss = forward_loss(model, batch, device)
    say(f"[dry-run] one forward pass under no_grad: batch {tuple(batch['input_ids'].shape)}, "
        f"{int((batch['labels'] != core.IGNORE).sum())} labelled tokens, loss {loss.item():.4f}, "
        f"{time.perf_counter() - t0:.2f}s")

    refs = data.eval_rows[:4]                           # validation rows, as in the real run
    try:
        preds = core.predict(model, tokenizer, vocab, refs, cfg.gen_batch, cfg.max_new_tokens,
                             "dry-run generate")
    except torch.cuda.OutOfMemoryError as e:
        say(f"[dry-run] OUT OF GPU MEMORY in the first generation: {e}")
        return 1
    for p in preds:
        say(f"[dry-run] {p['id']}: {len(p['output'])} hex digits, stopped={p['stopped']}, "
            f"{p['gen_ms']:.0f} ms, starts {p['output'][:32]!r}")
    if elf.qemu_available():
        say(f"[dry-run] scorer accepts the predictions: {core.rates_line(core.scorer().score(refs, preds))}")
    mem = core.gpu_memory(device)
    say(f"[dry-run] peak GPU memory {core.gib(mem['peak'])} (inference only; training needs far more)")
    if cfg.dry_steps:
        n_tests = [len(core.read_jsonl(p)) for p in data.tests.values()]
        n_probes = [len(rows) for rows in data.probes.values()]
        try:
            measured = measure_training(cfg, env, data)
        except torch.cuda.OutOfMemoryError as e:
            say(f"[dry-run] OUT OF GPU MEMORY with batch {cfg.batch}: {e}")
            say("[dry-run] lower --batch and raise --accum (same product), or add --grad-checkpointing")
            return 1
        say(measurement_report(cfg, data, measured, mem["total"], n_tests, n_probes, env))
        gate_ok, gate_line = dry_run_gate(cfg, measured["train_peak"])
        if not gate_ok:
            say(f"[dry-run] REFUSED: {gate_line}; do not start the real run")
            return 1
    say("[dry-run] done")
    return 0


# --------------------------------------------------------------------------
# The real run
# --------------------------------------------------------------------------

@dataclass
class State:
    step: int = 0                    # optimizer steps done
    epoch: float = 0.0
    tokens: int = 0                  # non-padding tokens seen in training passes
    train_s: float = 0.0             # time in training passes only (no evaluation)
    history: list = field(default_factory=list)     # validation value_correct per evaluation
    evals: list = field(default_factory=list)
    probes: list = field(default_factory=list)   # probe metrics per evaluation; logged only
    best_step: int = 0
    best_value: Optional[float] = None
    best_wall_s: Optional[float] = None
    stop_reason: Optional[str] = None
    train_peak: int = 0              # peak allocated GPU bytes in training passes
    eval_peak: int = 0               # peak allocated GPU bytes in evaluations


def progress_line(st: State, total: int, loss: float, lr: float, wall: float, device) -> str:
    mem = core.gpu_memory(device)
    peak = max(st.train_peak, st.eval_peak, mem["peak"])
    eta = st.train_s / st.step * (total - st.step)
    return (f"[train] step {st.step}/{total} | epoch {st.epoch:.2f} | loss {loss:.4f} | "
            f"lr {lr:.2e} | {st.tokens / st.train_s:,.0f} tok/s | elapsed {core.fmt_time(wall)} | "
            f"ETA {core.fmt_time(eta)} (+evals) | GPU {core.gib(mem['now'])} now, "
            f"{core.gib(peak)} peak")


def first_step_banner(device) -> str:
    mem = core.gpu_memory(device)
    bar = "=" * 78
    share = f" = {100 * mem['peak'] / mem['total']:.0f}% of {core.gib(mem['total'])}" if mem["total"] else ""
    return (f"{bar}\n PEAK GPU MEMORY AFTER THE FIRST OPTIMIZER STEP: {core.gib(mem['peak'])}{share}\n"
            f" (later steps can add a little: longer batches; evaluation adds its generation cache)\n{bar}")


def meta_of(cfg: Config, env: dict, n_rows: int, st: State, wall_s: float,
            checkpoint: Optional[str] = None) -> dict:
    device = env["device"]
    method = METHODS[cfg.method]
    return {"run": cfg.run_name, "model": cfg.model, "n_params": core.n_params(env["model"]),
            "trainable_params": core.trainable_params(env["model"]),
            "method": cfg.method, "quantization": method.quantization,
            "lora_rank": cfg.lora_rank if method.adapter else None,
            "lora_alpha": cfg.lora_alpha if method.adapter else None,
            "lora_targets": lora_target_list(cfg) if method.adapter else None,
            "param_dtype": cfg.param_dtype, "autocast": "bf16",
            "embeddings_tied": env["tied"], "grad_checkpointing": cfg.grad_checkpointing,
            "gpu_mem_cap_gib": cfg.gpu_mem_cap_gib, "optim": cfg.optim,
            "train_file": str(train_path(cfg)), "train_rows": n_rows, "seed": cfg.seed,
            "lr": cfg.lr, "batch": cfg.batch, "accum": cfg.accum,
            "weight_decay": cfg.weight_decay, "warmup": cfg.warmup, "clip": cfg.clip,
            "max_epochs": cfg.epochs, "steps": st.step, "epochs": round(st.epoch, 4),
            "stop_reason": st.stop_reason, "train_wall_s": round(wall_s, 1),
            "train_only_s": round(st.train_s, 1), "best_step": st.best_step,
            "best_eval_value_correct": st.best_value,
            "wall_to_best_s": None if st.best_wall_s is None else round(st.best_wall_s, 1),
            "peak_gpu_bytes": max(st.train_peak, st.eval_peak, core.gpu_memory(device)["peak"]),
            "train_peak_gpu_bytes": st.train_peak, "eval_peak_gpu_bytes": st.eval_peak,
            "tokens_per_s": round(st.tokens / st.train_s, 1) if st.train_s else None,
            "evals": st.evals, "probes": st.probes, **core.versions(), "gpu": core.gpu_name(device),
            "code_commit": core.git_commit(),
            "checkpoint": checkpoint or str(Path(cfg.out) / "best")}


def run_training(cfg: Config, env: dict, examples: list, eval_rows: list,
                 probes: Optional[dict] = None) -> tuple:
    """The optimisation loop. Returns (state, wall-clock seconds).

    `probes` are scored after the validation rows at every evaluation and only
    appended to State.probes. Nothing that selects a checkpoint or stops the
    run reads them.
    """
    probes = probes or {}
    model, tokenizer, vocab, device = env["model"], env["tokenizer"], env["vocab"], env["device"]
    plan = plan_steps(len(examples), cfg)
    total = plan["total"]
    optimizer = make_optimizer(cfg, model, device)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: lr_factor(s, total, plan["warmup"]))
    say(f"[train] {len(examples):,} rows | batch {cfg.batch} x accum {cfg.accum} | "
        f"{total:,} optimizer steps ({plan['warmup']} warm-up) over at most {cfg.epochs:g} epochs | "
        f"evaluation every {cfg.eval_every} steps on {len(eval_rows)} rows")

    st, stream = State(), batches(examples, cfg, core.pad_id_of(tokenizer))
    loss_sum, loss_n, skipped = torch.zeros((), device=device), 0, 0
    model.train()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    wall0 = time.perf_counter()
    wall = lambda: time.perf_counter() - wall0  # noqa: E731
    try:
        while st.step < total and st.stop_reason is None:
            t0 = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            for _ in range(cfg.accum):
                epoch, batch = next(stream)
                loss = forward_loss(model, batch, device)
                (loss / cfg.accum).backward()
                loss_sum, loss_n = loss_sum + loss.detach(), loss_n + 1
                st.tokens += int(batch["attention_mask"].sum())
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
            if not torch.isfinite(grad_norm):              # one NaN step would destroy the weights
                skipped += 1
                say(f"[train] non-finite gradient at step {st.step + 1}: update skipped ({skipped} so far)")
                if skipped >= 20:
                    st.stop_reason = "20 non-finite gradients, giving up"
                continue
            lr_now = scheduler.get_last_lr()[0]
            optimizer.step()
            scheduler.step()
            st.step += 1
            st.epoch = st.step * cfg.accum / plan["passes_per_epoch"]
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            st.train_s += time.perf_counter() - t0

            if st.step == 1:
                say(first_step_banner(device))
            if st.step == 1 or st.step % cfg.log_every == 0 or st.step == total:
                say(progress_line(st, total, float(loss_sum) / loss_n, lr_now, wall(), device))
                loss_sum, loss_n = torch.zeros((), device=device), 0

            if st.step % cfg.eval_every == 0 or st.step == total:
                optimizer.zero_grad(set_to_none=True)          # free the gradients first
                # Separate peaks: training so far, then this evaluation's generation.
                st.train_peak = max(st.train_peak, core.gpu_memory(device)["peak"])
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                _, metrics = evaluate(model, tokenizer, vocab, eval_rows, cfg, f"eval @ {st.step}")
                # Only this validation metric enters the history that picks the
                # checkpoint and stops the run. Probe metrics never do.
                st.history.append(metrics["value_correct"])
                is_best, stop_reason = eval_verdict(st.history, cfg.patience)
                # --no-early-stop: the evaluation is logged and may name a best
                # checkpoint, but it never ends the run before --epochs.
                st.stop_reason = stop_reason if cfg.early_stop else None
                st.evals.append({"step": st.step, "wall_s": round(wall(), 1),
                                 **{k: metrics[k] for k in core.RATES}})
                say(f"[eval] step {st.step} | {core.rates_line(metrics)} | "
                    f"{'NEW BEST' if is_best else f'best is {st.best_value:.4f} @ {st.best_step}'}")
                by_shape = shape_value_line(metrics)
                if by_shape:
                    say(f"[eval] step {st.step} | value_correct by shape: {by_shape}")
                multi = trained_multicall_value(metrics)
                if multi:
                    value, n, shapes = multi
                    say(f"[eval] step {st.step} | trained multi-call value_correct: "
                        f"{value:.4f} (n={n}; call counts {', '.join(str(s) for s in shapes)})")
                if is_best and cfg.keep == "final":
                    # Track the best evaluation for the report only: no
                    # evaluation or probe chooses the weights with --keep final.
                    st.best_step, st.best_value, st.best_wall_s = st.step, st.history[-1], wall()
                if is_best and cfg.keep == "best":
                    t_save = time.perf_counter()
                    try:
                        path = core.save_checkpoint(model, tokenizer, cfg.out,
                                                   checkpoint_info(cfg, st.evals[-1]), cfg.method)
                        st.best_step, st.best_value, st.best_wall_s = st.step, st.history[-1], wall()
                        say(f"[save] best checkpoint -> {path} in {time.perf_counter() - t_save:.0f}s | "
                            f"{core.gib(core.free_bytes(cfg.out))} disk left")
                    except Exception as e:  # noqa: BLE001  a failed save must not end the run
                        st.history[-1] = -1.0              # not a best: nothing on disk for it
                        say(f"[save] FAILED ({e!r}); training continues, previous best kept")
                # The probe comes after the save, and its failure is contained:
                # a probe must never cost a checkpoint or end the run.
                try:
                    for record in evaluate_probes(model, tokenizer, vocab, probes, cfg, st.step):
                        st.probes.append(record)
                        line = (f"[probe] step {st.step} | {record['split']}: n {record['n']} | "
                                f"{core.rates_line(record)}"
                                f" | layout_exact {record['layout_exact']:.4f}"
                                f" | blocks_ok {record['blocks_ok']:.4f}"
                                f" | structure_ok {record['structure_ok']:.4f}"
                                f" | collapsed_to_trained {record['collapsed_to_trained']:.4f}"
                                f" | value_and_layout {record['value_and_layout']:.4f}")
                        by_shape = shape_value_line(record)
                        if by_shape:
                            line += f" | value_correct by shape: {by_shape}"
                        layout_by_shape = shape_rate_line(record, "layout_exact")
                        if layout_by_shape:
                            line += f" | layout_exact by shape: {layout_by_shape}"
                        joint_by_shape = shape_rate_line(record, "value_and_layout")
                        if joint_by_shape:
                            line += f" | value_and_layout by shape: {joint_by_shape}"
                        say(line)
                except Exception as e:  # noqa: BLE001
                    say(f"[probe] step {st.step} FAILED ({e!r}); training continues")
                    model.train()      # predict restores training mode only on its normal path
                st.eval_peak = max(st.eval_peak, core.gpu_memory(device)["peak"])
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                if st.stop_reason:
                    say(f"[train] stopping early: {st.stop_reason}")
    except KeyboardInterrupt:
        st.stop_reason = "interrupted by hand"
        say("\n[train] interrupted; finishing with the best checkpoint saved so far "
            "(Ctrl-C again to abort)")
    st.stop_reason = st.stop_reason or "all steps done"
    st.train_peak = max(st.train_peak, core.gpu_memory(device)["peak"])
    del optimizer, scheduler
    return st, wall()


def final_tests(cfg: Config, env: dict, meta: dict, tests: dict) -> int:
    """Predictions and metrics for every full test file; one results line each.

    Each split's predictions and metrics are written as soon as it is scored,
    so a crash in a later file cannot lose them. A manifest test file that is
    missing at test time fails with a non-zero return instead of being skipped.

    The manifest's `paired_test_splits` are then read across files: the control
    rows name their test row in `control_of`, and the report counts both right,
    only test, only control and both wrong on value and `layout_exact`
    jointly. It is stored in the test split's metrics. A pair without any
    `control_of` row is reported as not computed.
    """
    model, tokenizer, vocab = env["model"], env["tokenizer"], env["vocab"]
    scorer, out = core.scorer(), Path(cfg.out)
    scored = {}
    for split, refs_path in tests.items():
        if not refs_path.exists():
            say(f"[test] FATAL: {refs_path} is missing at test time; "
                f"{split} cannot be scored")
            return 2
        refs = core.read_jsonl(refs_path)
        preds, metrics, verdicts = evaluate(model, tokenizer, vocab, refs, cfg, split,
                                            with_examples=True)
        scored[split] = {"refs_path": refs_path, "refs": refs, "preds": preds,
                         "metrics": metrics, "verdicts": verdicts}
        # Crash-safe: write this split before the next one is generated.
        core.write_jsonl(out / f"preds_{split}.jsonl", preds)
        core.write_json(out / f"metrics_{split}.json", metrics)
        say(f"[test] {split}: predictions and metrics written to {out}")

    for pair in core.manifest(cfg.data_dir).get("paired_test_splits") or ():
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            continue
        a, b = (Path(str(name)).stem for name in pair)
        if a not in scored or b not in scored:
            say(f"[test] paired report {a} vs {b} not computed: split not scored")
            continue
        report = scorer.paired_control_report(scored[a]["refs"], scored[a]["verdicts"],
                                              scored[b]["refs"], scored[b]["verdicts"])
        if not report:
            say(f"[test] paired report {a} vs {b} not computed: "
                f"no row names a control in control_of")
            continue
        control_split = b if any("control_of" in r for r in scored[b]["refs"]) else a
        test_split = a if control_split == b else b
        scored[test_split]["metrics"]["paired_control"] = report
        core.write_json(out / f"metrics_{test_split}.json", scored[test_split]["metrics"])
        say(f"[test] {test_split} vs {control_split} (paired control): "
            f"n {report['n']} | both right {report['both_right']:.4f} | "
            f"only test {report['only_test']:.4f} | only control "
            f"{report['only_control']:.4f} | both wrong {report['both_wrong']:.4f}")

    for split, entry in scored.items():
        metrics = entry["metrics"]
        preds_path = out / f"preds_{split}.jsonl"
        record = scorer.run_record({**meta, "split": split}, str(entry["refs_path"]),
                                   str(preds_path), metrics)
        record["git_commit"] = record.get("git_commit") or meta["code_commit"]
        scorer.append_line(cfg.results, record)
        say(f"[test] {split}: n {metrics['n']} | {core.rates_line(metrics)}")
    say(f"[test] results appended to {cfg.results}; predictions and metrics in {out}")
    return 0


def recover_checkpoints(out_dir) -> None:
    """Recover both checkpoint names a run may have written: best and final."""
    for name in ("best", "final"):
        core.recover_checkpoint_dir(out_dir, name)


def real_run(cfg: Config) -> int:
    if not elf.qemu_available():
        say(f"[refuse] {elf.QEMU} is not on PATH; evaluation cannot run (Ubuntu: apt install qemu-user)")
        return 2
    # Validation rows are carved off the end of the (shuffled) training file and
    # never trained on, so checkpoint selection and early stopping do not touch
    # any test file. Training values are distinct, so these are unseen numbers.
    data, problems = load_data(cfg)
    if problems:
        say("\n".join(f"[refuse] {p}" for p in problems))
        return 2
    say_data(cfg, data)
    core.scorer()                                       # fail now, not after hours, if absent
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    env = setup(cfg)
    check = core.disk_check(cfg.out, env["model"], cfg.method)
    say(f"[setup] {check}")
    if not check.ok:
        say("[refuse] not starting: free some disk or point --out at a larger volume")
        return 2
    Path(cfg.out).mkdir(parents=True, exist_ok=True)
    recover_checkpoints(cfg.out)                    # stale best/final .tmp and .old
    with tempfile.TemporaryDirectory(dir=cfg.out, prefix="preflight-") as tmp:
        core.write_sidecars(env["model"], env["tokenizer"], tmp, {})    # must not fail later
        if METHODS[cfg.method].adapter:
            env["model"].save_pretrained(tmp)             # adapter save must not fail later
    core.write_json(Path(cfg.out) / "run.json", {"config": dataclasses.asdict(cfg)})

    t0 = time.perf_counter()
    rows, eval_rows = data.train_rows, data.eval_rows
    examples = core.build_examples(env["tokenizer"], env["vocab"], rows)
    lengths = sorted(len(e.input_ids) for e in examples)
    say(f"[data] {len(examples):,} examples tokenised in {time.perf_counter() - t0:.1f}s | "
        f"tokens per example min {lengths[0]}, median {lengths[len(lengths) // 2]}, max {lengths[-1]}")

    st, wall_s = run_training(cfg, env, examples, eval_rows, data.probes)
    checkpoint_dir = Path(cfg.out) / ("final" if cfg.keep == "final" else "best")
    if cfg.keep == "final":
        # --keep final: no evaluation or probe chose these weights; they are
        # simply the weights at the end of the run.
        t_save = time.perf_counter()
        try:
            checkpoint_dir = Path(core.save_checkpoint(
                env["model"], env["tokenizer"], cfg.out,
                checkpoint_info(cfg, {"step": st.step, "epochs": round(st.epoch, 4)}),
                cfg.method, name="final"))
        except Exception as e:  # noqa: BLE001
            say(f"[save] final checkpoint FAILED ({e!r}); nothing to test")
            return 1
        say(f"[save] final checkpoint -> {checkpoint_dir} in "
            f"{time.perf_counter() - t_save:.0f}s | "
            f"{core.gib(core.free_bytes(cfg.out))} disk left")
    elif st.best_value is None:
        say("[train] no evaluation happened, so there is no checkpoint; nothing to test")
        return 1
    meta = meta_of(cfg, env, len(rows), st, wall_s, checkpoint=str(checkpoint_dir))
    core.write_json(Path(cfg.out) / "run.json", {"config": dataclasses.asdict(cfg), "meta": meta})
    say(f"[train] finished: {st.stop_reason} | {st.step} steps, {st.epoch:.2f} epochs, "
        f"{core.fmt_time(wall_s)} | best value_correct {st.best_value} at step {st.best_step}")
    env["model"].zero_grad(set_to_none=True)
    if env["device"].type == "cuda":
        torch.cuda.empty_cache()
    # Always test the saved checkpoint itself, so the reported numbers can be
    # reproduced from it with predict.py and the file is proven loadable.
    # A save that failed mid-rename leaves <name>.old only; tidy the checkpoint
    # this run is about to load (best/ or final/).
    core.recover_checkpoint_dir(cfg.out, "final" if cfg.keep == "final" else "best")
    say(f"[test] reloading the {cfg.keep} weights from {checkpoint_dir}")
    core.load_trained_weights_into(env["model"], checkpoint_dir)
    return final_tests(cfg, env, meta, data.tests)


def main(argv=None) -> int:
    cfg = resolved(parse_args(argv))
    return dry_run(cfg) if cfg.dry_run else real_run(cfg)


if __name__ == "__main__":
    sys.exit(main())
