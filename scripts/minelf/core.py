"""Pieces shared by train.py and predict.py (minimal ELF experiment).

Prompt rendering, training examples and their label mask, padding, constrained
greedy generation, checkpoints and small reporting helpers. No optimisation
code lives here.
"""
import inspect
import json
import os
import shutil
import sys
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, NamedTuple, Optional, Sequence

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(HERE))
import tokens as hex_tokens  # noqa: E402

DATA_DIR = REPO / "dataset" / "processed" / "func"
RESULTS = REPO / "results" / "runs.jsonl"
MANIFEST = "manifest.json"          # in the data directory; its "test_splits" names the test files
# Test files of the first dataset (dataset/processed/minelf), whose manifest has no "test_splits".
LEGACY_TEST_SPLITS = ("test_unseen_numbers", "test_larger_numbers", "test_unseen_phrasings")
IGNORE = -100                       # label value that carries no loss
MAX_NEW_TOKENS = 1024               # longest target: 792 hex tokens (three calls) + the end token
EMPTY_THINK = "<think>\n\n</think>\n\n"   # what Qwen3 inserts for enable_thinking=False
DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}
WEIGHTS_FILE = "model.safetensors"
ADAPTER_CONFIG = "adapter_config.json"   # peft's file: its presence marks an adapter checkpoint
ADAPTER_WEIGHTS = "adapter_model.safetensors"
QUANTIZATIONS = (None, "nf4")            # None: the base weights are not quantised


# --------------------------------------------------------------------------
# Files
# --------------------------------------------------------------------------

def read_jsonl(path, limit: Optional[int] = None) -> list:
    with open(path, encoding="utf-8") as f:
        lines = (line for line in f if line.strip())
        return [json.loads(line) for _, line in zip(range(limit or sys.maxsize), lines)]


def write_jsonl(path, rows: Iterable[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def write_json(path, obj) -> None:
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def manifest(data_dir) -> dict:
    path = Path(data_dir) / MANIFEST
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def listed_splits(data_dir, key: str) -> tuple:
    """Stems of the files listed under `key` in the manifest, in its order."""
    return tuple(Path(name).stem for name in manifest(data_dir).get(key) or ())


def split_names(data_dir) -> tuple:
    """Stems of the test files of a data directory, in the manifest's order.

    Read from "test_splits" in <data_dir>/manifest.json; a directory without
    that key (the first dataset) has the three legacy files. Test files are
    only ever scored after training; validation rows come from the training
    file (see train.split_rows).
    """
    return listed_splits(data_dir, "test_splits") or LEGACY_TEST_SPLITS


def probe_split_names(data_dir) -> tuple:
    """Stems of the probe files listed under "probe_splits"; () when there are none.

    Probes are scored at every evaluation and only logged. They never select a
    checkpoint and never stop a run (see train.evaluate_probes).
    """
    return listed_splits(data_dir, "probe_splits")


def over_limit(rows: Iterable[dict], max_new_tokens: int) -> list:
    """Rows whose target cannot be generated within the limit.

    A target of n hex digits is n tokens plus the end token, so it needs
    n <= max_new_tokens - 1. Rows without a target are never reported.
    """
    return [r for r in rows if len(r.get("target_hex") or "") > max_new_tokens - 1]


def say(msg: str = "") -> None:
    print(msg, flush=True)


def fmt_time(seconds: float) -> str:
    s = int(max(0, seconds))
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


def gib(n_bytes: float) -> str:
    return f"{n_bytes / 2**30:.1f} GiB"


# --------------------------------------------------------------------------
# Prompt and training example
# --------------------------------------------------------------------------

def render_prompt(tokenizer, prompt: str) -> str:
    """Chat-template text up to the point where the assistant starts writing.

    Thinking is disabled. Qwen3's template then still inserts an *empty*
    thinking block after the assistant header; it is removed here so the
    assistant turn starts directly with the first hex token.
    """
    text = tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                         tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)
    text = text[:-len(EMPTY_THINK)] if text.endswith(EMPTY_THINK) else text
    if "<think>" in text:
        raise ValueError(f"rendered prompt still contains a thinking block: {text!r}")
    return text


def end_token_id(tokenizer) -> int:
    """Id of the token the chat template puts right after an assistant turn."""
    mark = "␂minelf␂"
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": "x"}, {"role": "assistant", "content": mark}],
        tokenize=False, enable_thinking=False)
    ids = tokenizer.encode(text.split(mark, 1)[1], add_special_tokens=False)
    if not ids or tokenizer.convert_ids_to_tokens(ids[0]) not in tokenizer.all_special_tokens:
        raise ValueError(f"cannot find the end-of-turn token in {text!r}")
    return ids[0]


def encode_prompts(tokenizer, prompts: Sequence[str]) -> list:
    """Token ids of each rendered prompt (no padding, no extra special tokens)."""
    texts = [render_prompt(tokenizer, p) for p in prompts]
    return tokenizer(texts, add_special_tokens=False)["input_ids"] if texts else []


class Example(NamedTuple):
    input_ids: list
    labels: list         # IGNORE on the prompt; the hex tokens and the end token elsewhere


def build_example(prompt_ids: Sequence[int], hex_ids: Sequence[int], end_id: int) -> Example:
    target = [*hex_ids, end_id]
    return Example([*prompt_ids, *target], [IGNORE] * len(prompt_ids) + target)


def build_examples(tokenizer, vocab, rows: Sequence[dict]) -> list:
    end_id = end_token_id(tokenizer)
    prompts = encode_prompts(tokenizer, [r["prompt"] for r in rows])
    return [build_example(p, vocab.encode(r["target_hex"]), end_id)
            for p, r in zip(prompts, rows)]


def pad_id_of(tokenizer) -> int:
    return tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id


def collate(examples: Sequence[Example], pad_id: int) -> dict:
    """Right-pad a batch to its own longest sequence."""
    width = max(len(e.input_ids) for e in examples)
    fill = lambda seq, value: seq + [value] * (width - len(seq))  # noqa: E731
    return {"input_ids": torch.tensor([fill(e.input_ids, pad_id) for e in examples]),
            "attention_mask": torch.tensor([fill([1] * len(e.input_ids), 0) for e in examples]),
            "labels": torch.tensor([fill(e.labels, IGNORE) for e in examples])}


def masked_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Mean cross-entropy over the labelled tokens, every token weighted equally.

    logits[:, t] predicts the token at t + 1. Computed in fp32 whatever the
    autocast or parameter dtype. Reference definition; training uses
    loss_from_hidden, which gives the same value with less memory.
    """
    logits, labels = logits[:, :-1], labels[:, 1:]
    keep = labels != IGNORE
    return torch.nn.functional.cross_entropy(logits[keep].float(), labels[keep])


def loss_from_hidden(hidden: torch.Tensor, head, labels: torch.Tensor) -> torch.Tensor:
    """masked_loss, with the output layer applied to the labelled positions only,
    so the full batch x length x vocabulary logits are never built."""
    keep = labels[:, 1:] != IGNORE
    return torch.nn.functional.cross_entropy(head(hidden[:, :-1][keep]).float(), labels[:, 1:][keep])


# --------------------------------------------------------------------------
# Constrained greedy generation
# --------------------------------------------------------------------------

def autocast(device) -> object:
    """bf16 autocast on CUDA, nothing elsewhere."""
    on_cuda = torch.device(device).type == "cuda"
    return torch.autocast("cuda", dtype=torch.bfloat16) if on_cuda else nullcontext()


def allowed_ids(vocab, end_id: int) -> torch.Tensor:
    """The 17 ids generation may emit: 16 hex tokens, then the end token."""
    return torch.tensor([*vocab.ids, end_id])


class Generated(NamedTuple):
    ids: list            # emitted tokens, without the end token
    stopped: bool        # the end token was emitted before the length limit
    ms: float            # from the start of its batch to its last token
    n_tokens: int = 0    # decode positions the batch ran (lockstep; the limit when forced)


def left_pad(prompts: Sequence[Sequence[int]], pad_id: int) -> tuple:
    width = max(len(p) for p in prompts)
    ids = torch.tensor([[pad_id] * (width - len(p)) + list(p) for p in prompts])
    mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in prompts])
    return ids, mask


def cache_name(model) -> str:
    """Name of the key/value cache argument: `cache` in newer transformers
    (5.26 has it), `past_key_values` before.

    A PeftModel's own forward takes **kwargs, so ask the wrapped model.
    """
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    return "cache" if "cache" in inspect.signature(base.forward).parameters else "past_key_values"


def base_transformer(model):
    """The transformer under a full model or a PeftModel (with the LoRA layers).

    Calling it directly gives the hidden states without building the vocabulary
    logits; for a PeftModel, model.base_model is the tuner and returns the
    causal-LM output instead.
    """
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    return base.base_model


@torch.no_grad()
def generate_batch(model, prompts: Sequence[Sequence[int]], allowed: torch.Tensor,
                   end_id: int, pad_id: int, max_new_tokens: int = MAX_NEW_TOKENS,
                   device=None, min_new_tokens: int = 0) -> list:
    """Greedy decoding where only the ids in `allowed` can ever be chosen.

    The arg-max is taken over the allowed columns alone, so no other token can
    be emitted whatever the logits are. One forward pass per new token, with
    the key/value cache. Rows that have stopped keep running (their output is
    ignored) until every row has stopped or the limit is reached.

    `min_new_tokens` is a measurement-only switch: during the first that many
    decode positions the end token is ignored as a stop (and not recorded), so
    the batch runs to `max_new_tokens` even for a model that would stop at once.
    Generation is otherwise unchanged.
    """
    device = device or next(model.parameters()).device
    step_ids, mask = (t.to(device) for t in left_pad(prompts, pad_id))
    allowed = allowed.to(device)
    out = [[] for _ in prompts]
    done_ms = [None] * len(prompts)
    cache_arg, past, t0 = cache_name(model), None, time.perf_counter()
    steps = 0
    for step in range(1, max_new_tokens + 1):
        steps = step
        with autocast(device):
            o = model(input_ids=step_ids, attention_mask=mask, use_cache=True,
                      **{cache_arg: past})
        past = getattr(o, cache_arg)
        choice = allowed[o.logits[:, -1, :].index_select(-1, allowed).argmax(-1)]
        now_ms = (time.perf_counter() - t0) * 1000
        forced = step <= min_new_tokens
        for i, tok in enumerate(choice.tolist()):          # .tolist() waits for the GPU
            if done_ms[i] is None:
                if tok == end_id:
                    if not forced:
                        done_ms[i] = now_ms
                else:
                    out[i].append(tok)
        if all(d is not None for d in done_ms):
            break
        step_ids = choice[:, None]
        mask = torch.cat([mask, torch.ones_like(step_ids)], dim=1)
    total_ms = (time.perf_counter() - t0) * 1000
    return [Generated(ids, d is not None, d if d is not None else total_ms, steps)
            for ids, d in zip(out, done_ms)]


def predict(model, tokenizer, vocab, rows: Sequence[dict], batch_size: int = 64,
            max_new_tokens: int = MAX_NEW_TOKENS, label: str = "generate",
            progress_every_s: float = 10.0, min_new_tokens: int = 0) -> list:
    """Prediction rows {"id", "output", "stopped", "gen_ms", "n_tokens"}.

    `min_new_tokens` is passed to generate_batch; it is for timing a full-length
    generation in the dry run, never for real predictions.
    """
    was_training = model.training
    model.eval()
    end_id, pad_id = end_token_id(tokenizer), pad_id_of(tokenizer)
    allowed = allowed_ids(vocab, end_id)
    prompts = encode_prompts(tokenizer, [r["prompt"] for r in rows])
    preds, t0, last = [], time.perf_counter(), time.perf_counter()
    for start in range(0, len(rows), batch_size):
        chunk = slice(start, start + batch_size)
        gens = generate_batch(model, prompts[chunk], allowed, end_id, pad_id, max_new_tokens,
                              min_new_tokens=min_new_tokens)
        preds += [{"id": r["id"], "output": vocab.decode(g.ids), "stopped": g.stopped,
                   "gen_ms": round(g.ms, 2), "n_tokens": g.n_tokens}
                  for r, g in zip(rows[chunk], gens)]
        now = time.perf_counter()
        if now - last >= progress_every_s or len(preds) == len(rows):
            last, rate = now, len(preds) / (now - t0)
            say(f"[{label}] {len(preds)}/{len(rows)} examples | {rate:.1f} ex/s | "
                f"elapsed {fmt_time(now - t0)} | ETA {fmt_time((len(rows) - len(preds)) / rate)}")
    model.train(was_training)
    return preds


# --------------------------------------------------------------------------
# Model, checkpoints, disk
# --------------------------------------------------------------------------

def pick_device(name: str = "auto") -> torch.device:
    return torch.device(("cuda" if torch.cuda.is_available() else "cpu") if name == "auto" else name)


def load_model(path_or_id: str, dtype: torch.dtype, device):
    """Plain full-precision-or-bf16 load of every weight; no adapters, no quantisation."""
    from transformers import AutoModelForCausalLM
    try:
        model = AutoModelForCausalLM.from_pretrained(path_or_id, dtype=dtype)
    except TypeError:                       # transformers < 4.56 only knows torch_dtype
        model = AutoModelForCausalLM.from_pretrained(path_or_id, torch_dtype=dtype)
    return model.to(device)


def load_tokenizer(path_or_id: str):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(path_or_id)


def n_params(model) -> int:
    return sum(p.numel() for p in model.parameters())


def trainable_params(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def checkpoint_bytes(model, method: str = "full") -> int:
    """Expected size of one checkpoint: bf16 weights, plus a little for sidecars.

    A full checkpoint holds every weight; an adapter checkpoint only the
    trainable LoRA matrices (and the tokenizer).
    """
    if method == "full":
        return 2 * n_params(model)
    return 2 * trainable_params(model) + (1 << 20)


def free_bytes(path) -> int:
    p = Path(path).expanduser().resolve()
    while not p.exists():
        p = p.parent
    return shutil.disk_usage(p).free


@dataclass(frozen=True)
class DiskCheck:
    path: str
    free: int
    need: int

    @property
    def ok(self) -> bool:
        return self.free >= self.need

    def __str__(self) -> str:
        verdict = "enough" if self.ok else "NOT ENOUGH"
        return (f"disk at {self.path}: {gib(self.free)} free, {gib(self.need)} needed "
                f"(twice one {gib(self.need / 2)} checkpoint, for a safe overwrite): {verdict}")


def disk_check(out_dir, model, method: str = "full") -> DiskCheck:
    return DiskCheck(str(out_dir), free_bytes(out_dir), 2 * checkpoint_bytes(model, method))


def bf16_state(model) -> dict:
    """CPU bf16 copy of the weights; a tied output layer is stored once."""
    tied = hex_tokens.embeddings_tied(model)
    return {k: v.detach().to("cpu", torch.bfloat16).contiguous()
            for k, v in model.state_dict().items()
            if not (tied and k == "lm_head.weight")}


def recover_checkpoint_dir(out_dir, name: str = "best") -> None:
    """Tidy up after a save that was interrupted (see save_checkpoint).

    `name` is "best" for the validation-selected checkpoint or "final" for the
    end-of-run checkpoint written by --keep final.
    """
    out = Path(out_dir)
    current, new, old = out / name, out / f"{name}.tmp", out / f"{name}.old"
    if old.exists() and not current.exists():
        old.rename(current)
    for stale in (new, old):
        shutil.rmtree(stale, ignore_errors=True)


def write_sidecars(model, tokenizer, directory, info: dict) -> None:
    """Everything of a checkpoint except the weights: config, tokenizer, info.json.

    No generation_config.json: generation here is our own constrained loop, and
    transformers refuses to save some shipped generation configs.
    """
    model.config.save_pretrained(directory)
    tokenizer.save_pretrained(directory)
    write_json(Path(directory) / "info.json", info)


def _commit_checkpoint(out_dir, write, name: str = "best") -> Path:
    """Write <out>/<name> through <out>/<name>.tmp, then rename it into place.

    The previous checkpoint is moved aside only once the new one is complete,
    so a crash or a full disk never destroys the last good checkpoint.
    """
    out = Path(out_dir)
    current, new, old = out / name, out / f"{name}.tmp", out / f"{name}.old"
    recover_checkpoint_dir(out, name)
    new.mkdir(parents=True)
    write(new)
    if current.exists():
        current.rename(old)
    new.rename(current)
    shutil.rmtree(old, ignore_errors=True)
    return current


def save_checkpoint(model, tokenizer, out_dir, info: dict, method: str = "full",
                    name: str = "best") -> Path:
    """Write <out>/<name> (default "best"), safely (see _commit_checkpoint).

    method "full": bf16 safetensors of every weight, config, tokenizer, info.json.
    method "lora"/"qlora": only the peft adapter (adapter_config.json and its
    weights), the tokenizer and info.json; the base model is named in info.
    `name` is "final" for the end-of-run checkpoint of --keep final.
    """
    if method == "full":
        from safetensors.torch import save_file

        def write(directory):
            write_sidecars(model, tokenizer, directory, info)
            save_file(bf16_state(model), str(directory / WEIGHTS_FILE), metadata={"format": "pt"})
    else:
        def write(directory):
            model.save_pretrained(str(directory))       # adapter only, never the base
            tokenizer.save_pretrained(str(directory))
            write_json(Path(directory) / "info.json", info)
    return _commit_checkpoint(out_dir, write, name)


def checkpoint_info(checkpoint_dir) -> dict:
    path = Path(checkpoint_dir) / "info.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def is_adapter_checkpoint(checkpoint_dir) -> bool:
    return (Path(checkpoint_dir) / ADAPTER_CONFIG).exists()


def load_weights_into(model, checkpoint_dir) -> None:
    """Overwrite every weight of an already-built full model from a checkpoint."""
    from safetensors.torch import load_file
    state = load_file(str(Path(checkpoint_dir) / WEIGHTS_FILE))
    missing, unexpected = model.load_state_dict(state, strict=False)
    tied_ok = {"lm_head.weight"} if hex_tokens.embeddings_tied(model) else set()
    if set(missing) - tied_ok or unexpected:
        raise RuntimeError(f"checkpoint mismatch: missing {missing}, unexpected {unexpected}")


def load_adapter_weights_into(model, checkpoint_dir) -> None:
    """Overwrite the LoRA weights of an already-built PeftModel from a checkpoint."""
    from peft import set_peft_model_state_dict
    from peft.utils import load_peft_weights
    set_peft_model_state_dict(model, load_peft_weights(str(checkpoint_dir)))


def load_trained_weights_into(model, checkpoint_dir) -> None:
    """Reload the trained part of a checkpoint into the model that trained it.

    A full checkpoint overwrites every weight; an adapter checkpoint only the
    adapter. The base stays exactly as it was during training (for qlora: 4-bit).
    """
    if is_adapter_checkpoint(checkpoint_dir):
        load_adapter_weights_into(model, checkpoint_dir)
    else:
        load_weights_into(model, checkpoint_dir)


def load_base_model(path_or_id: str, dtype: torch.dtype, device, quantization=None):
    """Base model for an adapter: plain (bf16/fp32), or 4-bit NF4 for qlora."""
    if quantization is None:
        return load_model(path_or_id, dtype, device)
    if quantization != "nf4":
        raise ValueError(f"unknown quantization {quantization!r}")
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    kwargs = {"quantization_config": quantization_config, "device_map": {"": torch.device(device)}}
    try:
        return AutoModelForCausalLM.from_pretrained(path_or_id, dtype=dtype, **kwargs)
    except TypeError:                       # transformers < 4.56 only knows torch_dtype
        return AutoModelForCausalLM.from_pretrained(path_or_id, torch_dtype=dtype, **kwargs)


def adapter_base_model(checkpoint_dir) -> str:
    """The base model an adapter checkpoint names (our info.json, else peft's)."""
    info = checkpoint_info(checkpoint_dir)
    if info.get("base_model"):
        return info["base_model"]
    path = Path(checkpoint_dir) / ADAPTER_CONFIG
    base = json.loads(path.read_text(encoding="utf-8")).get("base_model_name_or_path")
    if not base:
        raise ValueError(f"{path} names no base model; info.json has no 'base_model' either")
    return base


def load_checkpoint(checkpoint_dir, device, dtype: torch.dtype = torch.bfloat16) -> tuple:
    """(model, tokenizer, vocab) from a directory written by save_checkpoint.

    An adapter checkpoint loads its named base model, quantised exactly as its
    own info.json records, and attaches the adapter. The adapter is never merged
    into the base (merging into a 4-bit base is not supported and would change
    what was trained).
    """
    tokenizer = load_tokenizer(str(checkpoint_dir))
    if is_adapter_checkpoint(checkpoint_dir):
        from peft import PeftModel
        info = checkpoint_info(checkpoint_dir)
        base = load_base_model(adapter_base_model(checkpoint_dir), dtype, device,
                               info.get("quantization"))
        # the adapter holds no embeddings: give the fresh base the same hex rows training started from
        hex_tokens.init_hex_embeddings(base, tokenizer, hex_tokens.hex_vocab(tokenizer))
        model = PeftModel.from_pretrained(base, str(checkpoint_dir))
    else:
        model = load_model(str(checkpoint_dir), dtype, device)
    return model, tokenizer, hex_tokens.hex_vocab(tokenizer)


# --------------------------------------------------------------------------
# Environment facts and the scorer
# --------------------------------------------------------------------------

def gpu_name(device) -> Optional[str]:
    return torch.cuda.get_device_name(device) if torch.device(device).type == "cuda" else None


def gpu_memory(device) -> dict:
    """Current and peak allocated bytes, plus the card's total (zeros off CUDA)."""
    if torch.device(device).type != "cuda":
        return {"now": 0, "peak": 0, "total": 0}
    return {"now": torch.cuda.memory_allocated(device),
            "peak": torch.cuda.max_memory_allocated(device),
            "total": torch.cuda.mem_get_info(device)[1]}


def versions() -> dict:
    import transformers
    return {"torch": torch.__version__, "transformers": transformers.__version__}


def git_commit() -> Optional[str]:
    """HEAD of the code's repository; on a machine holding only an rsync copy,
    the content of <repo>/GIT_COMMIT written before copying (see README)."""
    import subprocess
    try:
        p = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"],
                           capture_output=True, text=True, timeout=10)
        if p.returncode == 0 and p.stdout.strip():
            return p.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    stamp = REPO / "GIT_COMMIT"
    return stamp.read_text().strip() or None if stamp.exists() else None


def scorer():
    """The scorer module (scripts/minelf/score.py), imported on first use."""
    import score
    return score


RATES = ("value_correct", "exact", "runs", "well_formed")


def rates_line(metrics: dict) -> str:
    return " | ".join(f"{k} {metrics[k]:.4f}" for k in RATES)
