#!/usr/bin/env python3
"""Unit tests for tokens.py, core.py and the pure parts of train.py.

Inference only: no optimizer is created and no weight is updated (the dry-run
test replaces AdamW by a stand-in that does nothing). Data comes from a tiny
synthetic data directory built in a temp folder, never from dataset/.

    python scripts/minelf/test_train.py
    MINELF_TEST_MODEL=<dir with a Qwen3 tokenizer> python scripts/minelf/test_train.py

Tests that need a real Qwen3 tokenizer are skipped when the directory is absent.
The model in these tests is a tiny randomly initialised Qwen3 (no download).
"""
import contextlib
import importlib.util
import io
import json
import os
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core  # noqa: E402
import elf  # noqa: E402
import tokens as hex_tokens  # noqa: E402
import train  # noqa: E402
from test_score import code_for, make_ref  # noqa: E402

MODEL_DIR = os.environ.get("MINELF_TEST_MODEL",
                           "models/base/qwen3-0.6b")
HAVE_TOKENIZER = (Path(MODEL_DIR) / "tokenizer.json").exists()
HAVE_PEFT = importlib.util.find_spec("peft") is not None
HAVE_BNB = importlib.util.find_spec("bitsandbytes") is not None
RETURNS_42 = elf.to_hex(elf.build(bytes.fromhex("9308d0051305a00273000000")))


def tokenizer_with_hex():
    tok = core.load_tokenizer(MODEL_DIR)
    return tok, hex_tokens.add_hex_tokens(tok)


def tiny_model(tied: bool, rows: int = 151936):
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=rows, hidden_size=16, intermediate_size=32,
                      num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                      head_dim=8, tie_word_embeddings=tied)
    return Qwen3ForCausalLM(cfg).eval()


def tiny_base_dir(directory: Path, tok, vocab) -> Path:
    """A tiny random Qwen3 on disk, so an adapter can name it as its base."""
    model = tiny_model(tied=False)
    hex_tokens.init_hex_embeddings(model, tok, vocab)
    model.config._name_or_path = str(directory)
    model.save_pretrained(directory)
    tok.save_pretrained(directory)
    return directory


class HexVocabTest(unittest.TestCase):
    vocab = hex_tokens.HexVocab(tuple(range(500, 516)))

    def test_round_trip(self):
        for text in ("", "0", elf.HEX_ALPHABET, RETURNS_42):
            self.assertEqual(self.vocab.decode(self.vocab.encode(text)), text)
        self.assertEqual(self.vocab.encode("0f"), [500, 515])

    def test_rejects_anything_else(self):
        for bad in ("A", "g", " ", "0x"):
            self.assertRaises(ValueError, self.vocab.encode, bad)
        self.assertRaises(ValueError, self.vocab.decode, [499])


@unittest.skipUnless(HAVE_TOKENIZER, f"no tokenizer at {MODEL_DIR}")
class TokenizerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok, cls.vocab = tokenizer_with_hex()

    def test_sixteen_new_single_tokens(self):
        base = core.load_tokenizer(MODEL_DIR)
        self.assertEqual(len(self.tok), len(base) + 16)
        self.assertTrue(all(i >= len(base) for i in self.vocab.ids))
        for name, i in zip(hex_tokens.HEX_TOKENS, self.vocab.ids):
            self.assertEqual(self.tok.encode(name, add_special_tokens=False), [i])

    def test_adding_twice_changes_nothing(self):
        n = len(self.tok)
        self.assertEqual(hex_tokens.add_hex_tokens(self.tok), self.vocab)
        self.assertEqual(len(self.tok), n)

    def test_round_trip_through_the_tokenizer(self):
        ids = self.vocab.encode(RETURNS_42)
        self.assertEqual(len(ids), len(RETURNS_42))
        self.assertEqual(self.vocab.decode(ids), RETURNS_42)
        self.assertEqual(self.tok.convert_ids_to_tokens(ids[:2]), ["<|hex_7|>", "<|hex_f|>"])

    def test_plain_text_does_not_use_hex_tokens(self):
        ids = self.tok.encode("Write a program that returns 42, 0xdeadbeef", add_special_tokens=False)
        self.assertFalse(set(ids) & set(self.vocab.ids))

    def test_embeddings_start_from_the_characters(self):
        for tied in (True, False):
            model = tiny_model(tied)
            before = model.get_input_embeddings().weight.detach().clone()
            head_before = model.get_output_embeddings().weight.detach().clone()
            report = hex_tokens.init_hex_embeddings(model, self.tok, self.vocab)
            self.assertEqual(report["tied"], tied)
            self.assertEqual(hex_tokens.embeddings_tied(model), tied)
            self.assertFalse(report["resized"])
            src, dst = list(hex_tokens.source_ids(self.tok)), list(self.vocab.ids)
            for w, old in ((model.get_input_embeddings().weight, before),
                           (model.get_output_embeddings().weight, head_before)):
                self.assertTrue(torch.equal(w[dst], old[src]))
                untouched = torch.ones(len(old), dtype=torch.bool)
                untouched[dst] = False
                self.assertTrue(torch.equal(w[untouched], old[untouched]))

    def test_embeddings_grow_when_the_tokenizer_does_not_fit(self):
        model = tiny_model(tied=False, rows=len(self.tok) - 16)
        report = hex_tokens.init_hex_embeddings(model, self.tok, self.vocab)
        self.assertTrue(report["resized"])
        for layer in (model.get_input_embeddings(), model.get_output_embeddings()):
            self.assertEqual(layer.weight.shape[0], len(self.tok))
            self.assertTrue(torch.equal(layer.weight[list(self.vocab.ids)],
                                        layer.weight[list(hex_tokens.source_ids(self.tok))]))

    # ---- prompt and label mask -------------------------------------------------

    def test_prompt_has_no_thinking_block(self):
        text = core.render_prompt(self.tok, "Write a program that returns 42")
        self.assertEqual(text, "<|im_start|>user\nWrite a program that returns 42<|im_end|>\n"
                               "<|im_start|>assistant\n")
        self.assertNotIn("think", text)

    def test_end_token_is_the_end_of_turn(self):
        self.assertEqual(self.tok.convert_ids_to_tokens(core.end_token_id(self.tok)), "<|im_end|>")

    def test_only_hex_and_end_tokens_carry_loss(self):
        rows = [{"prompt": "Write a program that returns 42", "target_hex": RETURNS_42},
                {"prompt": "Return 7 please, in a rather longer phrasing", "target_hex": RETURNS_42[:20]}]
        end = core.end_token_id(self.tok)
        examples = core.build_examples(self.tok, self.vocab, rows)
        for row, ex in zip(rows, examples):
            n_target = len(row["target_hex"]) + 1
            prompt_ids = core.encode_prompts(self.tok, [row["prompt"]])[0]
            self.assertEqual(ex.input_ids[:-n_target], prompt_ids)
            self.assertEqual(ex.labels[:-n_target], [core.IGNORE] * len(prompt_ids))
            self.assertEqual(ex.labels[-n_target:], ex.input_ids[-n_target:])
            self.assertEqual(self.vocab.decode(ex.labels[-n_target:-1]), row["target_hex"])
            self.assertEqual(ex.labels[-1], end)
            self.assertEqual(ex.input_ids.count(end), 2)        # user turn, assistant turn
        batch = core.collate(examples, core.pad_id_of(self.tok))
        labelled = batch["labels"][batch["labels"] != core.IGNORE].tolist()
        self.assertEqual(set(labelled) - set(self.vocab.ids), {end})
        self.assertEqual(len(labelled), sum(len(r["target_hex"]) + 1 for r in rows))
        self.assertTrue(((batch["labels"] != core.IGNORE) <= batch["attention_mask"].bool()).all())
        self.assertEqual(batch["attention_mask"].sum().item(), sum(len(e.input_ids) for e in examples))

    def test_checkpoint_round_trip(self):
        model = tiny_model(tied=False)
        hex_tokens.init_hex_embeddings(model, self.tok, self.vocab)
        with tempfile.TemporaryDirectory() as tmp:
            for step in (1, 2):                                   # second save overwrites
                path = core.save_checkpoint(model, self.tok, tmp, {"step": step})
            self.assertEqual(sorted(p.name for p in Path(tmp).iterdir()), ["best"])
            loaded, tok, vocab = core.load_checkpoint(path, "cpu")
            self.assertEqual(vocab, self.vocab)
            self.assertEqual(next(loaded.parameters()).dtype, torch.bfloat16)
            for (k, a), (_, b) in zip(model.state_dict().items(), loaded.state_dict().items()):
                self.assertTrue(torch.equal(a.to(torch.bfloat16), b), k)
            core.load_weights_into(model, path)


@unittest.skipUnless(HAVE_TOKENIZER and HAVE_PEFT,
                     f"no tokenizer at {MODEL_DIR} or peft is not installed")
class AdapterCheckpointTest(unittest.TestCase):
    """lora and qlora: save only the adapter, reload through core.load_checkpoint,
    and predict exactly as before saving."""

    @classmethod
    def setUpClass(cls):
        cls.tok, cls.vocab = tokenizer_with_hex()

    def round_trip(self, method: str, device: str):
        tmp = Path(tempfile.mkdtemp(prefix=f"minelf-{method}-"))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        base_dir = tiny_base_dir(tmp / "base", self.tok, self.vocab)
        cfg = train.Config(model=str(base_dir), method=method, run_name="t",
                           out=str(tmp / "out"), device=device, eval_n=8,
                           batch=2, accum=2, gen_batch=2, max_new_tokens=340)
        env = train.setup(cfg)
        model = env["model"]
        torch.manual_seed(0)
        with torch.no_grad():                       # a non-zero adapter, so it changes the output
            for p in model.parameters():
                if p.requires_grad:
                    p.copy_(torch.randn_like(p) * 0.05)
        rows = [{"id": "a", "prompt": "Write a program that returns 42"},
                {"id": "b", "prompt": "Return 7 please, in a rather longer phrasing"}]
        before = core.predict(model, env["tokenizer"], env["vocab"], rows,
                              batch_size=2, max_new_tokens=12, label=f"{method} before")
        path = core.save_checkpoint(model, env["tokenizer"], cfg.out,
                                    train.checkpoint_info(cfg, {"step": 1}), method)
        self.assertTrue(core.is_adapter_checkpoint(path))
        self.assertFalse((path / core.WEIGHTS_FILE).exists())   # no copy of the base
        self.assertEqual(core.checkpoint_info(path)["quantization"],
                         train.METHODS[method].quantization)
        self.assertEqual(core.checkpoint_info(path)["base_model"], str(base_dir))

        loaded, tok, vocab = core.load_checkpoint(path, torch.device(device))
        after = core.predict(loaded, tok, vocab, rows, batch_size=2, max_new_tokens=12,
                             label=f"{method} after")
        self.assertEqual([(p["output"], p["stopped"]) for p in before],
                         [(p["output"], p["stopped"]) for p in after])
        self.assertTrue(any(p["output"] for p in before))       # not a trivial empty answer

        with torch.no_grad():                                   # the final-test reload path
            for p in model.parameters():
                if p.requires_grad:
                    p.zero_()
        core.load_trained_weights_into(model, path)
        again = core.predict(model, env["tokenizer"], env["vocab"], rows,
                             batch_size=2, max_new_tokens=12, label=f"{method} reloaded")
        self.assertEqual([(p["output"], p["stopped"]) for p in before],
                         [(p["output"], p["stopped"]) for p in again])

    def test_lora_checkpoint_round_trip(self):
        self.round_trip("lora", "cpu")

    @unittest.skipUnless(HAVE_BNB and torch.cuda.is_available(),
                         "4-bit bitsandbytes needs a CUDA GPU")
    def test_qlora_checkpoint_round_trip(self):
        self.round_trip("qlora", "cuda")


@unittest.skipUnless(HAVE_TOKENIZER and HAVE_PEFT,
                     f"no tokenizer at {MODEL_DIR} or peft is not installed")
class LocalSmallModelAdapterTest(unittest.TestCase):
    """The same round trip on the local Qwen3-0.6B base named in the brief."""

    def round_trip(self, method: str, device: str):
        tmp = Path(tempfile.mkdtemp(prefix=f"minelf-0.6b-{method}-"))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        cfg = train.Config(model=MODEL_DIR, method=method, run_name="t",
                           out=str(tmp / "out"), device=device, eval_n=8,
                           batch=2, accum=2, gen_batch=2, max_new_tokens=340)
        env = train.setup(cfg)
        rows = [{"id": "a", "prompt": "Write a program that returns 42"},
                {"id": "b", "prompt": "Return 7 please, in a rather longer phrasing"}]
        before = core.predict(env["model"], env["tokenizer"], env["vocab"], rows,
                              batch_size=2, max_new_tokens=8, label=f"0.6b {method} before")
        path = core.save_checkpoint(env["model"], env["tokenizer"], cfg.out,
                                    train.checkpoint_info(cfg, {"step": 1}), method)
        loaded, tok, vocab = core.load_checkpoint(path, torch.device(device))
        after = core.predict(loaded, tok, vocab, rows, batch_size=2, max_new_tokens=8,
                             label=f"0.6b {method} after")
        self.assertEqual([(p["output"], p["stopped"]) for p in before],
                         [(p["output"], p["stopped"]) for p in after])

    def test_lora_on_the_local_base(self):
        self.round_trip("lora", "cpu")

    @unittest.skipUnless(HAVE_BNB and torch.cuda.is_available(),
                         "4-bit bitsandbytes needs a CUDA GPU")
    def test_qlora_on_the_local_base(self):
        self.round_trip("qlora", "cuda")


class Adversary(torch.nn.Module):
    """Fake model that puts huge logits on tokens generation must never pick."""

    def __init__(self, vocab_size, allowed, end_id, end_after=None):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1))
        self.vocab_size, self.allowed, self.end_id, self.end_after = vocab_size, allowed, end_id, end_after
        self.calls = 0

    def forward(self, input_ids, attention_mask, past_key_values=None, use_cache=True):
        self.calls += 1
        g = torch.Generator().manual_seed(self.calls)
        logits = torch.randn(input_ids.shape[0], input_ids.shape[1], self.vocab_size, generator=g)
        forbidden = torch.ones(self.vocab_size, dtype=torch.bool)
        forbidden[self.allowed] = False
        logits[..., forbidden] += 1e6
        logits[0, -1, 0] = float("nan") if self.calls % 3 == 0 else float("inf")
        logits[..., self.end_id] = -1e6
        if self.end_after is not None:
            for row, after in enumerate(self.end_after):
                if after is not None and self.calls > after:
                    logits[row, -1, self.end_id] = 1e3
        return types.SimpleNamespace(logits=logits, past_key_values=self.calls)


class ConstrainedGenerationTest(unittest.TestCase):
    vocab = hex_tokens.HexVocab(tuple(range(40, 56)))
    end_id, pad_id, size = 7, 3, 64
    prompts = [[1, 2, 5], [9], [4, 4, 4, 4, 4]]

    def generate(self, model, limit):
        allowed = core.allowed_ids(self.vocab, self.end_id)
        return core.generate_batch(model, self.prompts, allowed, self.end_id, self.pad_id, limit)

    def test_only_the_17_allowed_tokens_can_be_emitted(self):
        allowed = core.allowed_ids(self.vocab, self.end_id)
        self.assertEqual(len(set(allowed.tolist())), 17)
        model = Adversary(self.size, allowed, self.end_id)
        gens = self.generate(model, 50)
        for g in gens:
            self.assertEqual(len(g.ids), 50)
            self.assertFalse(g.stopped)
            self.assertLessEqual(set(g.ids), set(self.vocab.ids))
            self.vocab.decode(g.ids)                               # raises on a foreign id
        self.assertEqual(model.calls, 50)

    def test_stops_per_row_and_respects_the_limit(self):
        allowed = core.allowed_ids(self.vocab, self.end_id)
        model = Adversary(self.size, allowed, self.end_id, end_after=[4, None, 9])
        a, b, c = self.generate(model, 20)
        self.assertEqual((len(a.ids), a.stopped), (4, True))
        self.assertEqual((len(b.ids), b.stopped), (20, False))
        self.assertEqual((len(c.ids), c.stopped), (9, True))
        self.assertNotIn(self.end_id, a.ids + b.ids + c.ids)
        self.assertLessEqual(a.ms, c.ms)
        self.assertLessEqual(c.ms, b.ms)

    def test_stops_early_when_every_row_has_stopped(self):
        allowed = core.allowed_ids(self.vocab, self.end_id)
        model = Adversary(self.size, allowed, self.end_id, end_after=[2, 3, 1])
        self.assertTrue(all(g.stopped for g in self.generate(model, 20)))
        self.assertEqual(model.calls, 4)

    def test_min_new_tokens_ignores_the_end_token(self):
        """Measurement path: the batch runs to the limit even when the model
        would stop at once; the forced end tokens are not recorded."""
        allowed = core.allowed_ids(self.vocab, self.end_id)
        model = Adversary(self.size, allowed, self.end_id, end_after=[2, None, 1])
        gens = core.generate_batch(model, self.prompts, allowed, self.end_id, self.pad_id,
                                   8, min_new_tokens=8)
        self.assertEqual(model.calls, 8)
        self.assertTrue(all(g.n_tokens == 8 and not g.stopped for g in gens))
        self.assertEqual([len(g.ids) for g in gens], [2, 8, 1])
        self.assertNotIn(self.end_id, [t for g in gens for t in g.ids])
        # After the forced prefix the end token works as usual.
        model = Adversary(self.size, allowed, self.end_id, end_after=[2, None, 1])
        a, b, c = core.generate_batch(model, self.prompts, allowed, self.end_id, self.pad_id,
                                      20, min_new_tokens=2)
        self.assertEqual((len(a.ids), a.stopped), (2, True))
        self.assertEqual((len(b.ids), b.stopped), (20, False))
        self.assertEqual((len(c.ids), c.stopped), (1, True))

    def test_left_padding(self):
        ids, mask = core.left_pad(self.prompts, self.pad_id)
        self.assertEqual(ids.tolist(), [[3, 3, 1, 2, 5], [3, 3, 3, 3, 9], [4, 4, 4, 4, 4]])
        self.assertEqual(mask.tolist(), [[0, 0, 1, 1, 1], [0, 0, 0, 0, 1], [1, 1, 1, 1, 1]])

    def test_real_architecture_batched_equals_single(self):
        """Tiny random Qwen3: padding and the cache must not change the output."""
        model = tiny_model(tied=False, rows=self.size)
        allowed = core.allowed_ids(self.vocab, self.end_id)
        together = core.generate_batch(model, self.prompts, allowed, self.end_id, self.pad_id, 12)
        for prompt, g in zip(self.prompts, together):
            alone = core.generate_batch(model, [prompt], allowed, self.end_id, self.pad_id, 12)[0]
            self.assertEqual((alone.ids, alone.stopped), (g.ids, g.stopped))
            self.assertLessEqual(set(g.ids), set(self.vocab.ids))


class LossAndScheduleTest(unittest.TestCase):
    def test_masked_loss_ignores_unlabelled_positions(self):
        torch.manual_seed(0)
        logits = torch.randn(2, 5, 11)
        labels = torch.tensor([[-100, -100, 4, 6, 2], [-100, 3, 2, -100, -100]])
        loss = core.masked_loss(logits, labels)
        changed = logits.clone()
        changed[0, 0] += 5.0            # predicts position 1, unlabelled
        changed[1, 2:] -= 3.0           # predict unlabelled or nothing
        changed[0, 4] += 9.0            # last position predicts nothing
        self.assertTrue(torch.equal(loss, core.masked_loss(changed, labels)))
        picked = torch.stack([logits[0, 1], logits[0, 2], logits[0, 3], logits[1, 0], logits[1, 1]])
        expected = torch.nn.functional.cross_entropy(picked, torch.tensor([4, 6, 2, 3, 2]))
        self.assertAlmostEqual(loss.item(), expected.item(), places=6)

    def test_training_loss_equals_the_reference_loss(self):
        model = tiny_model(tied=False, rows=64)
        batch = {"input_ids": torch.tensor([[5, 6, 7, 8, 9], [1, 2, 3, 0, 0]]),
                 "attention_mask": torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]]),
                 "labels": torch.tensor([[-100, -100, 7, 8, 9], [-100, 2, 3, -100, -100]])}
        with torch.no_grad():
            logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
            self.assertAlmostEqual(train.forward_loss(model, batch, torch.device("cpu")).item(),
                                   core.masked_loss(logits, batch["labels"]).item(), places=5)

    def test_schedule(self):
        f = [train.lr_factor(s, 1000, 30) for s in range(1000)]
        self.assertAlmostEqual(f[0], 1 / 30)
        self.assertAlmostEqual(f[29], 1.0)
        self.assertAlmostEqual(f[30], 1.0)
        self.assertTrue(all(a >= b for a, b in zip(f[30:], f[31:])))
        self.assertLess(f[-1], 1e-4)
        self.assertAlmostEqual(f[515], 0.5, places=6)

    def test_plan_steps_defaults(self):
        plan = train.plan_steps(100_000, train.Config())
        self.assertEqual(plan, {"passes_per_epoch": 50000, "total": 7812, "warmup": 234})

    def test_defaults_of_the_functions_run(self):
        cfg = train.Config()
        got = {k: getattr(cfg, k) for k in ("batch", "accum", "lr", "epochs", "seed", "weight_decay", "warmup",
                                            "clip", "eval_every", "eval_n", "patience", "param_dtype",
                                            "max_new_tokens", "train_file", "probe", "dry_peak_limit_gib")}
        self.assertEqual(got, {"batch": 2, "accum": 32, "lr": 1e-5, "epochs": 5.0, "seed": 1,
                               "weight_decay": 0.01, "warmup": 0.03, "clip": 1.0, "eval_every": 500,
                               "eval_n": 500, "patience": 5, "param_dtype": "fp32",
                               "max_new_tokens": 1024, "train_file": "train_100k.jsonl", "probe": True,
                               "dry_peak_limit_gib": 165.0})
        self.assertEqual(Path(cfg.data_dir), core.REPO / "dataset" / "processed" / "func")
        self.assertEqual(core.MAX_NEW_TOKENS, 1024)
        self.assertEqual(train.parse_args([]), cfg)
        self.assertFalse(train.parse_args(["--no-probe"]).probe)
        self.assertTrue(train.parse_args(["--probe"]).probe)

    def test_method_defaults_and_an_explicit_lr_wins(self):
        self.assertEqual(train.parse_args(["--method", "full"]).lr, 1e-5)
        self.assertEqual(train.parse_args(["--method", "full"]).param_dtype, "fp32")
        for method in ("lora", "qlora"):
            cfg = train.parse_args(["--method", method])
            self.assertEqual(cfg.lr, 1e-4)
            self.assertEqual(cfg.param_dtype, "bf16")
            self.assertEqual(train.parse_args(["--method", method, "--lr", "1e-5"]).lr, 1e-5)
            self.assertEqual(train.parse_args(["--method", method, "--param-dtype", "fp32"]).param_dtype,
                             "fp32")
        self.assertEqual(train.lora_target_list(train.Config()),
                         ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])

    def test_projection(self):
        cfg = train.Config(eval_every=500, gen_batch=64)
        p = train.projection(7773, cfg, step_s=10.0, gen_batch_s=30.0, n_eval=500,
                             n_tests=[2000, 2000, 2000, 2000], n_probes=[200])
        # 8 validation batches + 4 probe batches per evaluation; each test file
        # is padded to its own 32 batches.
        self.assertEqual(p, {"train_s": 77730.0, "eval_s": 16 * (8 + 4) * 30.0,
                             "test_s": 4 * 32 * 30.0,
                             "total_s": 77730.0 + 5760.0 + 3840.0})
        without_probe = train.projection(7773, cfg, 10.0, 30.0, 500, [8000], [])
        self.assertEqual(without_probe["eval_s"], 16 * 8 * 30.0)
        self.assertEqual(without_probe["test_s"], 125 * 30.0)

    def test_dry_run_gate_and_longest_rows_first(self):
        cfg = train.Config(batch=2, accum=32, dry_steps=3, dry_peak_limit_gib=165.0)
        rows = [{"prompt": "p" * n, "target_hex": "ab" * m}
                for n, m in ((1, 1), (5, 5), (3, 3), (4, 4), (2, 2))]
        # Real token counts deliberately disagree with the character counts:
        # rows 0 and 2 are the longest examples, not rows 1 and 3.
        examples = [core.Example(list(range(n)), []) for n in (9, 1, 7, 2, 5)]
        picked = train.dry_run_training_rows(cfg, rows, examples)
        self.assertEqual(picked[:2], [rows[2], rows[0]])   # the first pass is the worst case
        self.assertEqual(picked[2:], rows)                 # then the file order
        self.assertEqual(len(train.dry_run_training_rows(
            train.Config(batch=2, accum=32, dry_steps=0), rows, examples)), 0)
        with self.assertRaises(ValueError):
            train.dry_run_training_rows(cfg, rows, examples[:2])
        ok, line = train.dry_run_gate(cfg, 165 * 2**30)
        self.assertTrue(ok)
        self.assertIn("165 GiB", line)
        self.assertIn("<=", line)
        ok, line = train.dry_run_gate(cfg, 165 * 2**30 + 1)
        self.assertFalse(ok)
        self.assertIn("> 165 GiB", line)

    def test_measurement_report_has_the_gate(self):
        cfg = train.Config(dry_peak_limit_gib=165.0)
        data = train.Data([], [], {}, {})
        measured = {"train_peak": 166 * 2**30, "eval_peak": 0, "step_s": 1.0,
                    "tokens_per_s": 1.0, "gen_batch_s": 1.0, "gen_rows": 1, "gen_tokens": 1}
        env = {"model": tiny_model(tied=False, rows=64)}
        text = train.measurement_report(cfg, data, measured, 0, [], [], env)
        self.assertIn("dry-run gate", text)
        self.assertIn("FAIL", text)
        measured["train_peak"] = 165 * 2**30
        self.assertIn("PASS", train.measurement_report(cfg, data, measured, 0, [], [], env))

    def test_eval_verdict(self):
        v = train.eval_verdict
        self.assertEqual(v([0.0], 5), (True, None))
        self.assertEqual(v([0.2, 0.2], 5), (False, None))
        self.assertEqual(v([0.2, 0.5], 5), (True, None))
        self.assertEqual(v([0.5, 0.4, 0.4], 2)[0], False)
        self.assertIn("no improvement", v([0.5, 0.4, 0.4], 2)[1])
        self.assertIsNone(v([0.5, 0.4, 0.4], 3)[1])
        self.assertEqual(v([0.9, 1.0], 5), (True, None))
        self.assertEqual(v([0.9, 1.0, 1.0], 5)[0], False)
        self.assertIn("two consecutive", v([0.9, 1.0, 1.0], 5)[1])
        self.assertIsNone(v([1.0, 0.99], 5)[1])

    def test_new_flag_defaults_and_parsing(self):
        cfg = train.Config()
        self.assertTrue(cfg.early_stop)
        self.assertEqual(cfg.keep, "best")
        parsed = train.parse_args(["--no-early-stop", "--keep", "final"])
        self.assertFalse(parsed.early_stop)
        self.assertEqual(parsed.keep, "final")
        self.assertTrue(train.parse_args(["--early-stop"]).early_stop)
        self.assertEqual(train.parse_args(["--keep", "best"]).keep, "best")

    def test_shape_counts_call_counts_and_old_shapes(self):
        rows = [{"shape": "2"}, {"shape": "1"}, {"shape": "L"}, {"shape": "B"},
                {"shape": 3}, {"shape": "1"}, {"shape": "3"}, {}]
        counts = train.shape_counts(rows)
        self.assertEqual(list(counts), ["1", "2", 3, "3", "B", "L"])
        self.assertEqual(counts["1"], 2)
        self.assertEqual(counts["3"], 1)          # the string and the int stay apart
        self.assertEqual(counts[3], 1)
        line = train.shape_value_line({"by_shape": {
            "1": {"n": 4, "value_correct": 1.0}, "2": {"n": 3, "value_correct": 0.5},
            "L": {"n": 2, "value_correct": 0.25}}})
        self.assertEqual(line, "1 1.0000 (n=4) | 2 0.5000 (n=3) | L 0.2500 (n=2)")
        self.assertIsNone(train.shape_value_line({}))

    def test_token_stats_prompt_target_and_total(self):
        examples = [core.Example([1, 2, 3, 4], [core.IGNORE, core.IGNORE, 5, 6]),
                    core.Example([1, 2, 3], [core.IGNORE, 7, 8])]
        stats = train.token_stats(examples)
        self.assertEqual(stats["n"], 2)
        self.assertEqual(stats["prompt"], {"mean": 1.5, "max": 2})
        self.assertEqual(stats["target"], {"mean": 2.0, "max": 2})
        self.assertEqual(stats["total"], {"mean": 3.5, "max": 4})
        self.assertEqual(train.token_stats([])["total"], {"mean": 0.0, "max": 0})

    def test_param_groups_cover_every_weight_once(self):
        model = tiny_model(tied=False, rows=64)
        decay, plain = train.param_groups(model, 0.01)
        self.assertEqual(decay["weight_decay"], 0.01)
        self.assertEqual(plain["weight_decay"], 0.0)
        ids = [id(p) for g in (decay, plain) for p in g["params"]]
        self.assertEqual(sorted(ids), sorted(id(p) for p in model.parameters()))
        names = {id(p): n for n, p in model.named_parameters()}
        plain_names = {names[id(p)] for p in plain["params"]}
        self.assertIn("model.embed_tokens.weight", plain_names)
        self.assertIn("lm_head.weight", plain_names)
        self.assertTrue(all("norm" in n for n in plain_names - {"model.embed_tokens.weight", "lm_head.weight"}))
        self.assertTrue(all("proj" in names[id(p)] for p in decay["params"]))

    def test_batches_cover_each_epoch_and_reshuffle(self):
        cfg = train.Config(batch=4, seed=1)
        examples = [core.Example([i], [i]) for i in range(10)]
        stream = train.batches(examples, cfg, pad_id=0)
        seen = [next(stream) for _ in range(6)]
        first = [x for e, b in seen[:3] for x in b["input_ids"].flatten().tolist()]
        second = [x for e, b in seen[3:] for x in b["input_ids"].flatten().tolist()]
        self.assertEqual([e for e, _ in seen], [0, 0, 0, 1, 1, 1])
        self.assertEqual(sorted(first), list(range(10)))
        self.assertEqual(sorted(second), list(range(10)))
        self.assertNotEqual(first, second)


# --------------------------------------------------------------------------
# Data directory: test files from the manifest, validation from the training tail
# --------------------------------------------------------------------------

DIGITS_SPLITS = ("test_random_in_range", "test_by_length", "test_longer", "test_unseen_phrasings")


def rows_for(prefix: str, values) -> list:
    return [make_ref(v, code_for(v), prefix=prefix) for v in values]


def expr_row_for(value: int, shape: str, prefix: str = "expr") -> dict:
    """One row with every field of the expressions-run format.

    The target is a valid ELF that exits with `value`; the shape/ops metadata
    is what these trainer tests exercise.
    """
    builders = {
        "L": lambda v: ([v], "", "L", str(v)),
        "B": lambda v: ([v // 2, v - v // 2], "+", "B:+", f"{v // 2} + {v - v // 2}"),
        "LN": lambda v: ([v // 2, v - v // 2, 1], "+*", "LN:+*",
                         f"({v // 2} + {v - v // 2}) * 1"),
        "RN": lambda v: ([1, v // 2, v - v // 2], "+*", "RN:+*",
                         f"1 * ({v // 2} + {v - v // 2})"),
    }
    operands, ops, combo, text = builders[shape](value)
    code = code_for(value)
    return {"id": f"{prefix}-{shape}-{value}", "task": "expr",
            "prompt": f"Write a program that returns {text}", "value": value,
            "target_hex": elf.to_hex(elf.build(code)), "code_hex": code.hex(),
            "digits": max(len(str(abs(o))) for o in operands), "phrasing": 0,
            "shape": shape, "ops": ops, "combo": combo, "operands": operands,
            "expr": text, "held_out_combo": False}


def expr_rows_for(prefix: str, values) -> list:
    shapes = ("L", "B", "LN", "RN")
    return [expr_row_for(v, shapes[i % len(shapes)], prefix) for i, v in enumerate(values)]


def make_data_dir(directory, splits=DIGITS_SPLITS, manifest="test_splits", n_train=40, n_test=6,
                  probes=(), probe_manifest="probe_splits", row_maker=rows_for) -> dict:
    """A tiny data directory in the format of dataset/processed/digits or expr.

    Returns {file stem: rows}. Values are distinct across all files. `manifest`
    is the key the test file names are stored under; None writes no manifest.
    `probes` names probe files, listed under `probe_manifest` when non-empty.
    """
    files = {"train_100k": row_maker("train", range(n_train)),
             **{split: row_maker(split, range(1000 * i, 1000 * i + n_test))
                for i, split in enumerate(splits, 1)}}
    probe_rows = {split: row_maker(split, range(5000 + 1000 * j, 5000 + 1000 * j + 4))
                  for j, split in enumerate(probes)}
    for stem, rows in {**files, **probe_rows}.items():
        core.write_jsonl(Path(directory) / f"{stem}.jsonl", rows)
    if manifest is not None:
        body = {"task": "expr" if row_maker is expr_rows_for else "returns_digits",
                manifest: list(splits)}
        if probes:
            body[probe_manifest] = list(probes)
        core.write_json(Path(directory) / core.MANIFEST, body)
    return {**files, **probe_rows}


class DataTest(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="minelf-data-"))
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)
        self.data_dir, self.out = self.dir / "data", self.dir / "out" / "run"
        self.data_dir.mkdir()

    def cfg(self, **kw) -> train.Config:
        return train.Config(**{"data_dir": str(self.data_dir), "out": str(self.out), "run_name": "t",
                               "results": str(self.dir / "runs.jsonl"), "eval_n": 8, "device": "cpu",
                               "max_new_tokens": 340, **kw})

    def test_test_files_come_from_the_manifest(self):
        make_data_dir(self.data_dir)
        self.assertEqual(core.split_names(self.data_dir), DIGITS_SPLITS)
        self.assertEqual(list(train.split_files(self.cfg())), list(DIGITS_SPLITS))
        self.assertEqual(train.split_files(self.cfg())["test_longer"], self.data_dir / "test_longer.jsonl")

    def test_manifest_order_and_file_names_are_respected(self):
        core.write_json(self.data_dir / core.MANIFEST, {"test_splits": ["b.jsonl", "a"]})
        self.assertEqual(core.split_names(self.data_dir), ("b", "a"))

    def test_old_dataset_falls_back_to_the_three_old_names(self):
        old = ("test_unseen_numbers", "test_larger_numbers", "test_unseen_phrasings")
        self.assertEqual(core.split_names(self.data_dir), old)                 # no manifest at all
        make_data_dir(self.data_dir, splits=old, manifest="splits")            # manifest without the key
        self.assertEqual(core.split_names(self.data_dir), old)
        data, problems = train.load_data(self.cfg())
        self.assertEqual((list(data.tests), problems), (list(old), []))

    def test_split_rows_is_head_and_tail(self):
        rows = list(range(10))
        self.assertEqual(train.split_rows(rows, 3), ([0, 1, 2, 3, 4, 5, 6], [7, 8, 9]))
        self.assertEqual(train.split_rows(rows, 0), (rows, []))

    def test_validation_rows_are_exactly_the_tail_of_the_training_file(self):
        files = make_data_dir(self.data_dir)
        data, problems = train.load_data(self.cfg(eval_n=8))
        on_disk = core.read_jsonl(self.data_dir / "train_100k.jsonl")
        self.assertEqual(problems, [])
        self.assertEqual(data.eval_rows, on_disk[-8:])
        self.assertEqual(data.train_rows, on_disk[:-8])
        self.assertEqual(len(data.train_rows) + len(data.eval_rows), len(on_disk))
        test_ids = {r["id"] for split in DIGITS_SPLITS for r in files[split]}
        self.assertEqual(len(test_ids), 4 * 6)
        self.assertFalse(test_ids & {r["id"] for r in data.eval_rows + data.train_rows})

    def test_missing_files_and_bad_eval_n_are_refused(self):
        files = make_data_dir(self.data_dir)
        (self.data_dir / "test_longer.jsonl").unlink()
        data, problems = train.load_data(self.cfg())
        self.assertIsNone(data)
        self.assertIn("test_longer.jsonl", problems[0])
        core.write_jsonl(self.data_dir / "test_longer.jsonl", files["test_longer"])
        for eval_n in (0, 40, 41):
            self.assertIn("--eval-n", train.load_data(self.cfg(eval_n=eval_n))[1][0])

    def test_targets_longer_than_the_limit_are_refused(self):
        files = make_data_dir(self.data_dir)
        longest = max(len(r["target_hex"]) for rows in files.values() for r in rows)
        self.assertEqual(longest, 272 + 16 * 4)                    # test values reach 4 digits
        self.assertEqual(train.load_data(self.cfg(max_new_tokens=longest + 1))[1], [])
        problems = train.load_data(self.cfg(max_new_tokens=longest))[1]
        self.assertEqual(len(problems), 4)                         # the four test files, not the training file
        self.assertTrue(all(f"at least {longest + 1}" in p and "test_" in p for p in problems), problems)
        problems = train.load_data(self.cfg(max_new_tokens=289))[1]
        self.assertEqual(len(problems), 5)
        self.assertIn("train_100k.jsonl: 30 of 40", problems[0])   # values 10..39 have two digits
        self.assertEqual(core.over_limit([{"target_hex": "ab" * 4}, {"prompt": "no target"}], 9), [])
        self.assertEqual(len(core.over_limit([{"target_hex": "ab" * 4}], 8)), 1)

    def test_probe_files_come_from_the_manifest(self):
        make_data_dir(self.data_dir, probes=("probe_new_combinations",))
        self.assertEqual(core.probe_split_names(self.data_dir), ("probe_new_combinations",))
        self.assertEqual(list(train.probe_files(self.cfg())), ["probe_new_combinations"])
        self.assertEqual(train.probe_files(self.cfg(probe=False)), {})
        core.write_json(self.data_dir / core.MANIFEST, {"test_splits": list(DIGITS_SPLITS)})
        self.assertEqual(core.probe_split_names(self.data_dir), ())
        self.assertEqual(train.probe_files(self.cfg()), {})

    def test_probe_files_are_required_and_length_checked(self):
        make_data_dir(self.data_dir, probes=("probe_x",))
        data, problems = train.load_data(self.cfg())
        self.assertEqual(problems, [])
        self.assertEqual(list(data.probes), ["probe_x"])
        (self.data_dir / "probe_x.jsonl").unlink()
        data, problems = train.load_data(self.cfg())
        self.assertIsNone(data)
        self.assertIn("probe_x.jsonl", problems[0])
        core.write_jsonl(self.data_dir / "probe_x.jsonl",
                         [{"id": "p", "prompt": "x", "target_hex": "ab" * 400}])
        problems = train.load_data(self.cfg(max_new_tokens=768))[1]
        self.assertEqual(len(problems), 1)
        self.assertIn("probe_x.jsonl", problems[0])
        # --no-probe: the file is not part of the run at all.
        data, problems = train.load_data(self.cfg(max_new_tokens=768, probe=False))
        self.assertEqual(problems, [])
        self.assertEqual(data.probes, {})

    def test_validation_shape_histogram_is_printed(self):
        make_data_dir(self.data_dir, probes=("probe_x",), row_maker=expr_rows_for)
        cfg = self.cfg(eval_n=8)
        data, problems = train.load_data(cfg)
        self.assertEqual(problems, [])
        counts = train.shape_counts(data.eval_rows)
        self.assertEqual(sum(counts.values()), 8)
        self.assertEqual(set(counts), {"L", "B", "LN", "RN"})
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            train.say_data(cfg, data)
        text = said.getvalue()
        self.assertIn("probe files, scored at every evaluation and only logged: probe_x", text)
        self.assertIn("[data] validation shapes: " +
                      " | ".join(f"{k} {v}" for k, v in counts.items()), text)
        # Digits rows have no shape, so no histogram line is printed.
        plain_dir = self.dir / "plain"
        plain_dir.mkdir()
        make_data_dir(plain_dir)
        plain_cfg = self.cfg(data_dir=str(plain_dir))
        plain = io.StringIO()
        with contextlib.redirect_stdout(plain):
            train.say_data(plain_cfg, train.load_data(plain_cfg)[0])
        self.assertNotIn("validation shapes", plain.getvalue())

    def test_real_run_refuses_before_loading_a_model(self):
        make_data_dir(self.data_dir)
        said = io.StringIO()
        with mock.patch.object(train, "setup", side_effect=AssertionError("model was loaded")), \
                mock.patch.object(train.elf, "qemu_available", return_value=True), \
                contextlib.redirect_stdout(said):
            self.assertEqual(train.real_run(self.cfg(max_new_tokens=300)), 2)
            self.assertEqual(train.dry_run(self.cfg(max_new_tokens=300)), 2)
        self.assertEqual(said.getvalue().count("[refuse]"), 2 * 5)
        self.assertFalse(self.out.exists())

    def test_real_run_validates_on_the_training_tail_and_never_on_a_test_file(self):
        """real_run with the model, the tokeniser and the loop replaced: what it
        hands to the optimisation loop for evaluation is the tail of the training
        file, the rest is what is trained on, and no test row is in either."""
        files = make_data_dir(self.data_dir, probes=("probe_x",))
        seen = {}

        def fake_loop(cfg, env, examples, eval_rows, probes):
            seen.update(examples=examples, eval_rows=eval_rows, probes=probes)
            return train.State(stop_reason="not run"), 0.0         # no evaluation: real_run ends here

        env = {"device": torch.device("cpu"), "model": tiny_model(tied=False, rows=64), "vocab": None,
               "tokenizer": types.SimpleNamespace(save_pretrained=lambda d: None), "tied": False}
        with mock.patch.object(train, "setup", return_value=env), \
                mock.patch.object(train, "run_training", side_effect=fake_loop), \
                mock.patch.object(train, "final_tests", side_effect=AssertionError("tests ran")), \
                mock.patch.object(train.elf, "qemu_available", return_value=True), \
                mock.patch.object(core, "build_examples", side_effect=lambda tok, vocab, rows: [core.Example([r["id"]], []) for r in rows]), \
                mock.patch.object(train, "say"):
            self.assertEqual(train.real_run(self.cfg(eval_n=8)), 1)
        on_disk = core.read_jsonl(self.data_dir / "train_100k.jsonl")
        self.assertEqual(seen["eval_rows"], on_disk[-8:])
        trained_ids = [e.input_ids[0] for e in seen["examples"]]
        self.assertEqual(trained_ids, [r["id"] for r in on_disk[:-8]])
        test_ids = {r["id"] for split in DIGITS_SPLITS for r in files[split]}
        self.assertFalse(test_ids & {*trained_ids, *(r["id"] for r in seen["eval_rows"])})
        self.assertEqual(list(seen["probes"]), ["probe_x"])

    def test_probes_are_not_scored_again_as_test_files(self):
        make_data_dir(self.data_dir, probes=("probe_x",))
        seen = {}

        def fake_loop(cfg, env, examples, eval_rows, probes):
            seen["probes"] = probes
            return train.State(step=1, stop_reason="done", best_value=0.5, best_step=1,
                               evals=[{"step": 1, "value_correct": 0.5}]), 0.0

        env = {"device": torch.device("cpu"), "model": tiny_model(tied=False, rows=64), "vocab": None,
               "tokenizer": types.SimpleNamespace(save_pretrained=lambda d: None), "tied": False}
        with mock.patch.object(train, "setup", return_value=env), \
                mock.patch.object(train, "run_training", side_effect=fake_loop), \
                mock.patch.object(train, "final_tests", return_value=0) as finals, \
                mock.patch.object(train.elf, "qemu_available", return_value=True), \
                mock.patch.object(core, "build_examples",
                                  side_effect=lambda tok, vocab, rows: [core.Example([1], [1]) for _ in rows]), \
                mock.patch.object(core, "load_trained_weights_into"), \
                mock.patch.object(train, "say"):
            self.assertEqual(train.real_run(self.cfg(eval_n=8)), 0)
        self.assertEqual(list(seen["probes"]), ["probe_x"])
        # final_tests receives the test splits only; the probe is not one.
        self.assertEqual(list(finals.call_args[0][3]), list(DIGITS_SPLITS))
        meta = json.loads((self.out / "run.json").read_text())["meta"]
        self.assertEqual(meta["probes"], [])

    def test_disk_guard_looks_at_the_filesystem_of_out(self):
        """--out does not exist yet: the nearest existing parent is what is measured."""
        usage = types.SimpleNamespace(free=123)
        with mock.patch.object(core.shutil, "disk_usage", return_value=usage) as asked:
            check = core.disk_check(self.out, tiny_model(tied=False, rows=64))
        asked.assert_called_once_with(self.dir.resolve())
        self.assertEqual((check.free, check.path, check.ok), (123, str(self.out), False))
        self.assertEqual(check.need, 4 * core.n_params(tiny_model(tied=False, rows=64)))


class NoOptimizer:
    """Stands in for AdamW in the dry-run test: no state, no update."""

    def __init__(self, groups, **kw):
        self.params = [p for g in groups for p in g["params"]]

    def zero_grad(self, set_to_none=True):
        for p in self.params:
            p.grad = None

    def step(self):
        pass


class ProbeStateTest(unittest.TestCase):
    """A probe is logged at every evaluation but cannot pick the checkpoint,
    consume patience or stop the run."""

    def test_probe_metrics_never_enter_history_or_the_stopping_rule(self):
        tmp = Path(tempfile.mkdtemp(prefix="minelf-probe-"))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        core.write_jsonl(tmp / "probe_x.jsonl", [{"id": "p0"}, {"id": "p1"}])
        cfg = train.Config(data_dir=str(tmp), out=str(tmp / "out"), run_name="t", device="cpu",
                           batch=1, accum=1, epochs=1.0, eval_every=1, eval_n=2, patience=1,
                           gen_batch=2, max_new_tokens=8, probe=True)
        env = {"device": torch.device("cpu"), "model": tiny_model(tied=False, rows=64),
               "tokenizer": types.SimpleNamespace(pad_token_id=0, eos_token_id=0),
               "vocab": None, "tied": False}
        examples = [core.Example([1, 2, 3], [1, 2, 3]) for _ in range(2)]
        eval_rows = [{"id": "v0"}, {"id": "v1"}]
        probes = {"probe_x": tmp / "probe_x.jsonl"}
        val_values = iter([0.9, 0.8])
        val_metrics = {"n": 2, "exact": 0.0, "runs": 0.0, "well_formed": 0.0,
                       "by_shape": {"1": {"n": 1, "value_correct": 1.0},
                                    "2": {"n": 1, "value_correct": 0.8}}}
        probe_preds = [{"id": "p0", "output": "aa", "stopped": True},
                       {"id": "p1", "output": "bb", "stopped": True}]
        probe_metrics = {
            "n": 2, "value_correct": 1.0, "exact": 1.0, "runs": 1.0,
            "well_formed": 1.0, "layout_exact": 0.25, "blocks_ok": 0.5,
            "structure_ok": 0.5, "collapsed_to_trained": 0.75,
            "value_and_layout": 0.25,
            "by_shape": {"2": {"n": 2, "value_correct": 1.0,
                               "layout_exact": 0.25, "value_and_layout": 0.25}},
            "by_combo": {"P:same": {"n": 2, "value_correct": 1.0,
                                    "layout_exact": 0.25,
                                    "value_and_layout": 0.25}}}

        def fake_evaluate(model, tokenizer, vocab, rows, cfg, label):
            if label.startswith("probe"):
                return probe_preds, probe_metrics
            return [], {**val_metrics, "value_correct": next(val_values)}

        said = io.StringIO()
        with mock.patch.object(train, "evaluate", side_effect=fake_evaluate), \
                mock.patch.object(core, "save_checkpoint", return_value=tmp / "best"), \
                contextlib.redirect_stdout(said):
            st, _ = train.run_training(cfg, env, examples, eval_rows, probes)
        self.assertEqual(st.history, [0.9, 0.8])          # validation only
        self.assertEqual([p["value_correct"] for p in st.probes], [1.0, 1.0])
        self.assertEqual([p["split"] for p in st.probes], ["probe_x", "probe_x"])
        self.assertEqual(st.best_value, 0.9)              # not the probe's 1.0
        self.assertEqual(st.stop_reason, "no improvement for 1 evaluations")
        text = said.getvalue()
        self.assertIn("[eval] step 1 | value_correct by shape: 1 1.0000 (n=1) "
                      "| 2 0.8000 (n=1)", text)
        self.assertIn("[eval] step 1 | trained multi-call value_correct: 0.8000 "
                      "(n=1; call counts 2)", text)
        self.assertIn("[probe] step 1 | probe_x: n 2 | value_correct 1.0000 | exact 1.0000 "
                      "| runs 1.0000 | well_formed 1.0000 | layout_exact 0.2500 "
                      "| blocks_ok 0.5000 | structure_ok 0.5000 "
                      "| collapsed_to_trained 0.7500 | value_and_layout 0.2500 "
                      "| value_correct by shape: 2 1.0000 (n=2) "
                      "| layout_exact by shape: 2 0.2500 (n=2) "
                      "| value_and_layout by shape: 2 0.2500 (n=2)", text)
        record = st.probes[0]
        for key in ("layout_exact", "blocks_ok", "structure_ok",
                    "collapsed_to_trained", "value_and_layout"):
            self.assertIn(key, record)
        self.assertEqual(record["layout_exact"], 0.25)
        self.assertEqual(record["by_shape"],
                         {"2": {"n": 2, "value_correct": 1.0,
                               "layout_exact": 0.25, "value_and_layout": 0.25}})
        self.assertEqual(record["by_combo"],
                         {"P:same": {"n": 2, "value_correct": 1.0,
                                    "layout_exact": 0.25, "value_and_layout": 0.25}})
        written = tmp / "out" / "probes" / "probe_x_step1.jsonl"
        self.assertEqual(core.read_jsonl(written), probe_preds)
        self.assertIn("[probe] step 2 | probe_x:", text)


class EarlyStopTest(unittest.TestCase):
    """--no-early-stop trains exactly --epochs: evaluations are logged, never stop."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="minelf-stop-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.env = {"device": torch.device("cpu"),
                    "model": tiny_model(tied=False, rows=64),
                    "tokenizer": types.SimpleNamespace(pad_token_id=0, eos_token_id=0),
                    "vocab": None, "tied": False}
        self.examples = [core.Example([1, 2, 3], [1, 2, 3]) for _ in range(2)]
        self.eval_rows = [{"id": "v0"}, {"id": "v1"}]

    def run_with(self, **kw) -> tuple:
        cfg = train.Config(data_dir=str(self.tmp), out=str(self.tmp / "out"),
                           run_name="t", device="cpu", batch=1, accum=1, epochs=4.0,
                           eval_every=1, eval_n=2, patience=5, gen_batch=2,
                           max_new_tokens=8, probe=False, **kw)

        def fake_evaluate(model, tokenizer, vocab, rows, cfg, label):
            return [], {"n": 2, "value_correct": 1.0, "exact": 1.0, "runs": 1.0,
                        "well_formed": 1.0, "by_shape": {}}

        with mock.patch.object(train, "evaluate", side_effect=fake_evaluate), \
                mock.patch.object(core, "save_checkpoint",
                                  return_value=self.tmp / "best"), \
                contextlib.redirect_stdout(io.StringIO()):
            st, _ = train.run_training(cfg, self.env, self.examples, self.eval_rows)
        return cfg, st

    def test_early_stop_is_the_default(self):
        cfg, st = self.run_with()
        self.assertTrue(cfg.early_stop)
        self.assertEqual(st.step, 2)                  # stopped at the second 1.0
        self.assertIn("two consecutive", st.stop_reason)

    def test_no_early_stop_runs_every_step_and_has_no_early_stop_reason(self):
        _, st = self.run_with(early_stop=False)
        self.assertEqual(st.step, 8)                  # 2 rows x 4 epochs
        self.assertEqual(len(st.history), 8)          # every evaluation still logged
        self.assertEqual(st.stop_reason, "all steps done")
        self.assertNotIn("two consecutive", st.stop_reason)


class KeepFinalTest(unittest.TestCase):
    """--keep final: no evaluation or probe chooses the weights."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="minelf-keep-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.env = {"device": torch.device("cpu"),
                    "model": tiny_model(tied=False, rows=64),
                    "tokenizer": types.SimpleNamespace(pad_token_id=0, eos_token_id=0),
                    "vocab": None, "tied": False}
        self.examples = [core.Example([1, 2, 3], [1, 2, 3]) for _ in range(2)]
        self.eval_rows = [{"id": "v0"}, {"id": "v1"}]

    def cfg(self, **kw) -> train.Config:
        return train.Config(data_dir=str(self.tmp), out=str(self.tmp / "out"),
                            run_name="t", device="cpu", batch=1, accum=1, epochs=1.0,
                            eval_every=1, eval_n=2, gen_batch=2, max_new_tokens=8,
                            probe=False, results=str(self.tmp / "runs.jsonl"), **kw)

    def test_keep_final_never_saves_a_checkpoint_during_training(self):
        values = iter([0.5, 0.9])

        def fake_evaluate(model, tokenizer, vocab, rows, cfg, label):
            return [], {"n": 2, "value_correct": next(values), "exact": 0.0,
                        "runs": 1.0, "well_formed": 1.0, "by_shape": {}}

        with mock.patch.object(train, "evaluate", side_effect=fake_evaluate), \
                mock.patch.object(core, "save_checkpoint") as save, \
                contextlib.redirect_stdout(io.StringIO()):
            st, _ = train.run_training(self.cfg(keep="final"), self.env,
                                       self.examples, self.eval_rows)
        save.assert_not_called()
        self.assertEqual((st.best_value, st.best_step), (0.9, 2))  # tracked, not saved

    def test_real_run_saves_final_and_tests_it(self):
        cfg = self.cfg(keep="final")
        data = train.Data(train_rows=[{"id": "t0"}], eval_rows=[{"id": "v0"}],
                          tests={"test_x": self.tmp / "test_x.jsonl"}, probes={})
        (self.tmp / "test_x.jsonl").write_text('{"id": "x"}\n')
        st = train.State(step=2, epoch=1.0, best_value=0.5, best_step=1,
                         stop_reason="all steps done")
        saved, loaded, finals = [], [], []

        def fake_save(model, tokenizer, out_dir, info, method="full", name="best"):
            saved.append((Path(out_dir), name))
            return Path(out_dir) / name

        def fake_finals(cfg, env, meta, tests):
            finals.append(meta)
            return 0

        with mock.patch.object(train.elf, "qemu_available", return_value=True), \
                mock.patch.object(train, "load_data", return_value=(data, [])), \
                mock.patch.object(train, "setup", return_value=self.env), \
                mock.patch.object(train.core, "disk_check",
                                  return_value=core.DiskCheck(str(self.tmp), 10**12, 0)), \
                mock.patch.object(train.core, "write_sidecars"), \
                mock.patch.object(train.core, "build_examples",
                                  return_value=[core.Example([1], [1])]), \
                mock.patch.object(train, "run_training", return_value=(st, 1.0)), \
                mock.patch.object(train.core, "save_checkpoint", side_effect=fake_save), \
                mock.patch.object(train.core, "load_trained_weights_into",
                                  side_effect=lambda model, path: loaded.append(Path(path))), \
                mock.patch.object(train, "final_tests", side_effect=fake_finals), \
                contextlib.redirect_stdout(io.StringIO()) as said:
            self.assertEqual(train.real_run(cfg), 0)
        self.assertEqual(saved, [(self.tmp / "out", "final")])
        self.assertEqual(loaded, [self.tmp / "out" / "final"])
        self.assertEqual(finals[0]["checkpoint"], str(self.tmp / "out" / "final"))
        run = json.loads((self.tmp / "out" / "run.json").read_text())
        self.assertEqual(run["meta"]["checkpoint"], str(self.tmp / "out" / "final"))
        self.assertIn("reloading the final weights", said.getvalue())


class FinalTestsTest(unittest.TestCase):
    """Final tests write each split at once and never skip a missing file."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="minelf-final-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.out = self.tmp / "out"
        self.out.mkdir()
        self.cfg = train.Config(data_dir=str(self.tmp), out=str(self.out),
                                run_name="t", device="cpu",
                                results=str(self.tmp / "runs.jsonl"))
        self.env = {"device": torch.device("cpu"), "model": None,
                    "tokenizer": None, "vocab": None}
        self.meta = {"code_commit": "abc"}
        self.metrics = {"n": 1, "value_correct": 1.0, "exact": 1.0,
                        "runs": 1.0, "well_formed": 1.0,
                        "value_and_layout": 1.0}
        self.preds = [{"id": "x", "output": "00", "stopped": True}]
        self.verdicts = [{"id": "x", "value_correct": True, "layout_exact": True}]

    def test_each_split_is_written_before_the_next_is_scored(self):
        a, b = self.tmp / "a.jsonl", self.tmp / "b.jsonl"
        core.write_jsonl(a, [{"id": "a"}])
        core.write_jsonl(b, [{"id": "b"}])
        calls = []

        def fake_evaluate(model, tokenizer, vocab, rows, cfg, label,
                          with_examples=False):
            calls.append(label)
            if len(calls) == 2:
                raise RuntimeError("boom")
            return self.preds, dict(self.metrics), self.verdicts

        with mock.patch.object(train, "evaluate", side_effect=fake_evaluate), \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(RuntimeError):
                train.final_tests(self.cfg, self.env, self.meta,
                                  {"test_a": a, "test_b": b})
        self.assertTrue((self.out / "preds_test_a.jsonl").exists())
        self.assertTrue((self.out / "metrics_test_a.json").exists())
        self.assertFalse((self.out / "preds_test_b.jsonl").exists())

    def test_missing_test_file_fails_nonzero_and_keeps_earlier_splits(self):
        a = self.tmp / "a.jsonl"
        core.write_jsonl(a, [{"id": "a"}])
        said = io.StringIO()
        with mock.patch.object(train, "evaluate",
                               return_value=(self.preds, dict(self.metrics), self.verdicts)), \
                contextlib.redirect_stdout(said):
            rc = train.final_tests(self.cfg, self.env, self.meta,
                                   {"test_a": a, "test_missing": self.tmp / "missing.jsonl"})
        self.assertEqual(rc, 2)
        self.assertTrue((self.out / "preds_test_a.jsonl").exists())
        self.assertTrue((self.out / "metrics_test_a.json").exists())
        self.assertFalse((self.out / "preds_test_missing.jsonl").exists())
        self.assertIn("FATAL: ", said.getvalue())
        self.assertIn("missing.jsonl", said.getvalue())
        self.assertFalse((self.tmp / "runs.jsonl").exists())

    def test_pairs_without_control_of_are_reported_and_the_summary_is_kept(self):
        a, b = self.tmp / "a.jsonl", self.tmp / "b.jsonl"
        core.write_jsonl(a, [{"id": "a"}])
        core.write_jsonl(b, [{"id": "b"}])
        core.write_json(self.tmp / core.MANIFEST,
                        {"test_splits": ["a", "b"],
                         "paired_test_splits": [["a", "b"]]})
        said = io.StringIO()
        with mock.patch.object(train, "evaluate",
                               return_value=(self.preds, dict(self.metrics), self.verdicts)), \
                contextlib.redirect_stdout(said):
            rc = train.final_tests(self.cfg, self.env, self.meta,
                                   {"a": a, "b": b})
        self.assertEqual(rc, 0)
        text = said.getvalue()
        self.assertIn("paired report a vs b not computed: no row names a control", text)
        self.assertIn("[test] a: n 1 |", text)
        self.assertIn("[test] results appended to", text)
        self.assertEqual(len((self.tmp / "runs.jsonl").read_text().splitlines()), 2)
        for split in ("a", "b"):
            self.assertTrue((self.out / f"preds_{split}.jsonl").exists())
            self.assertTrue((self.out / f"metrics_{split}.json").exists())


    def test_real_run_returns_the_final_test_exit_code(self):
        cfg = train.Config(data_dir=str(self.tmp), out=str(self.out), run_name="t",
                           device="cpu", keep="final", eval_n=1, batch=1, accum=1,
                           epochs=1.0, results=str(self.tmp / "runs.jsonl"))
        test_file = self.tmp / "test_x.jsonl"
        core.write_jsonl(test_file, [{"id": "x"}])
        data = train.Data(train_rows=[{"id": "t"}], eval_rows=[{"id": "v"}],
                          tests={"test_x": test_file}, probes={})
        st = train.State(step=1, epoch=1.0, best_value=0.5, best_step=1,
                         stop_reason="all steps done")
        env = {"device": torch.device("cpu"), "model": tiny_model(tied=False, rows=64),
               "tokenizer": types.SimpleNamespace(save_pretrained=lambda d: None),
               "vocab": None, "tied": False}
        with mock.patch.object(train.elf, "qemu_available", return_value=True), \
                mock.patch.object(train, "load_data", return_value=(data, [])), \
                mock.patch.object(train, "setup", return_value=env), \
                mock.patch.object(train.core, "disk_check",
                                  return_value=core.DiskCheck(str(self.tmp), 10**12, 0)), \
                mock.patch.object(train.core, "write_sidecars"), \
                mock.patch.object(train.core, "build_examples",
                                  return_value=[core.Example([1], [1])]), \
                mock.patch.object(train, "run_training", return_value=(st, 1.0)), \
                mock.patch.object(train.core, "save_checkpoint",
                                  return_value=self.out / "final"), \
                mock.patch.object(train.core, "load_trained_weights_into"), \
                mock.patch.object(train, "final_tests", return_value=2), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(train.real_run(cfg), 2)


class RecoverCheckpointsTest(unittest.TestCase):
    """Start-up recovery covers both best and final (finding 9)."""

    def test_stale_tmp_and_old_dirs_of_both_names_are_recovered(self):
        tmp = Path(tempfile.mkdtemp(prefix="minelf-recover-"))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        out = tmp / "out"
        out.mkdir()
        (out / "best.tmp").mkdir()
        (out / "best.old").mkdir()
        (out / "best.old" / "marker").write_text("previous best")
        (out / "final").mkdir()
        (out / "final" / "marker").write_text("current final")
        (out / "final.old").mkdir()
        (out / "final.tmp").mkdir()

        train.recover_checkpoints(out)

        self.assertEqual((out / "best" / "marker").read_text(), "previous best")
        self.assertFalse((out / "best.tmp").exists())
        self.assertFalse((out / "best.old").exists())
        self.assertEqual((out / "final" / "marker").read_text(), "current final")
        self.assertFalse((out / "final.tmp").exists())
        self.assertFalse((out / "final.old").exists())


@unittest.skipUnless(HAVE_TOKENIZER and elf.qemu_available(), f"needs a tokenizer at {MODEL_DIR} and qemu")
class DryRunTest(unittest.TestCase):
    def test_dry_run_reports_memory_speed_and_projection_and_writes_nothing(self):
        tmp = Path(tempfile.mkdtemp(prefix="minelf-dry-"))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        (tmp / "data").mkdir()
        make_data_dir(tmp / "data", probes=("probe_x",))
        cfg = train.Config(data_dir=str(tmp / "data"), out=str(tmp / "out"), run_name="dry", device="cpu",
                           results=str(tmp / "runs.jsonl"), batch=2, accum=2, dry_steps=2, eval_n=8,
                           gen_batch=4, max_new_tokens=340, dry_run=True)
        tok, vocab = tokenizer_with_hex()
        model = tiny_model(tied=False)
        hex_tokens.init_hex_embeddings(model, tok, vocab)
        before = {k: v.clone() for k, v in model.state_dict().items()}
        env = {"device": torch.device("cpu"), "model": model, "tokenizer": tok, "vocab": vocab, "tied": False}
        said = io.StringIO()
        with mock.patch.object(train, "setup", return_value=env), \
                mock.patch.object(train.torch.optim, "AdamW", NoOptimizer), \
                contextlib.redirect_stdout(said):
            self.assertEqual(train.main(["--dry-run", *(f"--{k.replace('_', '-')}={v}" for k, v in
                                                        dataclasses_items(cfg))]), 0)
        text = said.getvalue()
        for wanted in ("held out for validation", "test_random_in_range, test_by_length, test_longer, "
                       "test_unseen_phrasings", "probe files, scored at every evaluation and only logged: "
                       "probe_x", "tokens per row (prompt + target)", "optimizer step 2/2",
                       "peak GPU memory", "tokens/s", "per optimizer step",
                       "full-length generation: 4 prompts x 340 tokens",
                       "projected wall-clock", "[dry-run] done"):
            self.assertIn(wanted, text)
        self.assertNotIn("[refuse]", text)
        self.assertEqual(sorted(p.name for p in tmp.iterdir()), ["data"])           # nothing written
        self.assertTrue(all(torch.equal(v, before[k]) for k, v in model.state_dict().items()))
        self.assertTrue(all(p.grad is None for p in model.parameters()))


def dataclasses_items(cfg) -> list:
    """The flags of a Config that differ from the defaults, as (name, value)."""
    default = train.Config()
    return [(k, v) for k, v in vars(cfg).items() if v != getattr(default, k) and k != "dry_run"]


if __name__ == "__main__":
    unittest.main(verbosity=2)
