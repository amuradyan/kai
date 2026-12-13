"""The 16 hex-digit tokens of the minimal ELF experiment.

One new token per hex digit, named so it cannot collide with ordinary text
(`<|hex_0|>` ... `<|hex_f|>`). Each new token starts from the model's existing
embedding of the plain character "0".."f", so training does not start from noise.

    vocab = add_hex_tokens(tokenizer)           # idempotent
    report = init_hex_embeddings(model, tokenizer, vocab)
    ids = vocab.encode("7f454c46")              # -> token ids
    vocab.decode(ids)                           # -> "7f454c46"

A checkpoint saved after this carries the tokens in its tokenizer; use
`hex_vocab(tokenizer)` there, nothing is added or initialised again.
"""
import os
import sys
from dataclasses import dataclass
from typing import Sequence

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from elf import HEX_ALPHABET  # noqa: E402

HEX_TOKENS = tuple(f"<|hex_{c}|>" for c in HEX_ALPHABET)


@dataclass(frozen=True)
class HexVocab:
    """Token id of every hex digit, in HEX_ALPHABET order."""
    ids: tuple

    def encode(self, hex_string: str) -> list:
        """Lowercase hex string -> token ids. Raises on any other character."""
        to_id = dict(zip(HEX_ALPHABET, self.ids))
        try:
            return [to_id[c] for c in hex_string]
        except KeyError as e:
            raise ValueError(f"not a lowercase hex digit: {e.args[0]!r}") from None

    def decode(self, ids: Sequence[int]) -> str:
        """Token ids -> hex string. Raises on any id that is not a hex token."""
        to_char = dict(zip(self.ids, HEX_ALPHABET))
        try:
            return "".join(to_char[int(i)] for i in ids)
        except KeyError as e:
            raise ValueError(f"not a hex token id: {e.args[0]!r}") from None


def hex_vocab(tokenizer) -> HexVocab:
    """Look the 16 tokens up in a tokenizer that already has them."""
    ids = tuple(tokenizer.convert_tokens_to_ids(t) for t in HEX_TOKENS)
    missing = [t for t, i in zip(HEX_TOKENS, ids)
               if i is None or i == tokenizer.unk_token_id]
    if missing or len(set(ids)) != len(HEX_TOKENS):
        raise ValueError(f"tokenizer lacks hex tokens: {missing or 'duplicate ids'}")
    return HexVocab(ids)


def add_hex_tokens(tokenizer) -> HexVocab:
    """Add the 16 tokens (as special tokens, so text never splits or merges them)."""
    tokenizer.add_tokens(list(HEX_TOKENS), special_tokens=True)
    return hex_vocab(tokenizer)


def source_ids(tokenizer) -> tuple:
    """Id of the existing single-character token for each hex digit."""
    encoded = [tokenizer.encode(c, add_special_tokens=False) for c in HEX_ALPHABET]
    bad = [c for c, e in zip(HEX_ALPHABET, encoded) if len(e) != 1]
    if bad:
        raise ValueError(f"characters without a single-token encoding: {bad}")
    return tuple(e[0] for e in encoded)


def embeddings_tied(model) -> bool:
    """True when the input embedding and the output layer share one weight."""
    out = model.get_output_embeddings()
    return out is not None and out.weight is model.get_input_embeddings().weight


def init_hex_embeddings(model, tokenizer, vocab: HexVocab) -> dict:
    """Make room for the new tokens and copy the digit characters' embeddings in.

    The matrix is grown only when the tokenizer no longer fits (Qwen3 ships
    with spare rows: 151,936 rows for 151,669 tokens); it is never shrunk.
    Returns a small report: {"tied", "resized", "rows_before", "rows", "sources"}.
    """
    import torch

    rows_before = model.get_input_embeddings().weight.shape[0]
    resized = len(tokenizer) > rows_before
    if resized:
        model.resize_token_embeddings(len(tokenizer), mean_resizing=False)
    tied = embeddings_tied(model)
    sources = source_ids(tokenizer)
    src, dst = torch.tensor(sources), torch.tensor(vocab.ids)
    out = model.get_output_embeddings()
    weights = [model.get_input_embeddings().weight] + ([] if tied or out is None else [out.weight])
    with torch.no_grad():
        for w in weights:
            w[dst.to(w.device)] = w[src.to(w.device)].clone()
    return {"tied": tied, "resized": resized, "rows_before": rows_before,
            "rows": model.get_input_embeddings().weight.shape[0],
            "sources": dict(zip(HEX_TOKENS, sources))}
