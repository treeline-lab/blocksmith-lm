"""
BPE (Byte Pair Encoding) Tokenizer — Encode / Decode
===================================================

OVERVIEW
--------
This module applies a trained BPE vocabulary to text. Training lives in
train_bpe.py; here we only *use* the learned vocab and merge list.

  encode(text)  -> list[int]     pretokenize, then merge each pretoken into vocab IDs
  decode(ids)   -> str           concatenate vocab byte strings and UTF-8 decode

The pipeline mirrors training but runs per string (not over a corpus):

  1. Pretokenization   (pretokenize)
  2. BPE on each pretoken byte sequence   (apply_bpe_to_pretoken)
  3. Optional streaming over an iterable   (encode_iterable)


STAGE 1: PRETOKENIZATION
------------------------
Text is split on special tokens first (longest match first via sorted alternation).
Segments that are special tokens become single atomic byte pretokens; all other
segments are matched with the same GPT-2-style regex used during training.

  Why split on special tokens before regex?
    Special tokens must never be broken apart or merged — they map directly to
    fixed vocab IDs and bypass the BPE merge loop.


STAGE 2: BPE ON A SINGLE PRETOKEN
-----------------------------------
Each pretoken starts as a list of single-byte pieces. Repeatedly find the adjacent
pair with the *lowest merge rank* (earliest merge in the training list), replace
that pair with the merged bytes, and continue until no mergeable pair remains.
Final piece byte strings are looked up in vocab_inv to produce token IDs.

KEY DATA STRUCTURES:
  vocab / vocab_inv
    Forward map ID -> bytes; inverse map bytes -> ID for encoding output.

  mergeable_ranks: dict[bytes, int]
    Rank 0..255 for raw bytes; rank 256+i for the i-th trained merge (left+right).
    Lower rank = merge first. This matches the greedy merge order from training.

  special_pattern
    Compiled regex that splits input on special token strings (longest first).
"""

import regex
from typing import Iterable, Iterator
from blocksmith_lm.train_bpe import build_fixed_vocab, load_vocab_merges_payload
import pickle


class Tokenizer:
    """BPE (or fixed) tokenizer. Construct from vocab+merges or Tokenizer.from_files."""

    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str],
        *,
        mode: str = "bpe",
        fixed_vocab_tokens: list[str] | None = None,
        fixed_vocab_map: dict[str, int] | None = None,
    ):
        # GPT-2 pretokenization regex; applied only to text between special tokens.
        self.PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
        self.mode = mode
        self.vocab : dict[int, bytes] = vocab
        self.merges : list[tuple[bytes, bytes]] = merges
        self.special_tokens : list[str] = special_tokens
        # Inverse lookup: merged pretoken bytes -> vocab ID for encode output.
        self.vocab_inv : dict[bytes, int] = {v: k for k, v in vocab.items()}
        # Merge priority table: which adjacent pair to combine next during BPE.
        self.mergeable_ranks = self.build_mergeable_ranks_from_merges(self.merges)
        self.special_tokens_bytes = []
        self.special_pattern = []
        if mode == "fixed":
            if fixed_vocab_tokens is None:
                fixed_vocab_tokens = [
                    token.decode("utf-8")
                    for _, token in sorted(vocab.items(), key=lambda item: item[0])
                ]
            self.fixed_vocab_tokens = list(fixed_vocab_tokens)
            if fixed_vocab_map is not None:
                self.token_to_id = dict[str, int](fixed_vocab_map)
            else:
                self.token_to_id = {token: i for i, token in enumerate(self.fixed_vocab_tokens)}
            self.sorted_tokens = sorted(self.token_to_id.keys(), key=len, reverse=True)
        if special_tokens and mode == "bpe":
            self.special_tokens_bytes : set[bytes] = {tok.encode("utf-8") for tok in special_tokens}
            # Longest special token first so overlapping markers split correctly.
            self.special_pattern : regex.Pattern | None = regex.compile("(" + "|".join(regex.escape(tok) for tok in sorted(special_tokens, key=len, reverse=True)) + ")") if special_tokens else []

    def pretokenize(self, text: str) -> list[bytes]:
        """Split text into pretoken byte strings (regex segments and special tokens)."""
        
        bytes_matches : list[bytes] = []
        if self.special_pattern:
            # Special-token path: atomic markers vs regex on normal text between them.
            for part in self.special_pattern.split(text):
                if not part:
                    continue

                if part in self.special_tokens:
                    bytes_matches.append(part.encode("utf-8"))
                else:
                    for match in regex.finditer(self.PAT, part):
                        bytes_matches.append(match.group().encode("utf-8"))
        else:
            # No special tokens: entire string is one regex pretokenization region.
            for match in regex.finditer(self.PAT, text):
                bytes_matches.append(match.group().encode("utf-8"))

        return bytes_matches

    @classmethod
    def from_fixed_vocab(cls, spec: dict[str, int] | list[str]) -> "Tokenizer":
        """Build a fixed-vocab tokenizer from a mapping or ordered token list."""
        vocab, merges, token_to_id, ordered_tokens = build_fixed_vocab(spec)
        return cls(
            vocab,
            merges,
            [],
            mode="fixed",
            fixed_vocab_tokens=ordered_tokens,
            fixed_vocab_map=token_to_id,
        )

    @classmethod
    def from_files(cls, vocab_filename: str, special_tokens: list[str] | None = None):
        """Load vocab and merges from a pickle written by train_bpe / llm --build-vocab."""
        
        data = load_vocab_merges_payload(vocab_filename)
        vocab = data["vocab"]
        merges = data.get("merges", [])
        mode = data.get("tokenizer_mode", "bpe")
        fixed_vocab_tokens = data.get("fixed_vocab_tokens")
        fixed_vocab_map = data.get("fixed_vocab_map")

        if mode == "fixed":
            if fixed_vocab_tokens is None:
                fixed_vocab_tokens = [
                    token.decode("utf-8")
                    for _, token in sorted(vocab.items(), key=lambda item: item[0])
                ]
            return cls(
                vocab,
                merges,
                special_tokens or [],
                mode="fixed",
                fixed_vocab_tokens=fixed_vocab_tokens,
                fixed_vocab_map=fixed_vocab_map,
            )

        if special_tokens:
            # Ensure caller-supplied specials exist in vocab even if not in training file.
            for token in special_tokens:
                byte_encoded_special_token = token.encode("utf-8")
                if byte_encoded_special_token not in set(vocab.values()):
                    vocab[len(vocab)] = byte_encoded_special_token
        else:
            special_tokens = []
        return cls(vocab, merges, special_tokens)

    def encode(self, text: str) -> list[int]:
        """Pretokenize and BPE-merge; return vocab IDs."""

        if self.mode == "fixed":
            return self._encode_fixed(text)

        tokens : list[int] = []
        token_bytes_list = self.pretokenize(text)

        for token_bytes in token_bytes_list:
            tokens.extend(self.apply_bpe_to_pretoken(token_bytes))
        return tokens

    def _encode_fixed(self, text: str) -> list[int]:
        """Left-to-right longest-match against the fixed vocab."""
        
        tokens: list[int] = []
        i = 0
        while i < len(text):
            matched = False
            for token in self.sorted_tokens:
                if text[i : i + len(token)] == token:
                    tokens.append(self.token_to_id[token])
                    i += len(token)
                    matched = True
                    break
            if not matched:
                raise ValueError(
                    f"Text at position {i} ({text[i]!r}) is not in fixed vocabulary "
                    f"{self.fixed_vocab_tokens!r}"
                )
        return tokens

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        """Like encode(), but stream IDs across many strings without building one big list."""
        for text in iterable:
            yield from self.encode(text)

    def decode(self, ids: list[int]) -> str:
        """Concatenate vocab bytes and decode UTF-8 (invalid bytes become replacement chars)."""
        byte_chunks = [self.vocab[token_id] for token_id in ids]
        bytes_combined = b"".join(byte_chunks)
        return bytes_combined.decode("utf-8", errors="replace")

    def build_mergeable_ranks_from_merges(self, merges: list[tuple[bytes, bytes]]) -> dict[bytes, int]:
        """Rank 0..255 for raw bytes; rank 256+i for merge i. Lower rank merges first."""
        mergeable_ranks: dict[bytes, int] = {
            bytes([i]): i
            for i in range(256)
        }

        for i, (left, right) in enumerate[tuple[bytes, bytes]](merges):
            merged_token = left + right
            mergeable_ranks[merged_token] = 256 + i

        return mergeable_ranks

    def apply_bpe_to_pretoken(self, token: bytes) -> list[int]:
        """Greedy BPE on one pretoken byte sequence."""
        if token in self.special_tokens_bytes:
            # Specials never merge; one pretoken maps to one fixed ID.
            return [self.vocab_inv[token]]
        else:
            pieces = [bytes([b]) for b in token]
            if len(pieces) == 1:
                return [self.vocab_inv[pieces[0]]]
            while True:
                found_merge = False
                i = 0
                lowest_rank = 1e9
                lowest_rank_piece = None
                lowest_rank_piece_index = None
                # Scan adjacent pairs; pick the merge with smallest rank (earliest rule).
                while i < len(pieces) - 1:
                    pair = pieces[i] + pieces[i+1]
                    if pair in self.mergeable_ranks:
                        rank = self.mergeable_ranks[pair]
                        if rank < lowest_rank:
                            lowest_rank = rank
                            lowest_rank_piece = pair
                            lowest_rank_piece_index = i
                        found_merge = True
                    i += 1
                if found_merge:
                    # Apply winning merge in-place and shrink the piece list by one.
                    pieces[lowest_rank_piece_index] = lowest_rank_piece
                    del pieces[lowest_rank_piece_index+1]
                else:
                    break
            return [self.vocab_inv[piece] for piece in pieces]

    def save_token_encoding(self, encoded_ids : list[int], filename: str):
        data = {
            "version": 1,
            "encoded_ids": encoded_ids,
        }

        with open(filename, "wb") as f:
            pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)

    def load_token_encoding(self, filename):
        with open(filename, "rb") as f:
            data = pickle.load(f)

        if data.get("version") != 1:
            raise ValueError(f"Unsupported tokenizer format version: {data.get('version')}")

        return data["encoded_ids"]
