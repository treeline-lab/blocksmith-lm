"""
BPE (Byte Pair Encoding) Tokenizer Training
============================================

OVERVIEW
--------
This module trains a BPE tokenizer on a text corpus. The output is:
  - vocab:  dict[int, bytes]         mapping token ID -> bytes
  - merges: list[tuple[bytes, bytes]] ordered merge rules applied during training

The pipeline has two stages:
  1. Parallel pretokenization  (chunk_file + process_chunk)
  2. BPE merge loop            (build_vocab)


STAGE 1: PARALLEL PRETOKENIZATION
----------------------------------
The corpus is split into byte-aligned chunks at special-token boundaries so no
chunk ever splits inside a special token. Each chunk is processed independently
in a worker process, producing a local pretoken count map. The parent then sums
all local maps into a single corpus-wide map.

  Why parallel?
    Regex pretokenization is CPU-bound and embarrassingly parallel — each chunk
    is self-contained once special tokens are removed.

  Why split on special tokens?
    Special tokens (e.g. "<|endoftext|>") must never be fed into the pretokenization
    regex — they are atomic vocab entries that bypass the merge process entirely.
    Splitting before regex ensures they don't appear in pair counts.

  Why byte-align chunk boundaries to special tokens?
    Uniform byte splits could land mid-token. Snapping each boundary forward to
    the next special-token occurrence guarantees correct splitting in every worker.


STAGE 2: BPE MERGE LOOP
------------------------
Starting from a base vocabulary of the 256 raw bytes (plus special tokens), we
repeatedly find the most frequent adjacent pair of vocab IDs across all pretoken
sequences and merge them into a single new vocab entry. This continues until the
vocabulary reaches vocab_size.

KEY DATA STRUCTURES:
  tokens: list[TokenEntry]
    One entry per distinct pretoken byte sequence. Each entry holds the current
    list of vocab IDs for that sequence (mutable — updated in place as merges
    happen) and the corpus frequency of that pretoken.

  count_pairs: dict[(int, int), int]
    Maps each adjacent pair of vocab IDs to its NEGATIVE corpus frequency.
    Negative because Python's heapq is a MIN-heap: storing -frequency means
    heappop() always returns the most frequent pair first (largest frequency =
    smallest negative value).

  pair_to_tokens: dict[(int, int), set[int]]
    Maps each pair to the set of token indices (into `tokens`) that contain it.
    This is the key efficiency structure: when a merge happens, only the pretokens
    that contained that pair need to be updated — no need to scan all pretokens.

  merge_heap: list[tuple]
    Min-heap of (neg_freq, tiebreak_key1, tiebreak_key2, left_vocab_id, right_vocab_id).
    Tiebreak keys are ReverseBytes-wrapped vocab bytes so that among equally
    frequent pairs, the lexicographically larger merge is chosen (matching
    reference BPE implementations).

WHY LAZY DELETION ON THE HEAP?
  When a merge changes the frequency of a neighboring pair, we push a new entry
  with the updated frequency instead of modifying the existing heap entry.
  Modifying arbitrary heap entries is O(n); lazy deletion keeps each update O(log n).
  When we pop an entry, we check whether its stored frequency still matches
  count_pairs — if not, the entry is stale and we skip it.

WHY NEIGHBOR PAIR UPDATES?
  When pair (A, B) is merged into M, any sequence containing ...X A B Y... becomes
  ...X M Y.... This invalidates the old pairs (X, A) and (B, Y) and creates new
  pairs (X, M) and (M, Y). These neighbor pairs must have their counts updated and
  new heap entries pushed, otherwise the heap frequency counts go out of sync.
"""

import json
import os
import time
from typing import BinaryIO
import regex
from collections import defaultdict
import heapq
from concurrent.futures import ProcessPoolExecutor
import pickle

# Mutable per-pre-token byte sequence during BPE merges; starts as list of byte IDs.
class TokenEntry:
    """One pretoken during training: current vocab IDs and how often it appeared."""

    def __init__(self, vocab_id: list[int], count: int):
        self.vocab_id = vocab_id
        self.count = count


# GPT-2 pretokenization regex; only applied to text between special tokens.
PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_tokens: list[bytes],
) -> list[int]:
    """Split a corpus into parallel byte ranges, snapped forward to special tokens.

    # First divides the file into roughly equal-sized segments by byte position.
    # Each interior boundary is then shifted forward (never backward) until it
    #lands on the start of a special token (e.g. <|endoftext|>), so no chunk
    # straddles a token that must stay intact during pretokenization. Boundaries
    # are read in 4 KB windows from the initial guess until a special token or
    # EOF is found. Duplicate offsets are removed, so the returned list may contain
    # fewer than desired_num_chunks + 1 entries if several guesses snap to the
    # same location.
    """

    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)
    chunk_size = file_size 

    # Guess for chunk boundary locations every chunk_size bytes
    # Each chunk starts on previous index, but the last index is the end of the file
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    chunk_size = 4096  # 4K page size

    # move boundary forward to next special-token (or EOF).
    for bi in range(1, len(chunk_boundaries) - 1):
        start_inx = chunk_boundaries[bi]
        file.seek(start_inx)

        while True:
            chunk = file.read(chunk_size)

            # If EOF, this boundary should be at the end of the file
            if chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            break_token_hit = False

            # Any special tokens in this window? if so end loop
            for token in split_special_tokens:
                token_inx = chunk.find(token)
                if token_inx != -1:
                    chunk_boundaries[bi] = start_inx + token_inx
                    break_token_hit = True
                    break
            
            if break_token_hit:
                break

            start_inx += chunk_size

    # Combine boundaries when several guesses snap to the same token offset.
    # Make sure all boundaries are unique
    return sorted(set(chunk_boundaries))


class ReverseBytes:
    """Invert byte comparison so heapq tie-breaks pick the larger merged string."""
    def __init__(self, b): self.b = b
    def __lt__(self, other): return self.b > other.b
    def __eq__(self, other): return self.b == other.b


def process_chunk(args):
    """Pretokenize one byte range in a worker. args = (path, start, end, special_tokens)."""
    
    input_path, start, end, special_tokens = args

    local_pretoken_counts: defaultdict[bytes, int] = defaultdict(int)

    with open(input_path, "rb") as f:
        f.seek(start)
        chunk = f.read(end - start).decode("utf-8", errors="ignore")

    # Fast path: if none of the special tokens appear, avoid regex.split entirely.
    if not any(tok in chunk for tok in special_tokens):
        return pre_tokenize_chunk(chunk, local_pretoken_counts)

    # Split on special tokens so they are excluded from regex pretokenization counts.
    special_pattern = regex.compile("|".join(regex.escape(tok) for tok in special_tokens))
    parts = special_pattern.split(chunk)

    # Empty parts do not matter; pretokenization simply adds nothing for them.
    for part in parts:
        local_pretoken_counts = pre_tokenize_chunk(part, local_pretoken_counts)

    return local_pretoken_counts

def pre_tokenize_chunk(chunk: str, pre_token_counts: dict[bytes, int]) -> dict[bytes, int]:
    """Run the GPT-2 pretoken regex on one segment and add counts to pre_token_counts."""
    matches = regex.finditer(PAT, chunk)
    for match in matches:
        bytes_match = match.group().encode("utf-8")
        pre_token_counts[(bytes_match)] += 1
    return pre_token_counts


def chunk_file(input_path: str, special_tokens: list[str], num_processes: int) -> defaultdict[bytes, int]:
    """Parallel pretoken pass: split corpus, count pretokens per chunk, merge maps."""
    
    special_tokens_bytes = [token.encode("utf-8") for token in special_tokens]
    with open(input_path, "rb") as f:
        pretoken_counts: defaultdict[bytes, int] = defaultdict (int)
        start_time = time.perf_counter()
        boundaries = find_chunk_boundaries(f, num_processes, special_tokens_bytes)
        end_time = time.perf_counter()
        print(f"Finding chunk boundaries time: {end_time - start_time} seconds")

        # Each job is independent; workers reopen the file and read [start, end).
        start_time = time.perf_counter()
        jobs = [
            (input_path, start, end, special_tokens) for start, end in zip(boundaries[:-1], boundaries[1:])
        ]
        with ProcessPoolExecutor(max_workers=num_processes) as executor:
            results = executor.map(process_chunk, jobs)

        # Deterministic merge: sum counts in boundary order (map preserves job order).
        for local_pretoken_counts in results:
            for token, count in local_pretoken_counts.items():
                pretoken_counts[token] += count

        end_time = time.perf_counter()
        print(f"Processing chunks time: {end_time - start_time} seconds")

        return pretoken_counts


def build_vocab(pretoken_counts: defaultdict[bytes, int], special_tokens: list[str], vocab_size: int) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """BPE merge loop: pretoken counts -> (vocab id->bytes, ordered merge list)."""
    vocab: dict[int, bytes] = {x: bytes([x]) for x in range(256)}
    merges: list[tuple[bytes, bytes]] = []

    #add special tokens to vocab
    special_tokens_bytes = [token.encode("utf-8") for token in special_tokens]
    for token in special_tokens_bytes:
        vocab[len(vocab)] = token

    start_time = time.perf_counter()

    # One TokenEntry per distinct pre-token byte sequence and its corpus frequency.
    tokens: list[TokenEntry] = []
    for t, count in pretoken_counts.items():   
        tokens.append(TokenEntry(list(t), count))

    merge_heap: list[tuple[int, bytes, bytes, int, int]] = [] # (count, bytes_reversed1, bytes_reversed2, vocab_index1, vocab_index2)
    # Negative counts so heapq (min-heap) pops the most frequent pair first.
    count_pairs: defaultdict[tuple[int, int], int] = defaultdict(int) # (vocab_index1, vocab_index2) => count
    pair_to_tokens: defaultdict[tuple[int, int], set[int]] = defaultdict(set) # (vocab_index1, vocab_index2) => set of token indices

    for token_inx, t in enumerate(tokens):
        for i in range(len(t.vocab_id)-1):
            count_pairs[(t.vocab_id[i], t.vocab_id[i+1])] -= t.count
            pair_to_tokens[(t.vocab_id[i], t.vocab_id[i+1])].add(token_inx)
    end_time = time.perf_counter()
    print(f"Counting pairs time: {end_time - start_time} seconds")

    # Tie-break merges by lexicographically larger merged bytes (via ReverseBytes).
    merge_heap = [(count, ReverseBytes(vocab[i]), ReverseBytes(vocab[j]), i, j) for (i, j), count in count_pairs.items()]
    heapq.heapify(merge_heap)       

    start_time = time.perf_counter()    
    while True:
        freq, left_tiebreak_key, right_tiebreak_key, left_vocab_id, right_vocab_id = heapq.heappop(merge_heap)

        # lazy delete: if the frequency of the pair has changed, skip
        if freq != count_pairs[(left_vocab_id, right_vocab_id)]:
            continue

        # get the strings of the two tokens
        left_string = vocab[left_vocab_id]
        right_string = vocab[right_vocab_id]
        count = -freq
    
        # add the merged token to the vocab
        merged_vocab_id = len(vocab)
        vocab[merged_vocab_id] = left_string + right_string
        merges.append((left_string, right_string))
        merged_bytes_reversed = ReverseBytes(vocab[merged_vocab_id])

        # Only pre-token sequences that contained this pair need local updates.
        affected_pretoken_indices = list(pair_to_tokens[(left_vocab_id, right_vocab_id)])

        for token_inx in affected_pretoken_indices:
            t = tokens[token_inx]
            i = 0
            # Scan each position in this pretoken's vocab ID list looking for
            # occurrences of (left_vocab_id, right_vocab_id) to merge.
            # Note: we use a while loop (not for) because del t.vocab_id[i+1]
            # shortens the list in place — a for loop would skip positions.
            while i < len(t.vocab_id)-1:
                if t.vocab_id[i] == left_vocab_id and t.vocab_id[i+1] == right_vocab_id:

                    # This occurrence of (left, right) is being consumed by the merge,
                    # so remove its contribution from count_pairs (move toward zero).
                    count_pairs[(left_vocab_id, right_vocab_id)] += t.count

                    if (i > 0):
                        # There is a token to the left: X A B -> X M
                        # The old pair (X, A) no longer exists; the new pair (X, M) does.
                        left_neighbor_vocab_id = t.vocab_id[i-1]
                        count_pairs[(left_neighbor_vocab_id, left_vocab_id)] += t.count   # (X, A) disappears
                        count_pairs[(left_neighbor_vocab_id, merged_vocab_id)] -= t.count  # (X, M) appears
                        rev_bytes_far_left = ReverseBytes(vocab[left_neighbor_vocab_id])
                        # Push stale entry for old pair (X, A) so the heap reflects its reduced count.
                        heapq.heappush(merge_heap, ((count_pairs[(left_neighbor_vocab_id, left_vocab_id)]), rev_bytes_far_left, ReverseBytes(vocab[left_vocab_id]), left_neighbor_vocab_id, left_vocab_id))
                        # Push new entry for new pair (X, M).
                        heapq.heappush(merge_heap, ((count_pairs[(left_neighbor_vocab_id, merged_vocab_id)]), rev_bytes_far_left, merged_bytes_reversed, left_neighbor_vocab_id, merged_vocab_id))
                        pair_to_tokens[(left_neighbor_vocab_id, merged_vocab_id)].add(token_inx)

                    if (i+2 < len(t.vocab_id)):
                        # There is a token to the right: A B Y -> M Y
                        # The old pair (B, Y) no longer exists; the new pair (M, Y) does.
                        right_neighbor_vocab_id = t.vocab_id[i+2]
                        count_pairs[(right_vocab_id, right_neighbor_vocab_id)] += t.count   # (B, Y) disappears
                        count_pairs[(merged_vocab_id, right_neighbor_vocab_id)] -= t.count  # (M, Y) appears
                        rev_bytes_far_right = ReverseBytes(vocab[right_neighbor_vocab_id])
                        # Push stale entry for old pair (B, Y) so the heap reflects its reduced count.
                        heapq.heappush(merge_heap, ((count_pairs[(right_vocab_id, right_neighbor_vocab_id)]), ReverseBytes(vocab[right_vocab_id]), rev_bytes_far_right, right_vocab_id, right_neighbor_vocab_id))
                        # Push new entry for new pair (M, Y).
                        heapq.heappush(merge_heap, ((count_pairs[(merged_vocab_id, right_neighbor_vocab_id)]), merged_bytes_reversed, rev_bytes_far_right, merged_vocab_id, right_neighbor_vocab_id))
                        pair_to_tokens[(merged_vocab_id, right_neighbor_vocab_id)].add(token_inx)

                    # Replace adjacent pair with single merged ID in this pre-token.
                    # Deleting index i+1 shifts everything left, so i stays at the
                    # merged position — no need to increment before the next check.
                    t.vocab_id[i] = merged_vocab_id
                    del t.vocab_id[i+1]
                    # Re-register all pairs for this pretoken in pair_to_tokens now
                    # that its ID list has changed.
                    for j in range(len(t.vocab_id) - 1):
                        pair_to_tokens[(t.vocab_id[j], t.vocab_id[j + 1])].add(token_inx)
                i += 1

        # vocab_size includes byte tokens, special tokens, and merge-created tokens.
        if len(vocab) >= vocab_size:
            break

    end_time = time.perf_counter()
    print(f"Building merges time: {end_time - start_time} seconds")
    return vocab, merges

def train_bpe(
    input_path: str,
    vocab_size: int,
    special_tokens: list[str],
    *,
    num_processes: int = 4,
) -> tuple[dict[bytes, int], list[tuple[bytes, bytes]]]:
    """End-to-end BPE training on a corpus file."""

    # Start timing the entire pipeline.
    beginning_time = time.perf_counter()
    # Parallel pretokenization; num_processes controls both chunk count and pool size.
    pretoken_counts = chunk_file(input_path, special_tokens, num_processes)
    end_time = time.perf_counter()
    print(f"Chunking time: {end_time - beginning_time} seconds")

    start_time = time.perf_counter()
    vocab, merges = build_vocab(pretoken_counts, special_tokens, vocab_size)
    end_time = time.perf_counter()
    print(f"Building vocab time: {end_time - start_time} seconds")

    total_time = time.perf_counter() - beginning_time
    print(f"Total time: {total_time} seconds")

    return vocab, merges

def parse_fixed_vocab_spec(
    spec: dict[str, int] | list[str],
) -> tuple[dict[int, bytes], dict[str, int], list[str]]:
    """
    Parse a user-supplied fixed vocabulary.

    Accepts either:
      - ``dict[str, int]`` mapping token string -> ID, e.g.
        ``{"a": 0, "b": 1, "<BOS>": 2}``
      - ``list[str]`` of tokens in ID order, e.g.
        ``["<BOS>", "a", "b"]``  (IDs 0, 1, 2)

    Returns:
        Tuple of (vocab, token_to_id, ordered_token_strings).
    """
    if isinstance(spec, list):
        seen: set[str] = set()
        for token in spec:
            if token in seen:
                raise ValueError(f"Duplicate fixed vocab token: {token!r}")
            seen.add(token)
        token_to_id = {token: i for i, token in enumerate(spec)}
        vocab = {i: token.encode("utf-8") for i, token in enumerate(spec)}
        return vocab, token_to_id, list(spec)

    if isinstance(spec, dict):
        if not spec:
            raise ValueError("Fixed vocab mapping must not be empty")
        if not all(isinstance(token, str) and isinstance(token_id, int) for token, token_id in spec.items()):
            raise ValueError("Fixed vocab mapping must be dict[str, int]")
        if len(set(spec.values())) != len(spec):
            raise ValueError("Duplicate token IDs in fixed vocab mapping")
        if min(spec.values()) < 0:
            raise ValueError("Fixed vocab token IDs must be non-negative")
        ordered_tokens = [token for token, _ in sorted(spec.items(), key=lambda item: item[1])]
        vocab = {token_id: token.encode("utf-8") for token, token_id in spec.items()}
        return vocab, dict(spec), ordered_tokens

    raise TypeError(f"Fixed vocab spec must be dict[str, int] or list[str], got {type(spec)!r}")


def load_fixed_vocab_json(path: str) -> tuple[dict[int, bytes], dict[str, int], list[str]]:
    """Load a fixed vocab from a JSON file (object or array format)."""
    with open(path, encoding="utf-8") as f:
        spec = json.load(f)
    return parse_fixed_vocab_spec(spec)


def build_fixed_vocab(
    spec: dict[str, int] | list[str],
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]], dict[str, int], list[str]]:
    """Build a fixed character-level vocab (no BPE merges). Longest-match encode."""
    vocab, token_to_id, ordered_tokens = parse_fixed_vocab_spec(spec)
    return vocab, [], token_to_id, ordered_tokens


def save_vocab_merges(
    vocab,
    merges,
    filename,
    *,
    tokenizer_mode: str = "bpe",
    fixed_vocab_tokens: list[str] | None = None,
    fixed_vocab_map: dict[str, int] | None = None,
):
    data = {
        "version": 1,
        "vocab": vocab,
        "merges": merges,
        "tokenizer_mode": tokenizer_mode,
    }
    if fixed_vocab_tokens is not None:
        data["fixed_vocab_tokens"] = fixed_vocab_tokens
    if fixed_vocab_map is not None:
        data["fixed_vocab_map"] = fixed_vocab_map

    with open(filename, "wb") as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_vocab_merges_payload(filename) -> dict:
    with open(filename, "rb") as f:
        data = pickle.load(f)

    if data.get("version") != 1:
        raise ValueError(f"Unsupported tokenizer format version: {data.get('version')}")

    return data


def load_vocab_merges(filename):
    data = load_vocab_merges_payload(filename)
    return data["vocab"], data["merges"]

# spawn on macOS/Windows: guard the __main__ train call
if __name__ == "__main__":
    vocab, merges = train_bpe("data/TinyStoriesV2-GPT4-train.txt", 10000, ["<|endoftext|>"])
