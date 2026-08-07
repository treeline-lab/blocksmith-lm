import io
import pytest
from blocksmith_lm.train_bpe import find_chunk_boundaries

TOKEN = b"<|endoftext|>"


def delimited(count: int) -> bytes:
    return b"".join(b"segment %02d body text " % i + TOKEN for i in range(count))


def test_boundaries_cover_the_whole_file():
    data = delimited(40)
    bounds = find_chunk_boundaries(io.BytesIO(data), 8, [TOKEN])

    assert bounds[0] == 0
    assert bounds[-1] == len(data)
    assert bounds == sorted(set(bounds))


def test_interior_boundaries_sit_on_a_token_start():
    data = delimited(40)
    bounds = find_chunk_boundaries(io.BytesIO(data), 8, [TOKEN])

    assert len(bounds) > 2, "expected the file to actually split"
    for offset in bounds[1:-1]:
        assert data[offset : offset + len(TOKEN)] == TOKEN


def test_chunks_reassemble_the_original():
    data = delimited(40)
    bounds = find_chunk_boundaries(io.BytesIO(data), 6, [TOKEN])
    pieces = [data[start:end] for start, end in zip(bounds, bounds[1:])]

    assert b"".join(pieces) == data


def test_requested_chunk_count_is_honoured_when_tokens_allow():
    data = delimited(40)
    bounds = find_chunk_boundaries(io.BytesIO(data), 8, [TOKEN])

    assert len(bounds) - 1 == 8


def test_empty_file():
    assert find_chunk_boundaries(io.BytesIO(b""), 4, [TOKEN]) == [0]


def test_file_with_no_special_token_stays_whole():
    data = b"n" * 500
    assert find_chunk_boundaries(io.BytesIO(data), 4, [TOKEN]) == [0, len(data)]


def test_zero_chunks_requested_is_clamped_to_one():
    data = delimited(3)
    assert find_chunk_boundaries(io.BytesIO(data), 0, [TOKEN]) == [0, len(data)]


def test_more_chunks_than_tokens_collapses_duplicates():
    data = b"hello" + TOKEN + b"world"
    bounds = find_chunk_boundaries(io.BytesIO(data), 16, [TOKEN])

    assert bounds == sorted(set(bounds))
    assert len(bounds) - 1 <= 2


def test_any_of_several_special_tokens_can_end_a_chunk():
    # Offset 11 is <|b|>. Snapping to the nearest token must land there, not on
    # the later <|a|> at 19 that the old list-order search would prefer.
    data = b"aaa<|a|>bbb<|b|>ccc<|a|>ddd"
    assert find_chunk_boundaries(io.BytesIO(data), 4, [b"<|a|>", b"<|b|>"]) == [
        0,
        11,
        19,
        27,
    ]


def test_special_tokens_must_be_bytes():
    with pytest.raises(AssertionError):
        find_chunk_boundaries(io.BytesIO(b"abc"), 2, ["<|endoftext|>"])


def test_token_lying_across_a_read_window_is_still_found():
    size = 10_000
    guess = size // 2
    start = guess + 4096 - 6
    data = b"x" * start + TOKEN + b"y" * (size - start - len(TOKEN))

    assert find_chunk_boundaries(io.BytesIO(data), 2, [TOKEN]) == [0, start, size]
