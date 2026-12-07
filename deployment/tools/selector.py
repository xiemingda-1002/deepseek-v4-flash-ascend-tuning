"""Host-side admission for the first shared hot-cache QLI experiment."""


def is_hot32_mixed_wave(offsets, seq_lens, *, num_decodes, num_prefills, rows):
    """Recognize the two frozen eager waves captured on the eight ranks."""
    if num_prefills != 1 or num_decodes not in (10, 11):
        return False
    if len(offsets) != num_decodes + 2 or len(seq_lens) != num_decodes + 1:
        return False
    decode_rows = num_decodes * 8
    if rows != decode_rows + 4179 or offsets[-1] != rows:
        return False
    if offsets[:-1] != list(range(0, decode_rows + 1, 8)):
        return False
    if seq_lens[-1] != 28672 + 4179:
        return False
    return all(32768 <= end <= 34000 for end in seq_lens[:-1])
