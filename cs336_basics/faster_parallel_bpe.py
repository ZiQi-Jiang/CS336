import os
from collections import Counter, defaultdict
from multiprocessing import Pool
from typing import BinaryIO

import regex as re


PAT = re.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")
BYTE_TOKENS = tuple(bytes([value]) for value in range(256))
END_OF_TEXT = "<|endoftext|>"


def find_chunk_boundaries(
    file: BinaryIO, desired_num_chunks: int, split_special_token: bytes
) -> list[int]:
    """Find document-aligned offsets, following pretokenization_example.py."""
    if desired_num_chunks < 1 or not split_special_token:
        raise ValueError("a positive chunk count and a nonempty separator are required")

    file_size = file.seek(0, os.SEEK_END)
    boundaries = [0]
    overlap_size = len(split_special_token) - 1

    for index in range(1, desired_num_chunks):
        offset = file_size * index // desired_num_chunks
        if offset <= boundaries[-1]:
            continue

        file.seek(offset)
        overlap = b""
        while block := file.read(64 * 1024):
            data = overlap + block
            found_at = data.find(split_special_token)
            if found_at != -1:
                boundaries.append(file.tell() - len(data) + found_at)
                break

            # Preserve a marker that straddles two consecutive reads.
            overlap = data[-overlap_size:] if overlap_size else b""
        else:
            break

    if boundaries[-1] != file_size:
        boundaries.append(file_size)
    return boundaries


def _count_pretokens(text: str, special_tokens: tuple[str, ...]) -> Counter[str]:
    special_pattern = "|".join(re.escape(token) for token in special_tokens)
    chunks = re.splititer(special_pattern, text) if special_pattern else (text,)
    counts = Counter()
    for chunk in chunks:
        counts.update(match.group() for match in PAT.finditer(chunk))
    return counts


def _pretokenize_chunk(task: tuple[str, int, int, tuple[str, ...]]) -> Counter[str]:
    input_path, start, end, special_tokens = task
    with open(input_path, "rb") as file:
        file.seek(start)
        text = file.read(end - start).decode("utf-8")

    # Match the universal-newline handling of the original text-mode reader.
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return _count_pretokens(text, special_tokens)


def _pretokenize(input_path, special_tokens: tuple[str, ...], num_processes: int | None) -> Counter[str]:
    if num_processes is not None and num_processes < 1:
        raise ValueError("num_processes must be at least 1")

    # Avoid process startup overhead on small inputs by default.
    if num_processes is None:
        file_size = os.path.getsize(input_path)
        num_processes = min(8, os.cpu_count() or 1, max(1, file_size // (8 * 1024 * 1024)))

    # The course datasets have a single, unambiguous document separator.
    # For other special-token configurations, preserve the exact original split behavior.
    if num_processes > 1 and special_tokens == (END_OF_TEXT,):
        with open(input_path, "rb") as file:
            boundaries = find_chunk_boundaries(file, num_processes, END_OF_TEXT.encode("utf-8"))

        tasks = [
            (os.fspath(input_path), start, end, special_tokens)
            for start, end in zip(boundaries, boundaries[1:])
        ]
        if len(tasks) > 1:
            counts = Counter()
            with Pool(processes=len(tasks)) as pool:
                for chunk_counts in pool.imap_unordered(_pretokenize_chunk, tasks):
                    counts.update(chunk_counts)
            return counts

    with open(input_path, encoding="utf-8") as file:
        return _count_pretokens(file.read(), special_tokens)


def bpe(input_path, vocab_size, special_tokens, num_processes=None):
    """Train the original byte-level BPE with parallel counting and cached pair frequencies."""
    special_tokens = tuple(special_tokens)
    vocab = dict(enumerate(BYTE_TOKENS))
    for special_token in special_tokens:
        vocab[len(vocab)] = special_token.encode("utf-8")
    merges = []

    # Count strings first, then encode each distinct pre-token only once.
    word_frequency = _pretokenize(input_path, special_tokens, num_processes)
    words = [
        (tuple(BYTE_TOKENS[byte] for byte in word.encode("utf-8")), freq)
        for word, freq in word_frequency.items()
    ]
    del word_frequency

    pair_frequency = Counter()
    pair_to_words = defaultdict(set)
    for word_id, (word, freq) in enumerate(words):
        for pair in zip(word, word[1:]):
            pair_frequency[pair] += freq
            pair_to_words[pair].add(word_id)

    while len(vocab) < vocab_size and pair_frequency:
        merged_pair = max(pair_frequency, key=lambda pair: (pair_frequency[pair], pair))
        merged_token = merged_pair[0] + merged_pair[1]
        merges.append(merged_pair)
        vocab[len(vocab)] = merged_token

        affected_words = list(pair_to_words[merged_pair])
        for word_id in affected_words:
            word, freq = words[word_id]

            for pair, count in Counter(zip(word, word[1:])).items():
                pair_frequency[pair] -= count * freq
                pair_to_words[pair].remove(word_id)
                if pair_frequency[pair] == 0:
                    del pair_frequency[pair]
                    del pair_to_words[pair]

            new_word = []
            index = 0
            word_len = len(word)
            while index < word_len:
                if (
                    index + 1 < word_len
                    and word[index] == merged_pair[0]
                    and word[index + 1] == merged_pair[1]
                ):
                    new_word.append(merged_token)
                    index += 2
                else:
                    new_word.append(word[index])
                    index += 1

            new_word = tuple(new_word)
            for pair, count in Counter(zip(new_word, new_word[1:])).items():
                pair_frequency[pair] += count * freq
                pair_to_words[pair].add(word_id)
            words[word_id] = (new_word, freq)

    return vocab, merges
