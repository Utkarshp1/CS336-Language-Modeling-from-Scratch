import os
import re
import sys
import regex
import cProfile
import multiprocessing
from pathlib import Path
from functools import reduce, partial
from collections import defaultdict, Counter

module_dir = Path(__file__).resolve().parent.parent
sys.path.append(str(module_dir))

from utils.file_handling import find_chunk_boundaries

def read_file_chunks(file_path : str,
                     special_token : bytes,
                     num_processes : int = multiprocessing.cpu_count()) -> list[str]:

    with open(file_path, "rb") as f:
        boundaries = find_chunk_boundaries(f, num_processes, special_token)

        chunks = []
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            f.seek(start)
            chunks.append(f.read(end - start).decode("utf-8", errors="ignore"))

    return chunks

def pre_tokenise_chunk(chunk : str, special_tokens : list[str]) -> dict[bytes, int]:
    # Removing special tokens before pre-tokenisation
    if special_tokens:
        escaped_special_tokens = map(re.escape, special_tokens)
        docs = re.split("|".join(escaped_special_tokens), chunk)
    else:
        docs = [chunk]

    # pre-tokenise
    # regex pattern: github.com/openai/tiktoken/pull/234/files
    pattern = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    # pattern = r"\S+" # to tokenise on whitespace characters

    pre_token_count = defaultdict(int)
    for doc in docs:
        for match in regex.finditer(pattern, doc):
            word = match.group().encode("utf-8")
            word = tuple([bytes([char]) for char in word])
            pre_token_count[word] += 1

    return pre_token_count

def merge_pre_token_counts(accumulator, item):
    accumulator.update(item)  # Mutates 'accumulator' in place (much faster for large lists)

    return accumulator

def get_pairs_count(pre_token_count):
    pairs_count = defaultdict(int)
    pair_to_token_map = defaultdict(list)
    for pre_token, count in pre_token_count.items():
        for i in range(len(pre_token) - 1):
            pairs_count[pre_token[i], pre_token[i + 1]] += count
            pair_to_token_map[pre_token[i], pre_token[i + 1]].append(pre_token)

    return pairs_count, pair_to_token_map

def update_pairs_count(pairs_count, best_pair, merge_count, pre_tokens_with_best_pair, pre_token_count, pair_to_token_map):
    # print('-'*100)
    # print(pairs_count)
    # print(best_pair)
    # print(pre_tokens_with_best_pair)
    # print(pre_token_count)
    # print(merge_count)
    pairs_count[best_pair] -= merge_count
    best_pair_bytes = best_pair[0] + best_pair[1]
    del pair_to_token_map[best_pair]
    for pre_token in pre_tokens_with_best_pair:
        for i in range(len(pre_token)):
            if pre_token[i] == best_pair_bytes:
                # backward
                if i - 1 >= 0 and pre_token[i - 1] != best_pair_bytes:
                    pairs_count[pre_token[i - 1], pre_token[i]] += pre_token_count[pre_token]
                    pairs_count[pre_token[i - 1], best_pair[0]] -= pre_token_count[pre_token]
                    pair_to_token_map[pre_token[i - 1], pre_token[i]].append(pre_token)

                    assert pairs_count[pre_token[i - 1], best_pair[0]] >= 0
                elif i - 1 >= 0:
                    pairs_count[pre_token[i - 1], pre_token[i]] += pre_token_count[pre_token]
                    pairs_count[best_pair[1], best_pair[0]] -= pre_token_count[pre_token]
                    pair_to_token_map[pre_token[i - 1], pre_token[i]].append(pre_token)

                    assert pairs_count[best_pair[1], best_pair[0]] >= 0

                # forward
                if i + 1 < len(pre_token) and pre_token[i + 1] != best_pair_bytes:
                    pairs_count[pre_token[i], pre_token[i + 1]] += pre_token_count[pre_token]
                    pairs_count[best_pair[1], pre_token[i + 1]] -= pre_token_count[pre_token]
                    pair_to_token_map[pre_token[i], pre_token[i + 1]].append(pre_token)

                    assert pairs_count[best_pair[1], pre_token[i + 1]] >= 0


        # if len(pre_token) >= 2 and pre_token[0] == best_pair_bytes and pre_token[1] != best_pair_bytes:
        #     pairs_count[pre_token[0], pre_token[1]] += pre_token_count[pre_token]
        #     pairs_count[best_pair[1], pre_token[1]] -= pre_token_count[pre_token]

        # if len(pre_token) >= 2 and pre_token[-1] == best_pair_bytes:
        #     pairs_count[pre_token[-2], pre_token[-1]] += pre_token_count[pre_token]
        #     pairs_count[pre_token[-2], best_pair[0]] -= pre_token_count[pre_token]

    # print(pairs_count)

    return pairs_count, pair_to_token_map

def update_pair_to_token_map(pair_to_token_map, old_pre_token, new_pre_token, best_pair):
    for i in range(len(old_pre_token) - 1):
        if old_pre_token[i] != best_pair[0] or old_pre_token[i + 1] != best_pair[1]:
            pair_to_token_map[old_pre_token[i], old_pre_token[i + 1]].append(new_pre_token)

    return pair_to_token_map

def merge_bytes(pre_token_count, best_pair, pair_to_token_map):
    pre_tokens_with_best_pair = []
    best_pair_merge_count = 0
    best_pair_bytes = best_pair[0] + best_pair[1]
    # print("------ hello ------")
    # print(best_pair)
    # print(pair_to_token_map[best_pair])
    for pre_token in pair_to_token_map[best_pair]:
        count = pre_token_count[pre_token]
        if count:
            new_pre_token = []
            i = 0
            while i < len(pre_token):
                if i < len(pre_token) - 1 and pre_token[i] == best_pair[0] and pre_token[i + 1] == best_pair[1]:
                    new_pre_token.append(best_pair_bytes)
                    i += 2
                    best_pair_merge_count += count
                else:
                    new_pre_token.append(pre_token[i])
                    i += 1

            del pre_token_count[pre_token]

            new_pre_token = tuple(new_pre_token)
            pre_token_count[new_pre_token] = count

            pair_to_token_map = update_pair_to_token_map(pair_to_token_map, pre_token, new_pre_token, best_pair)

            if len(new_pre_token) < len(pre_token):
                pre_tokens_with_best_pair.append(new_pre_token)

    return pre_token_count, pre_tokens_with_best_pair, best_pair_merge_count

def bpe(pre_token_count, vocab_size, special_tokens):
    # chr(i).encode("utf-8") doesn't work because utf-8 will encode the
    # numbers between 128 to 255 in 2 bytes rather than 1 byte.
    vocab = {i : bytes([i]) for i in range(256)}

    for token in special_tokens:
        vocab[len(vocab)] = token.encode("utf-8")
    merges = []

    pairs_count, pair_to_token_map = get_pairs_count(pre_token_count)

    while pairs_count and len(vocab) < vocab_size:
        # merge lexicographically the greatest pair in case of ties
        best_pair = max(pairs_count.items(), key = lambda x: (x[1], x[0]))[0]
        if pairs_count[best_pair] > 0:
            assert best_pair[0] + best_pair[1] not in vocab
            vocab[len(vocab)] = best_pair[0] + best_pair[1]
            merges.append((best_pair[0], best_pair[1]))
            pre_token_count, pre_tokens_with_best_pair, merge_count = merge_bytes(pre_token_count, best_pair, pair_to_token_map)
            pairs_count, pair_to_token_map = update_pairs_count(pairs_count, best_pair, merge_count, pre_tokens_with_best_pair, pre_token_count, pair_to_token_map)
        else:
            break

    return vocab, merges

def train_bpe(input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
    **kwargs,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:

    chunks = read_file_chunks(input_path, special_tokens[0].encode("utf-8"))
    pre_tokeniser = partial(pre_tokenise_chunk, special_tokens=special_tokens)
    num_processes = multiprocessing.cpu_count()
    with multiprocessing.Pool(processes = num_processes) as pool:
        # Use imap_unordered to avoid holding all dicts in memory at once
        # Pairing pool.imap_unordered() with functools.reduce() merges
        # each dictionary the moment a worker finishes, meaning you never
        # have to store every intermediate dictionary in RAM simultaneously.

        # imap_unordered has lazy execution instead of blocking execution unlike
        # pool.map. This is useful for processing large datasets where you want
        # results as soon as each finishes, regardless of order.
        pre_token_counts = pool.imap_unordered(pre_tokeniser, chunks)

        pre_token_count = reduce(merge_pre_token_counts, pre_token_counts, Counter())

    return bpe(pre_token_count, vocab_size, special_tokens)

if __name__ == '__main__':
    special_tokens = ["<|endoftext|>"]
    num_processes = multiprocessing.cpu_count()
    vocab_size = 1000
    chunks = read_file_chunks("../../data/TinyStoriesV2-GPT4-train.txt", b"<|endoftext|>")
    # chunks = read_file_chunks("../../data/tokeniser_debug.txt", b"<|endoftext|>")
    # chunks = read_file_chunks("../../data/tokeniser_debug1.txt", b"<|endoftext|>")
    # print(chunks)
    pre_tokeniser = partial(pre_tokenise_chunk, special_tokens=special_tokens)

    print(len(chunks))
    # breakpoint()

    with multiprocessing.Pool(processes = num_processes) as pool:
        # Use imap_unordered to avoid holding all dicts in memory at once
        # Pairing pool.imap_unordered() with functools.reduce() merges
        # each dictionary the moment a worker finishes, meaning you never
        # have to store every intermediate dictionary in RAM simultaneously.

        # imap_unordered has lazy execution instead of blocking execution unlike
        # pool.map. This is useful for processing large datasets where you want
        # results as soon as each finishes, regardless of order.
        pre_token_counts = pool.imap_unordered(pre_tokeniser, chunks)

        pre_token_count = reduce(merge_pre_token_counts, pre_token_counts, Counter())

    # print(pre_token_count)
    # pre_tokenise_chunk(chunks[0], special_tokens)
    cProfile.run("bpe(pre_token_count, vocab_size, special_tokens)")
    # breakpoint()