import os
import sys
import time
import pickle
from pathlib import Path
from dataclasses import dataclass

module_dir = Path(__file__).resolve().parent.parent
sys.path.append(str(module_dir))

from tokeniser import BPETokeniser

@dataclass
class Dataset:
    name: str
    train_data_path: str | os.PathLike
    val_data_path : str | os.PathLike
    tokeniser_dir_path: str | os.PathLike
    tokeniser: BPETokeniser | None = None

def get_compression_ratio(token_seq, input_str):
    return len(input_str.encode("utf-8")) / len(token_seq)

def get_tokeniser_throughput(text, tokeniser):
    start_time = time.time()
    tokeniser.encode(text)
    end_time = time.time()

    return len(text.encode("utf-8")) / (end_time - start_time)

def load_tokeniser(dataset : Dataset):
    with open(dataset.tokeniser_dir_path / "special_tokens.pkl", "rb") as f:
        special_tokens = pickle.load(f)

    dataset.tokeniser = BPETokeniser.from_file(
        dataset.tokeniser_dir_path / "vocab.pkl",
        dataset.tokeniser_dir_path / "merges.pkl",
        special_tokens
    )

if __name__ == '__main__':
    doc_limit = 20
    special_token = "<|endoftext|>"
    tiny_stories = Dataset(
        name="TinyStoriesV2-GPT4",
        train_data_path= module_dir.parent / Path("data/TinyStoriesV2-GPT4-train.txt"),
        val_data_path= module_dir.parent / Path("data/TinyStoriesV2-GPT4-valid.txt"),
        tokeniser_dir_path= module_dir.parent / Path("artifacts/TinyStoriesV2-GPT4")
    )
    load_tokeniser(tiny_stories)

    with open(tiny_stories.val_data_path, "r", encoding="utf-8") as f:
        file_content = f.read()

    docs = special_token.join(file_content.split(special_token)[:doc_limit])
    tokeniser_throughput = get_tokeniser_throughput(docs, tiny_stories.tokeniser)

    with open(tiny_stories.train_data_path, "r", encoding="utf-8") as f:
        file_content = f.read()

    est_time = len(file_content.encode("utf-8")) / tokeniser_throughput
    print(f"Time taken to tokenise TinyStoriesV2 train: {est_time}")