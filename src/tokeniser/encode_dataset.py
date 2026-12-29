import os
import sys
import time
import pickle
from pathlib import Path
from dataclasses import dataclass

from tqdm import tqdm
import numpy as np

module_dir = Path(__file__).resolve().parent.parent

from bpe import BPETokeniser

@dataclass
class Dataset:
    name: str
    train_data_path: str | os.PathLike
    val_data_path : str | os.PathLike
    tokeniser_dir_path: str | os.PathLike
    tokeniser: BPETokeniser | None = None

def load_tokeniser(dataset : Dataset):
    with open(dataset.tokeniser_dir_path / "special_tokens.pkl", "rb") as f:
        special_tokens = pickle.load(f)

    dataset.tokeniser = BPETokeniser.from_file(
        dataset.tokeniser_dir_path / "vocab.pkl",
        dataset.tokeniser_dir_path / "merges.pkl",
        special_tokens
    )

if __name__ == '__main__':
    tiny_stories = Dataset(
        name = "TinyStoriesV2-GPT4",
        train_data_path = module_dir.parent / Path("data/TinyStoriesV2-GPT4-train.txt"),
        val_data_path = module_dir.parent / Path("data/TinyStoriesV2-GPT4-valid.txt"),
        # val_data_path = module_dir.parent / Path("data/tokeniser_debug.txt"),
        tokeniser_dir_path = module_dir.parent / Path("artifacts/TinyStoriesV2-GPT4")
    )
    load_tokeniser(tiny_stories)

    token_ids = []
    with open(tiny_stories.val_data_path, "r", encoding="utf-8") as file:
        itr = tiny_stories.tokeniser.encode_iterable(file)
        token_ids = [id for id in tqdm(itr)]

    token_ids = np.array(token_ids, dtype=np.uint16)
    np.save(tiny_stories.tokeniser_dir_path / "val_data.npy", token_ids)

    # print(np.load(tiny_stories.tokeniser_dir_path / "val_data.npy"))
    assert np.all(token_ids == np.load(tiny_stories.tokeniser_dir_path / "val_data.npy"))