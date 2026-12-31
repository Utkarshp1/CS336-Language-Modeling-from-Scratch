from pathlib import Path

import torch
import numpy as np

from utils import resolve_path

module_dir = Path(__file__).resolve().parent.parent

def load_encoded_data(data_config):
    train_data = np.load(resolve_path(data_config.encoded_train_data), mmap_mode='r')
    val_data = np.load(resolve_path(data_config.encoded_val_data), mmap_mode='r')

    return train_data, val_data

def _load_batch(tokenised_data: np.ndarray, context_length: int,
                start_indices: np.ndarray, device: str = 'cpu'):
    window = np.arange(context_length)
    X_indices = start_indices + window
    y_indices = start_indices + window + 1

    X = torch.from_numpy(tokenised_data[X_indices].astype(np.int64)).to(device)
    y = torch.from_numpy(tokenised_data[y_indices].astype(np.int64)).to(device)

    return X, y

def load_batch(tokenised_data: np.ndarray, batch_size: int, context_length: int,
               device: str = 'cpu',
               numpy_rng : np.random.Generator = np.random.default_rng()):
    low, high = 0, tokenised_data.shape[0] - context_length
    start_indices = numpy_rng.integers(low, high, size=(batch_size, 1))

    return _load_batch(tokenised_data, context_length, start_indices, device)

def load_val_batch(tokenised_data: np.ndarray, batch_size: int,
                   context_length: int, device: str = 'cpu'):
    high = tokenised_data.shape[0] - context_length
    for i in range(0, high, batch_size * context_length):
        start_indices = np.arange(
            i, min(high, i + batch_size * context_length),
            context_length)[:, None]

        yield _load_batch(tokenised_data, context_length, start_indices, device)

if __name__ == '__main__':
    data_path = module_dir / "artifacts/TinyStoriesV2-GPT4/vocab_10000/val_data.npy"
    dataset = np.load(data_path, mmap_mode='r')
    X, y = load_batch(dataset, 32, 100)
    assert X.shape == (32, 100), f"Expected (32, 100), got {tuple(X.shape)}"
    assert y.shape == (32, 100), f"Expected (32, 100), got {tuple(y.shape)}"
    assert torch.all(X[:, 1:] == y[:, :-1])

    # Test val loader
    loader = load_val_batch(np.arange(23), batch_size=2, context_length=4)
    for X, y in loader:
        print(X, y)