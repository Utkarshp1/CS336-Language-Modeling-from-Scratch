from pathlib import Path

import torch
import numpy as np

module_dir = Path(__file__).resolve().parent.parent

def load_batch(tokenised_data: np.ndarray, batch_size: int, context_length: int,
               device: str = 'cpu',
               numpy_rng : np.random.Generator = np.random.default_rng()):
    low, high = [0, tokenised_data.shape[0] - context_length]
    start_indices = numpy_rng.integers(low, high, size=(batch_size, 1))

    window = np.arange(context_length)
    X_indices = start_indices + window
    y_indices = start_indices + window + 1

    X = torch.from_numpy(tokenised_data[X_indices].astype(np.int64)).to(device)
    y = torch.from_numpy(tokenised_data[y_indices].astype(np.int64)).to(device)

    return X, y

if __name__ == '__main__':
    data_path = module_dir / "artifacts/TinyStoriesV2-GPT4/val_data.npy"
    dataset = np.load(data_path, mmap_mode='r')
    X, y = load_batch(dataset, 32, 100)
    assert X.shape == (32, 100), f"Expected (32, 100), got {tuple(X.shape)}"
    assert y.shape == (32, 100), f"Expected (32, 100), got {tuple(y.shape)}"
    assert torch.all(X[:, 1:] == y[:, :-1])