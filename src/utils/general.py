import os
import random
from pathlib import Path

import torch
import numpy as np

def _find_project_root(marker: str = "pyproject.toml") -> Path:
    """Return the closest ancestor of this file that contains `marker`."""
    for parent in Path(__file__).resolve().parents:
        if (parent / marker).is_file():
            return parent
    raise FileNotFoundError(f"No {marker} found above {__file__}")

PROJECT_ROOT = _find_project_root()

REQUIRED_ENV_VARS = [
    'WANDB_API_KEY',
    'WANDB_MODE'
]

def resolve_path(path: str | Path) -> Path:
    """Turn a path relative to the project root into an absolute path.

    Absolute paths are returned unchanged.
    """
    return PROJECT_ROOT / path

def seed_everything(base_seed: int = 42) -> np.random.SeedSequence:
    """
    Seeds Python, NumPy (legacy), and PyTorch global states, and returns
    a dedicated SeedSequence for spawning independent default_rng instances.
    """
    # 1. Create master SeedSequence
    master_ss = np.random.SeedSequence(base_seed)

    # 2. Spawn 4 child sequences: 3 for global libraries, 1 reserved for your codebase
    py_ss, np_legacy_ss, torch_ss, app_ss = master_ss.spawn(4)

    # 3. Seed legacy global states
    random.seed(int(py_ss.generate_state(1)[0]))
    np.random.seed(int(np_legacy_ss.generate_state(1)[0]))

    torch.manual_seed(int(torch_ss.generate_state(1)[0]))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(torch_ss.generate_state(1)[0]))

    # 4. Return the isolated SeedSequence for your own functions/classes
    return app_ss

def get_rng(ss: np.random.SeedSequence | None = None) -> np.random.Generator:
    """Spawns a new Generator from ss, or creates an unseeded one if ss is None."""
    seed = ss.spawn(1)[0] if ss is not None else None
    return np.random.default_rng(seed)

def extract_required_kwargs(full_kwargs : dict, req_keys: list[str]):
    return {k : v for k, v in full_kwargs.items() if k in req_keys}

def check_required_env_vars():
    required_vars = {var_name: os.environ.get(var_name) for var_name in REQUIRED_ENV_VARS}
    missing_vars = [var_name for var_name, value in required_vars.items() if not value]

    if missing_vars:
        error_msg = f"Missing required environment variables: {', '.join(missing_vars)}"
        raise ValueError(error_msg)