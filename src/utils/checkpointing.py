import os
import typing

import torch

def save_checkpoint(model: torch.nn.Module,
                    optimiser: torch.optim.Optimizer,
                    iteration: int,
                    out: str | os.PathLike | typing.BinaryIO | typing.IO[bytes]):
    state_dict = {
        'iteration': iteration,
        'model': model.state_dict(),
        'optimiser': optimiser.state_dict()
    }

    torch.save(state_dict, out)

def load_checkpoint(src : str | os.PathLike | typing.BinaryIO | typing.IO[bytes],
                    model: torch.nn.Module,
                    optimiser: torch.optim.Optimizer) -> int:

    if not os.path.isfile(src):
        raise RuntimeError("=> no checkpoint found at '{}'" .format(src))

    # Required because weights_only = True loads doesn't allow to load
    # integers.
    torch.serialization.add_safe_globals([int])

    state_dict = torch.load(src)
    model.load_state_dict(state_dict['model'])
    optimiser.load_state_dict(state_dict['optimiser'])
    return state_dict['iteration']