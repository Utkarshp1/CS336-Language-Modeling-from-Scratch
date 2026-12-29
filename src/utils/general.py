import torch

def extract_required_kwargs(full_kwargs : dict, req_keys: list[str]):
    return {k : v for k, v in full_kwargs.items() if k in req_keys}

def clip_gradients(params, max_l2_norm, eps = 1e-6):
    # model.parameters() returns an iterator which can only be consumed
    # once, so have to create a list containing all the params first
    params = [p for p in params if p.grad is not None]

    # Use vector_norm instead of matrix_norm. vector_norm with dim = None
    # flattens the input tensor first and then computes the norm. Also,
    # matrix_norm expects a tensor of atleast two dimensions which can
    # fail for RMSNorm whose gain parameter is a vector of dim d_model.
    # Also, `dtype=torch.float32`. This first typecast p.grad to float32
    # before calculating the norm. This is important for mixed-precision
    # training where the gradients can be in FP16.
    norm = sum([torch.linalg.vector_norm(p.grad, dim=None, dtype=torch.float32) ** 2 for p in params])
    norm = norm ** 0.5

    if norm >= max_l2_norm:
        for p in params:
            # Do in-place mul. Can even do p.grad *= (max_l2_norm / (norm + eps))
            p.grad.mul_(max_l2_norm / (norm + eps))