import torch

def silu(x):
    return x * torch.sigmoid(x)

def softmax(x : torch.Tensor, dim : int):
    '''
    Softmax is invariant to adding any constant c to all inputs. So to
    prevent exp(v_i) -> inf for large values if v_i, we substract the
    max_val. This way all the values becomes <= 0.
    '''

    max_val = x.amax(dim = dim, keepdim = True)
    x = x - max_val
    x = torch.exp(x)

    return x / x.sum(dim = dim, keepdim = True)