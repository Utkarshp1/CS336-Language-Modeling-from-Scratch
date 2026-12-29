from collections.abc import Callable, Iterable
from typing import Optional
import torch

class AdamW(torch.optim.Optimizer):
    def __init__(self, params, lr = 1e-3, betas = (0.9, 0.95),
                 weight_decay = 1e-4, eps = 1e-8):
        defaults = {'lr': lr, 'beta_1': betas[0], 'beta_2': betas[1],
                    'weight_decay': weight_decay, 'eps': eps}
        super().__init__(params, defaults)

    def step(self, closure: Optional[Callable] = None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group['lr']
            beta_1, beta_2 = group['beta_1'], group['beta_2']
            weight_decay = group['weight_decay']
            eps = group['eps']

            for p in group['params']:
                if p.grad is None:
                    continue

                state = self.state[p]
                t = state.get('t', 1)
                m = state.get('m', torch.zeros_like(p.data))
                v = state.get('v', torch.zeros_like(p.data))
                grad = p.grad.data

                p.data -= lr * weight_decay * p.data
                m = beta_1 * m + (1 - beta_1) * grad
                v = beta_2 * v + (1 - beta_2) * (grad * grad)
                lr_t = lr * ((1 - beta_2 ** t) ** 0.5) / (1 - beta_1 ** t)
                p.data -= lr_t * (m / (v ** 0.5 + eps))

                state['t'] = t + 1
                state['m'] = m
                state['v'] = v

        return loss