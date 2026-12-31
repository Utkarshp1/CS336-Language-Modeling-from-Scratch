import math

def cosine_lr_schedule(it, max_learning_rate, min_learning_rate,
                       warmup_iters, cosine_cycle_iters):
    if it < warmup_iters:
        return it/warmup_iters * max_learning_rate
    elif it <= cosine_cycle_iters:
        frac = (it - warmup_iters) / (cosine_cycle_iters - warmup_iters)
        lr_diff = (max_learning_rate - min_learning_rate)
        return min_learning_rate + 0.5 * (1 + math.cos(frac * math.pi)) * lr_diff
    else:
        return min_learning_rate