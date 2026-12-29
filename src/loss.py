import torch

def cross_entropy_loss(pred, target):
    '''
        Typecasting to float32
        subtraction of max value
    '''

    pred, target = pred.to(torch.float32), target.to(torch.long)

    max_val = pred.amax(dim = -1, keepdim = True)
    pred = pred - max_val
    target_token_logit = torch.gather(pred, dim=-1, index=target.unsqueeze(-1)).squeeze(-1)
    pred_exp = torch.sum(torch.exp(pred), dim = -1)

    return torch.mean(-target_token_logit + torch.log(pred_exp))