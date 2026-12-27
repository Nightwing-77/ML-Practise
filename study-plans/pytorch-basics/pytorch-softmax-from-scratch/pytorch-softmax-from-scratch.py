import torch

def softmax(logits: torch.Tensor) -> torch.Tensor:
    max_val = torch.max(logits, dim=-1, keepdim=True).values

    shifted = logits - max_val

    exp_logits = torch.exp(shifted)

    denom = torch.sum(exp_logits, dim=-1, keepdim=True)

    return exp_logits / denom