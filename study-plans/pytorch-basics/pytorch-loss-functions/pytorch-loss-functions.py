import torch

def compute_loss(pred: torch.Tensor, target: torch.Tensor, method: str, delta: float = 1.0) -> torch.Tensor:
    """
    Returns a scalar float32 loss tensor connected to pred.
    """
    if method == "mse":
        result = pred - target
        return torch.mean(result ** 2)

    elif method == "cross_entropy":
        # Numerically stable log-sum-exp
        max_logits = torch.max(pred, dim=1, keepdim=True).values
        log_sum_exp = max_logits + torch.log(
            torch.sum(torch.exp(pred - max_logits), dim=1, keepdim=True)
        )

        # Gather the logits corresponding to target classes
        target_logits = pred.gather(1, target.unsqueeze(1))

        # Mean loss across rows
        return torch.mean(log_sum_exp - target_logits)

    elif method == "huber":
        error = torch.abs(pred - target)

        # Piecewise Huber loss
        loss = torch.where(
            error <= delta,
            0.5 * error ** 2,
            delta * (error - 0.5 * delta)
        )

        return torch.mean(loss)