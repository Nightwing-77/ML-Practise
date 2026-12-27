import torch

def activate(x: torch.Tensor, method: str = "relu") -> torch.Tensor:
    if method == "relu":
        return torch.clamp(x, min=0.0)

    elif method == "sigmoid":
        z = torch.clamp(x, -80, 80)
        return 1.0 / (1.0 + torch.exp(-z))

    elif method == "tanh":
        z = torch.clamp(2.0 * x, -80, 80)
        e = torch.exp(z)
        return (e - 1.0) / (e + 1.0)

    elif method == "leaky_relu":
        return torch.where(x > 0, x, 0.01 * x)

    raise ValueError("Unsupported activation method")