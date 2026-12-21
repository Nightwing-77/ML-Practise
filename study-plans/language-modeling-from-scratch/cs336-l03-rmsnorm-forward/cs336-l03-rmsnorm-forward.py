import torch

def rmsnorm(x: torch.Tensor, g: torch.Tensor, epsilon: float) -> torch.Tensor:
    x_fp32 = x.float()

    variance = torch.mean(x_fp32 ** 2, dim=-1, keepdim=True)

    norm = x_fp32 * torch.rsqrt(variance + epsilon)

    return (norm * g.float()).to(x.dtype)