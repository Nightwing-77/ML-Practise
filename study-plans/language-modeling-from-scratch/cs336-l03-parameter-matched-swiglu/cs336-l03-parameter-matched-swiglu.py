import torch

def parameter_matched_swiglu(
    x: torch.Tensor,
    w_g: torch.Tensor,
    w_v: torch.Tensor,
    w_o: torch.Tensor,
    base_params: int,
) -> dict:

    d = x.shape[-1]

    # Maximum available hidden width
    H = min(w_g.shape[-1], w_v.shape[-1], w_o.shape[0])

    # Select hidden width using parameter budget
    h = min(H, max(1, (2 * base_params + 3 * d) // (6 * d)))

    # Convert input to FP32
    x32 = x.to(torch.float32)

    # Slice weights and convert to FP32
    w_g = w_g[:, :h].to(device=x.device, dtype=torch.float32)
    w_v = w_v[:, :h].to(device=x.device, dtype=torch.float32)
    w_o = w_o[:h, :].to(device=x.device, dtype=torch.float32)

    # Gate and value projections
    gate = torch.nn.functional.silu(x32 @ w_g)
    value = x32 @ w_v

    # Elementwise gating
    hidden = gate * value

    # Output projection
    output = hidden @ w_o

    # Restore original input dtype
    output = output.to(dtype=x.dtype)

    return {
        "output": output,
        "hidden_width": h,
        "parameter_count": 3 * d * h
    }