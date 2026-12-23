import torch

def causal_gqa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:

    B, Hq, S, D = q.shape
    Hkv = k.shape[1]

    original_dtype = q.dtype

    G = Hq // Hkv

    # Convert to float32 for computation
    q = q.float()
    k = k.float()
    v = v.float()

    # Group query heads
    q = q.reshape(B, Hkv, G, S, D)

    # Broadcast KV heads across query groups
    k = k.unsqueeze(2)
    v = v.unsqueeze(2)

    # Attention scores
    scores = q @ k.transpose(-2, -1)
    scores = scores / (D ** 0.5)

    # Causal mask
    mask = torch.triu(
        torch.ones(S, S, device=q.device, dtype=torch.bool),
        diagonal=1
    )

    scores = scores.masked_fill(mask, float("-inf"))

    # Softmax
    attn = torch.softmax(scores, dim=-1)

    # Weighted sum
    out = attn @ v

    # Restore original shape and dtype
    out = out.reshape(B, Hq, S, D)

    return out.to(original_dtype)