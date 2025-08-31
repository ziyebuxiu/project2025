import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import flex_attention, create_block_mask
from einops import rearrange, repeat
from .utils import tensor_cache

def create_mask_mod(
    window_size: int,
    sink_size: int,
    block_size: int,
):
    block_window_size = window_size // block_size - 1
    def get_block_id(idx: torch.Tensor):
        return idx // block_size
    def sliding_window_with_sink(q, h, q_idx, kv_idx):
        mask = (get_block_id(kv_idx) >= get_block_id(q_idx) - block_window_size) \
            | (kv_idx <= sink_size)
        mask = mask & (q_idx >= kv_idx)
        return mask
    return sliding_window_with_sink

@tensor_cache
def create_block_mask_with_cache(
    window_size, sink_size, block_size, B, H, Q_LEN, KV_LEN,
):
    mask_mod = create_mask_mod(window_size, sink_size, block_size)
    block_mask = create_block_mask(
        mask_mod, B=B, H=H, Q_LEN=Q_LEN, KV_LEN=KV_LEN
    )
    return block_mask


def create_score_mod(
    attn_mask: torch.Tensor,
):
    block_window_size = window_size // block_size - 1
    def get_block_id(idx: torch.Tensor):
        return idx // block_size
    def score_mod(score: torch.Tensor, b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor):
        mask = (get_block_id(kv_idx) >= get_block_id(q_idx) - block_window_size) \
            | (kv_idx <= sink_size)
        mask = mask & (q_idx >= kv_idx)
        mask = mask & attn_mask[b, kv_idx]
        score = torch.where(mask, score, float('-inf'))
        return score
    return score_mod


def sliding_window_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: torch.Tensor,
    sink_size: int,
    window_size: int,
    block_size: int,
    softmax_scale: float
):
    B, HQ, T, K, V = *q.shape, v.shape[-1]
    H = k.shape[1]
    G = HQ // H

    if HQ != H:
        k = repeat(k, 'B H T K -> B (H G) T K', G=G)
        v = repeat(v, 'B H T V -> B (H G) T V', G=G)
        g = repeat(g, 'B H T -> B (H G) T', G=G)
    score_mod = create_score_mod(attn_mask)
    block_mask = create_block_mask_with_cache(
        window_size, sink_size, block_size, B=B, H=HQ, Q_LEN=T, KV_LEN=T
    )
    o = flex_attention(
        query=q,
        key=k,
        value=v,
        score_mod=score_mod,
        block_mask=block_mask,
        scale=softmax_scale,
    )
    return o

if __name__ == '__main__':
    q = torch.randn(2, 4, 256, 64).cuda().requires_grad_()
    k = torch.randn(2, 4, 256, 64).cuda().requires_grad_()
    v = torch.randn(2, 4, 256, 64).cuda().requires_grad_()
    attn_mask = torch.ones((2, 256), dtype=torch.bool).cuda()
    gk = k # * torch.sigmoid(g).unsqueeze(-1)
    gv = v # * torch.sigmoid(g).unsqueeze(-1)
    sink_size = 1
    window_size = 64
    block_size = 4
    token_counts = 1
    softmax_scale = 64 ** -0.5
    o = sliding_window_attention(q, gk, gv, attn_mask, sink_size, window_size, block_size, softmax_scale)
    print(o.shape)
    loss = o.sum()
    loss.backward()
    print(torch.any(q.grad.isnan()), q.grad)
    print(torch.any(k.grad.isnan()), k.grad)    
    print(torch.any(v.grad.isnan()), v.grad)
