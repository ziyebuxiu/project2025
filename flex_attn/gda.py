import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import flex_attention, create_block_mask
from einops import rearrange, repeat
from .utils import tensor_cache


def casual(q, h, q_idx, kv_idx):
    return q_idx >= kv_idx

@tensor_cache
def create_block_mask_with_cache(
    B, H, Q_LEN, KV_LEN,
):
    block_mask = create_block_mask(
        casual, B=B, H=H, Q_LEN=Q_LEN, KV_LEN=KV_LEN
    )
    return block_mask

def create_score_mod(
    attn_mask: torch.Tensor,
    gate_score: torch.Tensor,
    gate_mask: torch.Tensor,
    sink_size: int, 
    window_size: int, 
    block_size: int,
):
    block_window_size = window_size // block_size - 1
    def get_block_id(idx: torch.Tensor):
        return idx // block_size
    def score_mod(score: torch.Tensor, b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor):
        mask = gate_mask[b, h, kv_idx] \
            | (get_block_id(kv_idx) >= get_block_id(q_idx) - block_window_size) \
            | (kv_idx <= sink_size)
        mask = mask & (q_idx >= kv_idx)
        mask = mask & (attn_mask[b, kv_idx])
        score = torch.where(mask, score, float('-inf')) + torch.log(gate_score[b, h, kv_idx])
        return score
    return score_mod

def create_dilated_mask(g: torch.Tensor, block_size: int, token_counts: int):
    T = g.shape[-1]
    if T % block_size != 0:
        g = F.pad(g, (0, block_size - T % block_size), value=float('-inf'))
    g = rearrange(g, 'B H (TC C) -> B H TC C', C=block_size)
    topk_indices = torch.topk(g, k=token_counts, dim=-1).indices
    m = torch.zeros_like(g, dtype=torch.bool).scatter_(-1, topk_indices, True)
    m = rearrange(m, 'B H TC C -> B H (TC C)')
    if T % block_size != 0:
        m = m[..., :T].contiguous()
    return m

def gated_dilated_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    attn_mask: torch.Tensor,
    window_size: int,
    sink_size: int,
    block_size: int,
    token_counts: int,
    softmax_scale: float = None
):
    B, HQ, T, K, V = *q.shape, v.shape[-1]
    H = k.shape[1]
    G = HQ // H
    if attn_mask is None:
        attn_mask = torch.ones((B, T), dtype=torch.bool, device=q.device)
    if HQ != H:
        k = repeat(k, 'B H T K -> B (H G) T K', G=G)
        v = repeat(v, 'B H T V -> B (H G) T V', G=G)
        g = repeat(g, 'B H T -> B (H G) T', G=G)
    g = g * attn_mask.unsqueeze(1)
    g_mask = create_dilated_mask(g, block_size, token_counts)
    score_mod = create_score_mod(attn_mask, g, g_mask, sink_size=sink_size, window_size=window_size, block_size=block_size)
    block_mask = create_block_mask_with_cache(B=B, H=HQ, Q_LEN=T, KV_LEN=T)
    o = flex_attention(
        query=q,
        key=k,
        value=v,
        block_mask=block_mask,
        score_mod=score_mod,
        scale=softmax_scale,
    )
    return o

if __name__ == '__main__':
    q = torch.randn(2, 4, 256, 64).cuda().requires_grad_()
    k = torch.randn(2, 4, 256, 64).cuda().requires_grad_()
    v = torch.randn(2, 4, 256, 64).cuda().requires_grad_()
    g = torch.randn(2, 4, 256).cuda().requires_grad_()
    attn_mask = torch.ones((2, 256), dtype=torch.bool).cuda()
    gk = k # * torch.sigmoid(g).unsqueeze(-1)
    gv = v # * torch.sigmoid(g).unsqueeze(-1)
    sink_size = 1
    window_size = 64
    block_size = 4
    token_counts = 1
    softmax_scale = 64 ** -0.5
    o = gated_dilated_attention(q, gk, gv, torch.sigmoid(g), attn_mask, sink_size, window_size, block_size, token_counts, softmax_scale)
    print(o.shape)
    loss = o.sum()
    loss.backward()
    print(torch.any(q.grad.isnan()), q.grad)
    print(torch.any(k.grad.isnan()), k.grad)    
    print(torch.any(v.grad.isnan()), v.grad)
    print(torch.any(g.grad.isnan()), g.grad)
