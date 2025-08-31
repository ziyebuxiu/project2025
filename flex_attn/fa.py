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
):
    def score_mod(score: torch.Tensor, b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor):
        score = torch.where(attn_mask[b, kv_idx] & (q_idx >= kv_idx), score, float('-inf'))
        return score
    return score_mod


def full_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: torch.Tensor,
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
    block_mask = create_block_mask_with_cache(B=B, H=HQ, Q_LEN=T, KV_LEN=T)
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
    o = full_attention(q, gk, gv, attn_mask, sink_size, window_size, block_size, softmax_scale)
    print(o.shape)
    loss = o.sum()
    loss.backward()
    print(torch.any(q.grad.isnan()), q.grad)
    print(torch.any(k.grad.isnan()), k.grad)    
    print(torch.any(v.grad.isnan()), v.grad)
