import math
import functools
import contextlib
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional, Callable

import triton
import triton.language as tl

from .mola_kernel import mixture_attention


def next_power_of_2(n: int) -> int:
    """Return the smallest power of 2 greater than or equal to n."""
    if n <= 0:
        return 1
    return 1 << (n - 1).bit_length()


def mixture_attention_forward(
    q, # [s, n, h]
    k,  # [s, n, h]
    v,  # [s, n, h]
    attn_mask, 
    q_cu_seqlens, # [b + 1]
    kv_cu_seqlens, # [b + 1]
    batch_size: int,
    num_heads: int,
    window_size: int,
    softmax_scale: float | None,
) -> torch.Tensor:
    head_dim = q.shape[-1]
    head_dim_pow2 = next_power_of_2(k.shape[-1])
    pad_size = head_dim_pow2 - head_dim

    if pad_size > 0:
        q = F.pad(q, (0, pad_size))
        k = F.pad(k, (0, pad_size))
        v = F.pad(v, (0, pad_size))
    
    if softmax_scale is None:
        softmax_scale = head_dim ** -0.5
    outputs = mixture_attention(
        q,
        k,
        v,
        attn_mask,
        q_cu_seqlens,
        kv_cu_seqlens,
        batch_size,
        num_heads,
        window_size,
        softmax_scale,
    )
    if pad_size > 0:
        outputs = outputs[..., :head_dim]
    return outputs
