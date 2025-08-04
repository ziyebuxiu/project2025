import math
import functools
import contextlib
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional, Callable

import triton
import triton.language as tl

from .mola_kernel import mola_attention


def next_power_of_2(n: int) -> int:
    """Return the smallest power of 2 greater than or equal to n."""
    if n <= 0:
        return 1
    return 1 << (n - 1).bit_length()


def mola_attention_forward(
    module,
    q, # [s, h, d]
    q_ids,  # [s]
    k,  # [s, h, d]
    v,  # [s, h, d]
    q_cu_seqlens, # [b + 1]
    kv_cu_seqlens, # [b + 1]
    batch_size: int,
    num_heads: int,
    sm_scale: float,
) -> torch.Tensor:
    head_dim = q.shape[-1]
    head_dim_pow2 = next_power_of_2(k.shape[-1])
    pad_dim = head_dim_pow2 - head_dim

    if pad_dim > 0:
        q = F.pad(q, (0, pad_dim), mode="constant", value=0)
        k = F.pad(k, (0, pad_dim), mode="constant", value=0)
        v = F.pad(v, (0, pad_dim), mode="constant", value=0)
    
    outputs = mola_attention(
        q,
        q_ids,
        k,
        v,
        q_cu_seqlens,
        kv_cu_seqlens,
        batch_size,
        num_heads,
        sm_scale,
    )
    if pad_dim > 0:
        outputs = outputs[..., :head_dim]
    return outputs
