import math
import functools
import contextlib
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional, Callable

import triton
import triton.language as tl


def truncate_to_multiple(
    tensors: Tuple[torch.Tensor],
    cu_seqlens: torch.Tensor,
    block_size: int,
) -> Tuple[Tuple[torch.Tensor], torch.Tensor]:
    batch_seqlen = cu_seqlens[-1].item()

    seqlens = (cu_seqlens[1:] - cu_seqlens[:-1])
    truncate_seqlens = seqlens - seqlens % block_size

    seq_position_idx = torch.arange(0, batch_seqlen, dtype=torch.int, device=cu_seqlens.device)
    seq_batch_idx = (seq_position_idx[:, None] >= cu_seqlens).sum(dim=-1).sub(1)

    batch_start_idx = cu_seqlens[:-1]
    batch_end_idx = cu_seqlens[:-1] + truncate_seqlens

    truncate_mask = (seq_position_idx >= batch_start_idx[seq_batch_idx]) \
                        & (seq_position_idx < batch_end_idx[seq_batch_idx])
    
    trunc_tensors = tuple(t[truncate_mask, ...] for t in tensors)
    truncate_cu_seqlens = torch.cat(
        (torch.zeros((1,), dtype=torch.int, device=truncate_seqlens.device), truncate_seqlens), dim=0
    ).cumsum(dim=0)
    
    return trunc_tensors, truncate_cu_seqlens


def custom_device_ctx(index: int):
    return torch.cuda.device(index)

def input_guard(
    fn: Callable[..., torch.Tensor]
) -> Callable[..., torch.Tensor]:
    """
    A decorator to make sure all input tensors are contiguous and set the device based on input tensors.
    """

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        contiguous_args = (i if not isinstance(i, torch.Tensor) else i.contiguous() for i in args)
        contiguous_kwargs = {k: (v if not isinstance(v, torch.Tensor) else v.contiguous()) for k, v in kwargs.items()}

        tensor = None
        for arg in args:
            if isinstance(arg, torch.Tensor):
                tensor = arg
                break
        if tensor is None:
            for value in kwargs.values():
                if isinstance(value, torch.Tensor):
                    tensor = value
                    break

        if tensor is not None:
            ctx = custom_device_ctx(tensor.device.index)
        else:
            ctx = contextlib.nullcontext()

        with ctx:
            return fn(*contiguous_args, **contiguous_kwargs)

    return wrapper

@triton.jit
def store_seq_ids_kernel(
    cu_seqlens_ptr,
    output_ptr,
    BLOCK_SIZE: tl.constexpr = 128,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    st_idx = tl.load(cu_seqlens_ptr + pid)
    ed_idx = tl.load(cu_seqlens_ptr + pid + 1)
    seqlen = ed_idx - st_idx
    num_block = tl.cdiv(seqlen, BLOCK_SIZE)
    output_ptr += st_idx
    for i in range(num_block):
        tl.store(
            output_ptr + i * BLOCK_SIZE + offs, 
            i * BLOCK_SIZE + offs,
            mask=i * BLOCK_SIZE + offs < seqlen,
        )

@input_guard
def get_sequence_ids(
    cu_seqlens: torch.Tensor, # [b]
):
    max_length = cu_seqlens[-1].item()
    batch_size = cu_seqlens.shape[-1] - 1
    seq_ids = torch.empty(max_length, dtype=torch.int, device=cu_seqlens.device)
    grid = (batch_size,)
    store_seq_ids_kernel[grid](
        cu_seqlens,
        seq_ids,
    )
    return seq_ids
