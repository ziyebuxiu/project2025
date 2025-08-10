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

def pad_to_multiple(
    tensors: Tuple[torch.Tensor],
    cu_seqlens: torch.Tensor,
    block_size: int,
) -> Tuple[Tuple[torch.Tensor], torch.Tensor, torch.Tensor]:
    seqlens = cu_seqlens[1:] - cu_seqlens[:-1]  # [B]
    padded_seqlens = ((seqlens + block_size - 1) // block_size) * block_size  # [B]
    total_padded_len = padded_seqlens.sum().item()

    # 计算每个样本在pad后tensor中的起止位置
    padded_offsets = torch.cat([
        torch.zeros(1, dtype=torch.long, device=cu_seqlens.device),
        padded_seqlens.cumsum(0)
    ])  # [B+1]

    # 计算每个样本在原始tensor中的起止位置
    orig_offsets = cu_seqlens  # [B+1]

    # 生成mask向量化
    idx = torch.arange(total_padded_len, device=cu_seqlens.device)
    # batch_id: 记录每个pad后位置属于哪个batch
    batch_id = torch.bucketize(idx, padded_offsets, right=True) - 1  # [total_padded_len]
    # 在每个pad区间内的位置
    offset_in_batch = idx - padded_offsets[batch_id]
    # 真实token的mask
    mask = offset_in_batch < seqlens[batch_id]

    # 向量化拷贝数据
    padded_tensors = []
    for t in tensors:
        feature_shape = t.shape[1:]
        padded_t = t.new_zeros((total_padded_len, *feature_shape))
        # 计算每个原始token在pad后tensor中的目标位置
        # 每个batch的原始token在pad后tensor中的偏移
        src_idx = torch.arange(t.shape[0], device=cu_seqlens.device)
        batch_id_of_token = torch.bucketize(src_idx, orig_offsets, right=True) - 1  # [total_token]
        dst_idx = src_idx - orig_offsets[batch_id_of_token] + padded_offsets[batch_id_of_token]  # [total_token]
        # 拷贝
        padded_t[dst_idx] = t
        padded_tensors.append(padded_t)

    padded_cu_seqlens = padded_offsets  # [B+1]

    return tuple(padded_tensors), padded_cu_seqlens, mask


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
