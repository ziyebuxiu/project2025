import math
import functools
import contextlib
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional, Callable

import triton
import triton.language as tl

from .utils import input_guard
@triton.jit
def _attn_fwd_inner(acc, l_i, m_i, q,  #
                    K, V, Attn_mask,  #
                    stride_kn, stride_kk,  #
                    stride_vn, stride_vk,  #
                    stride_attn_n,
                    qk_scale, 
                    start_q,
                    kv_seqlen,  #
                    WINDOW_SIZE: tl.constexpr,
                    HEAD_DIM: tl.constexpr,
                    BLOCK_N: tl.constexpr, #
                    BLOCK_M: tl.constexpr,
                    SINK_SIZE: tl.constexpr,
                ):
    end_q = start_q + BLOCK_M
    offs_q = start_q + tl.arange(0, BLOCK_M)
    offs_qkk = tl.arange(0, HEAD_DIM)
    offs_vok = tl.arange(0, HEAD_DIM)
    # loop over k, v and update accumulator
    for start_kv in range(0, kv_seqlen, BLOCK_N):
        start_kv = tl.multiple_of(start_kv, BLOCK_N)
        if start_kv < end_q:
            offs_kv = start_kv + tl.arange(0, BLOCK_N)
            # -- compute qk ----
            k = tl.load(
                K + offs_kv[None, :] * stride_kn + offs_qkk[:, None] * stride_kk, 
                mask=offs_kv[None, :] < kv_seqlen
            )
            qk = tl.dot(q, k)

            attn_mask = tl.load(
                Attn_mask + offs_kv[None, :] * stride_attn_n,
                mask=offs_kv[None, :] < kv_seqlen
            )
            mask = attn_mask | (offs_q[:, None] - WINDOW_SIZE <= offs_kv[None, :])
            mask = mask | (offs_kv < SINK_SIZE)
            mask &= (offs_q[:, None] >= offs_kv[None, :]) 
            # attn_mask &= (offs_kv[None, :] < kv_seqlen)
            # attn_mask &= (offs_q[:, None] < q_seqlen)
            qk = qk * qk_scale + tl.where(mask, 0, float('-inf'))
            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            # m_mask = (m_ij == float('-inf'))
            qk -= m_ij[:, None]

            p = tl.math.exp2(qk)
            # p = tl.where(m_mask[:, None], 0, p)
            l_ij = tl.sum(p, 1)
            # -- update m_i and l_i
            alpha = tl.math.exp2(m_i - m_ij)
            # alpha = tl.where(m_mask, 0, alpha)
            l_i = l_i * alpha + l_ij
            # -- update output accumulator --
            acc = acc * alpha[:, None]
            # update acc
            v = tl.load(V + offs_kv[:, None] * stride_vn + offs_vok * stride_vk,  mask=offs_kv[:, None] < kv_seqlen)
            # p = p.to(tl.bfloat16)
            acc = tl.dot(p, v.to(tl.float32), acc)
            # update m_i and l_i
            m_i = m_ij
    return acc, l_i, m_i

# We don't run auto-tuning every time to keep the tutorial fast. Keeping
# the code below and commenting out the equivalent parameters is convenient for
# re-tuning.
# configs_fwd = [
#     triton.Config({'BLOCK_M': BM, 'BLOCK_N': BN}, num_stages=s, num_warps=w) \
#     for BM in [64] \
#     for BN in [32] \
#     for s in [4, 5, 7] \
#     for w in [2, 4] \
# ]
# @triton.autotune(configs_fwd, key=["HEAD_DIM_QK", "HEAD_DIM_VO"])
@triton.jit
def _attn_fwd(Q, K, V, M, Out, Attn_mask,
              Q_cu_seqlens,
              KV_cu_seqlens,
              sm_scale,  #
              stride_qm, stride_qh, stride_qk,  #
              stride_kn, stride_kh, stride_kk,  #
              stride_vn, stride_vh, stride_vk,  #
              stride_mm, stride_mh,
              stride_om, stride_oh, stride_ok,  #
              stride_attn_h, stride_attn_n,
              WINDOW_SIZE: tl.constexpr,
              HEAD_DIM: tl.constexpr,  #
              BLOCK_M: tl.constexpr = 64,  #
              BLOCK_N: tl.constexpr = 64,  #
              SINK_SIZE: tl.constexpr = 32,
              ):
    batch_id = tl.program_id(0)
    head_id = tl.program_id(1)
    start_id = tl.program_id(2)

    q_start = tl.load(Q_cu_seqlens + batch_id)
    q_end = tl.load(Q_cu_seqlens + batch_id + 1)
    q_seqlen = q_end - q_start
    
    kv_start = tl.load(KV_cu_seqlens + batch_id)
    kv_end = tl.load(KV_cu_seqlens + batch_id + 1)
    kv_seqlen = kv_end - kv_start

    if start_id * BLOCK_M >= q_end:
        return

    Q += q_start * stride_qm + head_id * stride_qh
    K += kv_start * stride_kn + head_id * stride_kh
    V += kv_start * stride_vn + head_id * stride_vh
    M += q_start * stride_mm + head_id * stride_mh
    Out += q_start * stride_om + head_id * stride_oh
    Attn_mask += kv_start * stride_attn_n + head_id * stride_attn_h

    # initialize offsets
    start_q = start_id * BLOCK_M
    offs_q = start_q + tl.arange(0, BLOCK_M)
    offs_qkk = tl.arange(0, HEAD_DIM)
    offs_vok = tl.arange(0, HEAD_DIM)
    # initialize pointer to m and l
    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    # load scales
    qk_scale = sm_scale
    qk_scale *= 1.44269504  # 1/log(2)
    # load q: it will stay in SRAM throughout
    q = tl.load(Q + offs_q[:, None] * stride_qm + offs_qkk * stride_qk, mask=offs_q[:, None] < q_seqlen)

    acc, l_i, m_i = _attn_fwd_inner(acc, l_i, m_i, q, K, V, Attn_mask,  #
                                    stride_kn, stride_kk,  #
                                    stride_vn, stride_vk,  #
                                    stride_attn_n,
                                    qk_scale, 
                                    start_q,
                                    kv_seqlen, #
                                    WINDOW_SIZE=WINDOW_SIZE,
                                    HEAD_DIM=HEAD_DIM, 
                                    BLOCK_N=BLOCK_N,
                                    BLOCK_M=BLOCK_M,
                                    SINK_SIZE=SINK_SIZE,
                                    )
    # epilogue
    m_i += tl.math.log2(l_i)
    acc = acc / l_i[:, None]
    m_ptrs = M + offs_q * stride_mm
    tl.store(m_ptrs, m_i, mask=offs_q < q_seqlen)
    tl.store(
        Out + offs_q[:, None] * stride_om + offs_vok * stride_ok, 
        acc.to(Out.type.element_ty),
        mask=offs_q[:, None] < q_seqlen
    )

# configs_bwd_pre = [
#     triton.Config({'BLOCK_M': BM}, num_stages=s, num_warps=w) \
#     for BM in [64, 128] \
#     for s in [4, 5, 7] \
#     for w in [2, 4] \
# ]
# @triton.autotune(configs_bwd_pre, key=["HEAD_DIM_VO"])
@triton.jit
def _attn_bwd_preprocess(O, DO, Delta,  #
                         stride_om, stride_oh, stride_ok,
                         stride_dom, stride_doh, stride_dok,
                         stride_dm, stride_dh,
                         cu_seqlens,  #
                         HEAD_DIM: tl.constexpr,  #
                         BLOCK_M: tl.constexpr = 128, 
                         ):
    batch_id = tl.program_id(0)
    head_id = tl.program_id(1)
    start_id = tl.program_id(2)
    o_start = tl.load(cu_seqlens + batch_id)
    o_end = tl.load(cu_seqlens + batch_id + 1)
    seqlen = o_end - o_start

    if start_id * BLOCK_M >= seqlen:
        return
        
    O += o_start * stride_om + head_id * stride_oh
    DO += o_start * stride_dom + head_id * stride_doh
    Delta += o_start * stride_dm + head_id * stride_dh
    
    offs_m = start_id * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = tl.arange(0, HEAD_DIM)
    # load
    o = tl.load(
        O + offs_m[:, None] * stride_om + offs_k[None, :] * stride_ok, 
        mask=offs_m[:, None] < seqlen
    ).to(tl.float32)
    do = tl.load(
        DO + offs_m[:, None] * stride_dom + offs_k[None, :] * stride_dok, 
        mask=offs_m[:, None] < seqlen
    ).to(tl.float32)
    delta = tl.sum(o * do, axis=1)
    # write-back
    tl.store(Delta + offs_m * stride_dm, delta, mask=offs_m < seqlen)

# The main inner-loop logic for computing dK and dV.
@triton.jit
def _attn_bwd_dkdv(dk, dv, k, v, attn_mask, #
                   Q, DO, M, D,  #
                   stride_qm, stride_qk,  #
                   stride_dom, stride_dok,  #
                   stride_mm,
                   stride_dm,
                   start_kv, num_steps,  #
                   q_seqlen, kv_seqlen,  #
                   WINDOW_SIZE: tl.constexpr,   #
                   HEAD_DIM: tl.constexpr,  #
                   BLOCK_M1: tl.constexpr,  #
                   BLOCK_N1: tl.constexpr,  #
                   SINK_SIZE: tl.constexpr,
                   ):
    end_kv = start_kv + BLOCK_N1
    offs_kv = start_kv + tl.arange(0, BLOCK_N1)
    offs_qkk = tl.arange(0, HEAD_DIM)
    offs_vok = tl.arange(0, HEAD_DIM)
    # BLOCK_N1 must be a multiple of BLOCK_M1, otherwise the code wouldn't work.
    tl.static_assert(BLOCK_N1 % BLOCK_M1 == 0)
    for start_q in range(0, q_seqlen, BLOCK_M1):
        start_q = tl.multiple_of(start_q, BLOCK_M1)
        end_q = start_q + BLOCK_M1
        if end_q > start_kv:
            offs_q = start_q + tl.arange(0, BLOCK_M1)

            qT_ptrs = Q + offs_q[None, :] * stride_qm + offs_qkk[:, None] * stride_qk
            qT_mask = offs_q[None, :] < q_seqlen
            do_ptrs = DO + offs_q[:, None] * stride_dom + offs_vok[None, :] * stride_dok
            do_mask = offs_q[:, None] < q_seqlen

            qT = tl.load(qT_ptrs, mask=qT_mask)
            m = tl.load(M + offs_q * stride_mm, mask=offs_q < q_seqlen)

            qkT = tl.dot(k, qT)
            pT = tl.math.exp2(qkT - m[None, :])
            # Autoregressive masking.
            mask = attn_mask | (offs_q[None, :] - WINDOW_SIZE <= offs_kv[:, None])
            mask = mask | (offs_kv[:, None] < SINK_SIZE)
            mask &= (offs_q[None, :] >= offs_kv[:, None])
            # mask &= (offs_q[None, :] < q_seqlen)
            # mask &= (offs_kv[:, None] < kv_seqlen)
            pT = tl.where(mask, pT, 0.0)
            do = tl.load(do_ptrs, mask=do_mask)
            # Compute dV.
            # _pT = pT.to(tl.bfloat16)

            dv += tl.dot(pT, do.to(tl.float32))
            # D (= delta) is pre-divided by ds_scale.
            delta = tl.load(D + offs_q * stride_dm, mask=offs_q < q_seqlen)
            # Compute dP and dS.
            dpT = tl.dot(v, tl.trans(do)).to(tl.float32)
            dsT = pT * (dpT - delta[None, :])
            dk += tl.dot(dsT, tl.trans(qT).to(tl.float32))
    return dk, dv

# the main inner-loop logic for computing dQ
@triton.jit
def _attn_bwd_dq(dq, q, do, m, 
                 K, V, D, Attn_mask,
                 stride_kn, stride_kk,  #
                 stride_vn, stride_vk,  #
                 stride_dm,
                 stride_attn_n,
                 start_q, num_steps,  #
                 q_seqlen, kv_seqlen, #
                 WINDOW_SIZE: tl.constexpr,  #
                 HEAD_DIM: tl.constexpr,  #
                 BLOCK_M2: tl.constexpr,  #
                 BLOCK_N2: tl.constexpr,  #
                 SINK_SIZE: tl.constexpr
                 ):
    end_q = start_q + BLOCK_M2
    offs_q = start_q + tl.arange(0, BLOCK_M2)
    offs_kk = tl.arange(0, HEAD_DIM)
    offs_vk = tl.arange(0, HEAD_DIM)
    # D (= delta) is pre-divided by ds_scale.
    delta = tl.load(D + offs_q * stride_dm, mask=offs_q < q_seqlen)
    # BLOCK_M2 must be a multiple of BLOCK_N2, otherwise the code wouldn't work.
    tl.static_assert(BLOCK_M2 % BLOCK_N2 == 0)
    for start_kv in range(0, kv_seqlen, BLOCK_N2):
        start_kv = tl.multiple_of(start_kv, BLOCK_N2)
        if start_kv < end_q:
            # Autoregressive masking.
            offs_kv = start_kv + tl.arange(0, BLOCK_N2)

            kT_ptrs = K + offs_kv[None, :] * stride_kn + offs_kk[:, None] * stride_kk
            kT_mask = offs_kv[None, :] < kv_seqlen
            vT_ptrs = V + offs_kv[None, :] * stride_vn + offs_vk[:, None] * stride_vk
            vT_mask = offs_kv[None, :] < kv_seqlen
            
            kT = tl.load(kT_ptrs, mask=kT_mask)
            vT = tl.load(vT_ptrs, mask=vT_mask)
            qk = tl.dot(q, kT)
            p = tl.math.exp2(qk - m[:, None])

            attn_mask = tl.load(
                Attn_mask + offs_kv[None, :] * stride_attn_n,
                mask=offs_kv[None, :] < kv_seqlen
            )

            mask = attn_mask | (offs_q[:, None] - WINDOW_SIZE <= offs_kv[None, :])
            mask = mask | (offs_kv[None, :] < SINK_SIZE)
            mask &= (offs_q[:, None] >= offs_kv[None, :])
            # mask &= (offs_q[:, None] < q_seqlen)
            # mask &= (offs_kv[None, :] < kv_seqlen)        
            p = tl.where(mask, p, 0.0)

            # Compute dP and dS.
            dp = tl.dot(do, vT).to(tl.float32)
            ds = p * (dp - delta[:, None])
            # ds = ds.to(tl.bfloat16)
            # Compute dQ.
            # NOTE: We need to de-scale dq in the end, because kT was pre-scaled.
            dq += tl.dot(ds, tl.trans(kT).to(tl.float32))
    return dq


# configs_bwd = [
#     triton.Config({'BLOCK_M1': BM, 'BLOCK_N1': BN, 'BLOCK_M2': BN, 'BLOCK_N2': BM}, num_stages=s, num_warps=w) \
#     for BM in [32] \
#     for BN in [64]\
#     for s in [4, 5, 7] \
#     for w in [2, 4] \
# ]
# @triton.autotune(configs_bwd, key=["HEAD_DIM_QK", "HEAD_DIM_VO"])
@triton.jit
def _attn_bwd(Q, K, V,  #
              DO, DQ, DK, DV,  #
              M, D,
              Attn_mask,
              Q_cu_seqlens,
              KV_cu_seqlens,
              stride_qm, stride_qh, stride_qk,  #
              stride_kn, stride_kh, stride_kk,  #
              stride_vn, stride_vh, stride_vk,  #
              stride_dom, stride_doh, stride_dok,  #
              stride_dqm, stride_dqh, stride_dqk,  #
              stride_dkn, stride_dkh, stride_dkk,  #
              stride_dvn, stride_dvh, stride_dvk,  #
              stride_mm, stride_mh,
              stride_dm, stride_dh,
              stride_attn_h, stride_attn_n,
              sm_scale,
              WINDOW_SIZE: tl.constexpr,
              HEAD_DIM: tl.constexpr,
              BLOCK_M1: tl.constexpr = 32,  #
              BLOCK_N1: tl.constexpr = 64,  #
              BLOCK_M2: tl.constexpr = 64,  #
              BLOCK_N2: tl.constexpr = 32,  #
              SINK_SIZE: tl.constexpr = 32,
            ):
    tl.static_assert(BLOCK_N1 == BLOCK_M2)

    LN2: tl.constexpr = 0.6931471824645996  # = ln(2)

    batch_id = tl.program_id(0)
    head_id = tl.program_id(1)
    start_id = tl.program_id(2)

    q_start = tl.load(Q_cu_seqlens + batch_id)
    q_end = tl.load(Q_cu_seqlens + batch_id + 1)
    q_seqlen = q_end - q_start
    
    kv_start = tl.load(KV_cu_seqlens + batch_id)
    kv_end = tl.load(KV_cu_seqlens + batch_id + 1)
    kv_seqlen = kv_end - kv_start


    # offset pointers for batch/head
    Q += q_start * stride_qm + head_id * stride_qh
    K += kv_start * stride_kn + head_id * stride_kh
    V += kv_start * stride_vn + head_id * stride_vh
    DO += q_start * stride_dom + head_id * stride_doh
    DQ += q_start * stride_dqm + head_id * stride_dqh
    DK += kv_start * stride_dkn + head_id * stride_dkh
    DV += kv_start * stride_dvn + head_id * stride_dvh
    M += q_start * stride_mm + head_id * stride_mh
    D += q_start * stride_dm + head_id * stride_dh
    Attn_mask += q_start * stride_attn_n + head_id * stride_attn_h

    # load scales
    offs_qkk = tl.arange(0, HEAD_DIM)
    offs_vok = tl.arange(0, HEAD_DIM)

    start_n = start_id * BLOCK_N1
    offs_kv = start_n + tl.arange(0, BLOCK_N1)
    
    if start_n < kv_seqlen:
        dv = tl.zeros([BLOCK_N1, HEAD_DIM], dtype=tl.float32)
        dk = tl.zeros([BLOCK_N1, HEAD_DIM], dtype=tl.float32)

        # load K and V: they stay in SRAM throughout the inner loop.
        k = tl.load(
            K + offs_kv[:, None] * stride_kn + offs_qkk[None, :] * stride_kk,
            mask=offs_kv[:, None] < kv_seqlen
        )
        v = tl.load(
            V + offs_kv[:, None] * stride_vn + offs_vok[None, :] * stride_vk,
            mask=offs_kv[:, None] < kv_seqlen
        )
        attn_mask = tl.load(Attn_mask + offs_kv[:, None] * stride_attn_n, mask=offs_kv[:, None] < kv_seqlen)

        num_steps = tl.cdiv(q_seqlen, BLOCK_M1)
        dk, dv = _attn_bwd_dkdv(dk, dv, k, v, attn_mask, #
                                Q, DO, M, D,  #
                                stride_qm, stride_qk,  #
                                stride_dom, stride_dok,  #
                                stride_mm,  #
                                stride_dm,  #
                                start_n, num_steps,  #
                                q_seqlen, kv_seqlen,
                                WINDOW_SIZE=WINDOW_SIZE,
                                HEAD_DIM=HEAD_DIM, 
                                BLOCK_M1=BLOCK_M1, 
                                BLOCK_N1=BLOCK_N1,  #
                                SINK_SIZE=SINK_SIZE
                                )

        dv_ptrs = DV + offs_kv[:, None] * stride_dvn + offs_vok[None, :] * stride_dvk
        tl.store(dv_ptrs, dv, mask=offs_kv[:, None] < kv_seqlen)

        # Write back dK.
        dk *= sm_scale
        dk_ptrs = DK + offs_kv[:, None] * stride_dkn + offs_qkk[None, :] * stride_dkk
        tl.store(dk_ptrs, dk, mask=offs_kv[:, None] < kv_seqlen)

    # THIS BLOCK DOES DQ:
    start_m = start_id * BLOCK_M2
    offs_q = start_m + tl.arange(0, BLOCK_M2)
    if start_m < q_seqlen:
        q = tl.load(
            Q + offs_q[:, None] * stride_qm + offs_qkk[None, :] * stride_qk, 
            mask=offs_q[:, None] < q_seqlen
        )
        dq = tl.zeros([BLOCK_M2, HEAD_DIM], dtype=tl.float32)
        do = tl.load(
            DO + offs_q[:, None] * stride_dom + offs_vok[None, :] * stride_dok, 
            mask=offs_q[:, None] < q_seqlen
        )

        m = tl.load(M + offs_q * stride_mm, mask=offs_q < q_seqlen)

        num_steps = tl.cdiv(kv_seqlen, BLOCK_M1)
        dq = _attn_bwd_dq(dq, q, do, m, 
                        K, V, D, Attn_mask,  #
                        stride_kn, stride_kk,  #
                        stride_vn, stride_vk,  #
                        stride_dm,
                        stride_attn_n,
                        start_m, num_steps,  #
                        q_seqlen, kv_seqlen,
                        WINDOW_SIZE=WINDOW_SIZE,
                        HEAD_DIM=HEAD_DIM, #
                        BLOCK_M2=BLOCK_M2, 
                        BLOCK_N2=BLOCK_N2, 
                        SINK_SIZE=SINK_SIZE
                        )
        # Write back dQ.
        dq_ptrs = DQ + offs_q[:, None] * stride_dqm + offs_qkk[None, :] * stride_dqk
        dq *= LN2
        tl.store(dq_ptrs, dq, mask=offs_q[:, None] < q_seqlen)

class _attention(torch.autograd.Function):

    @staticmethod
    @input_guard
    def forward(ctx, 
        q: torch.Tensor, 
        k: torch.Tensor, 
        v: torch.Tensor, 
        attn_mask: torch.Tensor,
        q_cu_seqlens: torch.Tensor,
        kv_cu_seqlens: torch.Tensor,
        batch_size: int,
        num_heads: int,
        window_size: int,
        sm_scale: float,
    ):
        HEAD_DIM_Q, HEAD_DIM_K, HEAD_DIM_V = q.shape[-1], k.shape[-1], v.shape[-1]
        assert HEAD_DIM_Q == HEAD_DIM_K

        HEAD_DIM_QK = HEAD_DIM_Q
        HEAD_DIM_VO = HEAD_DIM_V
        max_seqlen = max(
            (q_cu_seqlens[1:] - q_cu_seqlens[:-1]).amax().item(),
            (kv_cu_seqlens[1:] - kv_cu_seqlens[:-1]).amax().item()
        )

        M = q.new_empty((q.shape[0], q.shape[1]), dtype=torch.float32)
        o = q.new_empty((q.shape[0], q.shape[1], HEAD_DIM_VO), dtype=torch.float32)

        grid = lambda args: (batch_size, num_heads, triton.cdiv(max_seqlen, args["BLOCK_M"]))
        _attn_fwd[grid](
            q, k, v, M, o, attn_mask,  #
            q_cu_seqlens, kv_cu_seqlens,  #
            sm_scale,  #
            q.stride(0), q.stride(1), q.stride(2),  #
            k.stride(0), k.stride(1), k.stride(2),  #
            v.stride(0), v.stride(1), v.stride(2),  #
            M.stride(0), M.stride(1),
            o.stride(0), o.stride(1), o.stride(2),  #
            attn_mask.stride(0), attn_mask.stride(1),
            WINDOW_SIZE=window_size,
            HEAD_DIM=HEAD_DIM_QK,  #
        )

        ctx.save_for_backward(q, k, v, o, M, attn_mask, q_cu_seqlens, kv_cu_seqlens)
        ctx.batch_size = batch_size
        ctx.num_heads = num_heads
        ctx.max_seqlen = max_seqlen
        ctx.window_size = window_size
        ctx.sm_scale = sm_scale
        ctx.HEAD_DIM_QK = HEAD_DIM_QK
        ctx.HEAD_DIM_VO = HEAD_DIM_VO
        return o.bfloat16()

    @staticmethod
    @input_guard
    def backward(ctx, do):
        q, k, v, o, M, attn_mask, q_cu_seqlens, kv_cu_seqlens = ctx.saved_tensors
        num_heads = ctx.num_heads
        batch_size = ctx.batch_size
        max_seqlen = ctx.max_seqlen

        dq = torch.empty_like(q, dtype=torch.float32)
        dk = torch.empty_like(k, dtype=torch.float32)
        dv = torch.empty_like(v, dtype=torch.float32)

        # debug_tensor = torch.zeros(32, 32, 32, device="cuda", dtype=torch.float16)

        RCP_LN2 = 1.4426950408889634  # = 1.0 / ln(2)
        arg_k = k * (ctx.sm_scale * RCP_LN2)
        pre_grid = lambda args: (batch_size, num_heads, triton.cdiv(max_seqlen, args["BLOCK_M"]))
        delta = torch.empty_like(M)
        _attn_bwd_preprocess[pre_grid](
            o, do, delta,  #
            o.stride(0), o.stride(1), o.stride(2),  #
            do.stride(0), do.stride(1), do.stride(2),  #
            delta.stride(0), delta.stride(1),  #
            q_cu_seqlens,  #
            HEAD_DIM=ctx.HEAD_DIM_VO  #
        )
        grid = lambda args: (batch_size, num_heads, triton.cdiv(max_seqlen, args["BLOCK_M1"]))
        _attn_bwd[grid](
            q, arg_k, v, do, dq, dk, dv,  #
            M, delta,  #
            attn_mask,
            q_cu_seqlens, kv_cu_seqlens,  #
            q.stride(0), q.stride(1), q.stride(2),  #
            arg_k.stride(0), arg_k.stride(1), arg_k.stride(2),  #
            v.stride(0), v.stride(1), v.stride(2),  #
            do.stride(0), do.stride(1), do.stride(2),  #
            dq.stride(0), dq.stride(1), dq.stride(2),  #
            dk.stride(0), dk.stride(1), dk.stride(2),  #
            dv.stride(0), dv.stride(1), dv.stride(2),  #
            M.stride(0), M.stride(1),
            delta.stride(0), delta.stride(1),
            attn_mask.stride(0), attn_mask.stride(1),
            ctx.sm_scale,
            WINDOW_SIZE=ctx.window_size,
            HEAD_DIM=ctx.HEAD_DIM_QK,  #
        )
        
        return (
            dq.bfloat16(), 
            dk.bfloat16(), 
            dv.bfloat16(), 
            None, None, None, None, None, None, None
        )

mixture_attention = _attention.apply

def test_op():
    torch.manual_seed(42)
    window_size = 128
    num_heads = 16
    head_dim = 16
    
    cu_seqlens = torch.tensor([0, 8192], device="cuda")

    Q = torch.empty((cu_seqlens[-1].item(), num_heads, head_dim), dtype=torch.bfloat16, device="cuda").normal_(mean=0.0, std=0.2).requires_grad_()
    K = torch.empty((cu_seqlens[-1].item(), num_heads, head_dim), dtype=torch.bfloat16, device="cuda").normal_(mean=0.0, std=0.2).requires_grad_()
    V = torch.empty((cu_seqlens[-1].item(), num_heads, head_dim), dtype=torch.bfloat16, device="cuda").normal_(mean=0.0, std=0.2).requires_grad_()

    batch_size = cu_seqlens.shape[0] - 1

    Q_ids = []
    for i in range(batch_size):
        st_idx, ed_idx = cu_seqlens[i], cu_seqlens[i + 1]
        Q_ids.append(torch.arange(0, ed_idx - st_idx, device="cuda"))
    Q_ids= torch.cat(Q_ids)
    attn_mask = (Q_ids % 4 == 0) | (Q_ids == 0)
    attn_mask = attn_mask[None, :].repeat(num_heads, 1)
    SINK_SIZE = 32

    dO = torch.zeros((cu_seqlens[-1].item(), num_heads, head_dim), dtype=torch.bfloat16, device="cuda").normal_(mean=0.0, std=0.2)
    sm_scale = 1.0 / math.sqrt(head_dim)

    ref_O = torch.zeros((cu_seqlens[-1].item(), num_heads, head_dim), dtype=torch.bfloat16, device="cuda")
    for i in range(batch_size):
        for h in range(num_heads):
            st_idx, ed_idx = cu_seqlens[i], cu_seqlens[i + 1]
            q = Q[st_idx:ed_idx, h]
            k = K[st_idx:ed_idx, h]
            v = V[st_idx:ed_idx, h]
            mask = attn_mask[h, st_idx:ed_idx]

            seqlen = ed_idx - st_idx

            rng_seqlen = torch.arange(0, seqlen, device="cuda", dtype=torch.int32)

            M = (rng_seqlen[:, None] >= rng_seqlen[None, :]) & \
                (mask[None] | (rng_seqlen[:, None] - window_size <= rng_seqlen[None, :]) | (rng_seqlen[None, :] < SINK_SIZE))
            p = torch.matmul(q, k.transpose(-1, 0))

            p[M == 0] = float("-inf")
            # print(f"p:\n{p}")
            p = torch.softmax(p.float() * sm_scale, dim=-1, dtype=torch.float32)
            ref_out = torch.matmul(p, v.float()).bfloat16()
            ref_O[st_idx:ed_idx, h] = ref_out
    ref_O.backward(dO)
    ref_dQ, Q.grad = Q.grad.clone(), None
    ref_dK, K.grad = K.grad.clone(), None
    ref_dV, V.grad = V.grad.clone(), None

    tri_O = mixture_attention(
        Q,
        K, 
        V,
        attn_mask,
        cu_seqlens, 
        cu_seqlens, 
        batch_size,
        num_heads, 
        window_size,
        sm_scale,
    )
    tri_O.backward(dO)
    tri_dQ, Q.grad = Q.grad.clone(), None
    tri_dK, K.grad = K.grad.clone(), None
    tri_dV, V.grad = V.grad.clone(), None

    # dp_rank = mpu.get_data_parallel_rank()
    # print("dp_rank: {}".format(dp_rank))
    print("========>")
    # print("ref_O:\n{}".format(ref_O))
    # print("tri_O:\n{}".format(tri_O))
    print("diff_O:\n mean[{}], max[{}]".format((tri_O - ref_O).abs().mean(), (tri_O - ref_O).abs().amax()))
    print("========>")
    # print("ref_dQ:\n{}".format(ref_dQ))
    # print("tri_dQ:\n{}".format(tri_dQ))
    print("diff_dQ:\n mean[{}], max[{}]".format((tri_dQ - ref_dQ).abs().mean(), (tri_dQ - ref_dQ).abs().amax()))
    print("========>")
    # print("ref_dK:\n{}".format(ref_dK))
    # print("tri_dK:\n{}".format(tri_dK))
    print("diff_dK:\n mean[{}], max[{}]".format((tri_dK - ref_dK).abs().mean(), (tri_dK - ref_dK).abs().amax()))
    print("========>")
    # print("ref_dV:\n{}".format(ref_dV))
    # print("tri_dV:\n{}".format(tri_dV))
    print("diff_dV:\n mean[{}], max[{}]".format((tri_dV - ref_dV).abs().mean(), (tri_dV - ref_dV).abs().amax()))
    exit(0)

# test_op()
