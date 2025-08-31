import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.utils import logging
from transformers.cache_utils import Cache
from typing import Optional, Tuple
from dataclasses import dataclass

from transformers.models.llama.modeling_llama import (
    LlamaAttention,
    LlamaForCausalLM,
    repeat_kv,
    apply_rotary_pos_emb,
)
from types import MethodType
from flex_attn import gated_dilated_attention

logger = logging.get_logger(__name__)

@dataclass
class AttnParams:
    window_size: int
    sink_size: int
    block_size: int
    token_counts: int


def llama_attention_forward(
    self,
    hidden_states: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_value: Optional[Cache] = None,
    output_attentions: bool = False,
    use_cache: bool = False,
    cache_position: Optional[torch.LongTensor] = None,
    position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,  # will become mandatory in v4.46
    **kwargs,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
    bsz, q_len, _ = hidden_states.size()

    query_states = self.q_proj(hidden_states)
    key_states = self.k_proj(hidden_states)
    value_states = self.v_proj(hidden_states)

    query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
    key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
    value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

    if position_embeddings is None:
        logger.warning_once(
            "The attention layers in this model are transitioning from computing the RoPE embeddings internally "
            "through `position_ids` (2D tensor with the indexes of the tokens), to using externally computed "
            "`position_embeddings` (Tuple of tensors, containing cos and sin). In v4.46 `position_ids` will be "
            "removed and `position_embeddings` will be mandatory."
        )
        cos, sin = self.rotary_emb(value_states, position_ids)
    else:
        cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

    if past_key_value is not None:
        # sin and cos are specific to RoPE models; cache_position needed for the static cache
        cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
        key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)
    
    # key_states: [B, H, T, K]
    gate = torch.sigmoid(key_states.mean(dim=-1))  # [B, H, T]

    attn_output = gated_dilated_attention(
        query_states,
        key_states,
        value_states,
        gate,
        attn_mask=attention_mask,
        window_size=self.attn_params.window_size,
        sink_size=self.attn_params.sink_size,
        block_size=self.attn_params.block_size,
        token_counts=self.attn_params.token_counts,
    )

    attn_output = attn_output.transpose(1, 2).contiguous()
    attn_output = attn_output.view(bsz, q_len, -1)

    attn_output = self.o_proj(attn_output)

    return attn_output, None, past_key_value

def add_attn_patch_llama(
    model: LlamaForCausalLM,
    window_size: int = 256,
    sink_size: int = 64,
    block_size: int = 64,
    token_counts: int = 16,
):
    assert isinstance(model, LlamaForCausalLM)
    for layer in model.model.layers:
        self_attn: LlamaAttention = layer.self_attn
        self_attn.forward = MethodType(llama_attention_forward, self_attn)
        self_attn.attn_params = AttnParams(
            window_size=window_size,
            sink_size=sink_size,
            block_size=block_size,
            token_counts=token_counts,
        )
