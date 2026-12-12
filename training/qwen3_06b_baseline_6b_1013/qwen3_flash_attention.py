"""Opt-in native PyTorch FlashAttention for packed causal Qwen3 training."""
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
from megatron.core.transformer.dot_product_attention import DotProductAttention
from megatron.core.transformer.enums import AttnMaskType


class FlashDotProductAttention(DotProductAttention):
    def forward(self, query, key, value, attention_mask, attn_mask_type=None,
                attention_bias=None, packed_seq_params=None):
        if attention_mask is not None or attention_bias is not None or packed_seq_params is not None:
            raise ValueError('This flash adapter requires unpadded causal token blocks')
        mode = self.attn_mask_type if attn_mask_type is None else attn_mask_type
        if mode != AttnMaskType.causal or self.config.softmax_type != 'vanilla':
            raise ValueError('Only vanilla causal self-attention is supported')
        if self.config.apply_query_key_layer_scaling or self.config.window_size is not None:
            raise ValueError('Layer-dependent scaling and sliding windows are not supported')
        if self.attention_dropout.p != 0:
            raise ValueError('This adapter is restricted to the current zero-dropout recipe')
        q, k, v = [tensor.permute(1, 2, 0, 3) for tensor in (query, key, value)]
        # Disabling all other backends prevents silent fallback to quadratic-memory math.
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            context = F.scaled_dot_product_attention(
                q, k, v, dropout_p=0.0, is_causal=True,
                scale=self.softmax_scale, enable_gqa=q.shape[1] != k.shape[1],
            )
        return context.permute(2, 0, 1, 3).contiguous().flatten(2)


qwen3_flash_spec = get_gpt_layer_local_spec(normalization='RMSNorm', qk_layernorm=True)
qwen3_flash_spec.submodules.self_attention.submodules.core_attention = FlashDotProductAttention
