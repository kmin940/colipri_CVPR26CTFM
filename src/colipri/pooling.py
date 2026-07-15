import torch
from einops import rearrange
from torch import nn

from .types import TypePooledEmbeddings
from .types import TypeSequenceEmbeddings
from .types import TypeTextAttentionMask
from .types import TypeValidTokenMask


def _get_valid_token_mask(
    sequence: TypeSequenceEmbeddings,
    attention_mask: TypeTextAttentionMask | None,
) -> TypeValidTokenMask | None:
    """Get a validated Boolean mask for valid sequence positions.

    Args:
        sequence: Sequence embeddings.
        attention_mask: Mask where nonzero entries identify valid positions.

    Returns:
        A Boolean mask on the sequence device, or `None` when no mask is provided.

    Raises:
        ValueError: If the mask shape does not match the sequence or any sequence
            contains no valid positions.
    """
    if attention_mask is None:
        return None

    expected_shape = sequence.shape[:2]
    if attention_mask.shape != expected_shape:
        msg = (
            f"Expected attention_mask shape {expected_shape},"
            f" but got {attention_mask.shape}"
        )
        raise ValueError(msg)

    valid_mask = attention_mask.to(device=sequence.device, dtype=torch.bool)
    if not valid_mask.any(dim=1).all():
        msg = "Each sequence must contain at least one valid token"
        raise ValueError(msg)
    return valid_mask


def _compute_masked_mean(
    sequence: TypeSequenceEmbeddings,
    valid_mask: TypeValidTokenMask | None,
) -> TypePooledEmbeddings:
    """Compute the sequence mean while excluding masked positions."""
    if valid_mask is None:
        return sequence.mean(dim=1)
    weights = rearrange(
        valid_mask,
        "batch length -> batch length 1",
    ).to(sequence.dtype)
    return (sequence * weights).sum(dim=1) / weights.sum(dim=1)


class AttentionPool1D(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)

    def forward(
        self,
        x: TypeSequenceEmbeddings,
        attention_mask: TypeTextAttentionMask | None = None,
    ) -> TypePooledEmbeddings:
        valid_mask = _get_valid_token_mask(x, attention_mask)
        query = rearrange(
            _compute_masked_mean(x, valid_mask),
            "batch embed_dim -> batch 1 embed_dim",
        )
        key = value = x
        key_padding_mask = None if valid_mask is None else ~valid_mask
        pooled, _ = self.attn(
            query,
            key,
            value,
            key_padding_mask=key_padding_mask,
        )
        return rearrange(pooled, "batch 1 embed_dim -> batch embed_dim")

    def to_dense(self):
        v_proj_in_weight_qkv = self.get_parameter("attn.in_proj_weight")
        v_proj_in_bias_qkv = self.get_parameter("attn.in_proj_bias")
        v_proj_out_weight = self.get_parameter("attn.out_proj.weight")
        v_proj_out_bias = self.get_parameter("attn.out_proj.bias")
        dim = v_proj_in_weight_qkv.shape[0] // 3
        v_proj_in_weight_v = v_proj_in_weight_qkv[2 * dim :]
        v_proj_in_bias_v = v_proj_in_bias_qkv[2 * dim :]

        value_projection = nn.Conv3d(
            in_channels=dim,
            out_channels=dim,
            kernel_size=1,
        )
        value_projection.weight.data = rearrange(
            v_proj_in_weight_v,
            "c_out c_in -> c_out c_in 1 1 1",
        )
        assert value_projection.bias is not None
        value_projection.bias.data = v_proj_in_bias_v

        out_projection = nn.Conv3d(
            in_channels=dim,
            out_channels=dim,
            kernel_size=1,
        )
        out_projection.weight.data = rearrange(
            v_proj_out_weight,
            "c_out c_in -> c_out c_in 1 1 1",
        )
        assert out_projection.bias is not None
        out_projection.bias.data = v_proj_out_bias

        return nn.Sequential(
            value_projection,
            out_projection,
        )


class MultiLearnedQueryAttentionPool1D(AttentionPool1D):
    def __init__(self, embed_dim: int, num_heads: int):
        super().__init__(embed_dim, num_heads)
        # 4 Queries instead of 1
        self.query = nn.Parameter(torch.randn(1, 4, embed_dim) / embed_dim**0.5)

    def forward(
        self,
        x: TypeSequenceEmbeddings,
        attention_mask: TypeTextAttentionMask | None = None,
    ) -> TypePooledEmbeddings:
        """
        x: [B, T, D] — sequence of token embeddings
        returns: [B, D] — pooled representation
        """
        valid_mask = _get_valid_token_mask(x, attention_mask)
        batch_size = x.shape[0]
        query = self.query.expand(batch_size, -1, -1)  # [B, 4, D]
        key_padding_mask = None if valid_mask is None else ~valid_mask
        pooled, _ = self.attn(
            query,
            x,
            x,
            key_padding_mask=key_padding_mask,
        )
        # pooled: [4, B, D_out], want [B, D_out] by pooling over queries (mean)
        return pooled.mean(dim=1)  # [B, D]
