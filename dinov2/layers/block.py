# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

# References:
#   https://github.com/facebookresearch/dino/blob/master/vision_transformer.py
#   https://github.com/rwightman/pytorch-image-models/tree/master/timm/layers/patch_embed.py

import logging
import importlib
import os
import warnings
from dataclasses import dataclass, replace
from typing import Callable, List, Any, Tuple, Dict, Optional

import torch
from torch import nn, Tensor

from .attention import Attention, FlashAttention3Parallel, MemEffAttention
from .drop_path import DropPath
from .layer_scale import LayerScale
from .mlp import Mlp


logger = logging.getLogger("dinov2")

_XFORMERS_FMHA = None
_XFORMERS_BLOCK_IMPORT_ERROR: Optional[ImportError] = None
_XFORMERS_BLOCK_STATUS_REPORTED = False


def _report_xformers_block_status(message: str) -> None:
    global _XFORMERS_BLOCK_STATUS_REPORTED
    if not _XFORMERS_BLOCK_STATUS_REPORTED:
        warnings.warn(message)
        _XFORMERS_BLOCK_STATUS_REPORTED = True


def _load_xformers_fmha():
    global _XFORMERS_FMHA, _XFORMERS_BLOCK_IMPORT_ERROR
    if _XFORMERS_FMHA is not None:
        return _XFORMERS_FMHA
    if os.environ.get("XFORMERS_DISABLED") is not None:
        _XFORMERS_BLOCK_IMPORT_ERROR = ImportError("xFormers is disabled (Block)")
        _report_xformers_block_status("xFormers is disabled (Block)")
        raise _XFORMERS_BLOCK_IMPORT_ERROR
    try:
        ops = importlib.import_module("xformers.ops")
    except ImportError as exc:
        _XFORMERS_BLOCK_IMPORT_ERROR = exc
        _report_xformers_block_status("xFormers is not available (Block)")
        raise
    _XFORMERS_FMHA = ops.fmha
    _report_xformers_block_status("xFormers is available (Block)")
    return _XFORMERS_FMHA


@dataclass(frozen=True)
class PackedSequenceBatch:
    x: Tensor
    cu_seqlens: Tensor
    max_seqlen: int
    seq_lens: List[int]
    group_names: List[str]
    group_seq_counts: List[int]
    group_tensor_shapes: List[Tuple[int, int]]


@dataclass(frozen=True)
class _PackedSequenceSlice:
    x: Tensor
    cu_seqlens: Tensor
    max_seqlen: int
    seq_lens: List[int]


class Block(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = False,
        proj_bias: bool = True,
        ffn_bias: bool = True,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        init_values=None,
        drop_path: float = 0.0,
        act_layer: Callable[..., nn.Module] = nn.GELU,
        norm_layer: Callable[..., nn.Module] = nn.LayerNorm,
        attn_class: Callable[..., nn.Module] = Attention,
        ffn_layer: Callable[..., nn.Module] = Mlp,
    ) -> None:
        super().__init__()
        # print(f"biases: qkv: {qkv_bias}, proj: {proj_bias}, ffn: {ffn_bias}")
        self.norm1 = norm_layer(dim)
        self.attn = attn_class(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            proj_bias=proj_bias,
            attn_drop=attn_drop,
            proj_drop=drop,
        )
        self.ls1 = LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
        self.drop_path1 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = ffn_layer(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            act_layer=act_layer,
            drop=drop,
            bias=ffn_bias,
        )
        self.ls2 = LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
        self.drop_path2 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        self.sample_drop_ratio = drop_path

    def forward(self, x: Tensor) -> Tensor:
        def attn_residual_func(x: Tensor) -> Tensor:
            return self.ls1(self.attn(self.norm1(x)))

        def ffn_residual_func(x: Tensor) -> Tensor:
            return self.ls2(self.mlp(self.norm2(x)))

        if self.training and self.sample_drop_ratio > 0.1:
            # the overhead is compensated only for a drop path rate larger than 0.1
            x = drop_add_residual_stochastic_depth(
                x,
                residual_func=attn_residual_func,
                sample_drop_ratio=self.sample_drop_ratio,
            )
            x = drop_add_residual_stochastic_depth(
                x,
                residual_func=ffn_residual_func,
                sample_drop_ratio=self.sample_drop_ratio,
            )
        elif self.training and self.sample_drop_ratio > 0.0:
            x = x + self.drop_path1(attn_residual_func(x))
            x = x + self.drop_path1(ffn_residual_func(x))  # FIXME: drop_path2
        else:
            x = x + attn_residual_func(x)
            x = x + ffn_residual_func(x)
        return x


def pack_token_groups(x_groups: List[Tensor], group_names: Optional[List[str]] = None) -> PackedSequenceBatch:
    if not x_groups:
        raise AssertionError("pack_token_groups requires at least one token group")
    if group_names is None:
        group_names = [f"group_{idx}" for idx in range(len(x_groups))]
    if len(group_names) != len(x_groups):
        raise AssertionError("group_names must match x_groups length")

    dim = x_groups[0].shape[-1]
    device = x_groups[0].device
    dtype = x_groups[0].dtype
    seq_lens: List[int] = []
    group_seq_counts: List[int] = []
    group_tensor_shapes: List[Tuple[int, int]] = []
    flat_groups = []

    for x in x_groups:
        if x.ndim != 3:
            raise AssertionError("Expected token groups shaped [batch, seq_len, dim]")
        if x.shape[-1] != dim:
            raise AssertionError("All token groups must share the same embedding dimension")
        if x.device != device or x.dtype != dtype:
            raise AssertionError("All token groups must share device and dtype")
        batch_size, seq_len, _ = x.shape
        flat_groups.append(x.reshape(batch_size * seq_len, dim))
        seq_lens.extend([seq_len] * batch_size)
        group_seq_counts.append(batch_size)
        group_tensor_shapes.append((batch_size, seq_len))

    total_tokens = sum(seq_lens)
    cu_seqlens = torch.empty(len(seq_lens) + 1, device=device, dtype=torch.int32)
    cu_seqlens[0] = 0
    if seq_lens:
        cu_seqlens[1:] = torch.tensor(seq_lens, device=device, dtype=torch.int32).cumsum(dim=0)
    x = torch.cat(flat_groups, dim=0) if total_tokens > 0 else x_groups[0].new_empty((0, dim))
    max_seqlen = max(seq_lens, default=0)
    return PackedSequenceBatch(
        x=x,
        cu_seqlens=cu_seqlens,
        max_seqlen=max_seqlen,
        seq_lens=seq_lens,
        group_names=list(group_names),
        group_seq_counts=group_seq_counts,
        group_tensor_shapes=group_tensor_shapes,
    )


def unpack_token_groups(packed: PackedSequenceBatch) -> List[Tensor]:
    outputs = []
    token_offset = 0
    dim = packed.x.shape[-1]
    for batch_size, seq_len in packed.group_tensor_shapes:
        n_tokens = batch_size * seq_len
        outputs.append(packed.x[token_offset : token_offset + n_tokens].reshape(batch_size, seq_len, dim))
        token_offset += n_tokens
    return outputs


class CausalAttentionBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        ffn_ratio: float = 4.0,
        ls_init_value: Optional[float] = None,
        is_causal: bool = True,
        act_layer: Callable = nn.GELU,
        norm_layer: Callable = nn.LayerNorm,
        dropout_prob: float = 0.0,
    ):
        super().__init__()

        self.dim = dim
        self.is_causal = is_causal
        self.ls1 = LayerScale(dim, init_values=ls_init_value) if ls_init_value else nn.Identity()
        self.attention_norm = norm_layer(dim)
        self.attention = Attention(dim, num_heads, attn_drop=dropout_prob, proj_drop=dropout_prob)

        self.ffn_norm = norm_layer(dim)
        ffn_hidden_dim = int(dim * ffn_ratio)
        self.feed_forward = Mlp(
            in_features=dim,
            hidden_features=ffn_hidden_dim,
            drop=dropout_prob,
            act_layer=act_layer,
        )

        self.ls2 = LayerScale(dim, init_values=ls_init_value) if ls_init_value else nn.Identity()

    def init_weights(
        self,
        init_attn_std: float | None = None,
        init_proj_std: float | None = None,
        init_fc_std: float | None = None,
        factor: float = 1.0,
    ) -> None:
        init_attn_std = init_attn_std or (self.dim**-0.5)
        init_proj_std = init_proj_std or init_attn_std * factor
        init_fc_std = init_fc_std or (2 * self.dim) ** -0.5
        self.attention.init_weights(init_attn_std, init_proj_std)
        self.attention_norm.reset_parameters()
        nn.init.normal_(self.feed_forward.fc1.weight, std=init_fc_std)
        nn.init.normal_(self.feed_forward.fc2.weight, std=init_proj_std)
        self.ffn_norm.reset_parameters()

    def forward(
        self,
        x: torch.Tensor,
    ):
        x_attn = x + self.ls1(self.attention(self.attention_norm(x), self.is_causal))
        x_ffn = x_attn + self.ls2(self.feed_forward(self.ffn_norm(x_attn)))
        return x_ffn


def drop_add_residual_stochastic_depth(
    x: Tensor,
    residual_func: Callable[[Tensor], Tensor],
    sample_drop_ratio: float = 0.0,
) -> Tensor:
    # 1) extract subset using permutation
    b, n, d = x.shape
    sample_subset_size = max(int(b * (1 - sample_drop_ratio)), 1)
    brange = (torch.randperm(b, device=x.device))[:sample_subset_size]
    x_subset = x[brange]

    # 2) apply residual_func to get residual
    residual = residual_func(x_subset)

    x_flat = x.flatten(1)
    residual = residual.flatten(1)

    residual_scale_factor = b / sample_subset_size

    # 3) add the residual
    x_plus_residual = torch.index_add(x_flat, 0, brange, residual.to(dtype=x.dtype), alpha=residual_scale_factor)
    return x_plus_residual.view_as(x)


def get_branges_scales(x, sample_drop_ratio=0.0):
    b, n, d = x.shape
    sample_subset_size = max(int(b * (1 - sample_drop_ratio)), 1)
    brange = (torch.randperm(b, device=x.device))[:sample_subset_size]
    residual_scale_factor = b / sample_subset_size
    return brange, residual_scale_factor


def get_sequence_branges_scales(n_sequences: int, device: torch.device, sample_drop_ratio: float = 0.0):
    if n_sequences == 0:
        return torch.empty(0, dtype=torch.long, device=device), 1.0
    sample_subset_size = max(int(n_sequences * (1 - sample_drop_ratio)), 1)
    brange = torch.randperm(n_sequences, device=device)[:sample_subset_size]
    residual_scale_factor = n_sequences / sample_subset_size
    return brange, residual_scale_factor


def add_residual(x, brange, residual, residual_scale_factor, scaling_vector=None):
    residual = residual.to(dtype=x.dtype)
    if scaling_vector is not None:
        residual = residual * scaling_vector.to(dtype=residual.dtype)
        return torch.index_add(x, 0, brange, residual, alpha=residual_scale_factor)
    x_flat = x.flatten(1)
    residual = residual.flatten(1)
    return torch.index_add(x_flat, 0, brange, residual, alpha=residual_scale_factor)


def _gather_packed_sequences(packed: PackedSequenceBatch, seq_ids: List[int]) -> _PackedSequenceSlice:
    seq_lens = [packed.seq_lens[idx] for idx in seq_ids]
    max_seqlen = max(seq_lens, default=0)
    token_slices = []
    for idx in seq_ids:
        start = int(packed.cu_seqlens[idx].item())
        end = int(packed.cu_seqlens[idx + 1].item())
        token_slices.append(packed.x[start:end])
    x = torch.cat(token_slices, dim=0) if token_slices else packed.x.new_empty((0, packed.x.shape[-1]))
    cu_seqlens = torch.empty(len(seq_lens) + 1, device=packed.x.device, dtype=torch.int32)
    cu_seqlens[0] = 0
    if seq_lens:
        cu_seqlens[1:] = torch.tensor(seq_lens, device=packed.x.device, dtype=torch.int32).cumsum(dim=0)
    return _PackedSequenceSlice(
        x=x,
        cu_seqlens=cu_seqlens,
        max_seqlen=max_seqlen,
        seq_lens=seq_lens,
    )


def _scatter_add_sequencewise(
    full_packed: PackedSequenceBatch,
    residual_packed: _PackedSequenceSlice,
    kept_seq_ids: List[int],
    kept_group_scales: List[float],
    scaling_vector: Optional[Tensor] = None,
) -> PackedSequenceBatch:
    out = full_packed.x.clone()
    for sub_seq_idx, (full_seq_idx, scale) in enumerate(zip(kept_seq_ids, kept_group_scales)):
        full_start = int(full_packed.cu_seqlens[full_seq_idx].item())
        full_end = int(full_packed.cu_seqlens[full_seq_idx + 1].item())
        sub_start = int(residual_packed.cu_seqlens[sub_seq_idx].item())
        sub_end = int(residual_packed.cu_seqlens[sub_seq_idx + 1].item())
        residual = residual_packed.x[sub_start:sub_end].to(dtype=out.dtype)
        if scaling_vector is not None:
            residual = residual * scaling_vector.to(dtype=residual.dtype)
        out[full_start:full_end] += residual * scale
    return replace(full_packed, x=out)


def packed_drop_add_residual_stochastic_depth(
    packed: PackedSequenceBatch,
    residual_func: Callable[[_PackedSequenceSlice], _PackedSequenceSlice],
    sample_drop_ratio: float = 0.0,
    scaling_vector: Optional[Tensor] = None,
) -> PackedSequenceBatch:
    kept_seq_ids: List[int] = []
    kept_group_scales: List[float] = []
    seq_base = 0
    for group_count in packed.group_seq_counts:
        brange, scale = get_sequence_branges_scales(group_count, packed.x.device, sample_drop_ratio=sample_drop_ratio)
        kept_seq_ids.extend((seq_base + brange).tolist())
        kept_group_scales.extend([scale] * brange.numel())
        seq_base += group_count

    subpacked = _gather_packed_sequences(packed, kept_seq_ids)
    residual_packed = residual_func(subpacked)
    return _scatter_add_sequencewise(
        packed,
        residual_packed,
        kept_seq_ids=kept_seq_ids,
        kept_group_scales=kept_group_scales,
        scaling_vector=scaling_vector,
    )


attn_bias_cache: Dict[Tuple, Any] = {}


def get_attn_bias_and_cat(x_list, branges=None):
    """
    this will perform the index select, cat the tensors, and provide the attn_bias from cache
    """
    fmha = _load_xformers_fmha()
    batch_sizes = [b.shape[0] for b in branges] if branges is not None else [x.shape[0] for x in x_list]
    all_shapes = tuple((b, x.shape[1]) for b, x in zip(batch_sizes, x_list))
    if all_shapes not in attn_bias_cache.keys():
        seqlens = []
        for b, x in zip(batch_sizes, x_list):
            for _ in range(b):
                seqlens.append(x.shape[1])
        attn_bias = fmha.BlockDiagonalMask.from_seqlens(seqlens)
        attn_bias._batch_sizes = batch_sizes
        attn_bias_cache[all_shapes] = attn_bias

    if branges is not None:
        cat_tensors = torch.cat(
            [x[brange].reshape(1, -1, x.shape[-1]) for x, brange in zip(x_list, branges)],
            dim=1,
        )
    else:
        tensors_bs1 = tuple(x.reshape([1, -1, *x.shape[2:]]) for x in x_list)
        cat_tensors = torch.cat(tensors_bs1, dim=1)

    return attn_bias_cache[all_shapes], cat_tensors


def drop_add_residual_stochastic_depth_list(
    x_list: List[Tensor],
    residual_func: Callable[[Tensor, Any], Tensor],
    sample_drop_ratio: float = 0.0,
    scaling_vector=None,
) -> Tensor:
    # 1) generate random set of indices for dropping samples in the batch
    branges_scales = [get_branges_scales(x, sample_drop_ratio=sample_drop_ratio) for x in x_list]
    branges = [s[0] for s in branges_scales]
    residual_scale_factors = [s[1] for s in branges_scales]

    # 2) get attention bias and index+concat the tensors
    attn_bias, x_cat = get_attn_bias_and_cat(x_list, branges)

    # 3) apply residual_func to get residual, and split the result
    residual_list = attn_bias.split(residual_func(x_cat, attn_bias=attn_bias))  # type: ignore

    outputs = []
    for x, brange, residual, residual_scale_factor in zip(x_list, branges, residual_list, residual_scale_factors):
        outputs.append(add_residual(x, brange, residual, residual_scale_factor, scaling_vector).view_as(x))
    return outputs


class NestedTensorBlock(Block):
    def forward_nested(self, x_list: List[Tensor]) -> List[Tensor]:
        """
        x_list contains a list of tensors to nest together and run
        """
        assert isinstance(self.attn, MemEffAttention)

        if self.training and self.sample_drop_ratio > 0.0:

            def attn_residual_func(x: Tensor, attn_bias=None) -> Tensor:
                return self.attn(self.norm1(x), attn_bias=attn_bias)

            def ffn_residual_func(x: Tensor, attn_bias=None) -> Tensor:
                return self.mlp(self.norm2(x))

            x_list = drop_add_residual_stochastic_depth_list(
                x_list,
                residual_func=attn_residual_func,
                sample_drop_ratio=self.sample_drop_ratio,
                scaling_vector=self.ls1.gamma if isinstance(self.ls1, LayerScale) else None,
            )
            x_list = drop_add_residual_stochastic_depth_list(
                x_list,
                residual_func=ffn_residual_func,
                sample_drop_ratio=self.sample_drop_ratio,
                scaling_vector=self.ls2.gamma if isinstance(self.ls1, LayerScale) else None,
            )
            return x_list
        else:

            def attn_residual_func(x: Tensor, attn_bias=None) -> Tensor:
                return self.ls1(self.attn(self.norm1(x), attn_bias=attn_bias))

            def ffn_residual_func(x: Tensor, attn_bias=None) -> Tensor:
                return self.ls2(self.mlp(self.norm2(x)))

            attn_bias, x = get_attn_bias_and_cat(x_list)
            x = x + attn_residual_func(x, attn_bias=attn_bias)
            x = x + ffn_residual_func(x)
            return attn_bias.split(x)

    def forward(self, x_or_x_list):
        if isinstance(x_or_x_list, Tensor):
            return super().forward(x_or_x_list)
        elif isinstance(x_or_x_list, list):
            try:
                _load_xformers_fmha()
            except ImportError:
                raise AssertionError("xFormers is required for using nested tensors")
            return self.forward_nested(x_or_x_list)
        else:
            raise AssertionError


class ParallelFA3Block(Block):
    def __init__(self, *args, **kwargs) -> None:
        if "attn_class" in kwargs:
            raise AssertionError("ParallelFA3Block does not accept an explicit attn_class override")
        kwargs["attn_class"] = FlashAttention3Parallel
        super().__init__(*args, **kwargs)

    def forward_packed(self, packed: PackedSequenceBatch) -> PackedSequenceBatch:
        if self.training and self.sample_drop_ratio > 0.0:

            def attn_residual_func(subpacked: _PackedSequenceSlice) -> _PackedSequenceSlice:
                return replace(
                    subpacked,
                    x=self.attn.forward_packed(
                        self.norm1(subpacked.x),
                        cu_seqlens=subpacked.cu_seqlens,
                        max_seqlen=subpacked.max_seqlen,
                    ),
                )

            def ffn_residual_func(subpacked: _PackedSequenceSlice) -> _PackedSequenceSlice:
                return replace(subpacked, x=self.mlp(self.norm2(subpacked.x)))

            packed = packed_drop_add_residual_stochastic_depth(
                packed,
                residual_func=attn_residual_func,
                sample_drop_ratio=self.sample_drop_ratio,
                scaling_vector=self.ls1.gamma if isinstance(self.ls1, LayerScale) else None,
            )
            packed = packed_drop_add_residual_stochastic_depth(
                packed,
                residual_func=ffn_residual_func,
                sample_drop_ratio=self.sample_drop_ratio,
                scaling_vector=self.ls2.gamma if isinstance(self.ls2, LayerScale) else None,
            )
            return packed

        packed = replace(
            packed,
            x=packed.x
            + self.ls1(
                self.attn.forward_packed(
                    self.norm1(packed.x),
                    cu_seqlens=packed.cu_seqlens,
                    max_seqlen=packed.max_seqlen,
                )
            ),
        )
        packed = replace(packed, x=packed.x + self.ls2(self.mlp(self.norm2(packed.x))))
        return packed

    def forward(self, x_or_packed: Tensor | PackedSequenceBatch) -> Tensor | PackedSequenceBatch:
        if isinstance(x_or_packed, PackedSequenceBatch):
            return self.forward_packed(x_or_packed)
        if isinstance(x_or_packed, Tensor):
            return super().forward(x_or_packed)
        raise AssertionError
