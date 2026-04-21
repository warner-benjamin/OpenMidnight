# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

# References:
#   https://github.com/facebookresearch/dino/blob/master/vision_transformer.py
#   https://github.com/rwightman/pytorch-image-models/tree/master/timm/models/vision_transformer.py

import logging
import importlib
import os
import warnings
from typing import Optional

import torch
from torch import nn, Tensor


logger = logging.getLogger("dinov2")

_FLASH_ATTN_FUNC = None
_FLASH_ATTN_VARLEN_FUNC = None
FLASH_ATTN_3_AVAILABLE = False
FLASH_ATTN_3_IMPORT_ERROR: Optional[ImportError] = None
_XFORMERS_ATTENTION_OPS = None
_XFORMERS_ATTENTION_STATUS_REPORTED = False


def _load_xformers_attention_ops():
    global _XFORMERS_ATTENTION_OPS, _XFORMERS_ATTENTION_STATUS_REPORTED
    if _XFORMERS_ATTENTION_OPS is not None:
        return _XFORMERS_ATTENTION_OPS
    if os.environ.get("XFORMERS_DISABLED") is not None:
        if not _XFORMERS_ATTENTION_STATUS_REPORTED:
            warnings.warn("xFormers is disabled (Attention)")
            _XFORMERS_ATTENTION_STATUS_REPORTED = True
        raise ImportError("xFormers is disabled (Attention)")
    try:
        ops = importlib.import_module("xformers.ops")
    except ImportError:
        if not _XFORMERS_ATTENTION_STATUS_REPORTED:
            warnings.warn("xFormers is not available (Attention)")
            _XFORMERS_ATTENTION_STATUS_REPORTED = True
        raise
    _XFORMERS_ATTENTION_OPS = (ops.memory_efficient_attention, ops.unbind)
    if not _XFORMERS_ATTENTION_STATUS_REPORTED:
        warnings.warn("xFormers is available (Attention)")
        _XFORMERS_ATTENTION_STATUS_REPORTED = True
    return _XFORMERS_ATTENTION_OPS


def _load_flash_attn_3_bindings():
    global _FLASH_ATTN_FUNC, _FLASH_ATTN_VARLEN_FUNC, FLASH_ATTN_3_AVAILABLE, FLASH_ATTN_3_IMPORT_ERROR
    if _FLASH_ATTN_FUNC is not None and _FLASH_ATTN_VARLEN_FUNC is not None:
        return _FLASH_ATTN_FUNC, _FLASH_ATTN_VARLEN_FUNC
    try:
        module = importlib.import_module("flash_attn_interface")
    except ImportError as exc:
        FLASH_ATTN_3_AVAILABLE = False
        FLASH_ATTN_3_IMPORT_ERROR = exc
        raise
    _FLASH_ATTN_FUNC = module.flash_attn_func
    _FLASH_ATTN_VARLEN_FUNC = module.flash_attn_varlen_func
    FLASH_ATTN_3_AVAILABLE = True
    FLASH_ATTN_3_IMPORT_ERROR = None
    return _FLASH_ATTN_FUNC, _FLASH_ATTN_VARLEN_FUNC


class Attention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        proj_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = attn_drop
        self.proj = nn.Linear(dim, dim, bias=proj_bias)
        self.proj_drop = nn.Dropout(proj_drop)

    def init_weights(
        self, init_attn_std: float | None = None, init_proj_std: float | None = None, factor: float = 1.0
    ) -> None:
        init_attn_std = init_attn_std or (self.dim**-0.5)
        init_proj_std = init_proj_std or init_attn_std * factor
        nn.init.normal_(self.qkv.weight, std=init_attn_std)
        nn.init.normal_(self.proj.weight, std=init_proj_std)
        if self.qkv.bias is not None:
            nn.init.zeros_(self.qkv.bias)
        if self.proj.bias is not None:
            nn.init.zeros_(self.proj.bias)

    def forward(self, x: Tensor, is_causal: bool = False) -> Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads)
        q, k, v = torch.unbind(qkv, 2)
        q, k, v = [t.transpose(1, 2) for t in [q, k, v]]
        x = nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=None, dropout_p=self.attn_drop if self.training else 0, is_causal=is_causal
        )
        x = x.transpose(1, 2).contiguous().view(B, N, C)
        x = self.proj_drop(self.proj(x))
        return x


class MemEffAttention(Attention):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        try:
            self._memory_efficient_attention, self._unbind = _load_xformers_attention_ops()
        except ImportError:
            self._memory_efficient_attention = None
            self._unbind = None

    def forward(self, x: Tensor, attn_bias=None) -> Tensor:
        if self._memory_efficient_attention is None or self._unbind is None:
            if attn_bias is not None:
                raise AssertionError("xFormers is required for using nested tensors")
            return super().forward(x)

        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads)

        q, k, v = self._unbind(qkv, 2)

        x = self._memory_efficient_attention(q, k, v, attn_bias=attn_bias)
        x = x.reshape([B, N, C])

        x = self.proj(x)
        x = self.proj_drop(x)
        return x


def is_flash_attn_3_available() -> bool:
    if _FLASH_ATTN_FUNC is not None and _FLASH_ATTN_VARLEN_FUNC is not None:
        return True
    try:
        _load_flash_attn_3_bindings()
    except ImportError:
        return False
    return True


def get_attention_backend_eval_dtype(attention_backend: str) -> Optional[torch.dtype]:
    if attention_backend == "fa3":
        return torch.float16
    return None


def ensure_flash_attn_3_available() -> None:
    try:
        _load_flash_attn_3_bindings()
    except ImportError as exc:
        raise ImportError(
            "attention_backend='fa3' requires the flash_attn_interface package "
            "with flash_attn_func and flash_attn_varlen_func available"
        ) from exc


class FlashAttention3Parallel(Attention):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if self.attn_drop != 0.0:
            raise AssertionError("attention_backend='fa3' does not support attention dropout")
        try:
            self._flash_attn_func, self._flash_attn_varlen_func = _load_flash_attn_3_bindings()
        except ImportError as exc:
            raise ImportError(
                "attention_backend='fa3' requires the flash_attn_interface package "
                "with flash_attn_func and flash_attn_varlen_func available"
            ) from exc

    def _validate_runtime(self, x: Tensor) -> None:
        if x.device.type != "cuda":
            raise AssertionError("attention_backend='fa3' requires CUDA tensors")
        if x.dtype not in (torch.float16, torch.bfloat16):
            raise AssertionError("attention_backend='fa3' requires fp16 or bf16 tensors")

    def _reshape_qkv(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        qkv = self.qkv(x).reshape(*x.shape[:-1], 3, self.num_heads, self.dim // self.num_heads)
        return torch.unbind(qkv, dim=-3)

    def _project_output(self, x: Tensor) -> Tensor:
        x = x.reshape(*x.shape[:-2], self.dim)
        return self.proj_drop(self.proj(x))

    def forward_dense(self, x: Tensor) -> Tensor:
        self._validate_runtime(x)
        q, k, v = self._reshape_qkv(x)
        x = self._flash_attn_func(  # type: ignore[misc]
            q,
            k,
            v,
            softmax_scale=self.scale,
            causal=False,
            window_size=(-1, -1),
        )
        return self._project_output(x)

    def forward_packed(self, x: Tensor, *, cu_seqlens: Tensor, max_seqlen: int) -> Tensor:
        self._validate_runtime(x)
        if x.ndim != 2:
            raise AssertionError("Packed FA3 attention expects [total_tokens, dim] input")
        q, k, v = self._reshape_qkv(x)
        x = self._flash_attn_varlen_func(  # type: ignore[misc]
            q,
            k,
            v,
            cu_seqlens,
            cu_seqlens,
            max_seqlen,
            max_seqlen,
            softmax_scale=self.scale,
            causal=False,
            window_size=(-1, -1),
        )
        return self._project_output(x)

    def forward(self, x: Tensor, attn_bias=None) -> Tensor:
        if attn_bias is not None:
            raise AssertionError("FlashAttention3Parallel does not accept attn_bias")
        return self.forward_dense(x)
