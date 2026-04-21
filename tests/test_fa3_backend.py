from dataclasses import replace
from functools import partial
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from dinov2.layers import Mlp
from dinov2.layers import attention as attention_mod
from dinov2.layers.attention import FlashAttention3Parallel, get_attention_backend_eval_dtype
from dinov2.layers.block import (
    PackedSequenceBatch,
    ParallelFA3Block,
    pack_token_groups,
    packed_drop_add_residual_stochastic_depth,
    unpack_token_groups,
)
from dinov2.loss import ibot_patch_loss as ibot_patch_loss_mod
from dinov2.models import build_model
from dinov2.models.vision_transformer import DinoVisionTransformer


def _fake_flash_attn(q, k, v, softmax_scale=None, causal=False, **kwargs):
    q = q.permute(0, 2, 1, 3)
    k = k.permute(0, 2, 1, 3)
    v = v.permute(0, 2, 1, 3)
    out = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
    return out.permute(0, 2, 1, 3)


def _fake_flash_attn_varlen(
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    softmax_scale=None,
    causal=False,
    **kwargs,
):
    del max_seqlen_q, max_seqlen_k, softmax_scale
    outputs = []
    n_sequences = cu_seqlens_q.numel() - 1
    for idx in range(n_sequences):
        q_start = int(cu_seqlens_q[idx].item())
        q_end = int(cu_seqlens_q[idx + 1].item())
        k_start = int(cu_seqlens_k[idx].item())
        k_end = int(cu_seqlens_k[idx + 1].item())
        q_seq = q[q_start:q_end].permute(1, 0, 2).unsqueeze(0)
        k_seq = k[k_start:k_end].permute(1, 0, 2).unsqueeze(0)
        # FA3 varlen uses the same sequence bounds for keys and values.
        v_seq = v[k_start:k_end].permute(1, 0, 2).unsqueeze(0)
        out = F.scaled_dot_product_attention(q_seq, k_seq, v_seq, is_causal=causal)
        outputs.append(out.squeeze(0).permute(1, 0, 2))
    return torch.cat(outputs, dim=0)


@pytest.fixture
def fake_fa3(monkeypatch):
    monkeypatch.setattr(attention_mod, "FLASH_ATTN_3_AVAILABLE", True)
    monkeypatch.setattr(attention_mod, "FLASH_ATTN_3_IMPORT_ERROR", None)
    monkeypatch.setattr(attention_mod, "_FLASH_ATTN_FUNC", _fake_flash_attn)
    monkeypatch.setattr(attention_mod, "_FLASH_ATTN_VARLEN_FUNC", _fake_flash_attn_varlen)
    monkeypatch.setattr(attention_mod.FlashAttention3Parallel, "_validate_runtime", lambda self, x: None)


def _make_small_vit(attention_backend="memeff", num_register_tokens=0, block_chunks=0, drop_path_rate=0.0):
    return DinoVisionTransformer(
        img_size=16,
        patch_size=8,
        embed_dim=32,
        depth=2,
        num_heads=4,
        mlp_ratio=2.0,
        qkv_bias=True,
        proj_bias=True,
        ffn_bias=True,
        drop_path_rate=drop_path_rate,
        drop_path_uniform=True,
        init_values=1.0e-5,
        block_chunks=block_chunks,
        num_register_tokens=num_register_tokens,
        attention_backend=attention_backend,
    )


def test_build_model_fa3_requires_flash_attn_interface():
    def fail_load_flash_attn():
        raise ImportError("flash_attn_interface missing")
    args = SimpleNamespace(
        arch="vit_small",
        attention_backend="fa3",
        patch_size=8,
        layerscale=1.0e-5,
        ffn_layer="mlp",
        block_chunks=0,
        qkv_bias=True,
        proj_bias=True,
        ffn_bias=True,
        num_register_tokens=0,
        interpolate_offset=0.1,
        interpolate_antialias=False,
        drop_path_rate=0.0,
        drop_path_uniform=True,
    )
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(attention_mod, "_FLASH_ATTN_FUNC", None)
        monkeypatch.setattr(attention_mod, "_FLASH_ATTN_VARLEN_FUNC", None)
        monkeypatch.setattr(attention_mod, "_load_flash_attn_3_bindings", fail_load_flash_attn)
        monkeypatch.setattr(attention_mod, "FLASH_ATTN_3_AVAILABLE", False)
        monkeypatch.setattr(attention_mod, "FLASH_ATTN_3_IMPORT_ERROR", ImportError("flash_attn_interface missing"))
        with pytest.raises(ImportError, match="flash_attn_interface"):
            build_model(args, img_size=16)


def test_pack_token_groups_roundtrip_preserves_order():
    global_tokens = torch.arange(2 * 5 * 3, dtype=torch.float32).reshape(2, 5, 3)
    local_tokens = torch.arange(3 * 4 * 3, dtype=torch.float32).reshape(3, 4, 3) + 1000

    packed = pack_token_groups([global_tokens, local_tokens], group_names=["global", "local"])

    assert packed.seq_lens == [5, 5, 4, 4, 4]
    assert packed.group_seq_counts == [2, 3]
    assert packed.group_tensor_shapes == [(2, 5), (3, 4)]
    roundtrip_global, roundtrip_local = unpack_token_groups(packed)
    assert torch.equal(roundtrip_global, global_tokens)
    assert torch.equal(roundtrip_local, local_tokens)


def test_dense_fa3_state_dict_and_intermediate_layers(fake_fa3):
    torch.manual_seed(0)
    memeff = _make_small_vit("memeff")
    fa3 = _make_small_vit("fa3")
    teacher = _make_small_vit("fa3")

    fa3.load_state_dict(memeff.state_dict(), strict=True)
    teacher.load_state_dict(fa3.state_dict(), strict=True)

    assert list(memeff.state_dict().keys()) == list(fa3.state_dict().keys())
    assert [name for name, _ in memeff.named_parameters()] == [name for name, _ in fa3.named_parameters()]

    x = torch.randn(2, 3, 16, 16)
    out = fa3(x, is_training=True)
    assert out["x_norm_clstoken"].shape == (2, 32)
    assert out["x_norm_patchtokens"].shape == (2, 4, 32)
    assert torch.isfinite(out["x_norm_patchtokens"]).all()

    intermediate = fa3.get_intermediate_layers(x, n=2, return_class_token=True)
    assert len(intermediate) == 2
    assert intermediate[0][0].shape == (2, 4, 32)
    assert intermediate[0][1].shape == (2, 32)


def test_fa3_list_path_matches_separate_dense_execution(fake_fa3):
    torch.manual_seed(1)
    model = _make_small_vit("fa3", num_register_tokens=4)
    model.eval()

    global_images = torch.randn(2, 3, 16, 16)
    local_images = torch.randn(6, 3, 8, 8)

    global_out, local_out = model([global_images, local_images], masks=[None, None], is_training=True)
    global_separate = model(global_images, is_training=True)
    local_separate = model(local_images, is_training=True)

    assert torch.allclose(global_out["x_norm_clstoken"], global_separate["x_norm_clstoken"], atol=1e-5, rtol=1e-4)
    assert torch.allclose(local_out["x_norm_clstoken"], local_separate["x_norm_clstoken"], atol=1e-5, rtol=1e-4)
    assert torch.allclose(
        global_out["x_norm_patchtokens"], global_separate["x_norm_patchtokens"], atol=1e-5, rtol=1e-4
    )
    assert torch.allclose(local_out["x_norm_patchtokens"], local_separate["x_norm_patchtokens"], atol=1e-5, rtol=1e-4)
    assert global_out["x_norm_regtokens"].shape[1] == 4
    assert local_out["x_norm_regtokens"].shape[1] == 4


def test_packed_stochastic_depth_scales_each_group_independently(monkeypatch):
    def fake_randperm(n, device=None):
        if n == 2:
            return torch.tensor([1, 0], device=device)
        if n == 3:
            return torch.tensor([2, 1, 0], device=device)
        raise AssertionError(f"unexpected group size: {n}")

    monkeypatch.setattr("dinov2.layers.block.torch.randperm", fake_randperm)

    packed = pack_token_groups(
        [
            torch.zeros(2, 2, 1, dtype=torch.float32),
            torch.zeros(3, 2, 1, dtype=torch.float32),
        ],
        group_names=["global", "local"],
    )

    def residual_func(subpacked: PackedSequenceBatch) -> PackedSequenceBatch:
        return replace(subpacked, x=torch.ones_like(subpacked.x))

    out = packed_drop_add_residual_stochastic_depth(packed, residual_func, sample_drop_ratio=0.5)
    global_out, local_out = unpack_token_groups(out)

    assert torch.equal(global_out[0], torch.zeros_like(global_out[0]))
    assert torch.equal(global_out[1], torch.full_like(global_out[1], 2.0))
    assert torch.equal(local_out[0], torch.zeros_like(local_out[0]))
    assert torch.equal(local_out[1], torch.zeros_like(local_out[1]))
    assert torch.equal(local_out[2], torch.full_like(local_out[2], 3.0))


def test_fa3_block_chunks_fail_early(fake_fa3):
    with pytest.raises(AssertionError, match="block_chunks == 0"):
        _make_small_vit("fa3", block_chunks=1)


def test_fa3_rejects_attention_dropout(fake_fa3):
    with pytest.raises(AssertionError, match="does not support attention dropout"):
        FlashAttention3Parallel(dim=32, num_heads=4, attn_drop=0.1)


def test_eval_dtype_policy_uses_fp16_for_fa3(fake_fa3):
    assert get_attention_backend_eval_dtype("fa3") == torch.float16
    assert get_attention_backend_eval_dtype("memeff") is None


def test_ibot_loss_falls_back_when_xformers_cross_entropy_is_missing(monkeypatch):
    class FakeOps:
        pass

    monkeypatch.setattr(ibot_patch_loss_mod, "_XFORMERS_CROSS_ENTROPY", None)
    monkeypatch.setattr(ibot_patch_loss_mod.importlib, "import_module", lambda name: FakeOps())

    teacher = torch.tensor([[0.6, 0.4], [0.3, 0.7]], dtype=torch.float32)
    student = torch.tensor([[0.2, -0.1], [0.5, 0.4]], dtype=torch.float32)

    loss = ibot_patch_loss_mod.lossfunc(teacher, student, temp=0.1)
    expected = torch.sum(teacher * torch.log_softmax(student / 0.1, dim=-1), dim=-1)
    torch.testing.assert_close(loss, expected)


def test_ibot_loss_honors_xformers_disabled_env(monkeypatch):
    def fail_import(_name):
        raise AssertionError("xformers import should be skipped")

    monkeypatch.setattr(ibot_patch_loss_mod, "_XFORMERS_CROSS_ENTROPY", None)
    monkeypatch.setenv("XFORMERS_DISABLED", "1")
    monkeypatch.setattr(ibot_patch_loss_mod.importlib, "import_module", fail_import)

    teacher = torch.tensor([[0.4, 0.6]], dtype=torch.float32)
    student = torch.tensor([[0.1, -0.2]], dtype=torch.float32)

    loss = ibot_patch_loss_mod.lossfunc(teacher, student, temp=0.2)
    expected = torch.sum(teacher * torch.log_softmax(student / 0.2, dim=-1), dim=-1)
    torch.testing.assert_close(loss, expected)


def test_ibot_loss_env_override_ignores_cached_xformers_cross_entropy(monkeypatch):
    def fail_cached_cross_entropy(*_args, **_kwargs):
        raise AssertionError("cached xformers CE should be ignored")

    monkeypatch.setenv("XFORMERS_DISABLED", "1")
    monkeypatch.setattr(ibot_patch_loss_mod, "_XFORMERS_CROSS_ENTROPY", fail_cached_cross_entropy)

    teacher = torch.tensor([[0.7, 0.3]], dtype=torch.float32)
    student = torch.tensor([[0.4, -0.5]], dtype=torch.float32)

    loss = ibot_patch_loss_mod.lossfunc(teacher, student, temp=0.3)
    expected = torch.sum(teacher * torch.log_softmax(student / 0.3, dim=-1), dim=-1)
    torch.testing.assert_close(loss, expected)


def test_parallel_fa3_block_packed_matches_separate_execution(fake_fa3):
    torch.manual_seed(2)
    block = ParallelFA3Block(
        dim=32,
        num_heads=4,
        mlp_ratio=2.0,
        qkv_bias=True,
        proj_bias=True,
        ffn_bias=True,
        drop_path=0.0,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        act_layer=nn.GELU,
        ffn_layer=Mlp,
        init_values=1.0e-5,
    )
    block.eval()

    global_tokens = torch.randn(2, 5, 32)
    local_tokens = torch.randn(3, 4, 32)
    packed = pack_token_groups([global_tokens, local_tokens], group_names=["global", "local"])

    packed_out = block(packed)
    global_out, local_out = unpack_token_groups(packed_out)

    assert torch.allclose(global_out, block(global_tokens), atol=1e-5, rtol=1e-4)
    assert torch.allclose(local_out, block(local_tokens), atol=1e-5, rtol=1e-4)
