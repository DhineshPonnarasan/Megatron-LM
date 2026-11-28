# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Tests for the PyTorch fallback path in FusedLayerNorm."""

import pytest
import torch

from megatron.core.ops.norm import fused_layer_norm as fused_layer_norm_module
from megatron.core.ops.norm.fused_layer_norm import FusedLayerNorm
from megatron.core.transformer.transformer_config import TransformerConfig

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")


def _config(**overrides):
    kwargs = dict(
        num_layers=1,
        hidden_size=128,
        num_attention_heads=1,
        normalization="LayerNorm",
        use_cpu_initialization=True,
    )
    kwargs.update(overrides)
    return TransformerConfig(**kwargs)


def _disable_apex(monkeypatch):
    monkeypatch.setattr(fused_layer_norm_module, "HAVE_FUSED_LAYER_NORM", False)
    monkeypatch.setattr(fused_layer_norm_module, "HAVE_PERSIST_LAYER_NORM", False)


def _reference(x, weight, bias, eps, zero_centered_gamma):
    effective_weight = weight + 1 if zero_centered_gamma else weight
    return torch.nn.functional.layer_norm(x, weight.shape, effective_weight, bias, eps)


class TestFusedLayerNormFallbackConstruction:
    def test_construction_without_apex(self, monkeypatch):
        _disable_apex(monkeypatch)
        layer = FusedLayerNorm(_config(), hidden_size=128)
        assert layer.use_torch_fallback is True
        assert layer.persist_layer_norm is False
        assert list(layer.state_dict()) == ["weight", "bias"]
        assert layer.weight.shape == layer.bias.shape == torch.Size([128])

    def test_persist_layer_norm_downgrades_to_torch_when_unavailable(self, monkeypatch):
        _disable_apex(monkeypatch)
        config = _config(persist_layer_norm=True)
        layer = FusedLayerNorm(config, hidden_size=128, persist_layer_norm=True)
        assert layer.use_torch_fallback is True
        assert layer.persist_layer_norm is False

    def test_sequence_parallel_attributes_set(self, monkeypatch):
        _disable_apex(monkeypatch)
        # Valid TransformerConfig: sequence parallelism requires TP > 1, and
        # num_attention_heads must be a multiple of tensor_model_parallel_size.
        config = _config(
            sequence_parallel=True,
            tensor_model_parallel_size=2,
            num_attention_heads=2,
        )
        layer = FusedLayerNorm(config, hidden_size=128)
        assert layer.sequence_parallel is True
        assert layer.weight.sequence_parallel is True
        assert layer.bias.sequence_parallel is True
        assert layer.use_torch_fallback is True


class TestFusedLayerNormFallbackForwardBackward:
    @pytest.mark.parametrize("zero_centered_gamma", [False, True])
    def test_forward_matches_pytorch(self, monkeypatch, zero_centered_gamma):
        _disable_apex(monkeypatch)
        config = _config(layernorm_zero_centered_gamma=zero_centered_gamma)
        layer = FusedLayerNorm(config, hidden_size=128)
        x = torch.randn(4, 2, 128)

        out = layer(x)
        ref = _reference(x, layer.weight, layer.bias, layer.eps, zero_centered_gamma)
        torch.testing.assert_close(out, ref, atol=1e-6, rtol=1e-6)

    @pytest.mark.parametrize("zero_centered_gamma", [False, True])
    def test_backward_matches_pytorch(self, monkeypatch, zero_centered_gamma):
        _disable_apex(monkeypatch)
        config = _config(layernorm_zero_centered_gamma=zero_centered_gamma)
        layer = FusedLayerNorm(config, hidden_size=64)

        x = torch.randn(3, 5, 64, requires_grad=True)
        ref_x = x.detach().clone().requires_grad_(True)
        ref_weight = layer.weight.detach().clone().requires_grad_(True)
        ref_bias = layer.bias.detach().clone().requires_grad_(True)

        out = layer(x)
        ref = _reference(ref_x, ref_weight, ref_bias, layer.eps, zero_centered_gamma)

        grad = torch.randn_like(out)
        out.backward(grad)
        ref.backward(grad)

        torch.testing.assert_close(x.grad, ref_x.grad, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(layer.weight.grad, ref_weight.grad, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(layer.bias.grad, ref_bias.grad, atol=1e-6, rtol=1e-6)

    @pytest.mark.parametrize("shape", [(8, 128), (2, 4, 128), (3, 5, 7, 128)])
    def test_various_shapes(self, monkeypatch, shape):
        _disable_apex(monkeypatch)
        layer = FusedLayerNorm(_config(), hidden_size=shape[-1])
        x = torch.randn(*shape)
        out = layer(x)
        ref = _reference(x, layer.weight, layer.bias, layer.eps, False)
        torch.testing.assert_close(out, ref, atol=1e-6, rtol=1e-6)

    def test_hidden_size_as_tuple(self, monkeypatch):
        _disable_apex(monkeypatch)
        layer = FusedLayerNorm(_config(), hidden_size=(128,))
        x = torch.randn(2, 3, 128)
        out = layer(x)
        ref = _reference(x, layer.weight, layer.bias, layer.eps, False)
        torch.testing.assert_close(out, ref, atol=1e-6, rtol=1e-6)

    def test_noncontiguous_input_forward_backward(self, monkeypatch):
        _disable_apex(monkeypatch)
        layer = FusedLayerNorm(_config(), hidden_size=64)
        # Contiguous (3, 64, 5) -> transpose -> (3, 5, 64) with non-unit stride on
        # the normalized last dimension.
        x = torch.randn(3, 64, 5).transpose(1, 2).requires_grad_(True)
        assert x.shape == torch.Size([3, 5, 64])
        assert not x.is_contiguous()
        assert layer.use_torch_fallback is True

        ref_x = x.detach().clone().requires_grad_(True)
        ref_weight = layer.weight.detach().clone().requires_grad_(True)
        ref_bias = layer.bias.detach().clone().requires_grad_(True)

        out = layer(x)
        ref = _reference(ref_x, ref_weight, ref_bias, layer.eps, False)

        grad = torch.randn_like(out)
        out.backward(grad)
        ref.backward(grad)

        torch.testing.assert_close(out, ref, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(x.grad, ref_x.grad, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(layer.weight.grad, ref_weight.grad, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(layer.bias.grad, ref_bias.grad, atol=1e-6, rtol=1e-6)


class TestFusedLayerNormFallbackSemantics:
    def test_zero_centered_gamma_init_and_forward(self, monkeypatch):
        _disable_apex(monkeypatch)
        layer = FusedLayerNorm(_config(layernorm_zero_centered_gamma=True), hidden_size=64)
        assert torch.all(layer.weight == 0)
        assert torch.all(layer.bias == 0)

        x = torch.randn(2, 4, 64)
        out = layer(x)
        ref = _reference(x, layer.weight, layer.bias, layer.eps, True)
        torch.testing.assert_close(out, ref, atol=1e-6, rtol=1e-6)

    def test_checkpoint_state_dict_roundtrip(self, monkeypatch):
        _disable_apex(monkeypatch)
        config = _config(layernorm_zero_centered_gamma=True)
        layer = FusedLayerNorm(config, hidden_size=32)
        torch.manual_seed(0)
        with torch.no_grad():
            layer.weight.add_(torch.randn_like(layer.weight))
            layer.bias.add_(torch.randn_like(layer.bias))

        state = {k: v.clone() for k, v in layer.state_dict().items()}
        assert set(state.keys()) == {"weight", "bias"}

        layer2 = FusedLayerNorm(config, hidden_size=32)
        layer2.load_state_dict(state)

        x = torch.randn(2, 3, 32)
        torch.testing.assert_close(layer(x), layer2(x), atol=0, rtol=0)

    def test_memory_efficient_flag_ignored_in_fallback(self, monkeypatch):
        _disable_apex(monkeypatch)
        layer = FusedLayerNorm(_config(memory_efficient_layer_norm=True), hidden_size=128)
        x = torch.randn(2, 2, 128)
        out = layer(x)
        ref = _reference(x, layer.weight, layer.bias, layer.eps, False)
        torch.testing.assert_close(out, ref, atol=1e-6, rtol=1e-6)


class TestFusedLayerNormApexPathPreserved:
    def test_fused_path_used_when_apex_available(self, monkeypatch):
        monkeypatch.setattr(fused_layer_norm_module, "HAVE_PERSIST_LAYER_NORM", False)
        monkeypatch.setattr(fused_layer_norm_module, "HAVE_FUSED_LAYER_NORM", True)
        calls = []

        class FakeFusedLayerNormAffineFunction:
            @staticmethod
            def forward(ctx, input, weight, bias, hidden_size, eps):
                return None

            @staticmethod
            def apply(input, weight, bias, hidden_size, eps):
                calls.append((hidden_size, eps))
                return torch.nn.functional.layer_norm(input, hidden_size, weight, bias, eps)

        monkeypatch.setattr(
            fused_layer_norm_module,
            "FusedLayerNormAffineFunction",
            FakeFusedLayerNormAffineFunction,
            raising=False,
        )

        layer = FusedLayerNorm(_config(persist_layer_norm=False), hidden_size=4, eps=1e-5)
        x = torch.tensor([[1.0, -2.0, 3.0, 4.0]])
        out = layer(x)

        assert layer.use_torch_fallback is False
        assert calls == [(torch.Size([4]), 1e-5)]
        expected = torch.nn.functional.layer_norm(
            x, layer.hidden_size, layer.weight, layer.bias, layer.eps
        )
        torch.testing.assert_close(out, expected)

    def test_persist_path_preferred_when_fused_unavailable(self, monkeypatch):
        # Persist must win over the PyTorch fallback when the hidden size is
        # supported, even if the non-persistent fused Apex kernel is missing.
        monkeypatch.setattr(fused_layer_norm_module, "HAVE_PERSIST_LAYER_NORM", True)
        monkeypatch.setattr(fused_layer_norm_module, "HAVE_FUSED_LAYER_NORM", False)
        calls = []

        class FakeFastLayerNormFN:
            @staticmethod
            def forward(input, weight, bias, eps):
                return None

            @staticmethod
            def apply(input, weight, bias, eps):
                calls.append(eps)
                return torch.nn.functional.layer_norm(
                    input, weight.shape, weight, bias, eps
                )

        monkeypatch.setattr(
            fused_layer_norm_module,
            "FastLayerNormFN",
            FakeFastLayerNormFN,
            raising=False,
        )

        layer = FusedLayerNorm(_config(persist_layer_norm=True), hidden_size=1024, eps=1e-5)
        assert layer.persist_layer_norm is True
        assert layer.use_torch_fallback is False

        x = torch.randn(2, 3, 1024)
        out = layer(x)

        assert calls == [1e-5]
        expected = torch.nn.functional.layer_norm(
            x, layer.hidden_size, layer.weight, layer.bias, layer.eps
        )
        torch.testing.assert_close(out, expected)


@requires_cuda
class TestFusedLayerNormFallbackCUDA:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
    @pytest.mark.parametrize("zero_centered_gamma", [False, True])
    def test_cuda_forward_backward(self, monkeypatch, dtype, zero_centered_gamma):
        _disable_apex(monkeypatch)
        config = _config(layernorm_zero_centered_gamma=zero_centered_gamma)
        layer = FusedLayerNorm(config, hidden_size=128).to(device="cuda", dtype=dtype)

        x = torch.randn(4, 3, 128, device="cuda", dtype=dtype, requires_grad=True)
        ref_x = x.detach().clone().requires_grad_(True)
        ref_weight = layer.weight.detach().clone().requires_grad_(True)
        ref_bias = layer.bias.detach().clone().requires_grad_(True)

        out = layer(x)
        ref = _reference(ref_x, ref_weight, ref_bias, layer.eps, zero_centered_gamma)
        grad = torch.randn_like(out)
        out.backward(grad)
        ref.backward(grad)

        atol = 2e-3 if dtype == torch.float16 else 1e-5
        rtol = 2e-3 if dtype == torch.float16 else 1e-5
        torch.testing.assert_close(out, ref, atol=atol, rtol=rtol)
        torch.testing.assert_close(x.grad, ref_x.grad, atol=atol, rtol=rtol)
        torch.testing.assert_close(layer.weight.grad, ref_weight.grad, atol=atol, rtol=rtol)
        torch.testing.assert_close(layer.bias.grad, ref_bias.grad, atol=atol, rtol=rtol)
