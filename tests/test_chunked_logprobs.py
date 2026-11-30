"""Chunked no-grad log-probabilities (OELLM_PATCH_CHUNKED_LOGPROBS) against TMAX's own forward_for_logprobs, on a
small random Qwen3 (the architecture of Prelude), with and without TMAX's fp32 lm_head patch."""

import types

import pytest

torch = pytest.importorskip("torch")
grpo_utils = pytest.importorskip("open_instruct.grpo_utils")
transformers = pytest.importorskip("transformers")

from oellm_rlvr import compat  # noqa: E402


def _patched_copy(monkeypatch, shards):
    monkeypatch.setenv("OELLM_LOGPROB_SHARDS", str(shards))
    module = types.ModuleType("grpo_utils_copy")
    module.__dict__.update(grpo_utils.__dict__)    # patch a copy: the real module stays untouched for other tests
    assert compat.patch_chunked_logprobs(module) and not compat.patch_chunked_logprobs(module)
    return module


def _model(fp32_head):
    from open_instruct.qwen3_5_packing_patch import patch_hf_lm_head_fp32

    torch.manual_seed(0)
    config = transformers.Qwen3Config(vocab_size=503, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                                      num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                                      max_position_embeddings=256)
    model = transformers.Qwen3ForCausalLM(config).eval().to(torch.bfloat16)
    if fp32_head:
        patch_hf_lm_head_fp32(model)
    return model


@pytest.mark.parametrize("fp32_head", [True, False])
@pytest.mark.parametrize("temperature", [1.0, 0.7])
def test_chunked_logprobs_equal_the_full_pass(monkeypatch, fp32_head, temperature):
    model, pad = _model(fp32_head), 3
    patched = _patched_copy(monkeypatch, shards=5)       # 39 positions in five uneven pieces
    tokens = torch.randint(4, 503, (1, 40))
    tokens[0, -5:] = pad                                  # trailing padding, as in a pack
    positions = torch.arange(40).unsqueeze(0)
    with torch.no_grad():
        full, _ = grpo_utils.forward_for_logprobs(model, tokens, None, positions, pad, temperature)
        chunked, entropy = patched.forward_for_logprobs(model, tokens, None, positions, pad, temperature)
    assert entropy is None and chunked.shape == full.shape == (1, 39) and chunked.dtype == full.dtype
    tolerance = 1e-4 if fp32_head else 2e-2               # bf16 logits round per GEMM shape
    assert torch.allclose(chunked, full, atol=tolerance, rtol=0), (chunked - full).abs().max()


def test_gradient_and_entropy_passes_use_the_original(monkeypatch):
    patched = _patched_copy(monkeypatch, shards=5)
    hidden_calls = []
    helper = patched.forward_for_liger_hidden_states

    def counting(*args, **kwargs):          # only the chunked path runs the backbone through this helper
        hidden_calls.append(1)
        return helper(*args, **kwargs)

    monkeypatch.setattr(patched, "forward_for_liger_hidden_states", counting)
    model, tokens, positions = _model(True), torch.randint(4, 503, (1, 12)), torch.arange(12).unsqueeze(0)
    with torch.no_grad():
        _, entropy = patched.forward_for_logprobs(model, tokens, None, positions, 3, 1.0, return_entropy=True)
    assert entropy is not None and not hidden_calls             # entropy: the original
    with torch.enable_grad():
        result, _ = patched.forward_for_logprobs(model, tokens, None, positions, 3, 1.0)
    assert result.requires_grad and not hidden_calls            # gradients: the original
    with torch.no_grad():
        patched.forward_for_logprobs(model, tokens, None, positions, 3, 1.0)
    assert hidden_calls == [1]                                  # no-grad: chunked


def test_every_rank_calls_lm_head_the_same_number_of_times(monkeypatch):
    # ZeRO-3 gathers lm_head's weight collectively on every call: the count must not depend on the length
    # (job 24019187 deadlocked with a fixed chunk size)
    patched = _patched_copy(monkeypatch, shards=8)
    model = _model(True)
    calls = []
    handle = model.lm_head.register_forward_pre_hook(lambda module, args: calls.append(args[0].shape[1]))
    try:
        for length in (5, 9, 40, 113):
            calls.clear()
            tokens, positions = torch.randint(4, 503, (1, length)), torch.arange(length).unsqueeze(0)
            with torch.no_grad():
                result, _ = patched.forward_for_logprobs(model, tokens, None, positions, 3, 1.0)
            assert len(calls) == 8 and sum(calls) == length - 1 and result.shape == (1, length - 1)
    finally:
        handle.remove()


def test_shards_must_be_positive(monkeypatch):
    monkeypatch.setenv("OELLM_LOGPROB_SHARDS", "0")
    module = types.ModuleType("grpo_utils_copy")
    module.__dict__.update(grpo_utils.__dict__)
    with pytest.raises(ValueError):
        compat.patch_chunked_logprobs(module)
