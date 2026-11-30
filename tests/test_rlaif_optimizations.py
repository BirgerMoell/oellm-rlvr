"""Tests for RLAIF correctness fixes (#1, #6) and throughput optimizations (balanced LPT packing,
single-gather chunked logprobs, fast tiled GRPO loss + deferred vLLM-vs-local debug metrics,
packed chunked weight sync, and ZeRO-3 ref_policy checkpoint save/load)."""

from __future__ import annotations

import contextlib
import math
import types
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
grpo_utils = pytest.importorskip("open_instruct.grpo_utils")
rl_utils = pytest.importorskip("open_instruct.rl_utils")
data_loader = pytest.importorskip("open_instruct.data_loader")
transformers = pytest.importorskip("transformers")

from oellm_rlvr import compat  # noqa: E402


# -------------------------------------------------------------------------------------- #1 balanced LPT packing


def test_balanced_packing_drops_zero_samples_and_preserves_advantage_lookup():
    rng = np.random.default_rng(7)
    n_prompts, k = 16, 8
    n = n_prompts * k
    # Mix of short and long sequences that caused ~16% drops in upstream greedy packing
    q_lens = rng.integers(80, 1400, size=n_prompts).repeat(k)
    r_lens = rng.integers(60, 2600, size=n)
    queries = [[10 + (j % 50) for j in range(int(ql))] for ql in q_lens]
    responses = [[100 + (j % 50) for j in range(int(rl))] for rl in r_lens]
    masks = [[1 if j % 3 != 0 else 0 for j in range(int(rl))] for rl in r_lens]
    vllm_lps = [[-0.5 - 0.01 * (j % 10) for j in range(int(rl))] for rl in r_lens]
    pack_length = 24576
    dp_world_size = 8

    packed = compat.pack_sequences_balanced(
        queries=queries,
        responses=responses,
        masks=masks,
        pack_length=pack_length,
        pad_token_id=0,
        vllm_logprobs=vllm_lps,
        min_num_batches=dp_world_size,
        mask_tool_use=True,
    )
    assert len(packed.query_responses) % dp_world_size == 0
    assert all(len(t) <= pack_length for t in packed.query_responses)

    # Every original sequence must appear exactly once and map to its exact advantage via 1-based response_masks
    advantages = rng.standard_normal(n).astype(np.float32)
    lookup = np.zeros(n + 1, dtype=np.float32)
    lookup[1:] = advantages
    seen_ids: set[int] = set()
    total_tokens_out = 0
    for qr, am, pos, rm, pm, sid, dn, vlp in zip(
        packed.query_responses,
        packed.attention_masks,
        packed.position_ids,
        packed.response_masks,
        packed.prompt_masks,
        packed.rollout_sample_ids,
        packed.dones,
        packed.vllm_logprobs,
    ):
        total_tokens_out += len(qr)
        # Position IDs must reset cleanly to 0 at every pack-local sequence boundary
        n_local = int(am.max().item())
        for local_id in range(1, n_local + 1):
            sel = am == local_id
            assert torch.equal(pos[sel], torch.arange(int(sel.sum().item())))
            orig_idx = int(sid[sel][0].item())
            seen_ids.add(orig_idx)
            assert int(dn[sel][-1].item()) == orig_idx + 1
            # Prompt tokens have response_mask == 0 and NaN vllm_logprobs; unmasked response tokens have orig_idx + 1
            seq_rm = rm[sel]
            seq_pm = pm[sel]
            seq_vlp = vlp[sel]
            ql = int(q_lens[orig_idx])
            assert (seq_pm[:ql] == 1).all() and (seq_pm[ql:] == 0).all()
            assert (seq_rm[:ql] == 0).all() and torch.isnan(seq_vlp[:ql]).all()
            expected_rm = torch.tensor([orig_idx + 1 if m else 0 for m in masks[orig_idx]], dtype=torch.long)
            assert torch.equal(seq_rm[ql:], expected_rm)
            packed_adv = torch.tensor(lookup[seq_rm.numpy()], dtype=torch.float32)
            assert torch.allclose(packed_adv[seq_rm > 0], torch.full((int((seq_rm > 0).sum()),), float(advantages[orig_idx])))

    assert seen_ids == set(range(n))
    assert total_tokens_out == int(q_lens.sum() + r_lens.sum())

    # Rank loads after contiguous slicing by prepare_collated_data_for_workers must be tightly balanced
    B = len(packed.query_responses) // dp_world_size
    rank_loads = [sum(len(packed.query_responses[B * r + j]) for j in range(B)) for r in range(dp_world_size)]
    assert max(rank_loads) / (sum(rank_loads) / dp_world_size) < 1.15


def test_patch_balanced_packing_patches_both_rl_utils_and_data_loader():
    m1 = types.ModuleType("fake_rl_utils")
    m1.pack_sequences = rl_utils.pack_sequences
    m2 = types.ModuleType("fake_data_loader")
    m2.pack_sequences = data_loader.pack_sequences
    assert compat.patch_balanced_packing(m1) and not compat.patch_balanced_packing(m1)
    assert compat.patch_balanced_packing(m2)
    assert m1.pack_sequences is compat.pack_sequences_balanced
    assert m2.pack_sequences is compat.pack_sequences_balanced


# -------------------------------------------------------------------- single-gather chunked logprobs (ZeRO-3)


def test_chunked_logprobs_zero3_gathers_once(monkeypatch):
    from open_instruct.qwen3_5_packing_patch import patch_hf_lm_head_fp32
    import deepspeed

    torch.manual_seed(0)
    cfg = transformers.Qwen3Config(
        vocab_size=257, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=64,
    )
    model = transformers.Qwen3ForCausalLM(cfg).eval().to(torch.bfloat16)
    # Mark lm_head.weight as a ZeRO-3 parameter BEFORE fp32 patch so it stays bf16 like real ZeRO-3
    model.lm_head.weight.ds_id = 42
    patch_hf_lm_head_fp32(model)

    gather_calls = []

    @contextlib.contextmanager
    def fake_gather(params, enabled=True, **kwargs):
        if enabled:
            gather_calls.append(list(params))
        yield

    monkeypatch.setattr(deepspeed.zero, "GatheredParameters", fake_gather)
    monkeypatch.setenv("OELLM_LOGPROB_SHARDS", "8")
    mod = types.ModuleType("grpo_utils_z3_copy")
    mod.__dict__.update(grpo_utils.__dict__)
    assert compat.patch_chunked_logprobs(mod)

    tokens = torch.randint(4, 257, (1, 35))
    positions = torch.arange(35).unsqueeze(0)
    with torch.no_grad():
        ref, _ = grpo_utils.forward_for_logprobs(model, tokens, None, positions, 3, 0.8)
        got, _ = mod.forward_for_logprobs(model, tokens, None, positions, 3, 0.8)
    assert len(gather_calls) == 1
    assert torch.allclose(got, ref, atol=1e-4, rtol=0), (got - ref).abs().max()


# ----------------------------------------------------- fast tiled GRPO loss + deferred vLLM debug metrics


@pytest.mark.parametrize("loss_fn", ["dapo", "cispo"])
@pytest.mark.parametrize("fp32_head", [True, False])
def test_fast_tiled_grpo_matches_upstream_loss_grads_and_debug_metrics(monkeypatch, loss_fn, fp32_head):
    from open_instruct.qwen3_5_packing_patch import patch_hf_lm_head_fp32
    import deepspeed

    torch.manual_seed(11)
    B, T, H, V = 1, 37, 32, 127
    dtype = torch.bfloat16
    lm_ref = torch.nn.Linear(H, V, bias=False, dtype=dtype)
    lm_fast = torch.nn.Linear(H, V, bias=False, dtype=dtype)
    lm_fast.load_state_dict(lm_ref.state_dict())
    # Simulate ZeRO-3 parameter tag on fast head so single-gather path is exercised
    lm_fast.weight.ds_id = 7
    if fp32_head:
        lm_ref.weight.ds_id = 7
        patch_hf_lm_head_fp32(SimpleNamespace(lm_head=lm_ref))
        patch_hf_lm_head_fp32(SimpleNamespace(lm_head=lm_fast))

    gather_count = []

    @contextlib.contextmanager
    def fake_gather(params, enabled=True, **kwargs):
        if enabled:
            gather_count.append(len(list(params)))
        yield

    monkeypatch.setattr(deepspeed.zero, "GatheredParameters", fake_gather)

    hidden_base = torch.randn(B, T, H, dtype=torch.float32 if fp32_head else dtype)
    hidden_ref = hidden_base.clone().detach().requires_grad_(True)
    hidden_fast = hidden_base.clone().detach().requires_grad_(True)
    labels = torch.randint(0, V, (B, T))
    mask = torch.zeros(B, T, dtype=torch.bool)
    mask[:, 5:33] = True
    adv = torch.where(mask, torch.randn(B, T), torch.zeros(B, T))
    vllm_lp = torch.where(mask, -torch.rand(B, T) * 3.0 - 0.1, torch.full((B, T), 1.0))
    old_lp = torch.where(mask, vllm_lp, torch.zeros(B, T))
    ref_lp = torch.where(mask, -torch.rand(B, T) * 3.0 - 0.1, torch.zeros(B, T))
    scale = torch.tensor(1.25)

    # Upstream reference
    loss_ref, kl_ref, clip_ref, ratio_ref = grpo_utils.tiled_grpo_lm_head_loss(
        lm_head=lm_ref,
        hidden_states=hidden_ref,
        selected_token_ids=labels,
        response_mask=mask,
        advantages=adv,
        old_logprobs=old_lp,
        ref_logprobs=ref_lp,
        temperature=1.0,
        beta=0.01,
        clip_lower=0.2,
        clip_higher=0.272,
        shards=8,
        loss_scale=scale,
        loss_fn=loss_fn,
    )
    loss_ref.backward()

    # Patched fast tiled GRPO on a patched module copy + direct call to patched TiledGRPOLMHeadLoss
    mod = types.ModuleType("grpo_utils_fast_copy")
    mod.__dict__.update(grpo_utils.__dict__)
    assert compat.patch_fast_tiled_grpo_utils(mod)

    capture = {
        "vllm_logprobs_flat": vllm_lp.reshape(-1),
        "valid_mask_flat": (mask & ~torch.isnan(vllm_lp)).reshape(-1),
        "count": 0,
        "diff_sum": torch.zeros((), dtype=torch.float64),
        "diff_sq_sum": torch.zeros((), dtype=torch.float64),
        "diff_max": torch.zeros((), dtype=torch.float64),
        "rev_kl_sum": torch.zeros((), dtype=torch.float64),
    }
    mod._oellm_active_debug_capture = capture
    empty_b = torch.empty(0, dtype=mask.dtype)
    empty_l = torch.empty(0, dtype=torch.long)
    loss_fast, kl_fast, clip_fast, ratio_fast = mod.TiledGRPOLMHeadLoss.apply(
        lm_fast,
        hidden_fast,
        labels,
        mask,
        empty_b,
        False,
        empty_b,
        False,
        adv,
        old_lp,
        ref_lp,
        True,
        1.0,
        0.01,
        0.2,
        0.272,
        loss_fn,
        "tv",
        0.1,
        20.0,
        False,
        empty_l,
        False,
        None,
        8,
        scale,
        list(lm_fast.parameters(recurse=False)),
    )
    loss_fast.backward()
    mod._oellm_active_debug_capture = None

    assert len(gather_count) == 1
    tol = 1e-4 if fp32_head else 3e-2
    assert torch.allclose(loss_fast, loss_ref, atol=tol, rtol=1e-3), (loss_fast, loss_ref)
    assert torch.allclose(kl_fast, kl_ref, atol=tol, rtol=1e-3)
    assert torch.allclose(clip_fast, clip_ref, atol=1e-5)
    assert torch.allclose(ratio_fast, ratio_ref, atol=tol, rtol=1e-3)
    assert torch.allclose(hidden_fast.grad, hidden_ref.grad, atol=tol, rtol=1e-2)
    assert lm_fast.weight.grad is not None and lm_ref.weight.grad is not None
    # Fast path accumulates across shards in fp32 before one bf16 cast, so bf16 tolerance is ~2e-2
    assert torch.allclose(lm_fast.weight.grad.float(), lm_ref.weight.grad.float(), atol=2e-2, rtol=2e-2)

    # Verify deferred vLLM-vs-local debug stats match exact full computation
    with torch.no_grad():
        logits_exact = lm_ref(hidden_base)
        lp_exact = torch.gather(logits_exact, -1, labels.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(logits_exact, -1)
        valid = mask & ~torch.isnan(vllm_lp)
        diff_exact = (lp_exact.float() - vllm_lp.float()).abs()[valid]
        rev_kl_exact = (torch.exp(vllm_lp.float()) * (vllm_lp.float() - lp_exact.float()))[valid].mean().item()
    n = capture["count"]
    assert n == int(valid.sum().item())
    got_mean = capture["diff_sum"].item() / n
    got_max = capture["diff_max"].item()
    got_std = math.sqrt(max(0.0, (capture["diff_sq_sum"].item() - capture["diff_sum"].item() ** 2 / n) / (n - 1)))
    got_rev_kl = capture["rev_kl_sum"].item() / n
    dtol = 1e-4 if fp32_head else 3e-2
    assert abs(got_mean - diff_exact.mean().item()) < dtol
    assert abs(got_max - diff_exact.max().item()) < dtol
    assert abs(got_std - diff_exact.std().item()) < dtol
    assert abs(got_rev_kl - rev_kl_exact) < dtol


def test_fast_tiled_grpo_trainer_skips_pass3_for_dapo_and_keeps_it_for_dppo():
    gu = types.ModuleType("fake_grpo_utils")
    gu.GRPOLossType = grpo_utils.GRPOLossType
    gu.TiledGRPOLMHeadLoss = grpo_utils.TiledGRPOLMHeadLoss
    gu.model_utils = grpo_utils.model_utils
    gu._sequence_loss_weights = grpo_utils._sequence_loss_weights
    fwd_calls = []

    def fake_fwd(model, qr, am, pos, pad, temp, return_entropy=False, cp_context=None):
        fwd_calls.append(model)
        return torch.zeros((qr.shape[0], qr.shape[1] - 1)), None

    gu.forward_for_logprobs = fake_fwd
    compat.patch_fast_tiled_grpo_utils(gu)

    class FakeTrainer:
        def __init__(self, loss_fn):
            self.model = object()
            self.ref_policy = object()
            self.local_metrics = {}
            self.args = SimpleNamespace(
                use_liger_grpo_loss=True,
                use_vllm_logprobs=True,
                loss_fn=loss_fn,
                truncated_importance_sampling_ratio_cap=0.0,
                tis_mask_lower=0.0,
                tis_mask_upper=0.0,
                sequence_tis_mask_log_ratio_threshold=0.0,
            )

        def _compute_logprobs(self, model, data_BT, cp_contexts_BT):
            return [gu.forward_for_logprobs(model, data_BT, None, data_BT, 0, 1.0)[0]]

        def _record_vllm_local_logprob_debug(self, local_lp, vllm_lp, mask):
            self.local_metrics["recorded_directly"] = 1.0

        def _compute_tiled_dapo_loss(self, *args, **kwargs):
            # Simulate _FastTiledGRPOLMHeadLoss populating active capture
            cap = getattr(gu, "_oellm_active_debug_capture", None)
            if cap is not None:
                cap["count"] = 2
                cap["diff_sum"] = torch.tensor(0.3, dtype=torch.float64)
                cap["diff_sq_sum"] = torch.tensor(0.05, dtype=torch.float64)
                cap["diff_max"] = torch.tensor(0.2, dtype=torch.float64)
                cap["rev_kl_sum"] = torch.tensor(0.04, dtype=torch.float64)
            return torch.tensor(0.0), ()

        def step(self, training_step=None):
            qr = torch.ones((1, 5), dtype=torch.long)
            vllm_lp = torch.full((1, 4), -1.0)
            mask = torch.ones((1, 4), dtype=torch.bool)
            self._compute_logprobs(self.ref_policy, qr, [None])       # Pass 1: must NEVER be skipped
            with torch.no_grad():
                dbg, _ = gu.forward_for_logprobs(self.model, qr, None, qr, 0, 1.0)  # Pass 3
                self._record_vllm_local_logprob_debug(dbg, vllm_lp, mask)
            self._compute_tiled_dapo_loss()
            return self.local_metrics, {}

    gf = types.ModuleType("fake_grpo_fast")
    gf.grpo_utils = gu
    gf.PolicyTrainerRayProcess = FakeTrainer
    assert compat.patch_fast_tiled_grpo_trainer(gf)

    # DAPO: Pass 1 runs, Pass 3 is skipped, and deferred debug metrics are populated!
    t_dapo = FakeTrainer(grpo_utils.GRPOLossType.dapo)
    t_dapo.step(1)
    assert fwd_calls == [t_dapo.ref_policy]
    assert "recorded_directly" not in t_dapo.local_metrics
    assert abs(t_dapo.local_metrics["debug/vllm_vs_local_logprob_diff_mean"] - 0.15) < 1e-6
    assert abs(t_dapo.local_metrics["debug/vllm_vs_local_logprob_diff_max"] - 0.2) < 1e-6
    assert abs(t_dapo.local_metrics["debug/vllm_local_reverse_kl"] - 0.02) < 1e-6

    # DPPO: Pass 3 is NOT skipped
    fwd_calls.clear()
    t_dppo = FakeTrainer(grpo_utils.GRPOLossType.dppo)
    t_dppo.step(1)
    assert fwd_calls == [t_dppo.ref_policy, t_dppo.model]
    assert t_dppo.local_metrics["recorded_directly"] == 1.0


# ------------------------------------------------------------------ packed chunked hierarchical weight sync


def test_chunk_parameters_matches_hierarchical_receiver_and_broadcasts_packed(monkeypatch):
    from vllm.distributed.weight_transfer.nccl_engine import NCCLWeightTransferUpdateInfo
    from oellm_rlvr.hierarchical_weight_transfer import HierarchicalNCCLWeightTransferEngine
    import deepspeed

    params = [
        ("a", torch.nn.Parameter(torch.arange(4, dtype=torch.bfloat16))),     # 8 bytes
        ("b", torch.nn.Parameter(torch.arange(6, dtype=torch.bfloat16))),     # 12 bytes -> 20 > 16 flush
        ("c", torch.nn.Parameter(torch.arange(10, dtype=torch.bfloat16))),    # 20 bytes > 16 flush (oversized single)
        ("d", torch.nn.Parameter(torch.arange(2, dtype=torch.bfloat16))),     # 4 bytes -> tail chunk
    ]
    chunks = compat.chunk_parameters_for_packed_sync(params, buffer_size_bytes=16)
    update = NCCLWeightTransferUpdateInfo(
        names=[n for n, _ in params],
        dtype_names=["bfloat16"] * len(params),
        shapes=[list(p.shape) for _, p in params],
        packed=True,
        packed_buffer_size_bytes=16,
    )
    recv_chunks = HierarchicalNCCLWeightTransferEngine._metadata_chunks(update)
    assert [[n for n, _ in ch] for ch in chunks] == [[item[0] for item in ch] for ch in recv_chunks]
    assert [[n for n, _ in ch] for ch in chunks] == [["a", "b"], ["c"], ["d"]]

    # End-to-end mock broadcast_weights_to_vllm check
    class FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w1 = torch.nn.Parameter(torch.ones(4, dtype=torch.bfloat16))
            self.w2 = torch.nn.Parameter(torch.full((6,), 2.0, dtype=torch.bfloat16))
            self.w1.ds_id = 1
            self.w2.ds_id = 2

    sent = []
    rpc_calls = []

    class FakeGroup:
        def broadcast(self, tensor, src=0, stream=None):
            sent.append((tensor.dtype, tensor.numel(), tensor.clone()))

    class FakeEngine:
        class _Remote:
            def __init__(self, fn):
                self.remote = fn

        def __init__(self):
            self.sleep = self._Remote(lambda: "slept")
            self.update_weights = self._Remote(lambda names, dtypes, shapes, packed=True: rpc_calls.append((names, packed)) or "ref")

    @contextlib.contextmanager
    def fake_gather(ps, enabled=True, **kwargs):
        yield

    monkeypatch.setattr(deepspeed.zero, "GatheredParameters", fake_gather)
    vmod = types.ModuleType("fake_vllm_utils")
    vmod.FSDP = type("FSDP", (), {})
    vmod.FSDPModule = type("FSDPModule", (), {})
    vmod.ray = SimpleNamespace(get=lambda xs: xs)
    vmod._collect_weight_metadata = lambda m, mapper: (
        [n for n, _ in m.named_parameters()],
        ["bfloat16"] * 2,
        [list(p.shape) for _, p in m.named_parameters()],
    )
    vmod.broadcast_weights_to_vllm = lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should use packed path"))
    assert compat.patch_packed_weight_sync(vmod)

    refs = vmod.broadcast_weights_to_vllm(FakeModel(), [FakeEngine()], FakeGroup(), gather_whole_model=False)
    assert refs == ["ref"]
    assert rpc_calls == [(["w1", "w2"], True)]
    assert len(sent) == 1 and sent[0][0] == torch.uint8 and sent[0][1] == (4 + 6) * 2


def test_wrap_vllm_inference_batch_size_injects_env_when_omitted(monkeypatch):
    seen = []
    vmod = types.ModuleType("fake_vllm_utils_bs")
    vmod.create_vllm_engines = lambda *a, **kw: seen.append(kw.get("inference_batch_size"))
    assert compat.wrap_vllm_inference_batch_size(vmod)
    monkeypatch.setenv("OELLM_VLLM_INFERENCE_BATCH_SIZE", "32")
    vmod.create_vllm_engines(4)
    vmod.create_vllm_engines(4, inference_batch_size=12)
    assert seen == [32, 12]


# ------------------------------------------------------------------ #6 ZeRO-3 ref_policy checkpoint save/load


def test_zero3_ref_policy_checkpoint_skips_frozen_and_gathers_polyak(monkeypatch, tmp_path):
    import deepspeed

    gathered_saves = []

    @contextlib.contextmanager
    def fake_gather(ps, modifier_rank=None, enabled=True, **kwargs):
        if enabled:
            gathered_saves.append((modifier_rank, len(list(ps))))
        yield

    monkeypatch.setattr(deepspeed.zero, "GatheredParameters", fake_gather)

    class FakeRef(torch.nn.Module):
        def __init__(self, fill):
            super().__init__()
            self.w = torch.nn.Parameter(torch.full((4,), fill))
            self.w.ds_id = 9

    class FakeTrainer:
        def __init__(self, update_freq):
            self.rank = 0
            self.args = SimpleNamespace(
                load_ref_policy=True,
                ref_policy_update_freq=update_freq,
                alpha=0.5,
                deepspeed_stage=3,
            )
            self.ref_policy = SimpleNamespace(module=FakeRef(3.5))
            self.orig_saw_load_ref = None

        def save_checkpoint_state(self, ckpt_dir, client_state):
            self.orig_saw_load_ref = self.args.load_ref_policy
            if self.args.load_ref_policy:
                client_state["ref_policy_saved"] = True

    assert compat.wrap_zero3_ref_policy_checkpoint(FakeTrainer)

    # Case 1: Frozen ref_policy (ref_policy_update_freq=None) -> skipped, args restored
    t_frozen = FakeTrainer(update_freq=None)
    cs1 = {}
    t_frozen.save_checkpoint_state(str(tmp_path / "frozen"), cs1)
    assert t_frozen.orig_saw_load_ref is False and t_frozen.args.load_ref_policy is True
    assert "ref_policy_saved" not in cs1
    assert not (tmp_path / "frozen" / "ref_policy" / "pytorch_model.bin").exists()

    # Case 2: Polyak-updated ZeRO-3 ref_policy -> gathered, saved, and reloadable via patched maybe_load_checkpoint
    t_polyak = FakeTrainer(update_freq=10)
    cs2 = {}
    t_polyak.save_checkpoint_state(str(tmp_path / "polyak"), cs2)
    assert t_polyak.orig_saw_load_ref is False and t_polyak.args.load_ref_policy is True
    assert cs2["ref_policy_saved"] is True
    saved_file = tmp_path / "polyak" / "ref_policy" / "pytorch_model.bin"
    assert saved_file.is_file()
    assert gathered_saves == [(None, 1)]

    # Test patched maybe_load_checkpoint on a fresh ZeRO-3 target
    mu = types.ModuleType("fake_model_utils")
    mu.logger = SimpleNamespace(info=lambda *a: None, error=lambda *a: None)
    mu.maybe_load_checkpoint = lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should use ZeRO-3 loader"))
    assert compat.patch_zero3_ref_policy_load(mu)
    target = FakeRef(0.0)
    mu.maybe_load_checkpoint(SimpleNamespace(module=target), str(saved_file), torch.device("cpu"), rank=0)
    assert torch.allclose(target.w, torch.full((4,), 3.5))
    assert gathered_saves[-1] == (0, 1)


def test_binomial_hierarchical_tree_forms_valid_log_depth_spanning_tree():
    trainer = {"master_address": "10.0.0.1", "master_port": 25000}
    for n in (2, 4, 6, 8):
        ports = list(range(25001, 25000 + n))
        infos = compat._hierarchical_init_infos(trainer, "10.0.0.2", ports, tree_mode="binomial")
        assert len(infos) == n
        assert infos[0]["upstream"] == trainer and infos[0]["role"] == "relay"
        # Every port is used once as a downstream link and once as a child's upstream link, and depth <= ceil(log2(n))
        port_parent = {}
        for idx, info in enumerate(infos):
            assert (info["role"] == "relay") == bool(info["downstream"])
            for link in info["downstream"]:
                port_parent[link["master_port"]] = idx
        assert sorted(port_parent.keys()) == ports
        depths = [0]
        for child in range(1, n):
            parent = port_parent[infos[child]["upstream"]["master_port"]]
            assert parent < child
            depths.append(depths[parent] + 1)
        assert max(depths) <= (n - 1).bit_length()
        # Simulate broadcast round completion: each relay sends to its children in order, 1 hop per round.
        arrival = [0] * n
        for parent_idx, info in enumerate(infos):
            t = arrival[parent_idx]
            for link in info["downstream"]:
                child = next(c for c in range(1, n) if infos[c]["upstream"] == link)
                t += 1
                arrival[child] = t
        assert max(arrival) == (n - 1).bit_length()
        # For n=6 and n=8, engine 0 fans out to only 3 children instead of 5 or 7
        if n in (6, 8):
            assert len(infos[0]["downstream"]) == 3


def test_multi_node_hierarchical_tree_spans_all_engines_without_cycles(monkeypatch):
    # Test 3 rollout nodes x 8 engines = 24 engines (8-node cluster), interleaved node order, and 1-engine edge case
    trainer = {"master_address": "10.0.0.1", "master_port": 25000}

    # Interleaved 24 engines across 3 rollout nodes (8 per node)
    node_ips = ["10.0.1.1", "10.0.1.2", "10.0.1.3"]
    engine_ips = [node_ips[i % 3] for i in range(24)]
    grouped: dict[str, list[int]] = {}
    for idx, ip in enumerate(engine_ips):
        grouped.setdefault(ip, []).append(idx)
    node_groups = []
    for n_idx, (ip, indices) in enumerate(grouped.items()):
        port_count = (1 if n_idx + 1 < len(grouped) else 0) + (len(indices) - 1)
        ports = [26000 + n_idx * 100 + k for k in range(port_count)]
        node_groups.append((ip, indices, ports))

    infos = compat._hierarchical_init_infos_multi_node(trainer, node_groups, tree_mode="binomial")
    assert len(infos) == 24

    # Validate strict rooted spanning tree from trainer -> all 24 engines
    link_to_parent: dict[tuple[str, int], int] = {
        (trainer["master_address"], trainer["master_port"]): -1
    }
    for idx, info in enumerate(infos):
        assert (info["role"] == "relay") == bool(info["downstream"])
        for link in info["downstream"]:
            key = (link["master_address"], link["master_port"])
            assert key not in link_to_parent, f"duplicate downstream link {key}"
            # Sender IP must match engine's own node IP
            assert link["master_address"] == engine_ips[idx]
            link_to_parent[key] = idx

    # Verify every engine is reachable from trainer (-1) without cycles and inter-node comes first on relays
    visited = {-1}
    children_by_parent: dict[int, list[int]] = {}
    for idx, info in enumerate(infos):
        up = info["upstream"]
        parent = link_to_parent[(up["master_address"], up["master_port"])]
        children_by_parent.setdefault(parent, []).append(idx)

    # BFS from trainer (-1)
    queue = [-1]
    order = []
    while queue:
        cur = queue.pop(0)
        for ch in children_by_parent.get(cur, []):
            assert ch not in visited
            visited.add(ch)
            order.append(ch)
            queue.append(ch)
    assert len(order) == 24

    # Check inter-node hops: only 2 inter-node links between rollout nodes (node0->node1, node1->node2)
    inter_edges = [
        (p, ch)
        for p, chs in children_by_parent.items()
        if p >= 0
        for ch in chs
        if engine_ips[p] != engine_ips[ch]
    ]
    assert len(inter_edges) == 2
    # Each node relay sends its inter-node link FIRST (index 0 in downstream)
    for p, ch in inter_edges:
        assert infos[p]["downstream"][0] == infos[ch]["upstream"]
        # 1 inter-node + 3 intra-node binomial children on 8-engine relay
        assert len(infos[p]["downstream"]) == 4

    # End-to-end check through patch_open_instruct_grpo_module on 2 rollout nodes (8 + 4 engines = 12)
    monkeypatch.setenv("OELLM_WEIGHT_TRANSFER", "hierarchical")
    monkeypatch.setenv("OELLM_HIERARCHICAL_TREE", "binomial")
    init_requests: list[tuple[int, dict]] = []

    class FakeRef:
        def __init__(self, v):
            self.value = v

    class RemoteMethod:
        def __init__(self, fn):
            self.fn = fn

        def remote(self, *args):
            return FakeRef(self.fn(*args))

    class FakeEngine:
        def __init__(self, idx: int, ip: str, base_port: int):
            self.oellm_node_ip = RemoteMethod(lambda: ip)
            self.oellm_hierarchical_endpoint = RemoteMethod(
                lambda count: {"address": ip, "ports": list(range(base_port, base_port + count))}
            )
            self.init_weight_transfer_engine = RemoteMethod(
                lambda req: init_requests.append((idx, req.init_info))
            )

    class FakePolicyActor:
        def from_pretrained(self, *a, **kw):
            return None

        def setup_model_update_group(self, vllm_engines):
            raise AssertionError("native setup should not run")

        @staticmethod
        def get_current_node_ip():
            return "10.0.0.1"

    mod = types.ModuleType("fake_grpo_multi")
    mod.PolicyTrainerRayProcess = FakePolicyActor
    mod.WeightTransferInitRequest = lambda init_info: SimpleNamespace(init_info=init_info)
    mod.ray = SimpleNamespace(get=lambda refs: [r.value for r in refs] if isinstance(refs, list) else refs.value)
    mod.utils = SimpleNamespace(find_free_port=lambda: 25000)
    mod.logger = SimpleNamespace(info=lambda *a: None)
    mod.NCCLWeightTransferEngine = SimpleNamespace(trainer_init=lambda info: ("trainer-group", info))
    mod.ray_get_with_progress = lambda refs, **_kw: None
    mod.torch = SimpleNamespace(
        cuda=SimpleNamespace(set_device=lambda _d: None),
        distributed=SimpleNamespace(barrier=lambda: None),
    )
    compat.patch_open_instruct_grpo_module(mod)

    actor = FakePolicyActor()
    actor.args = SimpleNamespace(single_gpu_mode=False)
    actor.vllm_config = SimpleNamespace(vllm_tensor_parallel_size=1)
    actor.rank = 0
    actor.local_rank = 0
    engines = [FakeEngine(i, "10.0.2.1", 27000) for i in range(8)] + [
        FakeEngine(8 + i, "10.0.2.2", 28000) for i in range(4)
    ]
    actor.setup_model_update_group(engines)
    assert len(init_requests) == 12
    # Node 0 root (engine 0) sends inter-node to engine 8 first, then 3 local binomial leaves
    root0 = init_requests[0][1]
    root1 = init_requests[8][1]
    assert root0["upstream"] == {"master_address": "10.0.0.1", "master_port": 25000}
    assert root0["downstream"][0] == root1["upstream"] == {"master_address": "10.0.2.1", "master_port": 27000}
    assert len(root0["downstream"]) == 4  # 1 inter + 3 intra
    assert len(root1["downstream"]) == 2  # 0 inter + 2 intra (for 4 local engines)

    # Edge case: 2 engines on 2 separate nodes (1 engine per node)
    infos_2 = compat._hierarchical_init_infos_multi_node(
        trainer, [("10.0.3.1", [0], [29000]), ("10.0.3.2", [1], [])], tree_mode="binomial"
    )
    assert infos_2[0]["role"] == "relay" and infos_2[0]["downstream"] == [{"master_address": "10.0.3.1", "master_port": 29000}]
    assert infos_2[1]["role"] == "leaf" and infos_2[1]["upstream"] == {"master_address": "10.0.3.1", "master_port": 29000}
