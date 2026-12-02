"""Regression tests for _adjust_config after spec model_config override and proposer offload-cache eviction flushing."""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import pytest
import torch

from freetoken.engine import engine as engine_mod
from freetoken.spec.proposer import DraftContext, SpecProposal
from freetoken.spec.runner import SpecRunner


@dataclasses.dataclass
class _FakeModelConfig:
    num_layers: int = 20
    first_k_dense_replace: int = 0
    extra_moe_layers: int = 0
    num_experts: int = 16
    is_moe: bool = True
    expert_quant: str = "ds_fp4"
    hidden_act: str = "silu"
    moe_strategy: str = "offload"
    decode_target: str = "gpu"
    slot_states: tuple = ()
    attention_groups: tuple = ()

    @property
    def num_moe_layers(self) -> int:
        return self.num_layers - self.first_k_dense_replace + self.extra_moe_layers


def test_adjust_config_refreshes_model_config_after_spec_override(monkeypatch):
    """If a speculative proposer's adjust_config replaces config.model_config (e.g. to add
    extra_moe_layers), downstream MoE resolution in _adjust_config must validate against and
    mutate the replacement ModelConfig rather than the stale local reference."""
    original_mc = _FakeModelConfig(num_layers=20, extra_moe_layers=0)

    class _ReplacingSpecRunner:
        @staticmethod
        def adjust_config(config, override):
            override("model_config", dataclasses.replace(config.model_config, extra_moe_layers=3))
            override("speculative_num_steps", 3)

        @staticmethod
        def slot_states(config):
            return ()

        @staticmethod
        def target_may_be_windowed(config):
            return True

    monkeypatch.setattr(engine_mod, "_spec_runner", lambda: _ReplacingSpecRunner)
    monkeypatch.setattr(engine_mod, "_required_attn_types", lambda mc: set())
    monkeypatch.setattr(engine_mod, "_validate_kv_format", lambda cfg, mc: None)
    monkeypatch.setattr(engine_mod, "_validate_attention_backend_choice", lambda cfg, ov, req: None)

    cfg = SimpleNamespace(
        model_config=original_mc,
        swa_full_tokens_ratio=0.2,
        max_running_req=8,
        cuda_graph_bs=None,
        cuda_graph_max_bs=4,
        attention_backend="triton",
        cache_type="naive",
        page_size=1,
        speculative_algorithm="fake_spec",
        speculative_num_steps=0,
        spec_slot_states=(),
        moe_strategy="hybrid",
        moe_cache_rate=None,
        moe_cache_size=0,
        moe_cache_mem=None,
        moe_cache_auto=True,
        moe_prefill_overlap=True,
        moe_prefill_hit_d2d=False,
        # Layer 22 is valid only on the replaced ModelConfig (20 + 3 = 23 MoE layers), not the original (20).
        moe_cpu_layers="22",
        num_token_override=None,
        num_page_override=None,
    )

    engine_mod._adjust_config(cfg)

    assert cfg.model_config is not original_mc
    assert cfg.model_config.num_moe_layers == 23
    assert cfg.model_config.moe_strategy == "hybrid"
    assert cfg.model_config.decode_target == "hybrid"
    # The discarded ModelConfig must remain untouched.
    assert original_mc.decode_target == "gpu"
    assert original_mc.moe_strategy == "offload"


def test_draft_context_and_spec_runner_flush_moe_evict():
    """DraftContext.flush_moe_evict and SpecRunner capture/propose hooks join offload-cache
    async eviction work when present and cleanly no-op otherwise."""
    events: list[str] = []

    class _FakeCache:
        def flush_evict(self) -> None:
            events.append("flush")

    class _FakeProposer:
        radix_lookahead = False

        def attach(self, ctx: DraftContext) -> None:
            self.ctx = ctx

        def capture_graphs(self, bs_list, pool) -> None:
            events.append("capture")
            self.ctx.flush_moe_evict()

        def propose(self, reqs, rows, pending) -> SpecProposal:
            events.append("propose")
            return SpecProposal(torch.zeros((len(reqs), 2), dtype=torch.int64))

    cache = _FakeCache()
    runner = object.__new__(SpecRunner)
    runner.config = SimpleNamespace(max_running_req=2, spec_slot_states=())
    runner.device = torch.device("cpu")
    runner.k = 2
    runner.proposer = _FakeProposer()
    runner.engine = None
    runner._proposal = None

    fake_engine = SimpleNamespace(
        linear_state_pool=None,
        page_table=torch.zeros((2, 8), dtype=torch.int32),
        num_pages=8,
        device=torch.device("cpu"),
        stream=None,
        dummy_req=None,
        kv_cache=None,
        moe_offload_cache=cache,
    )

    # Pin-memory allocation in SpecRunner.attach requires CUDA; stub torch.zeros if CPU-only.
    orig_zeros = torch.zeros
    if not torch.cuda.is_available():
        def _cpu_zeros(*args, **kwargs):
            kwargs.pop("pin_memory", None)
            return orig_zeros(*args, **kwargs)
        torch.zeros = _cpu_zeros  # type: ignore[assignment]
    try:
        runner.attach(fake_engine)
    finally:
        torch.zeros = orig_zeros  # type: ignore[assignment]

    assert runner.proposer.ctx.moe_offload_cache is cache

    runner.capture_graphs([1], None)
    assert events == ["flush", "capture", "flush", "flush"]

    events.clear()
    req = SimpleNamespace(table_idx=0, cached_len=1)
    token_pool = torch.zeros((2, 8), dtype=torch.int32)
    runner.propose_into([req], token_pool)
    assert events == ["propose", "flush"]

    # Clean no-op when cache is None or does not define flush_evict.
    for no_evict in (None, object()):
        ctx = DraftContext(
            page_table=fake_engine.page_table,
            num_pages=8,
            device=torch.device("cpu"),
            stream=None,  # type: ignore[arg-type]
            dummy_req=None,  # type: ignore[arg-type]
            slot_states={},
            kv_cache=None,  # type: ignore[arg-type]
            moe_offload_cache=no_evict,
        )
        ctx.flush_moe_evict()
