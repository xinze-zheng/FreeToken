"""Routed-expert banks straight from a GGUF's ``blk.N.ffn_{gate,up,down}_exps`` tensors, in their packed ggml rows: pinned host banks for the offload cache, or device banks for resident experts.

Each layer keeps its own ggml types, so each layer gets its own bank shapes: ``gate_up`` [E, 2I, row_bytes] (expert e's gate rows, then its up rows) and ``down`` [E, H, row_bytes]; a layer whose gate_up and down are both float (BF16 / F16 / F32) loads and runs bf16 ([E, 2I, H] and [E, H, I], the fused MoE's dtype), while a mixed float/quant layer keeps the float half in the file's own dtype, as main does.
A GGUF that stores ``ffn_gate_up_exps`` (gemma4) already holds the gate_up rows in that order.
When NVFP4 experts carry per-expert ``.scale`` tensors, every layer also gets ``global`` [E, 4] fp32: the (gate, up, down, 1) weight_scale_2, 1 where a tensor has none.
gpt-oss files carry per-expert gate / up / down biases; every layer then also gets ``gate_up_bias`` [E, 2I] and ``down_bias`` [E, H] bf16 rows, so the bias follows the expert through the slot cache like its weights do."""

from __future__ import annotations

import contextlib
import gc
import os

import torch

from freetoken.layers.quantization import QuantKind
from freetoken.layers.quantization.ggml_types import float_dtype, has_expert_scales, mmq_tail_bytes, pad_rows, type_name
from freetoken.utils import init_logger

from .reader import GgufTensorInfo, gguf_tensor_index
from .tensors import float_tensor, weight_scale

logger = init_logger(__name__)


def _expert_rows(info: GgufTensorInfo) -> torch.Tensor:
    """[E, rows, row_bytes] packed ggml rows, or an [E, rows, K] view in the file's float dtype; the
    bank allocation that copies decides bf16 (a whole-layer float layer) or the file's dtype (a mixed one)."""
    k, rows, experts = info.ne
    raw = torch.from_numpy(info.data()).view(experts, rows, info.nbytes // (experts * rows))
    dtype = float_dtype(info.ggml_type)
    return raw if dtype is None else raw.view(dtype)


def _drop_page_cache(info: GgufTensorInfo) -> None:
    try:
        fd = os.open(info.path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, info.offset, info.nbytes, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except OSError:
        pass


def _device_bank(shape: tuple[int, ...], ggml_type: int, k: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """An [E, rows, row] device bank; a zero row follows the last one when ggml's MMQ tiles read past it."""
    experts, rows, row = shape
    flat = torch.empty(experts * rows + pad_rows(ggml_type, k), row, dtype=dtype, device=device)
    flat[experts * rows :].zero_()
    return flat[: experts * rows].view(shape)


def resident_expert_bank(info: GgufTensorInfo, device: torch.device) -> torch.Tensor:
    """One stacked ``[E, rows, K]`` expert tensor as a resident device bank, in its packed ggml rows."""
    rows = _expert_rows(info)
    bank = _device_bank(tuple(rows.shape), info.ggml_type, info.ne[0], rows.dtype, device)
    bank.copy_(rows)
    return bank


def _expert_scales(gate_up: list[GgufTensorInfo], down: GgufTensorInfo, experts: int) -> torch.Tensor:
    """[E, 4] fp32 (gate, up, down, 1) weight_scale_2 of one layer's experts."""
    gate, up = gate_up if len(gate_up) == 2 else (gate_up[0], gate_up[0])
    out = torch.ones(experts, 4, dtype=torch.float32)
    for col, info in enumerate((gate, up, down)):
        s = weight_scale(info)
        if s is None:
            continue
        if s.numel() != experts:
            raise NotImplementedError(f"{info.name}: {s.numel()} scales for {experts} experts")
        out[:, col] = s
    return out


def load_gguf_expert_banks(model_path: str, num_layers: int, *, first_layer: int = 0, dummy: bool = False, device: torch.device | None = None):
    """``ExpertBanks`` with one bank per (layer, role): pinned host banks for the offload cache, filled from the file and pinned while later layers load, or resident banks on ``device``."""
    from freetoken.moe.expert_banks import ExpertBanks
    from freetoken.moe.host_banks import HostBank, PinPipeline

    index = gguf_tensor_index(model_path)
    scaled = has_expert_scales({name: info.ggml_type for name, info in index.items()})
    # gpt-oss: a bias tensor per expert and role; other families ship none
    biased = f"blk.{first_layer}.ffn_gate_exps.bias" in index
    roles = ("gate_up", "down", "global") if scaled else ("gate_up", "down")
    roles += ("gate_up_bias", "down_bias") if biased else ()
    sources: dict[str, list[torch.Tensor]] = {role: [] for role in roles}
    tails: dict[str, list[int]] = {role: [] for role in roles}
    tags = []
    with PinPipeline() if device is None else contextlib.nullcontext() as pins:
        for layer in range(num_layers):
            blk = f"blk.{first_layer + layer}"
            down = index[f"{blk}.ffn_down_exps.weight"]
            if f"{blk}.ffn_gate_up_exps.weight" in index:
                gate = index[f"{blk}.ffn_gate_up_exps.weight"]
                parts = [gate]
            else:
                gate, up = index[f"{blk}.ffn_gate_exps.weight"], index[f"{blk}.ffn_up_exps.weight"]
                if gate.ggml_type != up.ggml_type:
                    raise NotImplementedError(f"{blk}: gate and up experts have different ggml types")
                parts = [gate, up]
            tags.append(("ggml", type_name(gate.ggml_type), type_name(down.ggml_type)))
            tails["gate_up"].append(mmq_tail_bytes(gate.ggml_type, gate.ne[0]))
            tails["down"].append(mmq_tail_bytes(down.ggml_type, down.ne[0]))
            if scaled:
                tails["global"].append(0)
            if biased:
                tails["gate_up_bias"].append(0)
                tails["down_bias"].append(0)
            # a whole-layer float layer runs the bf16 fused MoE; a mixed float/quant layer keeps the float half's own dtype
            pure_float = float_dtype(gate.ggml_type) is not None and float_dtype(down.ggml_type) is not None
            rows = [_expert_rows(info) for info in parts]
            d = _expert_rows(down)
            gate_up_shape = (rows[0].shape[0], sum(r.shape[1] for r in rows), rows[0].shape[2])
            experts = rows[0].shape[0]
            gu_dtype, down_dtype = (torch.bfloat16, torch.bfloat16) if pure_float else (rows[0].dtype, d.dtype)
            if device is None:
                host = {"gate_up": HostBank(gate_up_shape, gu_dtype), "down": HostBank(tuple(d.shape), down_dtype)}
                if scaled:
                    host["global"] = HostBank((experts, 4), torch.float32)
                banks = {role: bank.tensor for role, bank in host.items()}
            else:
                banks = {
                    "gate_up": _device_bank(gate_up_shape, gate.ggml_type, gate.ne[0], gu_dtype, device),
                    "down": _device_bank(tuple(d.shape), down.ggml_type, down.ne[0], down_dtype, device),
                }
                if scaled:
                    banks["global"] = torch.empty(experts, 4, dtype=torch.float32, device=device)
            if scaled:
                banks["global"].copy_(_expert_scales(parts, down, experts))
            if biased:
                missing = [f"{blk}.ffn_{p}_exps.bias" for p in ("gate", "up", "down") if f"{blk}.ffn_{p}_exps.bias" not in index]
                if missing:
                    raise NotImplementedError(f"{model_path}: {', '.join(missing)}: the per-expert biases ship on every layer of a gpt-oss file")
                # gpt-oss per-expert biases: gate|up as one [E, 2I] row block, down as [E, H]
                gate_b, up_b, down_b = (
                    float_tensor(index[f"{blk}.ffn_{p}_exps.bias"]).to(torch.bfloat16) for p in ("gate", "up", "down")
                )
                gate_up_bias, down_bias = torch.cat([gate_b, up_b], dim=1), down_b
                for role, rows_bias in (("gate_up_bias", gate_up_bias), ("down_bias", down_bias)):
                    if rows_bias.shape[0] != experts:
                        raise NotImplementedError(f"{blk}.{role}: {tuple(rows_bias.shape)} for {experts} experts")
                    if device is None:
                        host[role] = HostBank(tuple(rows_bias.shape), torch.bfloat16)
                        banks[role] = host[role].tensor
                    else:
                        banks[role] = torch.empty_like(rows_bias, device=device)
                    banks[role].copy_(rows_bias)
            if dummy:
                banks["gate_up"].zero_()
                banks["down"].zero_()
                if biased:
                    banks["gate_up_bias"].zero_()
                    banks["down_bias"].zero_()
            else:
                start = 0
                for r in rows:
                    banks["gate_up"][:, start : start + r.shape[1]].copy_(r)
                    start += r.shape[1]
                banks["down"].copy_(d)
                for info in (*parts, down):
                    _drop_page_cache(info)
            if device is None:
                pins(layer, host)
            for role, bank in banks.items():
                sources[role].append(bank)
    total = sum(t.numel() * t.element_size() for ts in sources.values() for t in ts)
    logger.info_rank0(f"GGUF expert banks: {num_layers} layers, {total / 2**30:.1f} GiB {'on ' + str(device) if device is not None else 'in host RAM'}")
    # the _bias formats are the gguf layouts plus the per-expert bias bank rows (_BANK_SCHEMAS)
    return ExpertBanks(("gguf_scaled" if scaled else "gguf") + ("_bias" if biased else ""), sources, kind=QuantKind.GGUF, kernel="ggml", layout=None, layer_tags=tags, row_tail_bytes=tails)


def inspect_gguf_expert_meta(
    model_path: str,
    num_layers: int,
    *,
    first_layer: int = 0,
) -> tuple[str, dict[str, list[torch.Tensor]], list[tuple[str, str, str]], dict[str, list[int]]]:
    """Inspect GGUF expert bank shapes, dtypes, quant tags, and MMQ tails from header metadata only (0 weight bytes read)."""
    index = gguf_tensor_index(model_path)
    scaled = has_expert_scales({name: info.ggml_type for name, info in index.items()})
    biased = f"blk.{first_layer}.ffn_gate_exps.bias" in index
    roles = ("gate_up", "down", "global") if scaled else ("gate_up", "down")
    roles += ("gate_up_bias", "down_bias") if biased else ()
    meta_sources: dict[str, list[torch.Tensor]] = {role: [] for role in roles}
    tails: dict[str, list[int]] = {role: [] for role in roles}
    tags: list[tuple[str, str, str]] = []

    def _shape_and_dtype(info: GgufTensorInfo) -> tuple[tuple[int, int, int], torch.dtype]:
        k, rows, experts = info.ne
        fd = float_dtype(info.ggml_type)
        if fd is None:
            return (experts, rows, info.nbytes // (experts * rows)), torch.uint8
        return (experts, rows, k), fd

    for layer in range(num_layers):
        blk = f"blk.{first_layer + layer}"
        down = index[f"{blk}.ffn_down_exps.weight"]
        if f"{blk}.ffn_gate_up_exps.weight" in index:
            gate = index[f"{blk}.ffn_gate_up_exps.weight"]
            parts = [gate]
        else:
            gate, up = index[f"{blk}.ffn_gate_exps.weight"], index[f"{blk}.ffn_up_exps.weight"]
            if gate.ggml_type != up.ggml_type:
                raise NotImplementedError(f"{blk}: gate and up experts have different ggml types")
            parts = [gate, up]
        tags.append(("ggml", type_name(gate.ggml_type), type_name(down.ggml_type)))
        tails["gate_up"].append(mmq_tail_bytes(gate.ggml_type, gate.ne[0]))
        tails["down"].append(mmq_tail_bytes(down.ggml_type, down.ne[0]))
        if scaled:
            tails["global"].append(0)
        if biased:
            tails["gate_up_bias"].append(0)
            tails["down_bias"].append(0)

        pure_float = float_dtype(gate.ggml_type) is not None and float_dtype(down.ggml_type) is not None
        part_meta = [_shape_and_dtype(info) for info in parts]
        down_shape, down_dt = _shape_and_dtype(down)
        experts = part_meta[0][0][0]
        gate_up_shape = (experts, sum(s[1] for s, _ in part_meta), part_meta[0][0][2])
        gu_dtype, down_dtype = (torch.bfloat16, torch.bfloat16) if pure_float else (part_meta[0][1], down_dt)

        meta_sources["gate_up"].append(torch.empty(gate_up_shape, dtype=gu_dtype, device="meta"))
        meta_sources["down"].append(torch.empty(down_shape, dtype=down_dtype, device="meta"))
        if scaled:
            meta_sources["global"].append(torch.empty((experts, 4), dtype=torch.float32, device="meta"))
        if biased:
            meta_sources["gate_up_bias"].append(torch.empty((experts, gate_up_shape[1]), dtype=torch.bfloat16, device="meta"))
            meta_sources["down_bias"].append(torch.empty((experts, down_shape[1]), dtype=torch.bfloat16, device="meta"))

    quant_format = ("gguf_scaled" if scaled else "gguf") + ("_bias" if biased else "")
    return quant_format, meta_sources, tags, tails


def _pread_into(fd: int, dst_bytes: memoryview, file_offset: int) -> None:
    """Read dst_bytes.nbytes directly from fd@file_offset without faulting mmap PTEs into VmRSS."""
    total = dst_bytes.nbytes
    pos = 0
    # Linux pread caps a single read below 2 GiB; stream in 64 MiB chunks.
    chunk_max = 64 << 20
    has_preadv = hasattr(os, "preadv")
    while pos < total:
        n = min(chunk_max, total - pos)
        if has_preadv:
            got = os.preadv(fd, [dst_bytes[pos : pos + n]], file_offset + pos)
            if got == 0:
                raise EOFError(f"unexpected EOF in GGUF preadv at offset {file_offset + pos} ({pos}/{total} bytes)")
        else:
            data = os.pread(fd, n, file_offset + pos)
            if not data:
                raise EOFError(f"unexpected EOF in GGUF pread at offset {file_offset + pos} ({pos}/{total} bytes)")
            got = len(data)
            dst_bytes[pos : pos + got] = data
        pos += got


def _pread_tensor(fd: int, info: GgufTensorInfo, e_start: int, e_count: int, raw_dtype: torch.dtype, target_dtype: torch.dtype) -> torch.Tensor:
    """Read experts [e_start, e_start + e_count) of a GGUF expert tensor via pread into a small host buffer."""
    k, rows, experts = info.ne
    exp_nbytes = info.nbytes // experts
    nbytes = e_count * exp_nbytes
    buf = torch.empty(nbytes, dtype=torch.uint8)
    _pread_into(fd, memoryview(buf.numpy()), info.offset + e_start * exp_nbytes)
    if raw_dtype is torch.uint8:
        t = buf.view(e_count, rows, exp_nbytes // rows)
    else:
        t = buf.view(raw_dtype).view(e_count, rows, k)
    return t if t.dtype == target_dtype else t.to(target_dtype)


def load_low_ram_gguf_expert_banks(
    model_path: str,
    num_layers: int,
    *,
    first_layer: int = 0,
    plan,
    device: torch.device,
    dummy: bool = False,
):
    """Stream GGUF routed experts directly into per-pool GPU VRAM slabs and reduced unified DRAM banks (--moe-low-ram)."""
    from freetoken.moe.expert_banks import ExpertBanks
    from freetoken.moe.host_banks import HostBank, pin_banks
    from freetoken.moe.low_ram import LowRamLoadResult, alloc_low_ram_vram_slabs
    from .reader import _reader

    quant_format, meta_sources, tags, tails = inspect_gguf_expert_meta(
        model_path, num_layers, first_layer=first_layer
    )
    bank_roles = list(meta_sources.keys())
    P = len(plan.pools)
    E = plan.num_experts

    pool_layouts: list[list[tuple[torch.dtype, tuple[int, ...]]]] = []
    pool_pad_bytes: list[list[int]] = []
    for pp in plan.pools:
        rep = pp.layers[0]
        pool_layouts.append([(meta_sources[r][rep].dtype, tuple(meta_sources[r][rep].shape[1:])) for r in bank_roles])
        pool_pad_bytes.append([
            max((-(-tails[r][l] // 16) * 16) for l in pp.layers) for r in bank_roles
        ])

    vram_caches, vram_pool_views, _ = alloc_low_ram_vram_slabs(
        bank_roles=bank_roles,
        pool_layouts=pool_layouts,
        pool_sizes=[pp.cache_size for pp in plan.pools],
        pool_pad_bytes=pool_pad_bytes,
        device=device,
    )

    # Unpadded per-pool unified DRAM banks (matching load_gguf_expert_banks and CpuMoeExecutor expectations).
    pool_dram_banks: list[dict[str, torch.Tensor]] = [{} for _ in range(P)]
    all_hb: dict[tuple[int, str], HostBank] = {}
    for p, pp in enumerate(plan.pools):
        for k, role in enumerate(bank_roles):
            dtype, shape = pool_layouts[p][k]
            hb = HostBank((pp.dram_total, *shape), dtype)
            all_hb[(p, role)] = hb
            pool_dram_banks[p][role] = hb.tensor

    index = gguf_tensor_index(model_path)
    scaled = "global" in bank_roles
    biased = "gate_up_bias" in bank_roles
    fds: dict[str, int] = {}

    def _get_fd(path: str) -> int:
        fd = fds.get(path)
        if fd is None:
            fd = os.open(path, os.O_RDONLY)
            fds[path] = fd
        return fd

    try:
        for layer in range(num_layers):
            p = plan.pool_of_layer[layer]
            v_cnt = plan.vram_per_layer[layer]
            v_base = plan.vram_layer_base[layer]
            d_base = plan.dram_layer_base[layer]
            d_cnt = E - v_cnt

            if dummy:
                for role in bank_roles:
                    if role == "global":
                        if v_cnt > 0:
                            vram_pool_views[p][role][v_base : v_base + v_cnt].fill_(1.0)
                        if d_cnt > 0:
                            pool_dram_banks[p][role][d_base : d_base + d_cnt].fill_(1.0)
                    else:
                        if v_cnt > 0:
                            vram_pool_views[p][role][v_base : v_base + v_cnt].zero_()
                        if d_cnt > 0:
                            pool_dram_banks[p][role][d_base : d_base + d_cnt].zero_()
                continue

            blk = f"blk.{first_layer + layer}"
            down = index[f"{blk}.ffn_down_exps.weight"]
            if f"{blk}.ffn_gate_up_exps.weight" in index:
                parts = [index[f"{blk}.ffn_gate_up_exps.weight"]]
            else:
                parts = [index[f"{blk}.ffn_gate_exps.weight"], index[f"{blk}.ffn_up_exps.weight"]]

            gu_target_dt = pool_dram_banks[p]["gate_up"].dtype
            dn_target_dt = pool_dram_banks[p]["down"].dtype
            gu_raw_dt = float_dtype(parts[0].ggml_type) or torch.uint8
            dn_raw_dt = float_dtype(down.ggml_type) or torch.uint8

            # Stream via os.pread (zero mmap PTE bloat in VmRSS/VmHWM) + drop OS page cache per tensor.
            start = 0
            for info in parts:
                fd = _get_fd(info.path)
                span = info.ne[1]
                exp_nbytes = info.nbytes // E
                if v_cnt > 0:
                    v_chunk = _pread_tensor(fd, info, 0, v_cnt, gu_raw_dt, gu_target_dt)
                    vram_pool_views[p]["gate_up"][v_base : v_base + v_cnt, start : start + span].copy_(v_chunk)
                    del v_chunk
                if d_cnt > 0:
                    if len(parts) == 1 and gu_raw_dt == gu_target_dt:
                        dst_view = memoryview(
                            pool_dram_banks[p]["gate_up"][d_base : d_base + d_cnt].view(torch.uint8).numpy().reshape(-1)
                        )
                        assert dst_view.nbytes == d_cnt * exp_nbytes, (
                            f"gate_up DRAM slice size mismatch: {dst_view.nbytes} != {d_cnt * exp_nbytes}"
                        )
                        _pread_into(fd, dst_view, info.offset + v_cnt * exp_nbytes)
                    else:
                        step_e = max(1, (64 << 20) // max(1, exp_nbytes))
                        for c0 in range(0, d_cnt, step_e):
                            c1 = min(d_cnt, c0 + step_e)
                            d_chunk = _pread_tensor(fd, info, v_cnt + c0, c1 - c0, gu_raw_dt, gu_target_dt)
                            pool_dram_banks[p]["gate_up"][d_base + c0 : d_base + c1, start : start + span].copy_(d_chunk)
                            del d_chunk
                start += span
                try:
                    os.posix_fadvise(fd, info.offset, info.nbytes, os.POSIX_FADV_DONTNEED)
                except OSError:
                    pass

            fd_dn = _get_fd(down.path)
            dn_exp_nbytes = down.nbytes // E
            if v_cnt > 0:
                v_dn = _pread_tensor(fd_dn, down, 0, v_cnt, dn_raw_dt, dn_target_dt)
                vram_pool_views[p]["down"][v_base : v_base + v_cnt].copy_(v_dn)
                del v_dn
            if d_cnt > 0:
                if dn_raw_dt == dn_target_dt:
                    dst_view = memoryview(
                        pool_dram_banks[p]["down"][d_base : d_base + d_cnt].view(torch.uint8).numpy().reshape(-1)
                    )
                    assert dst_view.nbytes == d_cnt * dn_exp_nbytes, (
                        f"down DRAM slice size mismatch: {dst_view.nbytes} != {d_cnt * dn_exp_nbytes}"
                    )
                    _pread_into(fd_dn, dst_view, down.offset + v_cnt * dn_exp_nbytes)
                else:
                    step_e = max(1, (64 << 20) // max(1, dn_exp_nbytes))
                    for c0 in range(0, d_cnt, step_e):
                        c1 = min(d_cnt, c0 + step_e)
                        d_chunk = _pread_tensor(fd_dn, down, v_cnt + c0, c1 - c0, dn_raw_dt, dn_target_dt)
                        pool_dram_banks[p]["down"][d_base + c0 : d_base + c1].copy_(d_chunk)
                        del d_chunk
            try:
                os.posix_fadvise(fd_dn, down.offset, down.nbytes, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass

            if scaled:
                sc = _expert_scales(parts, down, E)
                if v_cnt > 0:
                    vram_pool_views[p]["global"][v_base : v_base + v_cnt].copy_(sc[:v_cnt])
                if d_cnt > 0:
                    pool_dram_banks[p]["global"][d_base : d_base + d_cnt].copy_(sc[v_cnt:])

            if biased:
                gate_b, up_b, down_b = (
                    float_tensor(index[f"{blk}.ffn_{q}_exps.bias"]).to(torch.bfloat16) for q in ("gate", "up", "down")
                )
                gate_up_bias = torch.cat([gate_b, up_b], dim=1)
                for role, rows_bias in (("gate_up_bias", gate_up_bias), ("down_bias", down_b)):
                    if v_cnt > 0:
                        vram_pool_views[p][role][v_base : v_base + v_cnt].copy_(rows_bias[:v_cnt])
                    if d_cnt > 0:
                        pool_dram_banks[p][role][d_base : d_base + d_cnt].copy_(rows_bias[v_cnt:])
    finally:
        for fd in fds.values():
            os.close(fd)

    if torch.cuda.is_available() and all_hb:
        pin_banks(all_hb)
    if hasattr(_reader, "cache_clear"):
        _reader.cache_clear()
    gc.collect()

    dram_total_bytes = sum(t.numel() * t.element_size() for db in pool_dram_banks for t in db.values())
    logger.info_rank0(
        f"low-ram GGUF expert banks: {num_layers} layers across {P} pool(s), "
        f"{dram_total_bytes / 2**30:.2f} GiB in host RAM + {plan.vram_resident} exclusive VRAM slots"
    )
    sources = {role: [pool_dram_banks[plan.pool_of_layer[l]][role] for l in range(num_layers)] for role in bank_roles}
    banks = ExpertBanks(
        quant_format,
        sources,
        kind=QuantKind.GGUF,
        kernel="ggml",
        layout=None,
        layer_tags=tags,
        row_tail_bytes=tails,
    )
    result = LowRamLoadResult(
        plan=plan,
        vram_caches=vram_caches,
        dram_banks=pool_dram_banks[0],
        dram_host_banks=all_hb,
        pool_dram_banks=pool_dram_banks,
        layer_tags=tags,
        row_tail_bytes=tails,
    )
    return banks, result


__all__ = [
    "inspect_gguf_expert_meta",
    "load_gguf_expert_banks",
    "load_low_ram_gguf_expert_banks",
    "resident_expert_bank",
]
