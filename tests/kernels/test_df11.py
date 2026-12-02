"""Unit tests for DF11 lossless BF16 compression (column-blocked parity and roundtrip)."""

from __future__ import annotations

import pytest
import torch

from freetoken.kernel.triton.df11 import df11_compress, df11_decompress_ref


@pytest.mark.parametrize("shape", [(1, 17), (137, 251), (256, 300)])
def test_df11_compress_col_block_bit_exact_cpu(shape: tuple[int, int]) -> None:
    """Column-blocked df11_compress matches single-block output and decodes bit-for-bit."""
    torch.manual_seed(0)
    w = torch.randn(shape, dtype=torch.bfloat16)
    full = df11_compress(w, col_block=10**9)
    for col_block in (1, 7, 64):
        blocked = df11_compress(w, col_block=col_block)
        for key in ("low8", "bitstream", "chunk_start", "lut"):
            assert torch.equal(full[key], blocked[key]), f"mismatch on {shape} col_block={col_block} key={key}"
        assert full["meta"] == blocked["meta"]
    if w.numel() <= 40000:
        dec = df11_decompress_ref(full)
        assert torch.equal(dec.view(torch.int16), w.view(torch.int16))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton df11_decompress")
@pytest.mark.parametrize("shape", [(137, 251), (2048, 1024)])
def test_df11_compress_col_block_roundtrip_cuda(shape: tuple[int, int]) -> None:
    from freetoken.kernel.triton.df11_decode import df11_decompress

    torch.manual_seed(1)
    w = torch.randn(shape, dtype=torch.bfloat16, device="cuda")
    full = df11_compress(w, col_block=10**9)
    blocked = df11_compress(w, col_block=13)
    for key in ("low8", "bitstream", "chunk_start", "lut"):
        assert torch.equal(full[key], blocked[key])
    out = df11_decompress(blocked)
    assert torch.equal(out.view(torch.int16), w.view(torch.int16))
