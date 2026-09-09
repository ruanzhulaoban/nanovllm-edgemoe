"""Fused fp8(e4m3)->bf16 dequant Triton kernel via a 256-entry LUT (Ampere-compatible).

Triton on Ampere (sm_86) can't load float8_e4m3fn directly (only fp8e4b15/fp8e5), so we dequant
through a lookup table: every fp8 byte (0..255) maps to a fixed bf16 value, precomputed ONCE in
torch (which does support the e4m3 conversion).  The kernel then loads the fp8 bytes as uint8 and
gathers bf16 from the 256-entry LUT (cached), scales, and writes bf16 -- one memory-bound pass
(~14MB/expert -> ~15us) vs the naive ``stage.to(bf16)*scale`` (~60us: convert + mul temp + copy).
Cutting the dequant tax pushes per-layer fetch below compute so the layer-streaming prefetch overlaps.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

_LUT: dict[torch.device, torch.Tensor] = {}


def _lut(device: torch.device) -> torch.Tensor:
    """256-entry bf16 LUT: LUT[b] = bf16 value of the fp8-e4m3 byte b.  Built once per device."""
    t = _LUT.get(device)
    if t is None:
        bytes_ = torch.arange(256, dtype=torch.uint8, device=device)
        t = bytes_.view(torch.float8_e4m3fn).to(torch.bfloat16)   # torch does the e4m3 conversion
        _LUT[device] = t
    return t


@triton.jit
def _dequant_lut_kernel(src_u8_ptr, lut_ptr, dst_ptr, scale, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    idx = tl.load(src_u8_ptr + offs, mask=mask, other=0).to(tl.int32)   # fp8 byte as index
    val = tl.load(lut_ptr + idx, mask=mask)                             # bf16 from LUT[256]
    tl.store(dst_ptr + offs, val * scale, mask=mask)


def dequant_fp8_to_bf16(src: torch.Tensor, dst: torch.Tensor, scale: float) -> None:
    """dst[:] = src(fp8 e4m3).to(bf16) * scale, in one pass.  src fp8 + dst bf16, contiguous, same numel."""
    src_u8 = src.reshape(-1).view(torch.uint8)
    dst = dst.reshape(-1)
    n = src_u8.numel()
    BLOCK = 4096
    _dequant_lut_kernel[(triton.cdiv(n, BLOCK),)](src_u8, _lut(src.device), dst, float(scale), n, BLOCK=BLOCK)


# ------------------------------------------------------ int4 (nibble-packed, group-wise scale, gs=128)
# int4 halves the PCIe fetch AGAIN vs fp8 (0.5 byte/elem vs 1): two signed 4-bit values [-8,7] packed
# per uint8 byte -- element 2j in the low nibble, 2j+1 in the high nibble (row-major over the [R, C]
# weight, C even).  Scale is GROUP-WISE along the input dim (one absmax/7 per contiguous run of
# GROUP_SIZE columns, the AWQ/GPTQ sweet spot): finer than per-tensor/per-row so the coarse 16-level
# grid keeps accuracy (real expert weights: per-row cos~0.988, g128 cos~0.993, vs fp8 0.9997).  The
# kernel runs one program per row and gathers each element's group scale from scale[R, C//GROUP_SIZE].
INT4_GROUP_SIZE = 128


@triton.jit
def _dequant_int4_kernel(packed_ptr, scale_ptr, dst_ptr, C, num_groups,
                         GROUP: tl.constexpr, BLOCK_C: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK_C)
    mask = col < C
    half = C // 2
    byte = tl.load(packed_ptr + row * half + (col // 2), mask=mask, other=0)   # uint8, one per 2 cols
    nibble = tl.where(col % 2 == 1, (byte >> 4) & 0xF, byte & 0xF).to(tl.int32) # hi nibble for odd cols
    signed = tl.where(nibble >= 8, nibble - 16, nibble)                        # 4-bit two's complement
    scale = tl.load(scale_ptr + row * num_groups + (col // GROUP), mask=mask, other=1.0).to(tl.float32)
    tl.store(dst_ptr + row * C + col, (signed.to(tl.float32) * scale).to(tl.bfloat16), mask=mask)


# ------------------------------------------------------ batched per-LAYER fp8 dequant (scatter to slots)
# One kernel dequants a whole layer's staging block [E, R, C] and SCATTERS each expert e to pool[slot[e]],
# instead of E separate per-expert dequant launches.  This (plus a single batched DMA) kills the
# per-expert memcpy+launch storm whose CPU cost was contending with compute-kernel launches.


@triton.jit
def _dequant_fp8_gateup_kernel(src_ptr, lut_ptr, dst_ptr, scale_ptr, slots_ptr,
                               ROWS, HALF, C, dst_slot_stride, dst_row_stride,
                               SPC, CELL_STRIDE, BLOCK: tl.constexpr):
    expert = tl.program_id(0)
    row = tl.program_id(1)
    slot = tl.load(slots_ptr + expert)
    is_up = (row >= HALF).to(tl.int32)                 # scale[E,2]: col 0 = gate, col 1 = up
    scale = tl.load(scale_ptr + expert * 2 + is_up)
    col = tl.arange(0, BLOCK)
    mask = col < C
    src_off = (expert * ROWS + row) * C + col          # staging [E, ROWS, C] contiguous
    idx = tl.load(src_ptr + src_off, mask=mask, other=0).to(tl.int32)
    val = tl.load(lut_ptr + idx, mask=mask) * scale
    # pool addressing: SPC==0 -> dense 3-D (slot * slot_stride); SPC>0 -> 4-D padded cells:
    # slot -> (cell = slot//SPC, row_in_cell = slot%SPC), offset = cell*CELL_STRIDE + row*SLOT_STRIDE.
    if SPC > 0:
        base = (slot // SPC).to(tl.int64) * CELL_STRIDE + (slot % SPC).to(tl.int64) * dst_slot_stride
    else:
        base = slot.to(tl.int64) * dst_slot_stride
    dst_off = base + row * dst_row_stride + col
    tl.store(dst_ptr + dst_off, val, mask=mask)


@triton.jit
def _dequant_fp8_down_kernel(src_ptr, lut_ptr, dst_ptr, scale_ptr, slots_ptr, ROWS, C,
                             dst_slot_stride, dst_row_stride, SPC, CELL_STRIDE,
                             BLOCK: tl.constexpr):
    expert = tl.program_id(0)
    row = tl.program_id(1)
    slot = tl.load(slots_ptr + expert)
    scale = tl.load(scale_ptr + expert)
    col = tl.arange(0, BLOCK)
    mask = col < C
    idx = tl.load(src_ptr + (expert * ROWS + row) * C + col, mask=mask, other=0).to(tl.int32)
    val = tl.load(lut_ptr + idx, mask=mask) * scale
    if SPC > 0:
        base = (slot // SPC).to(tl.int64) * CELL_STRIDE + (slot % SPC).to(tl.int64) * dst_slot_stride
    else:
        base = slot.to(tl.int64) * dst_slot_stride
    dst_off = base + row * dst_row_stride + col
    tl.store(dst_ptr + dst_off, val, mask=mask)


def dequant_fp8_layer(staging_gate_up: torch.Tensor, scale_gate_up: torch.Tensor,
                      staging_down: torch.Tensor, scale_down: torch.Tensor, slots: torch.Tensor,
                      dst_gate_up: torch.Tensor, dst_down: torch.Tensor) -> None:
    """Dequant a whole layer's fp8 staging into the pool, scattering expert e -> slot[e], in 2 kernels.
    staging_gate_up [E, 2I, H] fp8, scale_gate_up [E, 2] (gate,up); staging_down [E, H, I] fp8,
    scale_down [E]; slots [E] int; dst_* the bf16 pools [num_slots, ...] -- may be STRIDED (unified-pager
    as_strided arena views), so we scatter using their real strides, not an assumed contiguous layout."""
    assert dst_gate_up.stride(-1) == 1 and dst_down.stride(-1) == 1, "pool last dim must be contiguous"
    E, rows_gu, C_gu = staging_gate_up.shape
    lut = _lut(staging_gate_up.device)
    # pool addressing: 3-D dense ([slots, R, C]) or 4-D padded cells ([C_cells, spc, R, C]).
    if dst_gate_up.dim() == 4:
        spc, cell_stride, slot_stride = dst_gate_up.shape[1], dst_gate_up.stride(0), dst_gate_up.stride(1)
        row_stride_gu, row_stride_dn = dst_gate_up.stride(2), dst_down.stride(2)
        cell_stride_dn = dst_down.stride(0)
        assert cell_stride_dn == cell_stride and dst_down.stride(1) == slot_stride
    else:
        spc, cell_stride, slot_stride = 0, 0, dst_gate_up.stride(0)
        row_stride_gu, row_stride_dn = dst_gate_up.stride(1), dst_down.stride(1)
        cell_stride_dn = 0
    _dequant_fp8_gateup_kernel[(E, rows_gu)](staging_gate_up.view(torch.uint8), lut, dst_gate_up,
                                             scale_gate_up, slots, rows_gu, rows_gu // 2, C_gu,
                                             slot_stride, row_stride_gu, spc, cell_stride,
                                             BLOCK=triton.next_power_of_2(C_gu))
    _, rows_dn, C_dn = staging_down.shape
    _dequant_fp8_down_kernel[(E, rows_dn)](staging_down.view(torch.uint8), lut, dst_down,
                                           scale_down, slots, rows_dn, C_dn,
                                           slot_stride, row_stride_dn, spc, cell_stride,
                                           BLOCK=triton.next_power_of_2(C_dn))


def dequant_int4_to_bf16(packed: torch.Tensor, scale: torch.Tensor, dst: torch.Tensor,
                         group_size: int = INT4_GROUP_SIZE) -> None:
    """dst[R, C] = unpack(packed[R, C//2] int4) * group_scale, in one pass.  `dst` a contiguous bf16
    [R, C] tensor (row stride C); `packed` contiguous uint8 [R, C//2]; `scale` a contiguous
    [R, C//group_size] tensor (one scale per GROUP_SIZE-column group).  Requires C % group_size == 0."""
    assert dst.is_contiguous() and packed.is_contiguous()
    num_rows, C = dst.shape
    num_groups = C // group_size
    _dequant_int4_kernel[(num_rows,)](packed, scale, dst, C, num_groups,
                                      GROUP=group_size, BLOCK_C=triton.next_power_of_2(C))
