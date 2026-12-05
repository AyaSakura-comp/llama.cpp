#!/usr/bin/env python3
"""
RDNA 3.5 (gfx1151 / Radeon 8060S Strix Halo) Microarchitectural Roofline
& Instruction-Scheduling Estimator for LLM Prefill & Decode Kernels.

Calibrated against direct silicon microbenchmarks on this Strix Halo box
(20 WGPs / 40 CUs / 80 SIMD32s, 32 MiB MALL, 2 MiB L2, 256-bit LPDDR5X-8000)
and grounded in the local RDNA 3.5 ISA & LLVM AMDGPU scheduling model.

Usage:
  python3 tools/rdna35_roofline_estimator.py --db /path/to/results.db --slice 5353:17539
  python3 tools/rdna35_roofline_estimator.py --schedule-study
"""

import argparse
import collections
import dataclasses
import json
import math
import sqlite3
import sys
from typing import Dict, List, Optional, Tuple


# =============================================================================
# 1. RDNA 3.5 (gfx1151 / Radeon 8060S) Hardware Specification & Silicon Roofs
# =============================================================================
@dataclasses.dataclass(frozen=True)
class RDNA35Arch:
    name: str = "AMD Radeon 8060S (gfx1151 / RDNA 3.5 Strix Halo)"
    # [Official ISA / Topology]
    num_wgp: int = 20
    num_cu: int = 40
    num_simd32: int = 80
    wave_size: int = 32
    max_waves_per_simd: int = 16
    # [Official ISA / Compiler: Feature1_5xVGPRs on gfx1151]
    vgpr_file_kb_per_simd: int = 192
    vgpr_slots_per_simd: int = 1536       # 192 KiB / (32 lanes * 4 B)
    vgpr_alloc_granularity: int = 24      # wave32 VGPR granularity
    vgpr_max_per_thread: int = 256
    # [Official ISA / Topology]
    lds_bytes_per_wgp: int = 128 * 1024   # 128 KiB / WGP (2x 32-bank groups)
    lds_max_bytes_per_wg: int = 64 * 1024 # 64 KiB max per work-group
    lds_banks_per_group: int = 32
    l2_bytes: int = 2 * 1024 * 1024       # 2 MiB L2
    mall_bytes: int = 32 * 1024 * 1024    # 32 MiB MALL / Infinity Cache
    # [Measured Silicon on this Radeon 8060S @ 2.90 GHz DPM2, ~2.64 GHz full-chip TDP]
    boost_clk_ghz: float = 2.90
    sustained_clk_ghz: float = 2.64
    wmma_f16_tflops: float = 54.06        # v_wmma_f32_16x16x16_f16 (32 cyc/inst/SIMD32)
    wmma_bf16_tflops: float = 54.53       # v_wmma_f32_16x16x16_bf16 (32 cyc/inst/SIMD32)
    wmma_iu8_tops: float = 55.14          # v_wmma_i32_16x16x16_iu8 (32 cyc/inst/SIMD32)
    wmma_iu4_tops: float = 109.32         # v_wmma_i32_16x16x16_iu4 (16 cyc/inst/SIMD32)
    valu_dot4_tops: float = 29.06         # v_dot4_i32_iu8 (2 cyc/inst/SIMD32)
    valu_fma_tflops: float = 14.38        # v_fmac_f32 single-issue (1 cyc/inst/SIMD32)
    valu_vopd_tflops: float = 27.50       # v_dual_fmac_f32 conflict-free dual-issue ceiling
    # [Measured Silicon Memory Bandwidth Roofs, GB/s]
    lds_bw_gbs: float = 9878.0            # 0-conflict ds_load_b128 co-issued (~10 TB/s)
    l2_bw_gbs: float = 6117.0             # 1 MiB working set read
    mall_bw_gbs: float = 978.6            # 16-32 MiB working set read
    dram_read_gbs: float = 232.1          # 128-256 MiB LPDDR5X-8000 read
    dram_copy_gbs: float = 213.3          # 256 MiB read+write
    # [Measured Silicon WMMA + LDS co-issue derating: (ds_load_b128 / WMMA) -> TFLOP/s]
    wmma_lds_curve: Tuple[Tuple[float, float], ...] = (
        (0.0, 54.06),
        (1.0, 48.06),
        (2.0, 42.27),
        (4.0, 39.51),
    )
    # [Derived Microarchitectural Latencies (cycles @ ~2.7 GHz)]
    lat_wmma_cycles: float = 32.0         # issue throughput = 32 cyc/SIMD32
    lat_wmma_d_to_a_penalty: float = 12.0 # measured 45.8 vs 34 cyc on 1w/SIMD32
    lat_lds_cycles: float = 24.0
    lat_l2_cycles: float = 140.0
    lat_mall_cycles: float = 220.0
    lat_dram_cycles: float = 380.0
    lat_barrier_cycles: float = 40.0

    def vgpr_occupancy_waves_per_simd(self, vgprs: int) -> int:
        if vgprs <= 0:
            return self.max_waves_per_simd
        alloc = ((vgprs + self.vgpr_alloc_granularity - 1) // self.vgpr_alloc_granularity) * self.vgpr_alloc_granularity
        return min(self.max_waves_per_simd, self.vgpr_slots_per_simd // alloc)

    def wg_occupancy_per_wgp(self, vgprs: int, lds_bytes: int, wg_threads: int) -> Tuple[int, int, str]:
        """Return (wgs_per_wgp, waves_per_simd, limiter)."""
        waves_per_wg = max(1, (wg_threads + self.wave_size - 1) // self.wave_size)
        # 4 SIMD32 per WGP
        max_waves_wgp_vgpr = self.vgpr_occupancy_waves_per_simd(vgprs) * 4
        max_wgs_vgpr = max_waves_wgp_vgpr // waves_per_wg
        max_wgs_lds = (self.lds_bytes_per_wgp // lds_bytes) if lds_bytes > 0 else 32
        max_wgs_slot = (self.max_waves_per_simd * 4) // waves_per_wg
        wgs = max(1, min(max_wgs_vgpr, max_wgs_lds, max_wgs_slot, 32))
        waves_per_simd = (wgs * waves_per_wg) / 4.0
        if wgs == max_wgs_lds and max_wgs_lds < max_wgs_vgpr:
            lim = "LDS"
        elif wgs == max_wgs_vgpr and max_wgs_vgpr < max_wgs_slot:
            lim = "VGPR"
        else:
            lim = "WaveSlot"
        return wgs, int(round(waves_per_simd)), lim

    def wmma_effective_tflops(self, ds_b128_per_wmma: float, dtype: str = "f16") -> float:
        scale = 1.0
        if dtype == "bf16":
            scale = self.wmma_bf16_tflops / self.wmma_f16_tflops
        elif dtype == "iu8":
            scale = self.wmma_iu8_tops / self.wmma_f16_tflops
        elif dtype == "iu4":
            scale = self.wmma_iu4_tops / self.wmma_f16_tflops
        pts = self.wmma_lds_curve
        if ds_b128_per_wmma <= pts[0][0]:
            return pts[0][1] * scale
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            if ds_b128_per_wmma <= x1:
                t = (ds_b128_per_wmma - x0) / (x1 - x0)
                return (y0 + t * (y1 - y0)) * scale
        return pts[-1][1] * scale

    def ridge_point(self, compute_tflops: float, bw_gbs: float) -> float:
        return (compute_tflops * 1e3) / bw_gbs


ARCH = RDNA35Arch()


# =============================================================================
# 2. Microarchitectural Instruction-Scheduling & Software-Pipelining Estimator
# =============================================================================
@dataclasses.dataclass
class GEMMScheduleConfig:
    name: str
    BM: int
    BN: int
    BK: int
    waves_m: int
    waves_n: int
    wmma_dtype: str          # "f16", "bf16", "iu8", "iu4"
    weight_bytes_per_elem: float
    act_bytes_per_elem: float
    double_buf_lds: bool
    sw_pipelined: bool
    dequant_valu_per_thread_per_slab: int
    rescale_valu_per_wave_per_slab: int
    lds_pad_elems: int = 8
    act_in_mall: bool = True
    weights_in_mall: bool = False
    barriers_per_slab: Optional[int] = None
    extra_vgprs: int = 24
    spill_bytes: int = 0


def analyze_gemm_schedule(cfg: GEMMScheduleConfig, arch: RDNA35Arch = ARCH) -> Dict:
    """
    Derive cycle-level instruction schedule metrics (ResMII, RecMII, II, VGPR, LDS,
    occupancy, exposed latency, and predicted TFLOP/s) from RDNA 3.5 microarchitecture.
    """
    nw = cfg.waves_m * cfg.waves_n
    wg_threads = nw * arch.wave_size
    wm = cfg.BM // cfg.waves_m
    wn = cfg.BN // cfg.waves_n
    tm = wm // 16
    tn = wn // 16
    tk = cfg.BK // 16

    # WMMA counts per wave per K-slab
    wmmas_per_ks = tm * tn
    wmmas_per_slab_per_wave = wmmas_per_ks * tk
    flops_per_wg_slab = 2.0 * cfg.BM * cfg.BN * cfg.BK

    # Element byte size in LDS
    lds_elem_b = 1 if cfg.wmma_dtype == "iu8" else (0.5 if cfg.wmma_dtype == "iu4" else 2)
    lds_single = int((cfg.BM + cfg.BN) * (cfg.BK + cfg.lds_pad_elems) * lds_elem_b)
    lds_total = lds_single * (2 if cfg.double_buf_lds else 1)

    # Fragment register & LDS load accounting per wave
    frag_vgprs = 4 if cfg.wmma_dtype == "iu8" else (2 if cfg.wmma_dtype == "iu4" else 8)
    ds_b128_per_frag = frag_vgprs / 4.0  # 1 ds_load_b128 loads 4 VGPRs (16 B/lane)
    # Using outer-product reuse: load tm A-frags + tn B-frags per ks -> feeds tm*tn WMMAs
    ds_b128_per_ks = (tm + tn) * ds_b128_per_frag
    ds_b128_per_wmma = ds_b128_per_ks / max(1, wmmas_per_ks)

    # VGPR estimate per thread:
    # acc (tm*tn*8) + A-frags (tm*frag_vgprs) + B-frags (min(2, tn)*frag_vgprs) + prefetch regs + misc
    acc_vgprs = tm * tn * 8
    ab_vgprs = (tm + min(2, tn)) * frag_vgprs
    if cfg.sw_pipelined and not cfg.double_buf_lds:
        # Must hold prefetched global A + W in VGPRs across WMMA loop
        a_prefetch_regs = math.ceil((cfg.BM * cfg.BK * cfg.act_bytes_per_elem) / (wg_threads * 4.0))
        w_prefetch_regs = math.ceil((cfg.BN * cfg.BK * cfg.weight_bytes_per_elem) / (wg_threads * 4.0))
        prefetch_vgprs = a_prefetch_regs + w_prefetch_regs
    else:
        prefetch_vgprs = 8
    vgpr_est = acc_vgprs + ab_vgprs + prefetch_vgprs + cfg.extra_vgprs
    spill_risk = vgpr_est > arch.vgpr_max_per_thread
    vgpr_clamped = min(vgpr_est, arch.vgpr_max_per_thread)

    wgs_per_wgp, waves_per_simd, occ_lim = arch.wg_occupancy_per_wgp(vgpr_clamped, lds_total, wg_threads)

    # Resource MII (per SIMD32 cycles for 1 K-slab across waves assigned to that SIMD32)
    # 1 WG has nw waves distributed across 4 SIMD32s -> nw/4 waves per SIMD32 per WG
    waves_per_simd_per_wg = nw / 4.0
    wmma_cyc_per_inst = 16.0 if cfg.wmma_dtype == "iu4" else 32.0
    # WMMA resource cycles per SIMD32 for 1 WG's K-slab:
    t_wmma_cyc = wmmas_per_slab_per_wave * waves_per_simd_per_wg * wmma_cyc_per_inst

    # Co-issue LDS derating factor from silicon calibration
    peak_wmma = arch.wmma_iu4_tops if cfg.wmma_dtype == "iu4" else (
        arch.wmma_iu8_tops if cfg.wmma_dtype == "iu8" else arch.wmma_f16_tflops)
    eff_wmma = arch.wmma_effective_tflops(ds_b128_per_wmma, cfg.wmma_dtype)
    coissue_overhead = peak_wmma / eff_wmma
    t_compute_cyc = t_wmma_cyc * coissue_overhead

    # Dequant + rescale VALU overhead (serialized if single-buffered or per-K32 rescaled)
    # Single-issue VALU = 1 cyc/inst/wave -> * waves_per_simd_per_wg
    dequant_cyc = cfg.dequant_valu_per_thread_per_slab * waves_per_simd_per_wg * 0.85
    rescale_cyc = cfg.rescale_valu_per_wave_per_slab * waves_per_simd_per_wg * 0.85

    # Barriers per K-slab:
    # - Double-buffered LDS + SWPipe: 1 barrier per slab (overlapped!)
    # - Single-buffered LDS + SWPipe: 2 barriers per slab (read-done, write-done)
    # - Non-pipelined (like mmq.cuh): 2-4 barriers + exposed DRAM latency!
    if cfg.barriers_per_slab is not None:
        n_bar = cfg.barriers_per_slab
    elif cfg.double_buf_lds:
        n_bar = 1
    else:
        n_bar = 2
    barrier_cyc = n_bar * arch.lat_barrier_cycles * (1.0 if wgs_per_wgp == 1 else 0.5)

    # Global memory bandwidth & latency per slab (per WG)
    bytes_w = cfg.BN * cfg.BK * cfg.weight_bytes_per_elem
    bytes_a = cfg.BM * cfg.BK * cfg.act_bytes_per_elem
    # Chip-wide DRAM / MALL bandwidth allocated per WGP (divide by 20 WGPs)
    bw_w_wgp = (arch.mall_bw_gbs if cfg.weights_in_mall else arch.dram_read_gbs) / arch.num_wgp
    bw_a_wgp = (arch.mall_bw_gbs if cfg.act_in_mall else arch.dram_read_gbs) / arch.num_wgp
    # Convert GB/s/WGP -> B/cycle/WGP at sustained_clk_ghz
    t_mem_bw_cyc = (bytes_w / (bw_w_wgp / arch.sustained_clk_ghz)) + (bytes_a / (bw_a_wgp / arch.sustained_clk_ghz))
    mem_lat = arch.lat_mall_cycles if (cfg.act_in_mall and cfg.weights_in_mall) else arch.lat_dram_cycles

    # Exposed non-overlapped stalls:
    if cfg.sw_pipelined:
        # Global load overlaps with WMMA! Only dequant (if in store_stage between barriers) + barriers + spill serialize
        exposed_mem = max(0.0, t_mem_bw_cyc - t_compute_cyc)
        # If double-buffered LDS, dequant+lds_store can partially overlap with next wave's WMMA
        dequant_serialized = dequant_cyc * (0.35 if cfg.double_buf_lds else 0.90)
        spill_cyc = cfg.spill_bytes * 4.0 * waves_per_simd_per_wg
        slab_cyc = max(t_compute_cyc + rescale_cyc, t_mem_bw_cyc) + dequant_serialized + barrier_cyc + spill_cyc
    else:
        # Non-pipelined (like mmq.cuh): global load + dequant + barrier SERIALIZES with WMMA!
        lat_exposed = mem_lat / max(1, wgs_per_wgp)
        slab_cyc = t_compute_cyc + rescale_cyc + dequant_cyc + max(t_mem_bw_cyc, lat_exposed) + barrier_cyc

    # Convert slab_cyc per WGP -> chip-wide sustained TFLOP/s
    slab_time_s = slab_cyc / (arch.sustained_clk_ghz * 1e9)
    # 20 WGPs executing in parallel
    pred_tflops = (flops_per_wg_slab * arch.num_wgp) / slab_time_s / 1e12
    # Cap at hardware compute roof
    pred_tflops = min(pred_tflops, peak_wmma)
    pct_roof = 100.0 * pred_tflops / peak_wmma

    return {
        "name": cfg.name,
        "tile": f"{cfg.BM}x{cfg.BN}x{cfg.BK} ({nw}w, {tm}x{tn}/w)",
        "lds_kb": round(lds_total / 1024.0, 1),
        "vgpr_est": vgpr_est,
        "spill_risk": spill_risk or (cfg.spill_bytes > 0),
        "wgs_per_wgp": wgs_per_wgp,
        "waves_per_simd": waves_per_simd,
        "occ_lim": occ_lim,
        "ds_b128_per_wmma": round(ds_b128_per_wmma, 2),
        "wmmas_per_wave_slab": wmmas_per_slab_per_wave,
        "t_wmma_cyc": round(t_wmma_cyc, 0),
        "t_mem_bw_cyc": round(t_mem_bw_cyc, 0),
        "slab_cyc": round(slab_cyc, 0),
        "pred_tflops": round(pred_tflops, 1),
        "pct_roof": round(pct_roof, 1),
    }


# =============================================================================
# 3. Qwen4-35B-A3B 20K Prefill Analytical Roofline Mapper (from rocprofv3 DB)
# =============================================================================
def build_qwen4_prefill_roofline_table(db_path: str, slice_range: str, n_tokens: int = 20012) -> List[Dict]:
    """
    Extract exact kernel timings from rocprofv3 DB and map each kernel family
    against its analytical RDNA 3.5 Roofline Floor (compute vs memory).
    Qwen4-35B-A3B architecture (verified from UD-Q4_K_M GGUF):
      - 41 layers: 30 GDN (linear attn) + 11 Full QSA Sparse Attention
      - n_embd=2048, hc=4 (8192), 256 experts, top_k=8, ff_exp=512, ff_shexp=512
      - GDN: 32 heads, D=128, ssm_inner=4096, qkv_gate=[2048, 12288]
      - Full Attn: 16 Q heads, 2 KV heads (GQA=8), D=256, QSA top_k=2048
    """
    con = sqlite3.connect(db_path)
    cur = con.cursor()
    tables = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
    kt = [t for t in tables if t.startswith("rocpd_kernel_dispatch")][0]
    sym = [t for t in tables if t.startswith("rocpd_info_kernel_symbol")][0]

    rows = cur.execute(f"""
        SELECT k.start, k.end, s.display_name, k.group_segment_size, k.private_segment_size,
               s.arch_vgpr_count, k.workgroup_size_x * k.workgroup_size_y * k.workgroup_size_z
        FROM {kt} k JOIN {sym} s ON k.kernel_id = s.id
        ORDER BY k.start
    """).fetchall()

    if slice_range == "all":
        prefill = rows
    else:
        s0, s1 = [int(x) for x in slice_range.split(":")]
        prefill = rows[s0:s1]
    span_ms = (prefill[-1][1] - prefill[0][0]) / 1e6
    busy_ms = sum(r[1] - r[0] for r in prefill) / 1e6

    # Group dispatches into architectural categories (supports both baseline mmq/old and optimized WMMA/MALL kernels)
    cats = collections.defaultdict(lambda: {"ms": 0.0, "n": 0, "vgpr": 0, "lds": 0, "spill": 0, "wg": 0})
    def classify(name: str) -> str:
        if ("mul_mat_q<" in name and ", true, false>" in name) or "wmma_moe_gate_up_swiglu" in name:
            return "MoE Gate+Up+SwiGLU"
        if ("mul_mat_q<" in name and ", false, false>" in name) or "wmma_moe_down_kernel" in name:
            return "MoE Down"
        if "quantize_mmq_q8_1" in name:
            return "MoE Act Quantize (q8_1)"
        if "moe_reduce_compact_bf16" in name or "wmma_moe_reduce_compact_bf16" in name:
            return "MoE Weighted Reduce (BF16)"
        if "wmma_gemm_f16_q8_bk64_128x256" in name or "wmma_gemm_f16_q8_db32_128x256" in name or "wmma_gemm_f16_q5k_bk64_128x256" in name:
            return "Dense Q8/Q5K WMMA (128x256)"
        if "pack_act_f16_padded" in name or "pack_rms_norm_sigmul_128_f16_padded" in name:
            return "Dense Act Pre-Pack (FP16)"
        if "wmma_hc_up_pre_gated" in name:
            return "HC Up + Pre-Gated WMMA"
        if "wmma_gemm_f32_q8_1pass_32x272" in name or "wmma_gemm_f16_q8_1pass_64x272" in name or "wmma_splitk_reduce_f32" in name:
            return "HC Down-Inject WMMA"
        if "wmma_gemm_swiglu_quant" in name or "wmma_gemm_swiglu_f16_q8_128x128" in name:
            return "Shared Expert SwiGLU WMMA"
        if ("wmma_gemm_bf16x2" in name or "wmma_gemm_quant_kernel" in name or
                "wmma_gemm_f16_f32_bk64_64x256" in name or "wmma_gemm_bf16_f32_bk64_128x256" in name or
                "wmma_gemm_f16_q8_bk64_64x64" in name):
            return "Other Dense WMMA (BF16/Q)"
        if "shexp_gate_mul_add_prefill" in name:
            return "Elementwise Add/Mul Bcast"
        if "flash_attn_prefill_" in name or "compact_mask_gfx1151" in name or "pack_q_hi16_gfx1151" in name or "flash_attn_ext_f16" in name:
            return "QSA FlashAttn (Sparse+Dense)"
        if "gdn_single" in name:
            return "GDN Chunkwise MMA (30L)"
        if "dsv4_hc_post_rms_norm_f16_strip" in name:
            return "HC Post+RMSNorm Strip (MALL)"
        if "dsv4_hc_post" in name:
            return "HC Post Residual (hc=4)"
        if "rms_norm_f32" in name and "512" in name:
            return "HC RMSNorm (8192 F32)"
        if "rms_norm_f32" in name or "rms_norm_mul_rope" in name:
            return "Head/Layer RMSNorm + RoPE"
        if "ssm_conv4" in name or "ple_dilated_conv" in name or "replay_conv_update_hist" in name:
            return "GDN/PLE Causal Conv1D"
        if "lightning_indexer" in name or "top_k_" in name:
            return "QSA Lightning Indexer + TopK"
        if "Cijk_" in name or "im2col_1d_single_ic" in name or "cpy_scalar_transpose" in name:
            return "PLE Conv1D Unfused (rocBLAS)"
        if "k_bin_bcast" in name:
            return "Elementwise Add/Mul Bcast"
        return "Other Misc Kernels"

    for r in prefill:
        c = classify(r[2])
        a = cats[c]
        a["ms"] += (r[1] - r[0]) / 1e6
        a["n"] += 1
        a["vgpr"] = max(a["vgpr"], r[5])
        a["lds"] = max(a["lds"], r[3])
        a["spill"] = max(a["spill"], r[4])
        a["wg"] = max(a["wg"], r[6])

    # Analytical FLOPs (TFLOPs) and DRAM/MALL Bytes (GB) for 20,012 tokens (5 ubatches)
    M = float(n_tokens)
    ub = 5.0
    # MoE: 41 layers, 256 experts, top_k=8, K=2048, N=512
    moe_gu_tflops = 41 * 2 * (M * 8) * 2048 * 512 * 2 / 1e12        # gate + up = 27.49 TFLOPs
    moe_gu_bytes_gb = (41 * ub * 2 * 256 * 2048 * 512 * 0.58 + 41 * M * 2048 * 4 + 41 * M * 8 * 512 * 4) / 1e9
    moe_dn_tflops = 41 * (M * 8) * 512 * 2048 * 2 / 1e12            # down = 13.75 TFLOPs
    moe_dn_bytes_gb = (41 * ub * 256 * 512 * 2048 * 0.71 + 41 * M * 8 * 512 * 2 + 41 * M * 8 * 2048 * 2) / 1e9

    # Dense Q8_0 128x256: 30*qkv_gate(2048->12288) + 30*ssm_out(4096->2048) + 10*attn_q(2048->8192)
    #   + 10*attn_k/v(2048->512)*2 + 10*attn_out(4096->2048) + 40*shexp_down(512->2048)
    dense_q8_ops_per_tok = 2.0 * (
        30 * (2048 * 12288 + 4096 * 2048) +
        10 * (2048 * 8192 + 2 * 2048 * 512 + 4096 * 2048) +
        40 * (512 * 2048)
    )
    dense_q8_tflops = M * dense_q8_ops_per_tok / 1e12               # 50.85 TFLOPs
    dense_q8_w_bytes_gb = ub * (dense_q8_ops_per_tok / 2.0) * 1.0625 / 1e9
    dense_q8_io_gb = (M * (30 * (2048 + 12288 + 4096 + 2048) + 10 * (2048 + 8192 + 4096 + 2048) + 40 * (512 + 2048)) * 4) / 1e9

    # HC Down-Inject (32x272): 80 Q8_0 matmuls [M, 8192] x [260, 8192]
    hc_dn_tflops = 80 * 2.0 * M * 8192 * 260 / 1e12                 # 6.82 TFLOPs
    hc_dn_bytes_gb = (80 * M * (8192 + 260) * 4 + 80 * ub * 8192 * 260 * 1.0625) / 1e9 # 55.5 GB

    # HC Up + Pre-Gated: 80 Q8_0 matmuls [M, 256] x [8192, 256] + read Xn [M, 8192] + write Mixed [M, 2048]
    hc_up_tflops = 80 * 2.0 * M * 256 * 8192 / 1e12                 # 6.71 TFLOPs
    hc_up_bytes_gb = (80 * M * (256 + 8192 + 2048) * 4 + 80 * ub * 256 * 8192 * 1.0625) / 1e9 # 68.1 GB

    # Shared Expert SwiGLU: 40 layers, 2 * [M, 2048] x [512, 2048]
    shexp_tflops = 40 * 2 * 2.0 * M * 2048 * 512 / 1e12             # 3.36 TFLOPs
    shexp_bytes_gb = (40 * M * (2048 + 512) * 4 + 40 * ub * 2 * 2048 * 512 * 1.0625) / 1e9

    # GDN Chunkwise MMA (30 layers, 32 heads, D=128, C=16):
    # Pure mathematical FLOPs = 2.20 TFLOPs (with 3x BF16x2 residual = 6.60 TFLOPs WMMA)
    gdn_tflops = 30 * 32 * (M / 16.0) * (2 * 16 * 128 * 128 * 3 + 2 * 16 * 16 * 128 * 4) / 1e12
    gdn_bytes_gb = 30 * M * (4096 * 3 + 4096 + 64) * 4 / 1e9        # Q,K,V,Out,g,beta ~ 39.4 GB

    # QSA Sparse FlashAttn (11 layers, 16 Q heads, D=256, avg union KV ~ 3800 for 20K with topk=2048, NTOK=8)
    # Note: first 2048 tokens are causal (~1024 avg), remaining 17964 tokens have ~4000 union cells -> weighted avg ~3700
    avg_union_kv = 3700.0
    fa_tflops = 11 * M * 16 * avg_union_kv * 256 * 4 / 1e12         # QK + PV = 13.34 TFLOPs
    fa_bytes_gb = 11 * (M * 16 * 256 * 4 * 2 + M / 8 * avg_union_kv * 2 * 256 * 2 * 2) / 1e9

    # Pure DRAM-bound kernels:
    hc_post_gb = 82 * M * (2048 + 8192 + 8192) * 4 / 1e9            # ~121 GB (492 calls incl. MTP/output -> ~144 GB)
    hc_norm_gb = 82 * M * (8192 + 8192) * 4 / 1e9                   # ~107 GB (440 calls -> ~115 GB)
    pack_act_gb = (30 * M * (2048 * 6 + 4096 * 6) + 10 * M * (2048 * 6 + 4096 * 6) + 40 * M * 512 * 6) / 1e9
    moe_red_gb = 41 * M * (8 * 2048 * 2 + 2048 * 4) / 1e9           # ~33.6 GB

    specs = {
        # name: (tflops, bytes_gb, compute_roof_tflops, bw_roof_gbs, note)
        "MoE Gate+Up+SwiGLU":           (moe_gu_tflops,  moe_gu_bytes_gb, ARCH.wmma_f16_tflops, ARCH.dram_read_gbs, "FP16 WMMA BM=64 u32x4 SW-pipelined"),
        "MoE Down":                     (moe_dn_tflops,  moe_dn_bytes_gb, ARCH.wmma_bf16_tflops, ARCH.dram_read_gbs, "BF16 WMMA BM=64 u32x4 SW-pipelined"),
        "MoE Act Quantize (q8_1)":      (0.0,            35.0,            ARCH.valu_fma_tflops, ARCH.dram_copy_gbs, "Eliminated by FP16 WMMA MoE!"),
        "MoE Weighted Reduce (BF16)":   (0.0,            moe_red_gb,      ARCH.valu_fma_tflops, ARCH.dram_copy_gbs, "Near DRAM roof (~211 GB/s)"),
        "Dense Q8/Q5K WMMA (128x256)":  (dense_q8_tflops, dense_q8_w_bytes_gb + dense_q8_io_gb, ARCH.wmma_f16_tflops, ARCH.dram_read_gbs, "BK=64 4x4/w zero-spill + v_cvt_pkrtz"),
        "Dense Act Pre-Pack (FP16)":    (0.0,            pack_act_gb,     ARCH.valu_fma_tflops, ARCH.dram_copy_gbs, "2-entry LRU cache + HC dual-write X16"),
        "HC Up + Pre-Gated WMMA":       (hc_up_tflops,   hc_up_bytes_gb,  ARCH.wmma_f16_tflops, ARCH.mall_bw_gbs,   "Reads strip xn_f16 from MALL + dual-write X16"),
        "HC Down-Inject WMMA":          (hc_dn_tflops,   hc_dn_bytes_gb,  ARCH.wmma_f16_tflops, ARCH.mall_bw_gbs,   "64x272 2x4/w reads strip xn_f16 from MALL"),
        "Shared Expert SwiGLU WMMA":    (shexp_tflops,   shexp_bytes_gb,  ARCH.wmma_f16_tflops, ARCH.dram_read_gbs, "128x128 BK=64 MALL X16 zero-spill"),
        "QSA FlashAttn (Sparse+Dense)": (fa_tflops,      fa_bytes_gb,     ARCH.wmma_f16_tflops, ARCH.dram_read_gbs, "8w NTOK=16 + coalesced q_hi16 + dense causal"),
        "GDN Chunkwise MMA (30L)":      (gdn_tflops,     gdn_bytes_gb,    ARCH.wmma_f16_tflops, ARCH.dram_read_gbs, "C=32 dual-A 2x2 FP16 WMMA"),
        "HC Post+RMSNorm Strip (MALL)": (0.0,            hc_post_gb,      ARCH.valu_fma_tflops, ARCH.dram_copy_gbs, "Fused HC Post(NT)+RMSNorm -> strip xn_f16"),
        "HC Post Residual (hc=4)":      (0.0,            hc_post_gb,      ARCH.valu_fma_tflops, ARCH.dram_copy_gbs, "Unfused baseline HC Post"),
        "HC RMSNorm (8192 F32)":        (0.0,            hc_norm_gb,      ARCH.valu_fma_tflops, ARCH.dram_copy_gbs, "Unfused baseline HC RMSNorm"),
    }

    results = []
    for cname, data in sorted(cats.items(), key=lambda x: -x[1]["ms"]):
        ms = data["ms"]
        wgs_wgp, w_simd, lim = ARCH.wg_occupancy_per_wgp(data["vgpr"], data["lds"], data["wg"])
        if cname in specs:
            tf, gb, c_roof, b_roof, note = specs[cname]
            t_comp_ms = (tf / c_roof) * 1e3 if tf > 0 else 0.0
            t_mem_ms = (gb / b_roof) * 1e3 if gb > 0 else 0.0
            floor_ms = max(t_comp_ms, t_mem_ms)
            bound = "WMMA" if t_comp_ms >= t_mem_ms else "DRAM"
            ach_tf = (tf / (ms * 1e-3)) if tf > 0 else 0.0
            ach_gb = (gb / (ms * 1e-3)) if gb > 0 else 0.0
            pct_roof = 100.0 * floor_ms / ms if ms > 0 else 0.0
            headroom_ms = max(0.0, ms - floor_ms * 1.25) # vs realistic 80% roofline target
        else:
            tf = gb = floor_ms = ach_tf = ach_gb = pct_roof = headroom_ms = 0.0
            bound = "Mixed"
            note = ""
        results.append({
            "category": cname,
            "ms": ms,
            "pct_gpu": 100.0 * ms / busy_ms,
            "calls": data["n"],
            "vgpr": data["vgpr"],
            "lds_kb": data["lds"] / 1024.0,
            "spill": data["spill"],
            "occ": f"{wgs_wgp}wg/{w_simd}w({lim})",
            "tflops": tf,
            "bytes_gb": gb,
            "floor_ms": floor_ms,
            "bound": bound,
            "ach_tflops": ach_tf,
            "ach_gbs": ach_gb,
            "pct_roof": pct_roof,
            "headroom_ms": headroom_ms,
            "note": note,
        })
    return results, span_ms, busy_ms


def print_architecture_summary(arch: RDNA35Arch = ARCH):
    print("=" * 112)
    print(f"RDNA 3.5 MICROARCHITECTURAL ROOFLINE MODEL — {arch.name}")
    print("=" * 112)
    print(f"Topology [Official ISA]  : {arch.num_wgp} WGPs | {arch.num_cu} CUs | {arch.num_simd32} SIMD32s | Wave32")
    print(f"VGPR File [Feature1_5x]  : {arch.vgpr_file_kb_per_simd} KiB/SIMD32 ({arch.vgpr_slots_per_simd} slots, gran={arch.vgpr_alloc_granularity}, max={arch.vgpr_max_per_thread})")
    cliffs = [(v, arch.vgpr_occupancy_waves_per_simd(v)) for v in (96, 120, 144, 168, 192, 216, 240, 256)]
    print("VGPR Occupancy Cliffs    : " + " | ".join(f"<={v}:{w}w" for v, w in cliffs))
    print(f"LDS [Official ISA]       : {arch.lds_bytes_per_wgp//1024} KiB/WGP (64 KiB/WG cap, 2x32 banks) | Measured: {arch.lds_bw_gbs:.0f} GB/s (0-conf)")
    print(f"Compute Roofs [Measured] : FP16 WMMA={arch.wmma_f16_tflops:.2f} TF/s | BF16={arch.wmma_bf16_tflops:.2f} TF/s | IU8={arch.wmma_iu8_tops:.2f} TOP/s | IU4={arch.wmma_iu4_tops:.2f} TOP/s")
    print(f"                           VALU dot4={arch.valu_dot4_tops:.2f} TOP/s | FP32 FMA={arch.valu_fma_tflops:.2f} TF/s | VOPD dual={arch.valu_vopd_tflops:.1f} TF/s")
    print(f"Memory Roofs  [Measured] : L2(2MiB)={arch.l2_bw_gbs:.0f} GB/s | MALL(32MiB)={arch.mall_bw_gbs:.0f} GB/s | DRAM-R={arch.dram_read_gbs:.1f} GB/s | DRAM-RW={arch.dram_copy_gbs:.1f} GB/s")
    print(f"Ridge Points (FP16 WMMA) : DRAM={arch.ridge_point(arch.wmma_f16_tflops, arch.dram_read_gbs):.1f} | MALL={arch.ridge_point(arch.wmma_f16_tflops, arch.mall_bw_gbs):.1f} | L2={arch.ridge_point(arch.wmma_f16_tflops, arch.l2_bw_gbs):.1f} | LDS={arch.ridge_point(arch.wmma_f16_tflops, arch.lds_bw_gbs):.1f} FLOP/B")
    print("WMMA+LDS Co-Issue Curve  : " + " | ".join(f"{x:.0f} b128/WMMA -> {y:.1f} TF/s ({100*y/arch.wmma_f16_tflops:.0f}%)" for x, y in arch.wmma_lds_curve))
    print()


def print_schedule_study():
    print("=" * 112)
    print("RDNA 3.5 INSTRUCTION-SCHEDULING DESIGN SPACE STUDY (How to Reach Roofline)")
    print("=" * 112)
    configs = [
        # Current kernels
        GEMMScheduleConfig("CURRENT: mmq.cu MoE Q5_K Down (J=128)", 128, 128, 128, 2, 4, "iu8", 0.69, 1.125, False, False, 140, 260, barriers_per_slab=4, extra_vgprs=40),
        GEMMScheduleConfig("CURRENT: mmq.cu MoE Q4_K G+U (J=64)",    64, 128, 128, 2, 2, "iu8", 0.56, 1.125, False, False, 160, 260, barriers_per_slab=4, extra_vgprs=40),
        GEMMScheduleConfig("CURRENT: wmma_128x256 Q8_0 (spill=16B)", 128, 256, 64, 2, 4, "f16", 1.0625, 2.0, False, True, 240, 0, act_in_mall=True, extra_vgprs=44, spill_bytes=16),
        # Proposed roofline-aligned designs
        GEMMScheduleConfig("NEW: MoE FP16-WMMA Q4K/Q5K G+U (64x128x64)", 64, 128, 64, 2, 4, "f16", 0.60, 2.0, True, True, 55, 0, act_in_mall=True, extra_vgprs=24),
        GEMMScheduleConfig("NEW: MoE FP16-WMMA Q5K/Q6K Down (64x128x64)", 64, 128, 64, 2, 4, "f16", 0.70, 2.0, True, True, 65, 0, act_in_mall=True, extra_vgprs=24),
        GEMMScheduleConfig("NEW: Dense Q8_0 FP16-WMMA (128x256x32 2-buf)", 128, 256, 32, 2, 4, "f16", 1.0625, 2.0, True, True, 90, 0, act_in_mall=True, extra_vgprs=20),
        GEMMScheduleConfig("NEW: Dense Q8_0 IU8-WMMA (128x256x64 2-buf)", 128, 256, 64, 2, 4, "iu8", 1.0625, 1.0625, True, True, 16, 128, act_in_mall=True, extra_vgprs=24),
    ]
    hdr = f"{'Kernel Schedule Design':<44} {'Tile':<22} {'LDS':>5} {'VGPR':>4} {'Occ':>7} {'b128/W':>6} {'PredTF':>7} {'%Roof':>6}"
    print(hdr)
    print("-" * len(hdr))
    for c in configs:
        r = analyze_gemm_schedule(c)
        sp = "!" if r["spill_risk"] else " "
        print(f"{r['name']:<44} {r['tile']:<22} {r['lds_kb']:4.1f}K {r['vgpr_est']:3d}{sp} {r['wgs_per_wgp']}g/{r['waves_per_simd']}w {r['ds_b128_per_wmma']:6.2f} {r['pred_tflops']:6.1f}  {r['pct_roof']:5.1f}%")
    print()


def print_roofline_audit(results: List[Dict], span_ms: float, busy_ms: float, n_tokens: int):
    print("=" * 124)
    print(f"QWEN4-35B-A3B 20K PREFILL ROOFLINE AUDIT ({n_tokens} tokens | GPU Busy={busy_ms:.1f} ms | Span={span_ms:.1f} ms | Est={n_tokens/(busy_ms/1e3):.1f} tok/s)")
    print(f"Target: 2,500+ tok/s => <= {n_tokens/2500.0*1e3:.0f} ms (Required reduction >= {busy_ms - n_tokens/2500.0*1e3:.0f} ms)")
    print("=" * 124)
    hdr = f"{'Kernel Family':<30} {'Meas':>7} {'%GPU':>5} {'Floor':>7} {'%Rf':>5} {'Bnd':>5} {'AchTF':>6} {'AchGB':>6} {'VGPR':>4} {'LDS':>5} {'SPL':>3} {'Occ':<14} {'Diagnosis'}"
    print(hdr)
    print("-" * len(hdr))
    tot_headroom = 0.0
    for r in results:
        if r["ms"] < 40.0 and r["category"] != "Other Misc Kernels":
            continue
        tot_headroom += r["headroom_ms"]
        print(f"{r['category']:<30} {r['ms']:7.1f} {r['pct_gpu']:5.1f} {r['floor_ms']:7.1f} {r['pct_roof']:5.1f} {r['bound']:>5} "
              f"{r['ach_tflops']:6.1f} {r['ach_gbs']:6.0f} {r['vgpr']:4d} {r['lds_kb']:4.1f}K {r['spill']:3d} {r['occ']:<14} {r['note']}")
    print("-" * len(hdr))
    print(f"Total Realistic Headroom (vs 80% Roofline per family): ~{tot_headroom:.0f} ms -> Projected: {busy_ms - tot_headroom:.0f} ms ({n_tokens/((busy_ms - tot_headroom)/1e3):.0f} tok/s)")


def main():
    ap = argparse.ArgumentParser(description="RDNA 3.5 Roofline & Instruction-Scheduling Estimator")
    ap.add_argument("--db", type=str, default="/tmp/qwen4_ptq/ab_hybrid/rocprof_hybrid_q4km_mxfp4/trace/chihmin-desktop/1542820_results.db")
    ap.add_argument("--slice", type=str, default="5353:17539")
    ap.add_argument("--tokens", type=int, default=20012)
    ap.add_argument("--json-out", type=str, default="")
    args = ap.parse_args()

    print_architecture_summary()
    print_schedule_study()
    results, span_ms, busy_ms = build_qwen4_prefill_roofline_table(args.db, args.slice, args.tokens)
    print_roofline_audit(results, span_ms, busy_ms, args.tokens)

    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump({"span_ms": span_ms, "busy_ms": busy_ms, "results": results}, f, indent=2)


if __name__ == "__main__":
    main()
