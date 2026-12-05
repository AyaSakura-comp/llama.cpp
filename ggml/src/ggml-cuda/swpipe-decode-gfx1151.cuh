#pragma once

#include "common.cuh"

// Returns true when RDNA 3.5 (gfx1151) software-pipelined decode kernels are enabled.
// Set LLAMA_DISABLE_GFX1151_SWPIPE=1 for instant zero-rebuild A/B fallback.
bool ggml_cuda_gfx1151_swpipe_enabled();

// Dense quantized decode matmul (M = 1..8) with RDNA 3.5 Wave32 LDS Q8_1 caching,
// 2-stage register software pipelining (__builtin_amdgcn_sched_barrier), and
// non-temporal streaming loads (slc dlc) on large matrices (>= 4 MiB) to preserve
// 32 MiB MALL & 2 MiB GL2 cache residency.
// Supports GGML_TYPE_Q8_0, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_MXFP4,
// GGML_TYPE_Q4_0, and GGML_TYPE_IQ4_NL, optional epilogue scale, and optional
// pre-matmul sigmoid(gate) multiplication.
bool ggml_cuda_gfx1151_swpipe_mul_mat(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst,
        float out_scale = 1.0f,
        const ggml_tensor * sigmoid_gate = nullptr);

// Fused dual-projection Dense Gate + Up + SwiGLU decode kernel (M = 1..8)
// for shared experts (Q8_0 / Q5_K).
bool ggml_cuda_gfx1151_swpipe_mul_mat_swiglu(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0_up,
        const ggml_tensor * src0_gate,
        const ggml_tensor * src1,
        ggml_tensor * dst);

// Full 20-node (or 4-node) Fused SW-Pipelined MoE Decode Engine (T = 1..8):
//   1. Fused src1 -> Q8_1 quantization + GPU Active-Expert Deduplication Table (U <= 8*T)
//      with pre-multiplied router_weight * expert_scale and Hot-Expert priority ordering.
//   2. 16-step flattened 2-stage Register-Double-Buffered Gate + Up + SwiGLU + In-Register
//      Q8_1 Quantizer (eliminating separate quantize_row_q8_1 launch & F32 intermediate),
//      using a Contiguous Interleaved [Gate_row | Up_row] Hot-Expert MALL Arena (temporal)
//      for top structural experts and slc/dlc non-temporal streaming loads for cold tail experts,
//      plus tail L2 prefetch of active Down expert headers.
//   3. Cross-Expert 2-stage Register-Double-Buffered Down + Router Scale + Reduction
//      with all active glu_q8_1 vectors cached in LDS.
bool ggml_cuda_gfx1151_swpipe_moe_glu_down(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w_up,
        const ggml_tensor * w_gate,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        ggml_tensor * glu,
        const ggml_tensor * w_down,
        ggml_tensor * down,
        const ggml_tensor * weights = nullptr,
        const ggml_tensor * expert_scale = nullptr,
        ggml_tensor * dst_reduced = nullptr);

// Standalone 3-node Fused MoE Gate + Up + SwiGLU (T = 1..8) when Down is not fused
// (e.g. test-backend-ops or custom MoE graphs).
bool ggml_cuda_gfx1151_swpipe_moe_gate_up_swiglu(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w_up,
        const ggml_tensor * w_gate,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        ggml_tensor * glu);
