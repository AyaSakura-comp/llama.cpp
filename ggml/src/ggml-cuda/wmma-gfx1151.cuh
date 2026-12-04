#pragma once

#include "common.cuh"

bool ggml_cuda_gfx1151_wmma_enabled();

// Returns true if handled on RDNA 3.5 WMMA (Q8_0, Q5_K, BF16, F32 dense matmuls for prefill M >= 64).
bool ggml_cuda_gfx1151_wmma_mul_mat(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst,
        float out_scale = 1.0f,
        const ggml_tensor * sigmoid_gate = nullptr);

// Fused dual-projection SwiGLU: dst = silu(gate @ x) * (up @ x) for dense Q8_0 / Q5_K weights (M >= 64).
bool ggml_cuda_gfx1151_wmma_mul_mat_swiglu(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0_up,
        const ggml_tensor * src0_gate,
        const ggml_tensor * src1,
        ggml_tensor * dst);

// Stream-sharded Hyper-Connection pre-mix fusion (M >= 32):
//   lo = apply_silu ? silu(lo_in) : lo_in       [n_lo, M]
//   gate = w_up @ lo                            [n_embd * 4, M] (kept in WMMA registers, never written to DRAM)
//   dst[e, m] = scale * sum_{c=0..3} xn[e, c, m] * sigmoid(gate[e + c*n_embd, m])
bool ggml_cuda_gfx1151_wmma_hc_up_pre_gated(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w_up,
        const ggml_tensor * lo_in,
        const ggml_tensor * xn_3d,
        ggml_tensor * dst,
        float scale,
        bool apply_silu_in);
