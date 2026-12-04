#include "common.cuh"
#include "dsv4-hc.cuh"
#include <cstdint>

static __device__ __forceinline__ float dsv4_fast_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// Vectorized float4 hc=4 pre kernel: 2D grid (n_embd4, n_tokens), zero 64-bit div/mod
template <bool gated>
__launch_bounds__(256, 2)
static __global__ void dsv4_hc_pre_f32_hc4_vec4(
        const float4 * __restrict__ x,
        const float  * __restrict__ weights,
        float4       * __restrict__ dst,
        const int64_t n_embd4,
        const int64_t sx1_v4,
        const int64_t sx2_v4,
        const int64_t sw0,
        const int64_t sw1,
        const int64_t sw2,
        const int64_t sd1_v4,
        const float   scale) {
    const int64_t i4 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t it = blockIdx.y;
    if (i4 >= n_embd4) {
        return;
    }

    const float4 * xb = x + it * sx2_v4 + i4;
    const float4 x0 = xb[0];
    const float4 x1 = xb[sx1_v4];
    const float4 x2 = xb[2 * sx1_v4];
    const float4 x3 = xb[3 * sx1_v4];

    float4 acc;
    if constexpr (gated) {
        const float4 * wb = (const float4 *) (weights + it * sw2) + i4;
        const int64_t sw1_v4 = sw1 >> 2;
        const float4 w0 = wb[0];
        const float4 w1 = wb[sw1_v4];
        const float4 w2 = wb[2 * sw1_v4];
        const float4 w3 = wb[3 * sw1_v4];
        acc.x = scale * (x0.x * dsv4_fast_sigmoid(w0.x) + x1.x * dsv4_fast_sigmoid(w1.x) +
                         x2.x * dsv4_fast_sigmoid(w2.x) + x3.x * dsv4_fast_sigmoid(w3.x));
        acc.y = scale * (x0.y * dsv4_fast_sigmoid(w0.y) + x1.y * dsv4_fast_sigmoid(w1.y) +
                         x2.y * dsv4_fast_sigmoid(w2.y) + x3.y * dsv4_fast_sigmoid(w3.y));
        acc.z = scale * (x0.z * dsv4_fast_sigmoid(w0.z) + x1.z * dsv4_fast_sigmoid(w1.z) +
                         x2.z * dsv4_fast_sigmoid(w2.z) + x3.z * dsv4_fast_sigmoid(w3.z));
        acc.w = scale * (x0.w * dsv4_fast_sigmoid(w0.w) + x1.w * dsv4_fast_sigmoid(w1.w) +
                         x2.w * dsv4_fast_sigmoid(w2.w) + x3.w * dsv4_fast_sigmoid(w3.w));
    } else {
        const float * wt = weights + it * sw1;
        const float w0 = scale * wt[0];
        const float w1 = scale * wt[sw0];
        const float w2 = scale * wt[2 * sw0];
        const float w3 = scale * wt[3 * sw0];
        acc.x = fmaf(x3.x, w3, fmaf(x2.x, w2, fmaf(x1.x, w1, x0.x * w0)));
        acc.y = fmaf(x3.y, w3, fmaf(x2.y, w2, fmaf(x1.y, w1, x0.y * w0)));
        acc.z = fmaf(x3.z, w3, fmaf(x2.z, w2, fmaf(x1.z, w1, x0.z * w0)));
        acc.w = fmaf(x3.w, w3, fmaf(x2.w, w2, fmaf(x1.w, w1, x0.w * w0)));
    }

    dst[it * sd1_v4 + i4] = acc;
}

// Vectorized float4 hc=4 post kernel: loads x ONCE and residual[0..3] ONCE, writes all 4 streams in 1 pass!
template <bool has_comb, bool gated>
__launch_bounds__(256, 2)
static __global__ void dsv4_hc_post_f32_hc4_vec4(
        const float4 * __restrict__ x,
        const float4 * __restrict__ residual,
        const float  * __restrict__ post,
        const float  * __restrict__ comb,
        float4       * __restrict__ dst,
        const int64_t n_embd4,
        const int64_t sx1_v4,
        const int64_t sr1_v4,
        const int64_t sr2_v4,
        const int64_t sp0,
        const int64_t sp1,
        const int64_t sc0,
        const int64_t sc1,
        const int64_t sc2,
        const int64_t sd1_v4,
        const int64_t sd2_v4,
        const float   gate_scale_in,
        const float   gate_scale_out) {
    const int64_t i4 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t it = blockIdx.y;
    if (i4 >= n_embd4) {
        return;
    }

    // Uniform per token -> SGPR loads + computed once per wave!
    float p[4];
#pragma unroll
    for (int idst = 0; idst < 4; ++idst) {
        float pv = post[idst * sp0 + it * sp1];
        if constexpr (gated) {
            pv = gate_scale_out * dsv4_fast_sigmoid(gate_scale_in * pv);
        }
        p[idst] = pv;
    }

    const float4 xv = x[it * sx1_v4 + i4];
    const float4 * rb = residual + it * sr2_v4 + i4;
    const float4 r0 = rb[0];
    const float4 r1 = rb[sr1_v4];
    const float4 r2 = rb[2 * sr1_v4];
    const float4 r3 = rb[3 * sr1_v4];

    float4 * db = dst + it * sd2_v4 + i4;

    if constexpr (has_comb) {
        const float * ct = comb + it * sc2;
#pragma unroll
        for (int idst = 0; idst < 4; ++idst) {
            const float c0 = ct[idst * sc0 + 0 * sc1];
            const float c1 = ct[idst * sc0 + 1 * sc1];
            const float c2 = ct[idst * sc0 + 2 * sc1];
            const float c3 = ct[idst * sc0 + 3 * sc1];
            const float pd = p[idst];
            float4 out;
            out.x = fmaf(r3.x, c3, fmaf(r2.x, c2, fmaf(r1.x, c1, fmaf(r0.x, c0, xv.x * pd))));
            out.y = fmaf(r3.y, c3, fmaf(r2.y, c2, fmaf(r1.y, c1, fmaf(r0.y, c0, xv.y * pd))));
            out.z = fmaf(r3.z, c3, fmaf(r2.z, c2, fmaf(r1.z, c1, fmaf(r0.z, c0, xv.z * pd))));
            out.w = fmaf(r3.w, c3, fmaf(r2.w, c2, fmaf(r1.w, c1, fmaf(r0.w, c0, xv.w * pd))));
            db[idst * sd1_v4] = out;
        }
    } else {
        const float4 r[4] = { r0, r1, r2, r3 };
#pragma unroll
        for (int idst = 0; idst < 4; ++idst) {
            const float pd = p[idst];
            float4 out;
            out.x = fmaf(xv.x, pd, r[idst].x);
            out.y = fmaf(xv.y, pd, r[idst].y);
            out.z = fmaf(xv.z, pd, r[idst].z);
            out.w = fmaf(xv.w, pd, r[idst].w);
            db[idst * sd1_v4] = out;
        }
    }
}


static constexpr int DSV4_HC = 4;


static __device__ void dsv4_hc_comb_norm_cols(float * comb, float eps) {
    for (int idst = 0; idst < DSV4_HC; ++idst) {
        float sum = eps;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __device__ void dsv4_hc_comb_norm_rows(float * comb, float eps) {
    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float sum = eps;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __global__ void dsv4_hc_comb_f32(
        const float * mixes,
        const float * scale,
        const float * base,
        float * dst,
        int64_t n_tokens,
        int64_t sm0,
        int64_t sm1,
        int64_t ss0,
        int64_t sb0,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float eps,
        int32_t n_iter) {
    constexpr int comb_offset = 2*DSV4_HC;

    ggml_cuda_pdl_lc();
    const int64_t it = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;

    if (it >= n_tokens) {
        return;
    }

    ggml_cuda_pdl_sync();

    const float scale_comb = scale[2*ss0];
    float comb[DSV4_HC*DSV4_HC];

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float max = -INFINITY;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = mixes[(comb_offset + idx)*sm0 + it*sm1] * scale_comb + base[(comb_offset + idx)*sb0];
            comb[idx] = v;
            max = fmaxf(max, v);
        }

        float sum = 0.0f;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = expf(comb[idx] - max);
            comb[idx] = v;
            sum += v;
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            comb[idx] = comb[idx] * inv_sum + eps;
        }
    }

    dsv4_hc_comb_norm_cols(comb, eps);
    for (int32_t i = 1; i < n_iter; ++i) {
        dsv4_hc_comb_norm_rows(comb, eps);
        dsv4_hc_comb_norm_cols(comb, eps);
    }

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            dst[idst*sd0 + isrc*sd1 + it*sd2] = comb[idx];
        }
    }
}

template <bool gated>
static __global__ void dsv4_hc_pre_f32(
        const float * x,
        const float * weights,
        float * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sx2,
        int64_t sw0,
        int64_t sw1,
        int64_t sw2,
        int64_t sd0,
        int64_t sd1,
        float   scale) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0 = ir % n_embd;
    const int64_t it = ir / n_embd;

    float sum = 0.0f;
    for (int64_t ih = 0; ih < hc; ++ih) {
        const float xv = x[i0*sx0 + ih*sx1 + it*sx2];
        float wv;
        if constexpr (gated) {
            wv = 1.0f / (1.0f + expf(-weights[i0*sw0 + ih*sw1 + it*sw2]));
        } else {
            wv = weights[ih*sw0 + it*sw1];
        }
        sum += xv * wv;
    }

    dst[i0*sd0 + it*sd1] = scale * sum;
}

// gated: post = gate_scale_out*sigmoid(gate_scale_in*post), the fused SCALE -> SIGMOID -> SCALE chain of qwen4exp
template <bool has_comb, bool gated>
static __global__ void dsv4_hc_post_f32(
        const float * x,
        const float * residual,
        const float * post,
        const float * comb,
        float * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sr0,
        int64_t sr1,
        int64_t sr2,
        int64_t sp0,
        int64_t sp1,
        int64_t sc0,
        int64_t sc1,
        int64_t sc2,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float gate_scale_in,
        float gate_scale_out) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * hc * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0   = ir % n_embd;
    const int64_t idst = (ir / n_embd) % hc;
    const int64_t it   = ir / (n_embd * hc);

    float p = post[idst*sp0 + it*sp1];
    if constexpr (gated) {
        p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));
    }

    float sum = x[i0*sx0 + it*sx1] * p;
    if constexpr (has_comb) {
        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            sum += residual[i0*sr0 + isrc*sr1 + it*sr2] * comb[idst*sc0 + isrc*sc1 + it*sc2];
        }
    } else {
        sum += residual[i0*sr0 + idst*sr1 + it*sr2];
    }

    dst[i0*sd0 + idst*sd1 + it*sd2] = sum;
}

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * mixes = dst->src[0];
    const ggml_tensor * scale = dst->src[1];
    const ggml_tensor * base  = dst->src[2];

    GGML_ASSERT(mixes->type == GGML_TYPE_F32);
    GGML_ASSERT(scale->type == GGML_TYPE_F32);
    GGML_ASSERT(base->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    constexpr int64_t hc_mix_dim = (2 + DSV4_HC)*DSV4_HC;

    GGML_ASSERT(mixes->ne[0] == hc_mix_dim);
    GGML_ASSERT(dst->ne[0] == DSV4_HC);
    GGML_ASSERT(dst->ne[1] == DSV4_HC);
    GGML_ASSERT(dst->ne[2] == mixes->ne[1]);
    GGML_ASSERT(scale->ne[0] >= 3);
    GGML_ASSERT(base->ne[0] == hc_mix_dim);

    GGML_TENSOR_LOCALS(size_t, nbm, mixes, nb);
    GGML_TENSOR_LOCALS(size_t, nbs, scale, nb);
    GGML_TENSOR_LOCALS(size_t, nbb, base,  nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,   nb);

    const int64_t n_tokens = mixes->ne[1];
    const float eps = ggml_get_op_params_f32(dst, 0);
    const int32_t n_iter = ggml_get_op_params_i32(dst, 1);

    const int block_size = 256;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((n_tokens + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(dsv4_hc_comb_f32, launch_params,
            (const float *) mixes->data, (const float *) scale->data, (const float *) base->data, (float *) dst->data,
            n_tokens,
            nbm0 / sizeof(float), nbm1 / sizeof(float),
            nbs0 / sizeof(float),
            nbb0 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
            eps, n_iter);
}

void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x       = dst->src[0];
    const ggml_tensor * weights = dst->src[1];

    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    GGML_TENSOR_LOCALS(size_t, nbx, x,       nb);
    GGML_TENSOR_LOCALS(size_t, nbw, weights, nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,     nb);

    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];

    const float scale = ggml_get_op_params_f32(dst, 0);
    const bool  gated = ggml_get_op_params_i32(dst, 1) != 0;

    const int64_t sx0 = nbx0 / sizeof(float), sx1 = nbx1 / sizeof(float), sx2 = nbx2 / sizeof(float);
    const int64_t sw0 = nbw0 / sizeof(float), sw1 = nbw1 / sizeof(float), sw2 = nbw2 / sizeof(float);
    const int64_t sd0 = nbd0 / sizeof(float), sd1 = nbd1 / sizeof(float);

    const bool vec4_ok = (hc == 4) && (n_embd % 4 == 0) &&
                         (sx0 == 1) && (sd0 == 1) &&
                         (sx1 % 4 == 0) && (sx2 % 4 == 0) && (sd1 % 4 == 0) &&
                         (((uintptr_t) x->data % 16) == 0) && (((uintptr_t) dst->data % 16) == 0) &&
                         (!gated || ((sw0 == 1) && (sw1 % 4 == 0) && (sw2 % 4 == 0) && (((uintptr_t) weights->data % 16) == 0)));

    if (vec4_ok) {
        const int64_t n_embd4 = n_embd >> 2;
        const int block_size = (n_tokens <= 8 && n_embd4 >= 128) ? 64 : 256;
        const dim3 block_dims(block_size, 1, 1);
        const dim3 grid_dims((n_embd4 + block_size - 1) / block_size, n_tokens, 1);
        if (gated) {
            dsv4_hc_pre_f32_hc4_vec4<true><<<grid_dims, block_dims, 0, ctx.stream()>>>(
                (const float4 *) x->data, (const float *) weights->data, (float4 *) dst->data,
                n_embd4, sx1 >> 2, sx2 >> 2, sw0, sw1, sw2, sd1 >> 2, scale);
        } else {
            dsv4_hc_pre_f32_hc4_vec4<false><<<grid_dims, block_dims, 0, ctx.stream()>>>(
                (const float4 *) x->data, (const float *) weights->data, (float4 *) dst->data,
                n_embd4, sx1 >> 2, sx2 >> 2, sw0, sw1, sw2, sd1 >> 2, scale);
        }
        return;
    }

    const int block_size = 256;
    const int64_t nr = n_embd * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    auto kernel = gated ? dsv4_hc_pre_f32<true> : dsv4_hc_pre_f32<false>;
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const float *) x->data, (const float *) weights->data, (float *) dst->data,
            n_embd, hc, n_tokens,
            sx0, sx1, sx2,
            sw0, sw1, sw2,
            sd0, sd1,
            scale);
}

void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out) {
    const ggml_tensor * x        = dst->src[0];
    const ggml_tensor * residual = dst->src[1];
    const ggml_tensor * comb     = dst->src[3];

    // when fused, read the raw post weights from before SCALE -> SIGMOID -> SCALE or SIGMOID -> SCALE
    const bool          gated = gate_scale_in != nullptr;
    const ggml_tensor * post  = gated ? gate_scale_in->src[0] : dst->src[2];

    const float gate_in  = (gated && gate_scale_in->op == GGML_OP_SCALE) ? ggml_get_op_params_f32(gate_scale_in, 0) : 1.0f;
    const float gate_out = gated ? ggml_get_op_params_f32(gate_scale_out, 0) : 1.0f;

    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(residual->type == GGML_TYPE_F32);
    GGML_ASSERT(post->type == GGML_TYPE_F32);
    GGML_ASSERT(comb == nullptr || comb->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    GGML_TENSOR_LOCALS(size_t, nbx, x,        nb);
    GGML_TENSOR_LOCALS(size_t, nbr, residual, nb);
    GGML_TENSOR_LOCALS(size_t, nbp, post,     nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,      nb);

    const size_t nbc0 = comb ? comb->nb[0] : 0;
    const size_t nbc1 = comb ? comb->nb[1] : 0;
    const size_t nbc2 = comb ? comb->nb[2] : 0;

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];

    const int64_t sx0 = nbx0 / sizeof(float), sx1 = nbx1 / sizeof(float);
    const int64_t sr0 = nbr0 / sizeof(float), sr1 = nbr1 / sizeof(float), sr2 = nbr2 / sizeof(float);
    const int64_t sp0 = nbp0 / sizeof(float), sp1 = nbp1 / sizeof(float);
    const int64_t sc0 = nbc0 / sizeof(float), sc1 = nbc1 / sizeof(float), sc2 = nbc2 / sizeof(float);
    const int64_t sd0 = nbd0 / sizeof(float), sd1 = nbd1 / sizeof(float), sd2 = nbd2 / sizeof(float);

    const bool vec4_ok = (hc == 4) && (n_embd % 4 == 0) &&
                         (sx0 == 1) && (sr0 == 1) && (sd0 == 1) &&
                         (sx1 % 4 == 0) && (sr1 % 4 == 0) && (sr2 % 4 == 0) &&
                         (sd1 % 4 == 0) && (sd2 % 4 == 0) &&
                         (((uintptr_t) x->data % 16) == 0) &&
                         (((uintptr_t) residual->data % 16) == 0) &&
                         (((uintptr_t) dst->data % 16) == 0);

    if (vec4_ok) {
        const int64_t n_embd4 = n_embd >> 2;
        const int block_size = (n_tokens <= 8 && n_embd4 >= 128) ? 64 : 256;
        const dim3 block_dims(block_size, 1, 1);
        const dim3 grid_dims((n_embd4 + block_size - 1) / block_size, n_tokens, 1);
        auto k = comb ? (gated ? dsv4_hc_post_f32_hc4_vec4<true,  true> : dsv4_hc_post_f32_hc4_vec4<true,  false>)
                      : (gated ? dsv4_hc_post_f32_hc4_vec4<false, true> : dsv4_hc_post_f32_hc4_vec4<false, false>);
        k<<<grid_dims, block_dims, 0, ctx.stream()>>>(
            (const float4 *) x->data, (const float4 *) residual->data,
            (const float *) post->data, comb ? (const float *) comb->data : nullptr, (float4 *) dst->data,
            n_embd4, sx1 >> 2, sr1 >> 2, sr2 >> 2,
            sp0, sp1, sc0, sc1, sc2, sd1 >> 2, sd2 >> 2,
            gate_in, gate_out);
        return;
    }

    const int block_size = 256;
    const int64_t nr = n_embd * hc * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    auto kernel = comb ? (gated ? dsv4_hc_post_f32<true,  true> : dsv4_hc_post_f32<true,  false>)
                       : (gated ? dsv4_hc_post_f32<false, true> : dsv4_hc_post_f32<false, false>);
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const float *) x->data, (const float *) residual->data,
            (const float *) post->data, comb ? (const float *) comb->data : nullptr, (float *) dst->data,
            n_embd, hc, n_tokens,
            sx0, sx1,
            sr0, sr1, sr2,
            sp0, sp1,
            sc0, sc1, sc2,
            sd0, sd1, sd2,
            gate_in, gate_out);
}
