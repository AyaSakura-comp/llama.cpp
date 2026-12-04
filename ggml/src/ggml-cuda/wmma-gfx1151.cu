#include "wmma-gfx1151.cuh"
#include "ggml-cuda.h"
#include "ggml-backend-impl.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

bool ggml_cuda_gfx1151_wmma_enabled() {
#if defined(GGML_USE_HIP)
    static const bool enabled = []() {
        const char * env = std::getenv("LLAMA_DISABLE_GFX1151_WMMA");
        return !(env && env[0] != '\0' && env[0] != '0');
    }();
    if (!enabled) {
        return false;
    }
    const int dev = ggml_cuda_get_device();
    const int cc  = ggml_cuda_info().devices[dev].cc;
    return GGML_CUDA_CC_IS_RDNA3_5(cc);
#else
    return false;
#endif
}

#if defined(GGML_USE_HIP)

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__)
#define GFX1151_WMMA_DEV 1
#else
#define GFX1151_WMMA_DEV 0
#endif

namespace wmma1151 {

enum ActMode {
    ACT_F32    = 0,
    ACT_BF16   = 1,
    ACT_SIGMUL = 2, // X[m, k] * sigmoid(G[m, k])
    ACT_SILU   = 3, // silu(X[m, k])
};

#if GFX1151_WMMA_DEV
typedef _Float16 h16  __attribute__((ext_vector_type(16)));
typedef __bf16   hb16 __attribute__((ext_vector_type(16)));
typedef float    f8   __attribute__((ext_vector_type(8)));

static __device__ __forceinline__ f8 wmma_f16(h16 a, h16 b, f8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}

static __device__ __forceinline__ f8 wmma_bf16(hb16 a, hb16 b, f8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
}

static __device__ __forceinline__ h16 load_h16(const _Float16 * p) {
    const uint4 a = *reinterpret_cast<const uint4 *>(p);
    const uint4 b = *reinterpret_cast<const uint4 *>(p + 8);
    const uint32_t w[8] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
    return __builtin_bit_cast(h16, w);
}

static __device__ __forceinline__ hb16 load_hb16(const uint16_t * p) {
    const uint4 a = *reinterpret_cast<const uint4 *>(p);
    const uint4 b = *reinterpret_cast<const uint4 *>(p + 8);
    const uint32_t w[8] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
    return __builtin_bit_cast(hb16, w);
}

static __device__ __forceinline__ _Float16 f32_to_f16_sat(float x) {
    return (_Float16) (isnan(x) ? x : fminf(fmaxf(x, -65504.0f), 65504.0f));
}

static __device__ __forceinline__ uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffU) <= 0x7f800000U) {
        u += 0x7fffU + ((u >> 16) & 1U);
    } else {
        u |= 0x00400000U;
    }
    return (uint16_t) (u >> 16);
}

static __device__ __forceinline__ float bf16_bits_to_f32(uint16_t b) {
    return __uint_as_float(((uint32_t) b) << 16);
}

static __device__ __forceinline__ float fast_silu(float x) {
    return x / (1.0f + __expf(-x));
}

static __device__ __forceinline__ float fast_sigm(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

static __device__ __forceinline__ float fp16_bits_to_f32(uint16_t h) {
    _Float16 v;
    __builtin_memcpy(&v, &h, 2);
    return (float) v;
}

static __device__ __forceinline__ uint32_t ld32_align2(const uint8_t * p) {
    if (((uintptr_t) p & 3U) == 0U) {
        return *reinterpret_cast<const uint32_t *>(p);
    }
    const uint32_t lo = *reinterpret_cast<const uint16_t *>(p);
    const uint32_t hi = *reinterpret_cast<const uint16_t *>(p + 2);
    return lo | (hi << 16);
}

struct RawQ8_0 {
    uint32_t w[9];
};

// Full 64-weight pair of Q8_0 blocks (68 bytes = 17 uint32_t words when 4B-aligned)
struct RawQ8_0_Pair {
    uint32_t w[17];
};

static __device__ __forceinline__ RawQ8_0_Pair load_raw_q8_0_pair_aligned4(const uint8_t * row_ptr, int slab64) {
    const uint32_t * bp = reinterpret_cast<const uint32_t *>(row_ptr + (size_t) slab64 * 68);
    RawQ8_0_Pair r;
#pragma unroll
    for (int i = 0; i < 17; ++i) {
        r.w[i] = bp[i];
    }
    return r;
}

static __device__ __forceinline__ void store_lds_q8_0_pair(const RawQ8_0_Pair & r, _Float16 * dst64) {
    const float d0 = fp16_bits_to_f32((uint16_t) (r.w[0] & 0xFFFFU));
    const float d1 = fp16_bits_to_f32((uint16_t) (r.w[8] >> 16));
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t w0 = (r.w[2 * i + 0] >> 16) | (r.w[2 * i + 1] << 16);
        const uint32_t w1 = (r.w[2 * i + 1] >> 16) | (r.w[2 * i + 2] << 16);
        _Float16 out[8] = {
            (_Float16) (d0 * (float) (int8_t) (w0 & 0xFFU)),
            (_Float16) (d0 * (float) (int8_t) ((w0 >> 8) & 0xFFU)),
            (_Float16) (d0 * (float) (int8_t) ((w0 >> 16) & 0xFFU)),
            (_Float16) (d0 * (float) (int8_t) ((w0 >> 24) & 0xFFU)),
            (_Float16) (d0 * (float) (int8_t) (w1 & 0xFFU)),
            (_Float16) (d0 * (float) (int8_t) ((w1 >> 8) & 0xFFU)),
            (_Float16) (d0 * (float) (int8_t) ((w1 >> 16) & 0xFFU)),
            (_Float16) (d0 * (float) (int8_t) ((w1 >> 24) & 0xFFU)),
        };
        *reinterpret_cast<uint4 *>(dst64 + 8 * i) = *reinterpret_cast<const uint4 *>(out);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t w0 = r.w[9 + 2 * i + 0];
        const uint32_t w1 = r.w[9 + 2 * i + 1];
        _Float16 out[8] = {
            (_Float16) (d1 * (float) (int8_t) (w0 & 0xFFU)),
            (_Float16) (d1 * (float) (int8_t) ((w0 >> 8) & 0xFFU)),
            (_Float16) (d1 * (float) (int8_t) ((w0 >> 16) & 0xFFU)),
            (_Float16) (d1 * (float) (int8_t) ((w0 >> 24) & 0xFFU)),
            (_Float16) (d1 * (float) (int8_t) (w1 & 0xFFU)),
            (_Float16) (d1 * (float) (int8_t) ((w1 >> 8) & 0xFFU)),
            (_Float16) (d1 * (float) (int8_t) ((w1 >> 16) & 0xFFU)),
            (_Float16) (d1 * (float) (int8_t) ((w1 >> 24) & 0xFFU)),
        };
        *reinterpret_cast<uint4 *>(dst64 + 32 + 8 * i) = *reinterpret_cast<const uint4 *>(out);
    }
}

static __device__ __forceinline__ RawQ8_0 load_raw_q8_0(const uint8_t * row_ptr, int k32) {
    const uint8_t * bp = row_ptr + (size_t) k32 * 34;
    RawQ8_0 r;
    if (((uintptr_t) bp & 3U) == 2U) {
        r.w[8] = *reinterpret_cast<const uint16_t *>(bp);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            r.w[i] = *reinterpret_cast<const uint32_t *>(bp + 2 + 4 * i);
        }
    } else {
        r.w[8] = *reinterpret_cast<const uint16_t *>(bp);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            r.w[i] = ld32_align2(bp + 2 + 4 * i);
        }
    }
    return r;
}

static __device__ __forceinline__ void store_lds_q8_0(const RawQ8_0 & r, _Float16 * dst32) {
    const float d = fp16_bits_to_f32((uint16_t) r.w[8]);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t w0 = r.w[2 * i + 0];
        const uint32_t w1 = r.w[2 * i + 1];
        _Float16 out[8];
        out[0] = (_Float16) (d * (float) (int8_t) (w0 & 0xFFU));
        out[1] = (_Float16) (d * (float) (int8_t) ((w0 >> 8) & 0xFFU));
        out[2] = (_Float16) (d * (float) (int8_t) ((w0 >> 16) & 0xFFU));
        out[3] = (_Float16) (d * (float) (int8_t) ((w0 >> 24) & 0xFFU));
        out[4] = (_Float16) (d * (float) (int8_t) (w1 & 0xFFU));
        out[5] = (_Float16) (d * (float) (int8_t) ((w1 >> 8) & 0xFFU));
        out[6] = (_Float16) (d * (float) (int8_t) ((w1 >> 16) & 0xFFU));
        out[7] = (_Float16) (d * (float) (int8_t) ((w1 >> 24) & 0xFFU));
        *reinterpret_cast<uint4 *>(dst32 + 8 * i) = *reinterpret_cast<const uint4 *>(out);
    }
}

struct RawQ5_K {
    uint32_t qs[8];
    uint32_t qh[8];
    uint32_t dm;
    uint32_t sc_ib;
};

static __device__ __forceinline__ RawQ5_K load_raw_q5_k(const uint8_t * row_ptr, int k32) {
    const int sb = k32 >> 3;
    const int ib = k32 & 7;
    const uint8_t * bp = row_ptr + (size_t) sb * 176;
    RawQ5_K r;
    const uint8_t * q = bp + 48 + 32 * (ib >> 1);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        r.qs[i] = ld32_align2(q + 4 * i);
        r.qh[i] = ld32_align2(bp + 16 + 4 * i);
    }
    r.dm = ld32_align2(bp);
    const uint8_t * sc = bp + 4;
    uint32_t s = (ib < 4)
        ? ((uint32_t) sc[ib] | ((uint32_t) sc[ib + 4] << 8))
        : ((uint32_t) sc[ib + 4] | ((uint32_t) sc[ib - 4] << 8) | ((uint32_t) sc[ib] << 16));
    r.sc_ib = s | ((uint32_t) ib << 24);
    return r;
}

static __device__ __forceinline__ void store_lds_q5_k(const RawQ5_K & r, _Float16 * dst32) {
    const int ib = (int) (r.sc_ib >> 24);
    const int sh = 4 * (ib & 1);
    uint32_t sc, mn;
    if (ib < 4) {
        sc = r.sc_ib & 63U;
        mn = (r.sc_ib >> 8) & 63U;
    } else {
        sc = (r.sc_ib & 0xFU) | (((r.sc_ib >> 8) & 0xC0U) >> 2);
        mn = ((r.sc_ib >> 4) & 0xFU) | (((r.sc_ib >> 16) & 0xC0U) >> 2);
    }
    const float d1 = fp16_bits_to_f32((uint16_t) (r.dm & 0xFFFFU)) * (float) sc;
    const float m1 = fp16_bits_to_f32((uint16_t) (r.dm >> 16)) * (float) mn;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t q0 = (r.qs[2 * i + 0] >> sh) & 0x0F0F0F0FU;
        const uint32_t q1 = (r.qs[2 * i + 1] >> sh) & 0x0F0F0F0FU;
        const uint32_t h0 = ((r.qh[2 * i + 0] >> ib) & 0x01010101U) << 4;
        const uint32_t h1 = ((r.qh[2 * i + 1] >> ib) & 0x01010101U) << 4;
        const uint32_t v0 = q0 | h0;
        const uint32_t v1 = q1 | h1;
        _Float16 out[8];
        out[0] = (_Float16) (d1 * (float) (v0 & 0xFFU) - m1);
        out[1] = (_Float16) (d1 * (float) ((v0 >> 8) & 0xFFU) - m1);
        out[2] = (_Float16) (d1 * (float) ((v0 >> 16) & 0xFFU) - m1);
        out[3] = (_Float16) (d1 * (float) ((v0 >> 24) & 0xFFU) - m1);
        out[4] = (_Float16) (d1 * (float) (v1 & 0xFFU) - m1);
        out[5] = (_Float16) (d1 * (float) ((v1 >> 8) & 0xFFU) - m1);
        out[6] = (_Float16) (d1 * (float) ((v1 >> 16) & 0xFFU) - m1);
        out[7] = (_Float16) (d1 * (float) ((v1 >> 24) & 0xFFU) - m1);
        *reinterpret_cast<uint4 *>(dst32 + 8 * i) = *reinterpret_cast<const uint4 *>(out);
    }
}

template <int MODE>
static __device__ __forceinline__ void load_act8(
        const uint8_t * X, size_t nb_x1,
        const uint8_t * G, size_t nb_g1,
        int m_clamped, int k_col, bool aligned16,
        float4 & v0, float4 & v1) {
    if constexpr (MODE == ACT_BF16) {
        const uint16_t * row = reinterpret_cast<const uint16_t *>(X + (size_t) m_clamped * nb_x1) + k_col;
        if (aligned16) {
            const uint4 raw = *reinterpret_cast<const uint4 *>(row);
            const uint16_t * h = reinterpret_cast<const uint16_t *>(&raw);
            v0 = make_float4(bf16_bits_to_f32(h[0]), bf16_bits_to_f32(h[1]), bf16_bits_to_f32(h[2]), bf16_bits_to_f32(h[3]));
            v1 = make_float4(bf16_bits_to_f32(h[4]), bf16_bits_to_f32(h[5]), bf16_bits_to_f32(h[6]), bf16_bits_to_f32(h[7]));
        } else {
            v0 = make_float4(bf16_bits_to_f32(row[0]), bf16_bits_to_f32(row[1]), bf16_bits_to_f32(row[2]), bf16_bits_to_f32(row[3]));
            v1 = make_float4(bf16_bits_to_f32(row[4]), bf16_bits_to_f32(row[5]), bf16_bits_to_f32(row[6]), bf16_bits_to_f32(row[7]));
        }
    } else {
        const float * row = reinterpret_cast<const float *>(X + (size_t) m_clamped * nb_x1) + k_col;
        if (aligned16) {
            v0 = *reinterpret_cast<const float4 *>(row);
            v1 = *reinterpret_cast<const float4 *>(row + 4);
        } else {
            v0 = make_float4(row[0], row[1], row[2], row[3]);
            v1 = make_float4(row[4], row[5], row[6], row[7]);
        }
        if constexpr (MODE == ACT_SIGMUL) {
            const float * grow = reinterpret_cast<const float *>(G + (size_t) m_clamped * nb_g1) + k_col;
            float4 g0, g1;
            if (aligned16) {
                g0 = *reinterpret_cast<const float4 *>(grow);
                g1 = *reinterpret_cast<const float4 *>(grow + 4);
            } else {
                g0 = make_float4(grow[0], grow[1], grow[2], grow[3]);
                g1 = make_float4(grow[4], grow[5], grow[6], grow[7]);
            }
            v0.x *= fast_sigm(g0.x); v0.y *= fast_sigm(g0.y); v0.z *= fast_sigm(g0.z); v0.w *= fast_sigm(g0.w);
            v1.x *= fast_sigm(g1.x); v1.y *= fast_sigm(g1.y); v1.z *= fast_sigm(g1.z); v1.w *= fast_sigm(g1.w);
        } else if constexpr (MODE == ACT_SILU) {
            v0.x = fast_silu(v0.x); v0.y = fast_silu(v0.y); v0.z = fast_silu(v0.z); v0.w = fast_silu(v0.w);
            v1.x = fast_silu(v1.x); v1.y = fast_silu(v1.y); v1.z = fast_silu(v1.z); v1.w = fast_silu(v1.w);
        }
    }
}

static __device__ __forceinline__ void store_lds_act8(_Float16 * dst8, const float4 & v0, const float4 & v1) {
    _Float16 h[8] = {
        f32_to_f16_sat(v0.x), f32_to_f16_sat(v0.y), f32_to_f16_sat(v0.z), f32_to_f16_sat(v0.w),
        f32_to_f16_sat(v1.x), f32_to_f16_sat(v1.y), f32_to_f16_sat(v1.z), f32_to_f16_sat(v1.w)
    };
    *reinterpret_cast<uint4 *>(dst8) = *reinterpret_cast<const uint4 *>(h);
}
#endif // GFX1151_WMMA_DEV

// =================================================================================================
// 0. Coalesced 1-Pass Activation Pre-Pack to Padded FP16 (ldx = K + 64 defeats 4 KB channel camping
//    and halves activation footprint so [4096, 4096] fits inside Strix Halo's 32 MB MALL cache!)
// =================================================================================================
template <int ACT_MODE>
__global__ void __launch_bounds__(256)
pack_act_f16_padded_kernel(
        const uint8_t * __restrict__ X, size_t nb_x1,
        const uint8_t * __restrict__ G, size_t nb_g1,
        _Float16 * __restrict__ dst_f16, int M, int K, int ldx, int aligned16) {
#if GFX1151_WMMA_DEV
    const int k8 = K >> 3;
    const int64_t total8 = (int64_t) M * k8;
    for (int64_t idx = (int64_t) blockIdx.x * 256 + threadIdx.x; idx < total8; idx += (int64_t) gridDim.x * 256) {
        const int m = (int) (idx / k8);
        const int k = (int) (idx - (int64_t) m * k8) * 8;
        float4 v0, v1;
        load_act8<ACT_MODE>(X, nb_x1, G, nb_g1, m, k, aligned16 != 0, v0, v1);
        store_lds_act8(dst_f16 + (size_t) m * ldx + k, v0, v1);
    }
#else
    GGML_UNUSED_VARS(X, nb_x1, G, nb_g1, dst_f16, M, K, ldx, aligned16);
#endif
}

// =================================================================================================
// 1A. High-Throughput 128x256 (8-wave, BK=64) SW-Pipelined Q8_0 x Padded-FP16 WMMA GEMM (~38-41 TFLOPS)
//     1 thread per Q8_0 weight row (17-word 4B-aligned load), 4 uint4 loads for sA, 64 WMMAs/slab.
// =================================================================================================
__global__ void __launch_bounds__(256)
wmma_gemm_f16_q8_bk64_128x256_kernel(
        const uint8_t * __restrict__ W, size_t nb_w1,
        const _Float16 * __restrict__ X16, int ldx,
        float * __restrict__ Y, size_t sd1,
        int M, int N, int K, float out_scale) {
#if GFX1151_WMMA_DEV
    constexpr int BM  = 128;
    constexpr int BN  = 256;
    constexpr int WN  = 64;
    constexpr int BK  = 64;
    constexpr int LDK = BK + 8;
    constexpr int GM  = 8;

    __shared__ __align__(16) _Float16 sA[BM][LDK];
    __shared__ __align__(16) _Float16 sB[BN][LDK];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int wm   = wave & 1;
    const int wn   = wave >> 1;

    const int num_m = (M + BM - 1) / BM;
    const int num_n = (N + BN - 1) / BN;
    const int b     = blockIdx.x;
    const int group = b / (GM * num_n);
    const int fm    = group * GM;
    const int gsz   = min(GM, num_m - fm);
    const int mtile = fm + (b % (GM * num_n)) % gsz;
    const int ntile = (b % (GM * num_n)) / gsz;
    const int m0    = mtile * BM;
    const int n0    = ntile * BN;

    const int nslabs = K / BK;
    const int rot    = (mtile * 2) % nslabs;

    const int sr = tid >> 3;
    const int sq = tid & 7;
    const uint8_t * w_row_ptr = W + (size_t) min(n0 + tid, N - 1) * nb_w1;

    uint4 ra0, ra1, ra2, ra3;
    RawQ8_0_Pair rw;

    auto ldA = [&](int k0, int r) -> uint4 {
        return *reinterpret_cast<const uint4 *>(X16 + (size_t) min(m0 + r, M - 1) * ldx + k0 + 8 * sq);
    };

    auto fetch_stage = [&](int slab) {
        const int k0 = slab * BK;
        ra0 = ldA(k0, sr);
        ra1 = ldA(k0, sr + 32);
        ra2 = ldA(k0, sr + 64);
        ra3 = ldA(k0, sr + 96);
        rw  = load_raw_q8_0_pair_aligned4(w_row_ptr, slab);
    };

    auto store_stage = [&]() {
        *reinterpret_cast<uint4 *>(&sA[sr][8 * sq])      = ra0;
        *reinterpret_cast<uint4 *>(&sA[sr + 32][8 * sq]) = ra1;
        *reinterpret_cast<uint4 *>(&sA[sr + 64][8 * sq]) = ra2;
        *reinterpret_cast<uint4 *>(&sA[sr + 96][8 * sq]) = ra3;
        store_lds_q8_0_pair(rw, &sB[tid][0]);
    };

    f8 acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[i][j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    int cur_slab = rot;
    fetch_stage(cur_slab);
    store_stage();
    __syncthreads();

    const int ar = 64 * wm + l16;
    const int br = WN * wn + l16;

#pragma nounroll
    for (int s = 0; s < nslabs; ++s) {
        const bool more = (s + 1 < nslabs);
        if (more) {
            if (++cur_slab == nslabs) {
                cur_slab = 0;
            }
            fetch_stage(cur_slab);
        }
#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            const h16 a0 = load_h16(&sA[ar +  0][ks]);
            const h16 a1 = load_h16(&sA[ar + 16][ks]);
            const h16 a2 = load_h16(&sA[ar + 32][ks]);
            const h16 a3 = load_h16(&sA[ar + 48][ks]);
            {
                const h16 b0 = load_h16(&sB[br +  0][ks]);
                const h16 b1 = load_h16(&sB[br + 16][ks]);
                acc[0][0] = wmma_f16(a0, b0, acc[0][0]); acc[1][0] = wmma_f16(a1, b0, acc[1][0]);
                acc[2][0] = wmma_f16(a2, b0, acc[2][0]); acc[3][0] = wmma_f16(a3, b0, acc[3][0]);
                acc[0][1] = wmma_f16(a0, b1, acc[0][1]); acc[1][1] = wmma_f16(a1, b1, acc[1][1]);
                acc[2][1] = wmma_f16(a2, b1, acc[2][1]); acc[3][1] = wmma_f16(a3, b1, acc[3][1]);
            }
            __builtin_amdgcn_sched_barrier(0);
            {
                const h16 b2 = load_h16(&sB[br + 32][ks]);
                const h16 b3 = load_h16(&sB[br + 48][ks]);
                acc[0][2] = wmma_f16(a0, b2, acc[0][2]); acc[1][2] = wmma_f16(a1, b2, acc[1][2]);
                acc[2][2] = wmma_f16(a2, b2, acc[2][2]); acc[3][2] = wmma_f16(a3, b2, acc[3][2]);
                acc[0][3] = wmma_f16(a0, b3, acc[0][3]); acc[1][3] = wmma_f16(a1, b3, acc[1][3]);
                acc[2][3] = wmma_f16(a2, b3, acc[2][3]); acc[3][3] = wmma_f16(a3, b3, acc[3][3]);
            }
            __builtin_amdgcn_sched_barrier(0);
        }
        if (more) {
            __syncthreads();
            store_stage();
            __syncthreads();
        }
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n = n0 + WN * wn + 16 * j + l16;
            if (n >= N) {
                continue;
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = m0 + 64 * wm + 16 * i + 2 * e + hi;
                if (m < M) {
                    Y[(size_t) m * sd1 + n] = acc[i][j][e] * out_scale;
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(W, nb_w1, X16, ldx, Y, sd1, M, N, K, out_scale);
#endif
}

// =================================================================================================
// 1B. Specialized 96x160 (6-wave, BK=64, 3 blocks/WGP) Q8_0 x Padded-FP16 WMMA GEMM for Medium-N
//     (e.g. hc_*_down_inject N=260 -> only 2 N-blocks instead of 5, reading X16 from MALL!)
// =================================================================================================
__global__ void __launch_bounds__(192)
wmma_gemm_f16_q8_bk64_96x160_kernel(
        const uint8_t * __restrict__ W, size_t nb_w1,
        const _Float16 * __restrict__ X16, int ldx,
        float * __restrict__ Y, size_t sd1,
        int M, int N, int K, float out_scale) {
#if GFX1151_WMMA_DEV
    constexpr int BM  = 96;
    constexpr int BN  = 160;
    constexpr int BK  = 64;
    constexpr int LDK = BK + 8;
    constexpr int NT  = 192;
    constexpr int GM  = 8;

    __shared__ __align__(16) _Float16 sA[BM][LDK];
    __shared__ __align__(16) _Float16 sB[BN][LDK];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int wm   = wave % 3; // 0..2 -> 32 M rows each
    const int wn   = wave / 3; // 0..1 -> 80 N cols each (5 WMMA tiles)

    const int num_m = (M + BM - 1) / BM;
    const int num_n = (N + BN - 1) / BN;
    const int b     = blockIdx.x;
    const int group = b / (GM * num_n);
    const int fm    = group * GM;
    const int gsz   = min(GM, num_m - fm);
    const int mtile = fm + (b % (GM * num_n)) % gsz;
    const int ntile = (b % (GM * num_n)) / gsz;
    const int m0    = mtile * BM;
    const int n0    = ntile * BN;

    const int nslabs = K / BK;
    const int rot    = (mtile * 2) % nslabs;

    const uint8_t * w_row_ptr = W + (size_t) min(n0 + min(tid, BN - 1), N - 1) * nb_w1;

    uint4 ra0, ra1, ra2, ra3;
    RawQ8_0_Pair rw;

    auto ldA = [&](int k0, int p) -> uint4 {
        const int idx = tid + NT * p;
        const int r   = idx >> 3;
        const int q   = idx & 7;
        return *reinterpret_cast<const uint4 *>(X16 + (size_t) min(m0 + r, M - 1) * ldx + k0 + 8 * q);
    };

    auto fetch_stage = [&](int slab) {
        const int k0 = slab * BK;
        ra0 = ldA(k0, 0);
        ra1 = ldA(k0, 1);
        ra2 = ldA(k0, 2);
        ra3 = ldA(k0, 3);
        if (tid < BN) {
            rw = load_raw_q8_0_pair_aligned4(w_row_ptr, slab);
        }
    };

    auto store_stage = [&]() {
        const int i0 = tid, i1 = tid + NT, i2 = tid + 2 * NT, i3 = tid + 3 * NT;
        *reinterpret_cast<uint4 *>(&sA[i0 >> 3][8 * (i0 & 7)]) = ra0;
        *reinterpret_cast<uint4 *>(&sA[i1 >> 3][8 * (i1 & 7)]) = ra1;
        *reinterpret_cast<uint4 *>(&sA[i2 >> 3][8 * (i2 & 7)]) = ra2;
        *reinterpret_cast<uint4 *>(&sA[i3 >> 3][8 * (i3 & 7)]) = ra3;
        if (tid < BN) {
            store_lds_q8_0_pair(rw, &sB[tid][0]);
        }
    };

    f8 acc[2][5];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 5; ++j) {
            acc[i][j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    int cur_slab = rot;
    fetch_stage(cur_slab);
    store_stage();
    __syncthreads();

    const int ar = 32 * wm + l16;
    const int br = 80 * wn + l16;

#pragma nounroll
    for (int s = 0; s < nslabs; ++s) {
        const bool more = (s + 1 < nslabs);
        if (more) {
            if (++cur_slab == nslabs) {
                cur_slab = 0;
            }
            fetch_stage(cur_slab);
        }
#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            const h16 a0 = load_h16(&sA[ar +  0][ks]);
            const h16 a1 = load_h16(&sA[ar + 16][ks]);
            const h16 b0 = load_h16(&sB[br +  0][ks]);
            const h16 b1 = load_h16(&sB[br + 16][ks]);
            const h16 b2 = load_h16(&sB[br + 32][ks]);
            const h16 b3 = load_h16(&sB[br + 48][ks]);
            const h16 b4 = load_h16(&sB[br + 64][ks]);
            acc[0][0] = wmma_f16(a0, b0, acc[0][0]); acc[1][0] = wmma_f16(a1, b0, acc[1][0]);
            acc[0][1] = wmma_f16(a0, b1, acc[0][1]); acc[1][1] = wmma_f16(a1, b1, acc[1][1]);
            acc[0][2] = wmma_f16(a0, b2, acc[0][2]); acc[1][2] = wmma_f16(a1, b2, acc[1][2]);
            acc[0][3] = wmma_f16(a0, b3, acc[0][3]); acc[1][3] = wmma_f16(a1, b3, acc[1][3]);
            acc[0][4] = wmma_f16(a0, b4, acc[0][4]); acc[1][4] = wmma_f16(a1, b4, acc[1][4]);
        }
        if (more) {
            __syncthreads();
            store_stage();
            __syncthreads();
        }
    }

#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 5; ++j) {
            const int n = n0 + 80 * wn + 16 * j + l16;
            if (n >= N) {
                continue;
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = m0 + 32 * wm + 16 * i + 2 * e + hi;
                if (m < M) {
                    Y[(size_t) m * sd1 + n] = acc[i][j][e] * out_scale;
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(W, nb_w1, X16, ldx, Y, sd1, M, N, K, out_scale);
#endif
}

// =================================================================================================
// 1C-fast. Single-Pass 32x272 (8-wave, BK=64) Direct-F32 x Q8_0 WMMA GEMM for Tall-K Medium-N
//          (e.g. hc_*_down_inject N=260, K=8192 -> num_n=1, reads 134 MB F32 X ONCE with zero pre-pack!)
// =================================================================================================
__global__ void __launch_bounds__(256)
wmma_gemm_f32_q8_1pass_32x272_kernel(
        const uint8_t * __restrict__ W, size_t nb_w1,
        const uint8_t * __restrict__ X, size_t nb_x1,
        float * __restrict__ Y, size_t sd1,
        int M, int N, int K, float out_scale, int aligned16) {
#if GFX1151_WMMA_DEV
    constexpr int BM  = 32;
    constexpr int BN  = 272;
    constexpr int BK  = 64;
    constexpr int LDK = BK + 8;
    constexpr int GM  = 16;

    __shared__ __align__(16) _Float16 sA[BM][LDK];
    __shared__ __align__(16) _Float16 sB[BN][LDK];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int wm   = wave & 1;   // 0..1 -> 16 M rows each (1 WMMA M-tile)
    const int wn   = wave >> 1;  // 0..3 -> 64, 64, 64, 80 N cols (4, 4, 4, 5 WMMA N-tiles)

    const int num_m = (M + BM - 1) / BM;
    const int num_n = (N + BN - 1) / BN;
    const int b     = blockIdx.x;
    const int group = b / (GM * num_n);
    const int fm    = group * GM;
    const int gsz   = min(GM, num_m - fm);
    const int mtile = fm + (b % (GM * num_n)) % gsz;
    const int ntile = (b % (GM * num_n)) / gsz;
    const int m0    = mtile * BM;
    const int n0    = ntile * BN;

    const int nslabs = K / BK;
    const int rot    = (mtile * 3) % nslabs;

    const int sr = tid >> 3; // 0..31
    const int sq = tid & 7;  // 0..7
    const int m_clamped = min(m0 + sr, M - 1);
    const uint8_t * w_ptr0 = W + (size_t) min(n0 + tid, N - 1) * nb_w1;
    const uint8_t * w_ptr1 = W + (size_t) min(n0 + 256 + tid, N - 1) * nb_w1;

    float4 ax0, ax1;
    RawQ8_0_Pair rw0, rw1;

    auto fetch_stage = [&](int slab) {
        const int k0 = slab * BK;
        load_act8<ACT_F32>(X, nb_x1, nullptr, 0, m_clamped, k0 + 8 * sq, aligned16 != 0, ax0, ax1);
        rw0 = load_raw_q8_0_pair_aligned4(w_ptr0, slab);
        if (tid < 16) {
            rw1 = load_raw_q8_0_pair_aligned4(w_ptr1, slab);
        }
    };

    auto store_stage = [&]() {
        store_lds_act8(&sA[sr][8 * sq], ax0, ax1);
        store_lds_q8_0_pair(rw0, &sB[tid][0]);
        if (tid < 16) {
            store_lds_q8_0_pair(rw1, &sB[256 + tid][0]);
        }
    };

    f8 acc[5];
#pragma unroll
    for (int j = 0; j < 5; ++j) {
        acc[j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
    }

    int cur_slab = rot;
    fetch_stage(cur_slab);
    store_stage();
    __syncthreads();

    const int ar = 16 * wm + l16;
    const int br = 64 * wn + l16;

#pragma nounroll
    for (int s = 0; s < nslabs; ++s) {
        const bool more = (s + 1 < nslabs);
        if (more) {
            if (++cur_slab == nslabs) {
                cur_slab = 0;
            }
            fetch_stage(cur_slab);
        }
#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            const h16 a0 = load_h16(&sA[ar][ks]);
            const h16 b0 = load_h16(&sB[br +  0][ks]);
            const h16 b1 = load_h16(&sB[br + 16][ks]);
            const h16 b2 = load_h16(&sB[br + 32][ks]);
            const h16 b3 = load_h16(&sB[br + 48][ks]);
            acc[0] = wmma_f16(a0, b0, acc[0]);
            acc[1] = wmma_f16(a0, b1, acc[1]);
            acc[2] = wmma_f16(a0, b2, acc[2]);
            acc[3] = wmma_f16(a0, b3, acc[3]);
            if (wn == 3) {
                const h16 b4 = load_h16(&sB[br + 64][ks]);
                acc[4] = wmma_f16(a0, b4, acc[4]);
            }
        }
        if (more) {
            __syncthreads();
            store_stage();
            __syncthreads();
        }
    }

#pragma unroll
    for (int j = 0; j < 5; ++j) {
        if (j == 4 && wn != 3) {
            break;
        }
        const int n = n0 + 64 * wn + 16 * j + l16;
        if (n < N) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = m0 + 16 * wm + 2 * e + hi;
                if (m < M) {
                    Y[(size_t) m * sd1 + n] = acc[j][e] * out_scale;
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(W, nb_w1, X, nb_x1, Y, sd1, M, N, K, out_scale, aligned16);
#endif
}

// =================================================================================================
// 1C. General Fallback Quantized (Q8_0 / Q5_K) x (F32 / BF16) -> F32 WMMA GEMM (128x128 8w & 64x64 4w)
// =================================================================================================
template <bool IS_Q5K, int BM, int BN, int NWAVES, int ACT_MODE>
__global__ void __launch_bounds__(NWAVES * 32)
wmma_gemm_quant_kernel(
        const uint8_t * __restrict__ W, size_t nb_w1,
        const uint8_t * __restrict__ X, size_t nb_x1,
        const uint8_t * __restrict__ G, size_t nb_g1,
        float * __restrict__ Y, size_t sd1,
        int M, int N, int K, float out_scale, int aligned16) {
#if GFX1151_WMMA_DEV
    constexpr int NT  = NWAVES * 32;
    constexpr int BK  = 64;
    constexpr int LDK = BK + 8;
    constexpr int GM  = 8;
    constexpr int WM_TILES = (BM / 2) / 16;
    constexpr int WN_WAVES = NWAVES / 2;
    constexpr int WN       = BN / WN_WAVES;
    constexpr int WN_TILES = WN / 16;
    constexpr int A_PASSES = (BM * 8) / NT;

    __shared__ __align__(16) _Float16 sA[BM][LDK];
    __shared__ __align__(16) _Float16 sB[BN][LDK];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int wm   = wave & 1;
    const int wn   = wave >> 1;

    const int num_m = (M + BM - 1) / BM;
    const int num_n = (N + BN - 1) / BN;
    const int b     = blockIdx.x;
    const int group = b / (GM * num_n);
    const int fm    = group * GM;
    const int gsz   = min(GM, num_m - fm);
    const int mtile = fm + (b % (GM * num_n)) % gsz;
    const int ntile = ((b % (GM * num_n)) / gsz);
    const int m0    = mtile * BM;
    const int n0    = ntile * BN;

    const int nslabs = K / BK;
    const int rot    = (mtile * 2) % nslabs;

    const int sr = tid >> 3;
    const int sq = tid & 7;
    const int b_row = min(n0 + (tid >> 1), N - 1);
    const int b_sub = tid & 1;
    const uint8_t * w_row_ptr = W + (size_t) b_row * nb_w1;

    float4 ax0[A_PASSES], ax1[A_PASSES];
    float4 ag0[ACT_MODE == ACT_SIGMUL ? A_PASSES : 1], ag1[ACT_MODE == ACT_SIGMUL ? A_PASSES : 1];
    using RawW = typename std::conditional<IS_Q5K, RawQ5_K, RawQ8_0>::type;
    RawW rw;

    auto fetch_stage = [&](int slab) {
        const int k0 = slab * BK;
#pragma unroll
        for (int p = 0; p < A_PASSES; ++p) {
            const int r_local = sr + p * (NT >> 3);
            const int m_clamped = min(m0 + r_local, M - 1);
            const int sq_swz = sq ^ (r_local & 7);
            const int k_col  = k0 + 8 * sq_swz;
            if constexpr (ACT_MODE == ACT_BF16) {
                load_act8<ACT_BF16>(X, nb_x1, nullptr, 0, m_clamped, k_col, aligned16 != 0, ax0[p], ax1[p]);
            } else {
                const float * row = reinterpret_cast<const float *>(X + (size_t) m_clamped * nb_x1) + k_col;
                if (aligned16) {
                    ax0[p] = *reinterpret_cast<const float4 *>(row);
                    ax1[p] = *reinterpret_cast<const float4 *>(row + 4);
                } else {
                    ax0[p] = make_float4(row[0], row[1], row[2], row[3]);
                    ax1[p] = make_float4(row[4], row[5], row[6], row[7]);
                }
                if constexpr (ACT_MODE == ACT_SIGMUL) {
                    const float * grow = reinterpret_cast<const float *>(G + (size_t) m_clamped * nb_g1) + k_col;
                    if (aligned16) {
                        ag0[p] = *reinterpret_cast<const float4 *>(grow);
                        ag1[p] = *reinterpret_cast<const float4 *>(grow + 4);
                    } else {
                        ag0[p] = make_float4(grow[0], grow[1], grow[2], grow[3]);
                        ag1[p] = make_float4(grow[4], grow[5], grow[6], grow[7]);
                    }
                }
            }
        }
        const int k32 = (k0 >> 5) + b_sub;
        if constexpr (IS_Q5K) {
            rw = load_raw_q5_k(w_row_ptr, k32);
        } else {
            rw = load_raw_q8_0(w_row_ptr, k32);
        }
    };

    auto store_stage = [&]() {
#pragma unroll
        for (int p = 0; p < A_PASSES; ++p) {
            const int r_local = sr + p * (NT >> 3);
            const int sq_swz  = sq ^ (r_local & 7);
            float4 v0 = ax0[p], v1 = ax1[p];
            if constexpr (ACT_MODE == ACT_SIGMUL) {
                v0.x *= fast_sigm(ag0[p].x); v0.y *= fast_sigm(ag0[p].y); v0.z *= fast_sigm(ag0[p].z); v0.w *= fast_sigm(ag0[p].w);
                v1.x *= fast_sigm(ag1[p].x); v1.y *= fast_sigm(ag1[p].y); v1.z *= fast_sigm(ag1[p].z); v1.w *= fast_sigm(ag1[p].w);
            } else if constexpr (ACT_MODE == ACT_SILU) {
                v0.x = fast_silu(v0.x); v0.y = fast_silu(v0.y); v0.z = fast_silu(v0.z); v0.w = fast_silu(v0.w);
                v1.x = fast_silu(v1.x); v1.y = fast_silu(v1.y); v1.z = fast_silu(v1.z); v1.w = fast_silu(v1.w);
            }
            store_lds_act8(&sA[r_local][8 * sq_swz], v0, v1);
        }
        if constexpr (IS_Q5K) {
            store_lds_q5_k(rw, &sB[tid >> 1][32 * b_sub]);
        } else {
            store_lds_q8_0(rw, &sB[tid >> 1][32 * b_sub]);
        }
    };

    f8 acc[WM_TILES][WN_TILES];
#pragma unroll
    for (int i = 0; i < WM_TILES; ++i) {
#pragma unroll
        for (int j = 0; j < WN_TILES; ++j) {
            acc[i][j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    fetch_stage(rot);
    store_stage();
    __syncthreads();

    const int ar = (BM / 2) * wm + l16;
    const int br = WN * wn + l16;

#pragma nounroll
    for (int s = 0; s < nslabs; ++s) {
        const bool more = (s + 1 < nslabs);
        if (more) {
            fetch_stage((s + 1 + rot) % nslabs);
        }
#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            h16 b_frag[WN_TILES];
#pragma unroll
            for (int j = 0; j < WN_TILES; ++j) {
                b_frag[j] = load_h16(&sB[br + 16 * j][ks]);
            }
#pragma unroll
            for (int i = 0; i < WM_TILES; ++i) {
                const h16 af = load_h16(&sA[ar + 16 * i][ks]);
#pragma unroll
                for (int j = 0; j < WN_TILES; ++j) {
                    acc[i][j] = wmma_f16(af, b_frag[j], acc[i][j]);
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        if (more) {
            __syncthreads();
            store_stage();
            __syncthreads();
        }
    }

#pragma unroll
    for (int i = 0; i < WM_TILES; ++i) {
#pragma unroll
        for (int j = 0; j < WN_TILES; ++j) {
            const int n = n0 + WN * wn + 16 * j + l16;
            if (n >= N) {
                continue;
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = m0 + (BM / 2) * wm + 16 * i + 2 * e + hi;
                if (m < M) {
                    Y[(size_t) m * sd1 + n] = acc[i][j][e] * out_scale;
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(W, nb_w1, X, nb_x1, G, nb_g1, Y, sd1, M, N, K, out_scale, aligned16);
#endif
}

// =================================================================================================
// 2. Dual-Weight Fused SwiGLU WMMA Kernel (silu(W_gate @ X) * (W_up @ X)) for Dense Q8_0 / Q5_K
// =================================================================================================
template <bool IS_Q5K>
__global__ void __launch_bounds__(256)
wmma_gemm_swiglu_quant_kernel(
        const uint8_t * __restrict__ W_up,
        const uint8_t * __restrict__ W_gate, size_t nb_w1,
        const uint8_t * __restrict__ X, size_t nb_x1, int x_is_bf16,
        float * __restrict__ Y, size_t sd1,
        int M, int N, int K, int aligned16) {
#if GFX1151_WMMA_DEV
    constexpr int BM  = 128;
    constexpr int BN  = 64;
    constexpr int BK  = 64;
    constexpr int LDK = BK + 8;
    constexpr int GM  = 8;

    __shared__ __align__(16) _Float16 sA[BM][LDK];
    __shared__ __align__(16) _Float16 sU[BN][LDK];
    __shared__ __align__(16) _Float16 sG[BN][LDK];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int wm   = wave & 1;
    const int wn   = wave >> 1;

    const int num_m = (M + BM - 1) / BM;
    const int num_n = (N + BN - 1) / BN;
    const int b     = blockIdx.x;
    const int group = b / (GM * num_n);
    const int fm    = group * GM;
    const int gsz   = min(GM, num_m - fm);
    const int mtile = fm + (b % (GM * num_n)) % gsz;
    const int ntile = ((b % (GM * num_n)) / gsz);
    const int m0    = mtile * BM;
    const int n0    = ntile * BN;

    const int sr = tid >> 3;
    const int sq = tid & 7;

    const int b_active = (tid < 128);
    const int b_row    = min(n0 + ((tid & 127) >> 1), N - 1);
    const int b_sub    = tid & 1;
    const uint8_t * up_ptr   = W_up   + (size_t) b_row * nb_w1;
    const uint8_t * gate_ptr = W_gate + (size_t) b_row * nb_w1;

    float4 ax0[4], ax1[4];
    using RawW = typename std::conditional<IS_Q5K, RawQ5_K, RawQ8_0>::type;
    RawW ru, rg;

    auto fetch_stage = [&](int k0) {
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int r_local   = sr + p * 32;
            const int m_clamped = min(m0 + r_local, M - 1);
            const int sq_swz    = sq ^ (r_local & 7);
            const int k_col     = k0 + 8 * sq_swz;
            if (x_is_bf16) {
                load_act8<ACT_BF16>(X, nb_x1, nullptr, 0, m_clamped, k_col, aligned16 != 0, ax0[p], ax1[p]);
            } else {
                load_act8<ACT_F32>(X, nb_x1, nullptr, 0, m_clamped, k_col, aligned16 != 0, ax0[p], ax1[p]);
            }
        }
        if (b_active) {
            const int k32 = (k0 >> 5) + b_sub;
            if constexpr (IS_Q5K) {
                ru = load_raw_q5_k(up_ptr,   k32);
                rg = load_raw_q5_k(gate_ptr, k32);
            } else {
                ru = load_raw_q8_0(up_ptr,   k32);
                rg = load_raw_q8_0(gate_ptr, k32);
            }
        }
    };

    auto store_stage = [&]() {
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int r_local = sr + p * 32;
            const int sq_swz  = sq ^ (r_local & 7);
            store_lds_act8(&sA[r_local][8 * sq_swz], ax0[p], ax1[p]);
        }
        if (b_active) {
            const int r_b = (tid & 127) >> 1;
            if constexpr (IS_Q5K) {
                store_lds_q5_k(ru, &sU[r_b][32 * b_sub]);
                store_lds_q5_k(rg, &sG[r_b][32 * b_sub]);
            } else {
                store_lds_q8_0(ru, &sU[r_b][32 * b_sub]);
                store_lds_q8_0(rg, &sG[r_b][32 * b_sub]);
            }
        }
    };

    f8 acc_u[4], acc_g[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        acc_u[i] = f8{0, 0, 0, 0, 0, 0, 0, 0};
        acc_g[i] = f8{0, 0, 0, 0, 0, 0, 0, 0};
    }

    fetch_stage(0);
    store_stage();
    __syncthreads();

    const int ar = 64 * wm + l16;
    const int br = 16 * wn + l16;

#pragma nounroll
    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = (k0 + BK < K);
        if (more) {
            fetch_stage(k0 + BK);
        }
#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            const h16 bu = load_h16(&sU[br][ks]);
            const h16 bg = load_h16(&sG[br][ks]);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const h16 af = load_h16(&sA[ar + 16 * i][ks]);
                acc_u[i] = wmma_f16(af, bu, acc_u[i]);
                acc_g[i] = wmma_f16(af, bg, acc_g[i]);
            }
        }
        if (more) {
            __syncthreads();
            store_stage();
            __syncthreads();
        }
    }

    const int n = n0 + 16 * wn + l16;
    if (n < N) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = m0 + 64 * wm + 16 * i + 2 * e + hi;
                if (m < M) {
                    Y[(size_t) m * sd1 + n] = fast_silu(acc_g[i][e]) * acc_u[i][e];
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(W_up, W_gate, nb_w1, X, nb_x1, x_is_bf16, Y, sd1, M, N, K, aligned16);
#endif
}

// =================================================================================================
// 3. Stream-Sharded Hyper-Connection Up + Coalesced Pre-Gated Reduction WMMA Kernel (hc = 4)
//    WMMA computes gate_c in registers -> stores FP32 sigmoid(gate_c) into sGate[4][32][68] (0 memory!)
//    -> ALL 256 threads cooperatively load Xn via 256-byte coalesced float4s with rotated token order!
// =================================================================================================
template <bool IS_Q5K, bool APPLY_SILU_IN>
__global__ void __launch_bounds__(256)
wmma_hc_up_pre_gated_kernel(
        const uint8_t * __restrict__ W_up, size_t nb_w1,
        const uint8_t * __restrict__ Lo,   size_t nb_lo1,
        const float   * __restrict__ Xn,   size_t sx1, size_t sx2,
        float         * __restrict__ Mixed, size_t sd1,
        int M, int n_embd, int K, float scale, int aligned16, int aligned_xn16) {
#if GFX1151_WMMA_DEV
    constexpr int BM  = 64;
    constexpr int BE  = 64;
    constexpr int BN  = 256; // 4 streams * 64 embd dims
    constexpr int BK  = 64;
    constexpr int LDK = BK + 8;

    __shared__ __align__(16) _Float16 sA[BM][LDK];
    __shared__ __align__(16) _Float16 sB[BN][LDK]; // 36,864 bytes; reused as float sGate[4][32][68] (34,816 B)

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int wm   = wave & 1;   // 0..1 -> 32 tokens per wave
    const int sc   = wave >> 1;  // 0..3 -> stream c

    const int num_e = (n_embd + BE - 1) / BE;
    const int e0    = (blockIdx.x % num_e) * BE;
    const int m0    = (blockIdx.x / num_e) * BM;

    const int sr = tid >> 3;
    const int sq = tid & 7;

    const int b_sub  = tid & 1;
    const int br0    = tid >> 1;
    const int br1    = br0 + 128;
    const int wrow0  = (br0 >> 6) * n_embd + min(e0 + (br0 & 63), n_embd - 1);
    const int wrow1  = (br1 >> 6) * n_embd + min(e0 + (br1 & 63), n_embd - 1);
    const uint8_t * wp0 = W_up + (size_t) wrow0 * nb_w1;
    const uint8_t * wp1 = W_up + (size_t) wrow1 * nb_w1;

    float4 ax0[2], ax1[2];
    using RawW = typename std::conditional<IS_Q5K, RawQ5_K, RawQ8_0>::type;
    RawW rw0, rw1;

    auto fetch_stage = [&](int k0) {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r_local   = sr + p * 32;
            const int m_clamped = min(m0 + r_local, M - 1);
            const int sq_swz    = sq ^ (r_local & 7);
            load_act8<ACT_F32>(Lo, nb_lo1, nullptr, 0, m_clamped, k0 + 8 * sq_swz, aligned16 != 0, ax0[p], ax1[p]);
        }
        const int k32 = (k0 >> 5) + b_sub;
        if constexpr (IS_Q5K) {
            rw0 = load_raw_q5_k(wp0, k32);
            rw1 = load_raw_q5_k(wp1, k32);
        } else {
            rw0 = load_raw_q8_0(wp0, k32);
            rw1 = load_raw_q8_0(wp1, k32);
        }
    };

    auto store_stage = [&]() {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r_local = sr + p * 32;
            const int sq_swz  = sq ^ (r_local & 7);
            float4 v0 = ax0[p], v1 = ax1[p];
            if constexpr (APPLY_SILU_IN) {
                v0.x = fast_silu(v0.x); v0.y = fast_silu(v0.y); v0.z = fast_silu(v0.z); v0.w = fast_silu(v0.w);
                v1.x = fast_silu(v1.x); v1.y = fast_silu(v1.y); v1.z = fast_silu(v1.z); v1.w = fast_silu(v1.w);
            }
            store_lds_act8(&sA[r_local][8 * sq_swz], v0, v1);
        }
        if constexpr (IS_Q5K) {
            store_lds_q5_k(rw0, &sB[br0][32 * b_sub]);
            store_lds_q5_k(rw1, &sB[br1][32 * b_sub]);
        } else {
            store_lds_q8_0(rw0, &sB[br0][32 * b_sub]);
            store_lds_q8_0(rw1, &sB[br1][32 * b_sub]);
        }
    };

    f8 acc[2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[i][j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    fetch_stage(0);
    store_stage();
    __syncthreads();

    const int ar = 32 * wm + l16;
    const int br = 64 * sc + l16;

#pragma nounroll
    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = (k0 + BK < K);
        if (more) {
            fetch_stage(k0 + BK);
        }
#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            const h16 a0 = load_h16(&sA[ar][ks]);
            const h16 a1 = load_h16(&sA[ar + 16][ks]);
            {
                const h16 b0 = load_h16(&sB[br +  0][ks]);
                const h16 b1 = load_h16(&sB[br + 16][ks]);
                acc[0][0] = wmma_f16(a0, b0, acc[0][0]); acc[1][0] = wmma_f16(a1, b0, acc[1][0]);
                acc[0][1] = wmma_f16(a0, b1, acc[0][1]); acc[1][1] = wmma_f16(a1, b1, acc[1][1]);
            }
            __builtin_amdgcn_sched_barrier(0);
            {
                const h16 b2 = load_h16(&sB[br + 32][ks]);
                const h16 b3 = load_h16(&sB[br + 48][ks]);
                acc[0][2] = wmma_f16(a0, b2, acc[0][2]); acc[1][2] = wmma_f16(a1, b2, acc[1][2]);
                acc[0][3] = wmma_f16(a0, b3, acc[0][3]); acc[1][3] = wmma_f16(a1, b3, acc[1][3]);
            }
            __builtin_amdgcn_sched_barrier(0);
        }
        if (more) {
            __syncthreads();
            store_stage();
            __syncthreads();
        }
    }

    __syncthreads();
    // Alias sB (36,864 B) as sGate[4][32][68] floats (34,816 B): pure register->LDS store of sigmoid(gate_c),
    // followed by 256-thread 256-byte coalesced float4 global reads of Xn with rotated token indexing!
    float (*sGate)[32][68] = reinterpret_cast<float (*)[32][68]>(&sB[0][0]);
    const int lane_e  = tid & 15; // 0..15 -> 4 floats each = 64 floats coalesced!
    const int row_grp = tid >> 4; // 0..15
    const int re4     = lane_e * 4;
    const int rot_m   = (blockIdx.x * 5) & 31;

#pragma unroll
    for (int half_m = 0; half_m < 2; ++half_m) {
        if (wm == half_m) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int re = 16 * j + l16;
#pragma unroll
                for (int i = 0; i < 2; ++i) {
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        const int mt = 16 * i + 2 * u + hi;
                        sGate[sc][mt][re] = fast_sigm(acc[i][j][u]);
                    }
                }
            }
        }
        __syncthreads();

        if (aligned_xn16 && e0 + BE <= n_embd) {
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int mt = (row_grp + 16 * s + rot_m) & 31;
                const int m  = m0 + 32 * half_m + mt;
                if (m < M) {
                    const float * xbase = Xn + (size_t) m * sx2 + e0 + re4;
                    const float4 x0 = *reinterpret_cast<const float4 *>(xbase + 0 * sx1);
                    const float4 x1 = *reinterpret_cast<const float4 *>(xbase + 1 * sx1);
                    const float4 x2 = *reinterpret_cast<const float4 *>(xbase + 2 * sx1);
                    const float4 x3 = *reinterpret_cast<const float4 *>(xbase + 3 * sx1);
                    const float4 g0 = *reinterpret_cast<const float4 *>(&sGate[0][mt][re4]);
                    const float4 g1 = *reinterpret_cast<const float4 *>(&sGate[1][mt][re4]);
                    const float4 g2 = *reinterpret_cast<const float4 *>(&sGate[2][mt][re4]);
                    const float4 g3 = *reinterpret_cast<const float4 *>(&sGate[3][mt][re4]);
                    float4 out;
                    out.x = (x0.x * g0.x + x1.x * g1.x + x2.x * g2.x + x3.x * g3.x) * scale;
                    out.y = (x0.y * g0.y + x1.y * g1.y + x2.y * g2.y + x3.y * g3.y) * scale;
                    out.z = (x0.z * g0.z + x1.z * g1.z + x2.z * g2.z + x3.z * g3.z) * scale;
                    out.w = (x0.w * g0.w + x1.w * g1.w + x2.w * g2.w + x3.w * g3.w) * scale;
                    *reinterpret_cast<float4 *>(Mixed + (size_t) m * sd1 + e0 + re4) = out;
                }
            }
        } else {
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int mt = (row_grp + 16 * s + rot_m) & 31;
                const int m  = m0 + 32 * half_m + mt;
                if (m < M) {
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const int re = re4 + k;
                        const int e  = e0 + re;
                        if (e < n_embd) {
                            const float * xbase = Xn + (size_t) m * sx2 + e;
                            const float sum =
                                xbase[0 * sx1] * sGate[0][mt][re] +
                                xbase[1 * sx1] * sGate[1][mt][re] +
                                xbase[2 * sx1] * sGate[2][mt][re] +
                                xbase[3 * sx1] * sGate[3][mt][re];
                            Mixed[(size_t) m * sd1 + e] = sum * scale;
                        }
                    }
                }
            }
        }
        if (half_m == 0) {
            __syncthreads();
        }
    }
#else
    GGML_UNUSED_VARS(W_up, nb_w1, Lo, nb_lo1, Xn, sx1, sx2, Mixed, sd1, M, n_embd, K, scale, aligned16, aligned_xn16);
#endif
}

// =================================================================================================
// 4. High-Accuracy BF16x2 Residual WMMA GEMM for F32/BF16 Weights (MoE Router ffn_gate_inp & Indexer/PLE)
// =================================================================================================
template <bool W_IS_BF16, bool X_IS_BF16>
__global__ void __launch_bounds__(128)
wmma_gemm_bf16x2_kernel(
        const uint8_t * __restrict__ W, size_t nb_w1,
        const uint8_t * __restrict__ X, size_t nb_x1,
        float * __restrict__ Y, size_t sd1,
        int M, int N, int K, float out_scale, int aligned16) {
#if GFX1151_WMMA_DEV
    constexpr int BM  = 64;
    constexpr int BN  = 64;
    constexpr int BK  = 32;
    constexpr int LDK = BK + 8;
    constexpr int GM  = 8;

    __shared__ __align__(16) uint16_t sA_hi[BM][LDK];
    __shared__ __align__(16) uint16_t sA_lo[X_IS_BF16 ? 1 : BM][LDK];
    __shared__ __align__(16) uint16_t sB_hi[BN][LDK];
    __shared__ __align__(16) uint16_t sB_lo[W_IS_BF16 ? 1 : BN][LDK];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int wm   = wave & 1;
    const int wn   = wave >> 1;

    const int num_m = (M + BM - 1) / BM;
    const int num_n = (N + BN - 1) / BN;
    const int b     = blockIdx.x;
    const int group = b / (GM * num_n);
    const int fm    = group * GM;
    const int gsz   = min(GM, num_m - fm);
    const int mtile = fm + (b % (GM * num_n)) % gsz;
    const int ntile = ((b % (GM * num_n)) / gsz);
    const int m0    = mtile * BM;
    const int n0    = ntile * BN;

    const int sr = tid >> 2;
    const int sq = tid & 3;

    float4 ax0[2], ax1[2], bw0[2], bw1[2];
    uint4  ax16[2], bw16[2];

    auto fetch_stage = [&](int k0) {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r_local = sr + p * 32;
            const int mc = min(m0 + r_local, M - 1);
            const int nc = min(n0 + r_local, N - 1);
            const int kc = k0 + 8 * sq;
            if constexpr (X_IS_BF16) {
                const uint16_t * xr = reinterpret_cast<const uint16_t *>(X + (size_t) mc * nb_x1) + kc;
                if (aligned16) {
                    ax16[p] = *reinterpret_cast<const uint4 *>(xr);
                } else {
                    uint16_t tmp[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) tmp[i] = xr[i];
                    ax16[p] = *reinterpret_cast<const uint4 *>(tmp);
                }
            } else {
                load_act8<ACT_F32>(X, nb_x1, nullptr, 0, mc, kc, aligned16 != 0, ax0[p], ax1[p]);
            }
            if constexpr (W_IS_BF16) {
                const uint16_t * wr = reinterpret_cast<const uint16_t *>(W + (size_t) nc * nb_w1) + kc;
                if (aligned16) {
                    bw16[p] = *reinterpret_cast<const uint4 *>(wr);
                } else {
                    uint16_t tmp[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) tmp[i] = wr[i];
                    bw16[p] = *reinterpret_cast<const uint4 *>(tmp);
                }
            } else {
                load_act8<ACT_F32>(W, nb_w1, nullptr, 0, nc, kc, aligned16 != 0, bw0[p], bw1[p]);
            }
        }
    };

    auto store_stage = [&]() {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r_local = sr + p * 32;
            const int kc      = 8 * sq;
            if constexpr (X_IS_BF16) {
                *reinterpret_cast<uint4 *>(&sA_hi[r_local][kc]) = ax16[p];
            } else {
                const float vals[8] = { ax0[p].x, ax0[p].y, ax0[p].z, ax0[p].w, ax1[p].x, ax1[p].y, ax1[p].z, ax1[p].w };
                uint16_t hi8[8], lo8[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint16_t h = f32_to_bf16_rne(vals[i]);
                    hi8[i] = h;
                    lo8[i] = isfinite(vals[i]) ? f32_to_bf16_rne(vals[i] - bf16_bits_to_f32(h)) : 0;
                }
                *reinterpret_cast<uint4 *>(&sA_hi[r_local][kc]) = *reinterpret_cast<const uint4 *>(hi8);
                *reinterpret_cast<uint4 *>(&sA_lo[r_local][kc]) = *reinterpret_cast<const uint4 *>(lo8);
            }
            if constexpr (W_IS_BF16) {
                *reinterpret_cast<uint4 *>(&sB_hi[r_local][kc]) = bw16[p];
            } else {
                const float vals[8] = { bw0[p].x, bw0[p].y, bw0[p].z, bw0[p].w, bw1[p].x, bw1[p].y, bw1[p].z, bw1[p].w };
                uint16_t hi8[8], lo8[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint16_t h = f32_to_bf16_rne(vals[i]);
                    hi8[i] = h;
                    lo8[i] = isfinite(vals[i]) ? f32_to_bf16_rne(vals[i] - bf16_bits_to_f32(h)) : 0;
                }
                *reinterpret_cast<uint4 *>(&sB_hi[r_local][kc]) = *reinterpret_cast<const uint4 *>(hi8);
                *reinterpret_cast<uint4 *>(&sB_lo[r_local][kc]) = *reinterpret_cast<const uint4 *>(lo8);
            }
        }
    };

    f8 acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            acc[i][j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    fetch_stage(0);
    store_stage();
    __syncthreads();

    const int ar = 32 * wm + l16;
    const int br = 32 * wn + l16;

#pragma nounroll
    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = (k0 + BK < K);
        if (more) {
            fetch_stage(k0 + BK);
        }
#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            const hb16 ah0 = load_hb16(&sA_hi[ar][ks]);
            const hb16 ah1 = load_hb16(&sA_hi[ar + 16][ks]);
            const hb16 bh0 = load_hb16(&sB_hi[br][ks]);
            const hb16 bh1 = load_hb16(&sB_hi[br + 16][ks]);

            acc[0][0] = wmma_bf16(ah0, bh0, acc[0][0]);
            acc[1][0] = wmma_bf16(ah1, bh0, acc[1][0]);
            acc[0][1] = wmma_bf16(ah0, bh1, acc[0][1]);
            acc[1][1] = wmma_bf16(ah1, bh1, acc[1][1]);

            if constexpr (!W_IS_BF16) {
                const hb16 bl0 = load_hb16(&sB_lo[br][ks]);
                const hb16 bl1 = load_hb16(&sB_lo[br + 16][ks]);
                acc[0][0] = wmma_bf16(ah0, bl0, acc[0][0]);
                acc[1][0] = wmma_bf16(ah1, bl0, acc[1][0]);
                acc[0][1] = wmma_bf16(ah0, bl1, acc[0][1]);
                acc[1][1] = wmma_bf16(ah1, bl1, acc[1][1]);
            }
            if constexpr (!X_IS_BF16) {
                const hb16 al0 = load_hb16(&sA_lo[ar][ks]);
                const hb16 al1 = load_hb16(&sA_lo[ar + 16][ks]);
                acc[0][0] = wmma_bf16(al0, bh0, acc[0][0]);
                acc[1][0] = wmma_bf16(al1, bh0, acc[1][0]);
                acc[0][1] = wmma_bf16(al0, bh1, acc[0][1]);
                acc[1][1] = wmma_bf16(al1, bh1, acc[1][1]);
            }
        }
        if (more) {
            __syncthreads();
            store_stage();
            __syncthreads();
        }
    }

#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int n = n0 + 32 * wn + 16 * j + l16;
            if (n >= N) {
                continue;
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = m0 + 32 * wm + 16 * i + 2 * e + hi;
                if (m < M) {
                    Y[(size_t) m * sd1 + n] = acc[i][j][e] * out_scale;
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(W, nb_w1, X, nb_x1, Y, sd1, M, N, K, out_scale, aligned16);
#endif
}

// 128x128 8-wave high-throughput BF16x2 WMMA GEMM for M>=128, N>=128 (Router ffn_gate_inp & PLE projections)
template <bool W_IS_BF16, bool X_IS_BF16>
__global__ void __launch_bounds__(256)
wmma_gemm_bf16x2_128x128_kernel(
        const uint8_t * __restrict__ W, size_t nb_w1,
        const uint8_t * __restrict__ X, size_t nb_x1,
        float * __restrict__ Y, size_t sd1,
        int M, int N, int K, float out_scale, int aligned16) {
#if GFX1151_WMMA_DEV
    constexpr int BM  = 128;
    constexpr int BN  = 128;
    constexpr int BK  = 32;
    constexpr int LDK = BK + 8;
    constexpr int GM  = 8;

    __shared__ __align__(16) uint16_t sA_hi[BM][LDK];
    __shared__ __align__(16) uint16_t sA_lo[X_IS_BF16 ? 1 : BM][LDK];
    __shared__ __align__(16) uint16_t sB_hi[BN][LDK];
    __shared__ __align__(16) uint16_t sB_lo[W_IS_BF16 ? 1 : BN][LDK];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int wm   = wave & 1;   // 0..1 -> 64 M rows (4 M-tiles)
    const int wn   = wave >> 1;  // 0..3 -> 32 N cols (2 N-tiles)

    const int num_m = (M + BM - 1) / BM;
    const int num_n = (N + BN - 1) / BN;
    const int b     = blockIdx.x;
    const int group = b / (GM * num_n);
    const int fm    = group * GM;
    const int gsz   = min(GM, num_m - fm);
    const int mtile = fm + (b % (GM * num_n)) % gsz;
    const int ntile = ((b % (GM * num_n)) / gsz);
    const int m0    = mtile * BM;
    const int n0    = ntile * BN;

    const int nslabs = K / BK;
    const int rot    = (mtile * 2) % nslabs;

    const int sr = tid >> 2; // 0..63
    const int sq = tid & 3;  // 0..3

    float4 ax0[2], ax1[2], bw0[2], bw1[2];
    uint4  ax16[2], bw16[2];

    auto fetch_stage = [&](int slab) {
        const int k0 = slab * BK;
        const int kc = k0 + 8 * sq;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r_local = sr + p * 64;
            const int mc = min(m0 + r_local, M - 1);
            const int nc = min(n0 + r_local, N - 1);
            if constexpr (X_IS_BF16) {
                const uint16_t * xr = reinterpret_cast<const uint16_t *>(X + (size_t) mc * nb_x1) + kc;
                if (aligned16) {
                    ax16[p] = *reinterpret_cast<const uint4 *>(xr);
                } else {
                    uint16_t tmp[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) tmp[i] = xr[i];
                    ax16[p] = *reinterpret_cast<const uint4 *>(tmp);
                }
            } else {
                load_act8<ACT_F32>(X, nb_x1, nullptr, 0, mc, kc, aligned16 != 0, ax0[p], ax1[p]);
            }
            if constexpr (W_IS_BF16) {
                const uint16_t * wr = reinterpret_cast<const uint16_t *>(W + (size_t) nc * nb_w1) + kc;
                if (aligned16) {
                    bw16[p] = *reinterpret_cast<const uint4 *>(wr);
                } else {
                    uint16_t tmp[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) tmp[i] = wr[i];
                    bw16[p] = *reinterpret_cast<const uint4 *>(tmp);
                }
            } else {
                load_act8<ACT_F32>(W, nb_w1, nullptr, 0, nc, kc, aligned16 != 0, bw0[p], bw1[p]);
            }
        }
    };

    auto store_stage = [&]() {
        const int kc = 8 * sq;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r_local = sr + p * 64;
            if constexpr (X_IS_BF16) {
                *reinterpret_cast<uint4 *>(&sA_hi[r_local][kc]) = ax16[p];
            } else {
                const float vals[8] = { ax0[p].x, ax0[p].y, ax0[p].z, ax0[p].w, ax1[p].x, ax1[p].y, ax1[p].z, ax1[p].w };
                uint16_t hi8[8], lo8[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint16_t h = f32_to_bf16_rne(vals[i]);
                    hi8[i] = h;
                    lo8[i] = isfinite(vals[i]) ? f32_to_bf16_rne(vals[i] - bf16_bits_to_f32(h)) : 0;
                }
                *reinterpret_cast<uint4 *>(&sA_hi[r_local][kc]) = *reinterpret_cast<const uint4 *>(hi8);
                *reinterpret_cast<uint4 *>(&sA_lo[r_local][kc]) = *reinterpret_cast<const uint4 *>(lo8);
            }
            if constexpr (W_IS_BF16) {
                *reinterpret_cast<uint4 *>(&sB_hi[r_local][kc]) = bw16[p];
            } else {
                const float vals[8] = { bw0[p].x, bw0[p].y, bw0[p].z, bw0[p].w, bw1[p].x, bw1[p].y, bw1[p].z, bw1[p].w };
                uint16_t hi8[8], lo8[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint16_t h = f32_to_bf16_rne(vals[i]);
                    hi8[i] = h;
                    lo8[i] = isfinite(vals[i]) ? f32_to_bf16_rne(vals[i] - bf16_bits_to_f32(h)) : 0;
                }
                *reinterpret_cast<uint4 *>(&sB_hi[r_local][kc]) = *reinterpret_cast<const uint4 *>(hi8);
                *reinterpret_cast<uint4 *>(&sB_lo[r_local][kc]) = *reinterpret_cast<const uint4 *>(lo8);
            }
        }
    };

    f8 acc[4][2];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            acc[i][j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    int cur_slab = rot;
    fetch_stage(cur_slab);
    store_stage();
    __syncthreads();

    const int ar = 64 * wm + l16;
    const int br = 32 * wn + l16;

#pragma nounroll
    for (int s = 0; s < nslabs; ++s) {
        const bool more = (s + 1 < nslabs);
        if (more) {
            if (++cur_slab == nslabs) {
                cur_slab = 0;
            }
            fetch_stage(cur_slab);
        }
#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            const hb16 ah0 = load_hb16(&sA_hi[ar +  0][ks]);
            const hb16 ah1 = load_hb16(&sA_hi[ar + 16][ks]);
            const hb16 ah2 = load_hb16(&sA_hi[ar + 32][ks]);
            const hb16 ah3 = load_hb16(&sA_hi[ar + 48][ks]);
            const hb16 bh0 = load_hb16(&sB_hi[br +  0][ks]);
            const hb16 bh1 = load_hb16(&sB_hi[br + 16][ks]);

            acc[0][0] = wmma_bf16(ah0, bh0, acc[0][0]); acc[1][0] = wmma_bf16(ah1, bh0, acc[1][0]);
            acc[2][0] = wmma_bf16(ah2, bh0, acc[2][0]); acc[3][0] = wmma_bf16(ah3, bh0, acc[3][0]);
            acc[0][1] = wmma_bf16(ah0, bh1, acc[0][1]); acc[1][1] = wmma_bf16(ah1, bh1, acc[1][1]);
            acc[2][1] = wmma_bf16(ah2, bh1, acc[2][1]); acc[3][1] = wmma_bf16(ah3, bh1, acc[3][1]);

            if constexpr (!W_IS_BF16) {
                const hb16 bl0 = load_hb16(&sB_lo[br +  0][ks]);
                const hb16 bl1 = load_hb16(&sB_lo[br + 16][ks]);
                acc[0][0] = wmma_bf16(ah0, bl0, acc[0][0]); acc[1][0] = wmma_bf16(ah1, bl0, acc[1][0]);
                acc[2][0] = wmma_bf16(ah2, bl0, acc[2][0]); acc[3][0] = wmma_bf16(ah3, bl0, acc[3][0]);
                acc[0][1] = wmma_bf16(ah0, bl1, acc[0][1]); acc[1][1] = wmma_bf16(ah1, bl1, acc[1][1]);
                acc[2][1] = wmma_bf16(ah2, bl1, acc[2][1]); acc[3][1] = wmma_bf16(ah3, bl1, acc[3][1]);
            }
            if constexpr (!X_IS_BF16) {
                const hb16 al0 = load_hb16(&sA_lo[ar +  0][ks]);
                const hb16 al1 = load_hb16(&sA_lo[ar + 16][ks]);
                const hb16 al2 = load_hb16(&sA_lo[ar + 32][ks]);
                const hb16 al3 = load_hb16(&sA_lo[ar + 48][ks]);
                acc[0][0] = wmma_bf16(al0, bh0, acc[0][0]); acc[1][0] = wmma_bf16(al1, bh0, acc[1][0]);
                acc[2][0] = wmma_bf16(al2, bh0, acc[2][0]); acc[3][0] = wmma_bf16(al3, bh0, acc[3][0]);
                acc[0][1] = wmma_bf16(al0, bh1, acc[0][1]); acc[1][1] = wmma_bf16(al1, bh1, acc[1][1]);
                acc[2][1] = wmma_bf16(al2, bh1, acc[2][1]); acc[3][1] = wmma_bf16(al3, bh1, acc[3][1]);
            }
        }
        if (more) {
            __syncthreads();
            store_stage();
            __syncthreads();
        }
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int n = n0 + 32 * wn + 16 * j + l16;
            if (n >= N) {
                continue;
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = m0 + 64 * wm + 16 * i + 2 * e + hi;
                if (m < M) {
                    Y[(size_t) m * sd1 + n] = acc[i][j][e] * out_scale;
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(W, nb_w1, X, nb_x1, Y, sd1, M, N, K, out_scale, aligned16);
#endif
}

static bool tensor_is_local_gpu(int dev, const ggml_tensor * t) {
    if (!t) {
        return false;
    }
    if (!t->buffer) {
        return true;
    }
    const ggml_backend_buffer_type_t buft = t->buffer->buft;
    if (buft == ggml_backend_cuda_buffer_type(dev)) {
        return true;
    }
    if (ggml_cuda_info().devices[dev].integrated && buft == ggml_backend_cuda_host_buffer_type()) {
        return true;
    }
    return false;
}

static bool common_shape_ok(int dev, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int min_m) {
    if (!tensor_is_local_gpu(dev, src0) || !tensor_is_local_gpu(dev, src1) || !tensor_is_local_gpu(dev, dst)) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32 || (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16)) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
        dst->ne[2]  != 1 || dst->ne[3]  != 1) {
        return false;
    }
    if (src0->nb[0] != ggml_type_size(src0->type) ||
        src1->nb[0] != ggml_type_size(src1->type) ||
        dst->nb[0]  != sizeof(float) || (dst->nb[1] % sizeof(float)) != 0) {
        return false;
    }
    const int64_t K = src0->ne[0];
    const int64_t N = src0->ne[1];
    const int64_t M = src1->ne[1];
    if (M < min_m || N < 16 || K <= 0 || K > INT32_MAX || N > INT32_MAX || M > INT32_MAX) {
        return false;
    }
    return true;
}

} // namespace wmma1151

#endif // defined(GGML_USE_HIP)

bool ggml_cuda_gfx1151_wmma_mul_mat(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst,
        float out_scale,
        const ggml_tensor * sigmoid_gate) {
#if defined(GGML_USE_HIP)
    if (!ggml_cuda_gfx1151_wmma_enabled()) {
        return false;
    }
    if (ggml_get_src_scale(dst, 0) != nullptr) {
        return false;
    }
    if (dst->op == GGML_OP_MUL_MAT && ggml_get_op_params_i32(dst, 1) != GGML_HINT_NONE) {
        return false;
    }
    if (!wmma1151::common_shape_ok(ctx.device, src0, src1, dst, /*min_m=*/ 64)) {
        return false;
    }

    const int M = (int) src1->ne[1];
    const int N = (int) src0->ne[1];
    const int K = (int) src0->ne[0];
    const size_t sd1 = dst->nb[1] / sizeof(float);
    cudaStream_t stream = ctx.stream();

    if (src0->type == GGML_TYPE_Q8_0 || src0->type == GGML_TYPE_Q5_K) {
        const int req_k = (src0->type == GGML_TYPE_Q5_K) ? 256 : 64;
        if (K % req_k != 0 || ((uintptr_t) src0->data & 1U) != 0U || (src0->nb[1] & 1U) != 0U) {
            return false;
        }
        if (sigmoid_gate != nullptr) {
            if (!wmma1151::tensor_is_local_gpu(ctx.device, sigmoid_gate) ||
                src1->type != GGML_TYPE_F32 || sigmoid_gate->type != GGML_TYPE_F32 ||
                !ggml_are_same_shape(src1, sigmoid_gate) || sigmoid_gate->nb[0] != sizeof(float)) {
                return false;
            }
        }
        const bool aligned16 = (((uintptr_t) src1->data & 15U) == 0U) && ((src1->nb[1] & 15U) == 0U) &&
            (!sigmoid_gate || ((((uintptr_t) sigmoid_gate->data & 15U) == 0U) && ((sigmoid_gate->nb[1] & 15U) == 0U)));

        const uint8_t * W = (const uint8_t *) src0->data;
        const uint8_t * X = (const uint8_t *) src1->data;
        const uint8_t * G = sigmoid_gate ? (const uint8_t *) sigmoid_gate->data : nullptr;
        const size_t nb_g1 = sigmoid_gate ? sigmoid_gate->nb[1] : 0;
        float * Y = (float *) dst->data;

        // Fast 1-pass direct-F32 path for tall-K medium-N (e.g. hc_*_down_inject N=260, K=8192):
        // BN=272 covers all N<=272 in a SINGLE N-tile, reading 134 MB X once without any FP16 pre-pack pass!
        const bool w_aligned4 = (((uintptr_t) W & 3U) == 0U) && ((src0->nb[1] & 3U) == 0U);
        if (src0->type == GGML_TYPE_Q8_0 && w_aligned4 && sigmoid_gate == nullptr &&
            src1->type == GGML_TYPE_F32 && M >= 64 && N >= 129 && N <= 272 && K >= 2048) {
            const unsigned grid = (unsigned) (((M + 31) / 32) * ((N + 271) / 272));
            wmma1151::wmma_gemm_f32_q8_1pass_32x272_kernel<<<grid, 256, 0, stream>>>(
                W, src0->nb[1], X, src1->nb[1], Y, sd1, M, N, K, out_scale, aligned16 ? 1 : 0);
            return true;
        }

        // Fast pre-packed padded-FP16 activation path for Q8_0 (40+ TFLOPS 128x256 & 96x160):
        if (src0->type == GGML_TYPE_Q8_0 && w_aligned4 && M >= 96 && N >= 128) {
            const int ldx = K + 64; // +128B row padding avoids 4 KB channel camping and fits in 32 MB MALL
            ggml_cuda_pool_alloc<_Float16> x16_buf(ctx.pool(), (size_t) M * ldx);
            const int64_t total8 = (int64_t) M * (K >> 3);
            const unsigned pack_grid = (unsigned) std::min<int64_t>((total8 + 255) / 256, 4096);
            if (sigmoid_gate) {
                wmma1151::pack_act_f16_padded_kernel<wmma1151::ACT_SIGMUL><<<pack_grid, 256, 0, stream>>>(
                    X, src1->nb[1], G, nb_g1, x16_buf.get(), M, K, ldx, aligned16 ? 1 : 0);
            } else if (src1->type == GGML_TYPE_BF16) {
                wmma1151::pack_act_f16_padded_kernel<wmma1151::ACT_BF16><<<pack_grid, 256, 0, stream>>>(
                    X, src1->nb[1], nullptr, 0, x16_buf.get(), M, K, ldx, aligned16 ? 1 : 0);
            } else {
                wmma1151::pack_act_f16_padded_kernel<wmma1151::ACT_F32><<<pack_grid, 256, 0, stream>>>(
                    X, src1->nb[1], nullptr, 0, x16_buf.get(), M, K, ldx, aligned16 ? 1 : 0);
            }

            if (N >= 512 && M >= 128) {
                const unsigned grid = (unsigned) (((M + 127) / 128) * ((N + 255) / 256));
                wmma1151::wmma_gemm_f16_q8_bk64_128x256_kernel<<<grid, 256, 0, stream>>>(
                    W, src0->nb[1], x16_buf.get(), ldx, Y, sd1, M, N, K, out_scale);
            } else {
                const unsigned grid = (unsigned) (((M + 95) / 96) * ((N + 159) / 160));
                wmma1151::wmma_gemm_f16_q8_bk64_96x160_kernel<<<grid, 192, 0, stream>>>(
                    W, src0->nb[1], x16_buf.get(), ldx, Y, sd1, M, N, K, out_scale);
            }
            return true;
        }

        const bool use_large = (N >= 512 && M >= 128 && sigmoid_gate == nullptr);
        auto dispatch_q = [&](auto is_q5k_tag, auto act_tag) {
            constexpr bool IS_Q5K = decltype(is_q5k_tag)::value;
            constexpr int  ACT    = decltype(act_tag)::value;
            if (use_large) {
                const unsigned grid = (unsigned) (((M + 127) / 128) * ((N + 127) / 128));
                wmma1151::wmma_gemm_quant_kernel<IS_Q5K, 128, 128, 8, ACT><<<grid, 256, 0, stream>>>(
                    W, src0->nb[1], X, src1->nb[1], G, nb_g1, Y, sd1, M, N, K, out_scale, aligned16 ? 1 : 0);
            } else {
                const unsigned grid = (unsigned) (((M + 63) / 64) * ((N + 63) / 64));
                wmma1151::wmma_gemm_quant_kernel<IS_Q5K, 64, 64, 4, ACT><<<grid, 128, 0, stream>>>(
                    W, src0->nb[1], X, src1->nb[1], G, nb_g1, Y, sd1, M, N, K, out_scale, aligned16 ? 1 : 0);
            }
        };

        if (src0->type == GGML_TYPE_Q8_0) {
            if (sigmoid_gate) {
                dispatch_q(std::false_type{}, std::integral_constant<int, wmma1151::ACT_SIGMUL>{});
            } else if (src1->type == GGML_TYPE_BF16) {
                dispatch_q(std::false_type{}, std::integral_constant<int, wmma1151::ACT_BF16>{});
            } else {
                dispatch_q(std::false_type{}, std::integral_constant<int, wmma1151::ACT_F32>{});
            }
        } else {
            if (sigmoid_gate) {
                dispatch_q(std::true_type{}, std::integral_constant<int, wmma1151::ACT_SIGMUL>{});
            } else if (src1->type == GGML_TYPE_BF16) {
                dispatch_q(std::true_type{}, std::integral_constant<int, wmma1151::ACT_BF16>{});
            } else {
                dispatch_q(std::true_type{}, std::integral_constant<int, wmma1151::ACT_F32>{});
            }
        }
        return true;
    }

    if ((src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_BF16) && sigmoid_gate == nullptr) {
        if (K % 32 != 0) {
            return false;
        }
        const bool aligned16 = (((uintptr_t) src0->data & 15U) == 0U) && ((src0->nb[1] & 15U) == 0U) &&
                               (((uintptr_t) src1->data & 15U) == 0U) && ((src1->nb[1] & 15U) == 0U);
        const uint8_t * W = (const uint8_t *) src0->data;
        const uint8_t * X = (const uint8_t *) src1->data;
        float * Y = (float *) dst->data;

        if (M >= 128 && N >= 128) {
            const unsigned grid128 = (unsigned) (((M + 127) / 128) * ((N + 127) / 128));
            if (src0->type == GGML_TYPE_BF16) {
                if (src1->type == GGML_TYPE_BF16) {
                    wmma1151::wmma_gemm_bf16x2_128x128_kernel<true, true><<<grid128, 256, 0, stream>>>(
                        W, src0->nb[1], X, src1->nb[1], Y, sd1, M, N, K, out_scale, aligned16 ? 1 : 0);
                } else {
                    wmma1151::wmma_gemm_bf16x2_128x128_kernel<true, false><<<grid128, 256, 0, stream>>>(
                        W, src0->nb[1], X, src1->nb[1], Y, sd1, M, N, K, out_scale, aligned16 ? 1 : 0);
                }
            } else {
                if (src1->type == GGML_TYPE_BF16) {
                    wmma1151::wmma_gemm_bf16x2_128x128_kernel<false, true><<<grid128, 256, 0, stream>>>(
                        W, src0->nb[1], X, src1->nb[1], Y, sd1, M, N, K, out_scale, aligned16 ? 1 : 0);
                } else {
                    wmma1151::wmma_gemm_bf16x2_128x128_kernel<false, false><<<grid128, 256, 0, stream>>>(
                        W, src0->nb[1], X, src1->nb[1], Y, sd1, M, N, K, out_scale, aligned16 ? 1 : 0);
                }
            }
            return true;
        }

        const unsigned grid = (unsigned) (((M + 63) / 64) * ((N + 63) / 64));
        if (src0->type == GGML_TYPE_BF16) {
            if (src1->type == GGML_TYPE_BF16) {
                wmma1151::wmma_gemm_bf16x2_kernel<true, true><<<grid, 128, 0, stream>>>(
                    W, src0->nb[1], X, src1->nb[1], Y, sd1, M, N, K, out_scale, aligned16 ? 1 : 0);
            } else {
                wmma1151::wmma_gemm_bf16x2_kernel<true, false><<<grid, 128, 0, stream>>>(
                    W, src0->nb[1], X, src1->nb[1], Y, sd1, M, N, K, out_scale, aligned16 ? 1 : 0);
            }
        } else {
            if (src1->type == GGML_TYPE_BF16) {
                wmma1151::wmma_gemm_bf16x2_kernel<false, true><<<grid, 128, 0, stream>>>(
                    W, src0->nb[1], X, src1->nb[1], Y, sd1, M, N, K, out_scale, aligned16 ? 1 : 0);
            } else {
                wmma1151::wmma_gemm_bf16x2_kernel<false, false><<<grid, 128, 0, stream>>>(
                    W, src0->nb[1], X, src1->nb[1], Y, sd1, M, N, K, out_scale, aligned16 ? 1 : 0);
            }
        }
        return true;
    }

    return false;
#else
    GGML_UNUSED_VARS(ctx, src0, src1, dst, out_scale, sigmoid_gate);
    return false;
#endif
}

bool ggml_cuda_gfx1151_wmma_mul_mat_swiglu(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0_up,
        const ggml_tensor * src0_gate,
        const ggml_tensor * src1,
        ggml_tensor * dst) {
#if defined(GGML_USE_HIP)
    if (!ggml_cuda_gfx1151_wmma_enabled()) {
        return false;
    }
    if (!wmma1151::common_shape_ok(ctx.device, src0_up, src1, dst, /*min_m=*/ 64) ||
        !wmma1151::tensor_is_local_gpu(ctx.device, src0_gate)) {
        return false;
    }
    if (!src0_gate || src0_gate->type != src0_up->type ||
        !ggml_are_same_shape(src0_up, src0_gate) || !ggml_are_same_stride(src0_up, src0_gate)) {
        return false;
    }
    if (src0_up->type != GGML_TYPE_Q8_0 && src0_up->type != GGML_TYPE_Q5_K) {
        return false;
    }
    const int K = (int) src0_up->ne[0];
    const int N = (int) src0_up->ne[1];
    const int M = (int) src1->ne[1];
    const int req_k = (src0_up->type == GGML_TYPE_Q5_K) ? 256 : 64;
    if (K % req_k != 0 || ((uintptr_t) src0_up->data & 1U) != 0U ||
        ((uintptr_t) src0_gate->data & 1U) != 0U || (src0_up->nb[1] & 1U) != 0U) {
        return false;
    }

    const bool aligned16 = (((uintptr_t) src1->data & 15U) == 0U) && ((src1->nb[1] & 15U) == 0U);
    const unsigned grid = (unsigned) (((M + 127) / 128) * ((N + 63) / 64));
    const size_t sd1 = dst->nb[1] / sizeof(float);
    const int x_bf16 = (src1->type == GGML_TYPE_BF16) ? 1 : 0;

    if (src0_up->type == GGML_TYPE_Q8_0) {
        wmma1151::wmma_gemm_swiglu_quant_kernel<false><<<grid, 256, 0, ctx.stream()>>>(
            (const uint8_t *) src0_up->data, (const uint8_t *) src0_gate->data, src0_up->nb[1],
            (const uint8_t *) src1->data, src1->nb[1], x_bf16, (float *) dst->data, sd1, M, N, K, aligned16 ? 1 : 0);
    } else {
        wmma1151::wmma_gemm_swiglu_quant_kernel<true><<<grid, 256, 0, ctx.stream()>>>(
            (const uint8_t *) src0_up->data, (const uint8_t *) src0_gate->data, src0_up->nb[1],
            (const uint8_t *) src1->data, src1->nb[1], x_bf16, (float *) dst->data, sd1, M, N, K, aligned16 ? 1 : 0);
    }
    return true;
#else
    GGML_UNUSED_VARS(ctx, src0_up, src0_gate, src1, dst);
    return false;
#endif
}

bool ggml_cuda_gfx1151_wmma_hc_up_pre_gated(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w_up,
        const ggml_tensor * lo_in,
        const ggml_tensor * xn_3d,
        ggml_tensor * dst,
        float scale,
        bool apply_silu_in) {
#if defined(GGML_USE_HIP)
    if (!ggml_cuda_gfx1151_wmma_enabled()) {
        return false;
    }
    if (!wmma1151::tensor_is_local_gpu(ctx.device, w_up) ||
        !wmma1151::tensor_is_local_gpu(ctx.device, lo_in) ||
        !wmma1151::tensor_is_local_gpu(ctx.device, xn_3d) ||
        !wmma1151::tensor_is_local_gpu(ctx.device, dst)) {
        return false;
    }
    if ((w_up->type != GGML_TYPE_Q8_0 && w_up->type != GGML_TYPE_Q5_K) ||
        lo_in->type != GGML_TYPE_F32 || xn_3d->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t K      = w_up->ne[0];
    const int64_t hc     = xn_3d->ne[1];
    const int64_t n_embd = xn_3d->ne[0];
    const int64_t M      = xn_3d->ne[2];
    if (hc != 4 || w_up->ne[1] != 4 * n_embd || w_up->ne[2] != 1 || w_up->ne[3] != 1 ||
        lo_in->ne[0] != K || lo_in->ne[1] != M || lo_in->ne[2] != 1 || lo_in->ne[3] != 1 ||
        xn_3d->ne[3] != 1 || dst->ne[0] != n_embd || dst->ne[1] != M || dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }
    const int req_k = (w_up->type == GGML_TYPE_Q5_K) ? 256 : 64;
    if (M < 32 || K <= 0 || K % req_k != 0 || n_embd <= 0 ||
        w_up->nb[0] != ggml_type_size(w_up->type) || lo_in->nb[0] != sizeof(float) ||
        xn_3d->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float) ||
        (xn_3d->nb[1] % sizeof(float)) != 0 || (xn_3d->nb[2] % sizeof(float)) != 0 ||
        (dst->nb[1] % sizeof(float)) != 0 || ((uintptr_t) w_up->data & 1U) != 0U || (w_up->nb[1] & 1U) != 0U) {
        return false;
    }

    const bool aligned16    = (((uintptr_t) lo_in->data & 15U) == 0U) && ((lo_in->nb[1] & 15U) == 0U);
    const bool aligned_xn16 = (((uintptr_t) xn_3d->data & 15U) == 0U) && ((xn_3d->nb[1] & 15U) == 0U) &&
                              ((xn_3d->nb[2] & 15U) == 0U) && (((uintptr_t) dst->data & 15U) == 0U) && ((dst->nb[1] & 15U) == 0U);
    const unsigned num_e = (unsigned) ((n_embd + 63) / 64);
    const unsigned num_m = (unsigned) ((M + 63) / 64);
    const unsigned grid  = num_e * num_m;
    const size_t sx1 = xn_3d->nb[1] / sizeof(float);
    const size_t sx2 = xn_3d->nb[2] / sizeof(float);
    const size_t sd1 = dst->nb[1] / sizeof(float);

    if (w_up->type == GGML_TYPE_Q8_0) {
        if (apply_silu_in) {
            wmma1151::wmma_hc_up_pre_gated_kernel<false, true><<<grid, 256, 0, ctx.stream()>>>(
                (const uint8_t *) w_up->data, w_up->nb[1], (const uint8_t *) lo_in->data, lo_in->nb[1],
                (const float *) xn_3d->data, sx1, sx2, (float *) dst->data, sd1,
                (int) M, (int) n_embd, (int) K, scale, aligned16 ? 1 : 0, aligned_xn16 ? 1 : 0);
        } else {
            wmma1151::wmma_hc_up_pre_gated_kernel<false, false><<<grid, 256, 0, ctx.stream()>>>(
                (const uint8_t *) w_up->data, w_up->nb[1], (const uint8_t *) lo_in->data, lo_in->nb[1],
                (const float *) xn_3d->data, sx1, sx2, (float *) dst->data, sd1,
                (int) M, (int) n_embd, (int) K, scale, aligned16 ? 1 : 0, aligned_xn16 ? 1 : 0);
        }
    } else {
        if (apply_silu_in) {
            wmma1151::wmma_hc_up_pre_gated_kernel<true, true><<<grid, 256, 0, ctx.stream()>>>(
                (const uint8_t *) w_up->data, w_up->nb[1], (const uint8_t *) lo_in->data, lo_in->nb[1],
                (const float *) xn_3d->data, sx1, sx2, (float *) dst->data, sd1,
                (int) M, (int) n_embd, (int) K, scale, aligned16 ? 1 : 0, aligned_xn16 ? 1 : 0);
        } else {
            wmma1151::wmma_hc_up_pre_gated_kernel<true, false><<<grid, 256, 0, ctx.stream()>>>(
                (const uint8_t *) w_up->data, w_up->nb[1], (const uint8_t *) lo_in->data, lo_in->nb[1],
                (const float *) xn_3d->data, sx1, sx2, (float *) dst->data, sd1,
                (int) M, (int) n_embd, (int) K, scale, aligned16 ? 1 : 0, aligned_xn16 ? 1 : 0);
        }
    }
    return true;
#else
    GGML_UNUSED_VARS(ctx, w_up, lo_in, xn_3d, dst, scale, apply_silu_in);
    return false;
#endif
}
