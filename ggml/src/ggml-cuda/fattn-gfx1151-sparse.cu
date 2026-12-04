// gfx1151 (RDNA 3.5, wave32) hardware-intrinsic QSA Sparse Flash Attention (D = DV = 256, GQA = 8, F16 KV):
//   1. Vectorized uint4 + v_mbcnt sparse mask compaction (supports ncols1 = 1 and ncols1 = 8).
//   2. Prefill (nq > 4): Transposed double-buffered WMMA (v_wmma_f32_16x16x16_f16_w32) + v_permlanex16_b32
//      with 1-warp-per-cell 512B coalesced global_load_b128 sparse KV gathers (handles both sparse & dense).
//   3. Decode (nq <= 4): Split-K sparse-gather kernel with 512B coalesced uint4 K loads, DPP + v_permlanex16_b32
//      warp reductions, coalesced V accumulation, and fast Split-K online-softmax combine.

#include "fattn-gfx1151-sparse.cuh"
#include "fattn-common.cuh"
#include "convert.cuh"

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace fa1151_qsa {

constexpr int D    = 256;
constexpr int G    = 8;
constexpr int NTOK = 8;      // 8 tokens * 8 GQA = 64 query rows = 4 WMMA row groups
constexpr int NW   = 8;      // 8 waves = 256 threads (4 row groups * 2 DV halves)
constexpr int NT   = NW * 32;
constexpr int BN   = 16;     // KV cells per WMMA tile
constexpr int DVH  = D / 2;  // 128 output dims per wave
constexpr int QS   = D + 8;  // padded K LDS row stride (halves)
// Pad Vt by 2 halves (1 dword) per 8 rows so lstore bank stride is 65 dwords (gcd(65,32) == 1 -> zero bank conflicts!)
constexpr int VT_SIZE = D * BN + (D / 8) * 2;
static __device__ __forceinline__ int vt_off(int r) {
    return r * BN + (r >> 3) * 2;
}
constexpr float LOG2E = 1.44269504088896341f;

#if defined(GGML_USE_HIP)

#if defined(RDNA3)
typedef _Float16 h16 __attribute__((ext_vector_type(16)));
typedef float    f8  __attribute__((ext_vector_type(8)));

static __device__ __forceinline__ f8 wmma_f16_f32(h16 a, h16 b, f8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}

static __device__ __forceinline__ h16 load_vt_frag(const _Float16 * p) {
    const uint32_t * u = reinterpret_cast<const uint32_t *>(p);
    const uint32_t w[8] = { u[0], u[1], u[2], u[3], u[4], u[5], u[6], u[7] };
    return __builtin_bit_cast(h16, w);
}

static __device__ __forceinline__ float swap16f(float x) {
    return __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(x), 0x76543210, 0xfedcba98, false, true));
}

static __device__ __forceinline__ float swap16f_keep(float x) {
    return __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(x), __float_as_int(x), 0x76543210, 0xfedcba98, false, false));
}

static __device__ __forceinline__ uint32_t swap16u(uint32_t x) {
    return (uint32_t) __builtin_amdgcn_permlanex16(0, (int) x, 0x76543210, 0xfedcba98, false, true);
}

static __device__ __forceinline__ float wave_sum32(float x) {
    x += __int_as_float(__builtin_amdgcn_update_dpp(__float_as_int(x), __float_as_int(x), 0x0b1, 0xf, 0xf, true));
    x += __int_as_float(__builtin_amdgcn_update_dpp(__float_as_int(x), __float_as_int(x), 0x04e, 0xf, 0xf, true));
    x += __int_as_float(__builtin_amdgcn_update_dpp(__float_as_int(x), __float_as_int(x), 0x141, 0xf, 0xf, true));
    x += __int_as_float(__builtin_amdgcn_update_dpp(__float_as_int(x), __float_as_int(x), 0x128, 0xf, 0xf, true));
    x += swap16f(x);
    return x;
}

static __device__ __forceinline__ float wave_max32(float x) {
    x = fmaxf(x, __int_as_float(__builtin_amdgcn_update_dpp(__float_as_int(x), __float_as_int(x), 0x0b1, 0xf, 0xf, false)));
    x = fmaxf(x, __int_as_float(__builtin_amdgcn_update_dpp(__float_as_int(x), __float_as_int(x), 0x04e, 0xf, 0xf, false)));
    x = fmaxf(x, __int_as_float(__builtin_amdgcn_update_dpp(__float_as_int(x), __float_as_int(x), 0x141, 0xf, 0xf, false)));
    x = fmaxf(x, __int_as_float(__builtin_amdgcn_update_dpp(__float_as_int(x), __float_as_int(x), 0x128, 0xf, 0xf, false)));
    x = fmaxf(x, swap16f_keep(x));
    return x;
}
#endif // defined(RDNA3)

// =================================================================================================
// 1. Vectorized mask compaction: uint4 loads (8 halfs/load) + v_mbcnt_lo_u32_b32
// =================================================================================================
template <int NCOLS1, bool OOB, bool VEC8>
__launch_bounds__(256, 2)
static __global__ void compact_mask_gfx1151(
        const half * __restrict__ mask_ptr,
        int32_t * __restrict__ indices_ptr,
        int32_t * __restrict__ counts_ptr,
        const int ne30,
        const int n_queries,
        const int cap,
        const int64_t s31,
        const int64_t s33) {
#if defined(RDNA3)
    const int tid      = threadIdx.x;
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int group    = blockIdx.x;
    const int sequence = blockIdx.y;

    const int q0 = group * NCOLS1;
    const int q_valid = min(NCOLS1, n_queries - q0);

    const uint16_t * mask = (const uint16_t *) (mask_ptr + sequence * s33 + q0 * s31);
    int32_t * indices = indices_ptr + ((int64_t) sequence * gridDim.x + group) * cap;

    __shared__ int warp_offsets[8];
    int row_count = 0;

    if constexpr (VEC8) {
        // Each lane loads 8 consecutive halfs (uint4 = 16 bytes) -> 32 lanes = 256 halfs/warp, 2048 halfs/block
        const int ne30_v8 = ne30 >> 3;
        const int64_t s31_v8 = s31 >> 3;
        const uint4 * mask_v8 = (const uint4 *) mask;
        constexpr bool PACK_QMASK8 = (NCOLS1 == 8);
        const bool can_pack_qmask8 = PACK_QMASK8 && (ne30 < (1 << 24));
        int any_nonzero_finite = 0;

        for (int blk0 = 0; blk0 < ne30_v8; blk0 += 256) {
            const int iv8 = blk0 + tid;
            uint32_t sel_bits = 0; // bit e in [0..7] set if cell (iv8*8 + e) is finite in any query of group
            uint8_t  qmask[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            if (iv8 < ne30_v8) {
#pragma unroll
                for (int q = 0; q < NCOLS1; ++q) {
                    if (!OOB || q < q_valid) {
                        const uint4 v = mask_v8[(int64_t) q * s31_v8 + iv8];
                        const uint32_t words[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
                        for (int w = 0; w < 4; ++w) {
                            const uint32_t lo16 = words[w] & 0xFFFFu;
                            const uint32_t hi16 = words[w] >> 16;
                            const bool f_lo = ((lo16 & 0x7C00u) != 0x7C00u);
                            const bool f_hi = ((hi16 & 0x7C00u) != 0x7C00u);
                            sel_bits |= (uint32_t) f_lo << (2 * w);
                            sel_bits |= (uint32_t) f_hi << (2 * w + 1);
                            if constexpr (PACK_QMASK8) {
                                if (f_lo) {
                                    qmask[2 * w]     |= (uint8_t) (1u << q);
                                    any_nonzero_finite |= (int) ((lo16 & 0x7FFFu) != 0u);
                                }
                                if (f_hi) {
                                    qmask[2 * w + 1] |= (uint8_t) (1u << q);
                                    any_nonzero_finite |= (int) ((hi16 & 0x7FFFu) != 0u);
                                }
                            }
                        }
                    }
                }
            }

            const int lane_cnt = __popc(sel_bits);
            // Warp prefix sum over lane_cnt (zero LDS via DPP + permlanex16)
            int lane_incl = lane_cnt;
            lane_incl += __builtin_amdgcn_update_dpp(0, lane_incl, 0x111, 0xf, 0xf, true);
            lane_incl += __builtin_amdgcn_update_dpp(0, lane_incl, 0x112, 0xf, 0xf, true);
            lane_incl += __builtin_amdgcn_update_dpp(0, lane_incl, 0x114, 0xf, 0xf, true);
            lane_incl += __builtin_amdgcn_update_dpp(0, lane_incl, 0x118, 0xf, 0xf, true);
            const int lo15 = __builtin_amdgcn_permlanex16(lane_incl, lane_incl, 0xffffffff, 0xffffffff, false, false);
            if (lane >= 16) {
                lane_incl += lo15;
            }
            const int lane_excl = lane_incl - lane_cnt;

            if (lane == 31) {
                warp_offsets[warp] = lane_incl;
            }
            __syncthreads();

            int warp_base = 0;
            int chunk_total = 0;
#pragma unroll
            for (int iw = 0; iw < 8; ++iw) {
                const int wc = warp_offsets[iw];
                if (iw < warp) warp_base += wc;
                chunk_total += wc;
            }

            if (sel_bits != 0) {
                int dst = row_count + warp_base + lane_excl;
                const int base_cell = iv8 << 3;
                while (sel_bits != 0 && dst < cap) {
                    const int bit = __ffs(sel_bits) - 1;
                    int32_t packed = base_cell + bit;
                    if constexpr (PACK_QMASK8) {
                        if (can_pack_qmask8) {
                            packed |= ((int32_t) qmask[bit] << 24);
                        }
                    }
                    indices[dst++] = packed;
                    sel_bits &= sel_bits - 1u;
                }
            }
            row_count += chunk_total;
            __syncthreads();
        }
        if constexpr (PACK_QMASK8) {
            const int block_any_nz = __syncthreads_or(any_nonzero_finite);
            const int count = min(row_count, cap);
            if (tid == 0) {
                counts_ptr[(int64_t) sequence * gridDim.x + group] =
                    count | ((can_pack_qmask8 && block_any_nz == 0) ? 0x40000000 : 0);
            }
            return;
        }
    } else {
        // General path: 8 cells per lane per iteration using v_mbcnt_lo_u32_b32
        for (int i0 = 0; i0 < ne30; i0 += 2048) {
            uint32_t m_ballot[8];
            int warp_cnt = 0;
#pragma unroll
            for (int item = 0; item < 8; ++item) {
                const int i = i0 + (warp * 8 + item) * 32 + lane;
                bool sel = false;
                if (i < ne30) {
#pragma unroll
                    for (int q = 0; q < NCOLS1; ++q) {
                        if (!OOB || q < q_valid) {
                            const uint16_t bits = mask[(int64_t) q * s31 + i];
                            sel |= ((bits & 0x7C00u) != 0x7C00u);
                        }
                    }
                }
                const uint32_t b = (uint32_t) __ballot(sel);
                m_ballot[item] = b;
                warp_cnt += __popc(b);
            }
            if (lane == 0) {
                warp_offsets[warp] = warp_cnt;
            }
            __syncthreads();

            int warp_base = 0;
            int chunk_total = 0;
#pragma unroll
            for (int iw = 0; iw < 8; ++iw) {
                const int wc = warp_offsets[iw];
                if (iw < warp) warp_base += wc;
                chunk_total += wc;
            }

            int item_off = 0;
#pragma unroll
            for (int item = 0; item < 8; ++item) {
                const uint32_t b = m_ballot[item];
                const int i = i0 + (warp * 8 + item) * 32 + lane;
                if (b & (1u << lane)) {
                    const int rank = (int) __builtin_amdgcn_mbcnt_lo(b, 0u);
                    const int dst = row_count + warp_base + item_off + rank;
                    if (dst < cap) {
                        indices[dst] = i;
                    }
                }
                item_off += __popc(b);
            }
            row_count += chunk_total;
            __syncthreads();
        }
    }

    const int count = min(row_count, cap);
    if (tid == 0) {
        counts_ptr[(int64_t) sequence * gridDim.x + group] = count;
    }
#else
    GGML_UNUSED_VARS(mask_ptr, indices_ptr, counts_ptr, ne30, n_queries, cap, s31, s33);
    NO_DEVICE_CODE;
#endif
}

// =================================================================================================
// 2. Prefill WMMA Kernel (D=256, GQA=8, NTOK=8, NW=8, BN=16) - Sparse AND Dense
// =================================================================================================
struct prefill_params {
    const float * q;
    const half  * k;
    const half  * v;
    const half  * mask;
    const int32_t * indices;
    const int32_t * counts;
    float * o;
    int64_t q_nb1, q_nb2, q_nb3;
    int64_t k_nb1, k_nb2, k_nb3;
    int64_t v_nb1, v_nb2, v_nb3;
    int64_t m_nb1, m_nb3;
    int nq, nkv, n_head, n_head_kv, n_stream, ne13, ne23, ne33;
    int cap;
    float scale;
};

template <bool SPARSE>
__launch_bounds__(NT, 1)
static __global__ void flash_attn_prefill_gfx1151(const prefill_params p) {
#if defined(RDNA3)
    // Stage Q in LDS (32 KiB) so qb[16] does not consume 128 VGPRs and cause register spills!
    // Single-buffered Ks (8.4 KiB) + Vt (8.2 KiB) + Ms (0.25 KiB) + Qs (33.8 KiB) = 50.6 KiB (< 64 KiB LDS),
    // with global prefetch into pk0/pk1/pv0/pv1 overlapped with WMMA compute -> 0 VGPR spills!
    __shared__ __align__(16) _Float16 Qs[64 * QS];
    __shared__ __align__(16) _Float16 Ks[BN * QS];
    __shared__ __align__(16) _Float16 Vt[VT_SIZE];
    __shared__ __align__(16) _Float16 Ms[NTOK * BN];
    __shared__ uint8_t Ms_bits[BN];
    __shared__ int kv_limit_s;
    __shared__ int packed_mask_s;

    const int t    = threadIdx.x;
    const int lane = t & 31;
    const int w    = t >> 5;
    const int col  = lane & 15;
    const int hf   = lane >> 4;
    const int rg   = w >> 1;      // 0..3 (4 row-groups * 16 rows = 64 rows = 8 tokens * 8 GQA)
    const int dh   = w & 1;       // 0..1 (lower / upper 128 dims of DV)

    const int group  = blockIdx.x;
    const int kvh    = blockIdx.y;
    const int stream = blockIdx.z;
    const int tok0   = group * NTOK;

    const int R  = rg * 16 + col; // 0..63
    const int tl = R / G;         // 0..7 (local token within group)
    const int gh = R % G;         // 0..7 (GQA head)

    const float qscale = p.scale * LOG2E;

    // Collaboratively load Q[64][256] (scaled by scale*LOG2E) into Qs: 8 warps load 64 rows (8 rows/warp),
    // 32 lanes * 8 floats = 256 dims per row (2x float4 per lane)!
    {
        const int d8 = lane * 8;
#pragma unroll
        for (int ri = 0; ri < 8; ++ri) {
            const int qr  = w * 8 + ri; // 0..63
            const int qtl = qr / G;
            const int qgh = qr % G;
            const int tok = min(tok0 + qtl, p.nq - 1);
            const int h   = kvh * G + qgh;
            const float * qsrc = (const float *) ((const char *) p.q
                + (int64_t) stream * p.q_nb3
                + (int64_t) h * p.q_nb2
                + (int64_t) tok * p.q_nb1);
            const float4 xa = *(const float4 *) (qsrc + d8);
            const float4 xb = *(const float4 *) (qsrc + d8 + 4);
            _Float16 qh[8];
            qh[0] = (_Float16) (xa.x * qscale);
            qh[1] = (_Float16) (xa.y * qscale);
            qh[2] = (_Float16) (xa.z * qscale);
            qh[3] = (_Float16) (xa.w * qscale);
            qh[4] = (_Float16) (xb.x * qscale);
            qh[5] = (_Float16) (xb.y * qscale);
            qh[6] = (_Float16) (xb.z * qscale);
            qh[7] = (_Float16) (xb.w * qscale);
            *(uint4 *) (Qs + qr * QS + d8) = *(const uint4 *) qh;
        }
    }

    const int m_stream = (p.ne33 > 1) ? (stream % p.ne33) : 0;
    const int k_stream = (p.ne13 > 1) ? (stream % p.ne13) : 0;
    const int v_stream = (p.ne23 > 1) ? (stream % p.ne23) : 0;

    const int32_t * idx_list = nullptr;
    if constexpr (SPARSE) {
        const int64_t list_id = (int64_t) m_stream * gridDim.x + group;
        idx_list = p.indices + list_id * p.cap;
        if (t == 0) {
            const int raw_cnt = p.counts[list_id];
            kv_limit_s    = raw_cnt & 0x3FFFFFFF;
            packed_mask_s = (raw_cnt & 0x40000000) != 0 ? 1 : 0;
        }
    } else {
        if (t == 0) {
            kv_limit_s    = p.nkv;
            packed_mask_s = 0;
        }
    }

    const char * kbase = (const char *) p.k + (int64_t) k_stream * p.k_nb3 + (int64_t) kvh * p.k_nb2;
    const char * vbase = (const char *) p.v + (int64_t) v_stream * p.v_nb3 + (int64_t) kvh * p.v_nb2;
    const char * mbase = (const char *) p.mask + (int64_t) m_stream * p.m_nb3;

    // Coalesced loader: 1 warp loads 1 full KV row (32 lanes * 8 halfs = 256 halfs = 512B contiguous burst!)
    // 8 warps load 16 cells in 2 passes: pass 0 = cell w, pass 1 = cell w + 8.
    uint4 pk0, pk1, pv0, pv1;
    _Float16 pm_val;
    uint8_t  pm_bits = 0;
    int cell0, cell1;

    auto gload = [&](int c0, int kv_end, bool use_packed_mask) {
        const int i0 = c0 + w;
        const int i1 = c0 + w + 8;
        if constexpr (SPARSE) {
            cell0 = (i0 < kv_end) ? (idx_list[i0] & 0x00FFFFFF) : -1;
            cell1 = (i1 < kv_end) ? (idx_list[i1] & 0x00FFFFFF) : -1;
        } else {
            cell0 = (i0 < kv_end) ? i0 : -1;
            cell1 = (i1 < kv_end) ? i1 : -1;
        }
        const int d8 = lane * 8;
        pk0 = make_uint4(0, 0, 0, 0);
        pv0 = pk0;
        if (cell0 >= 0) {
            pk0 = *(const uint4 *) (kbase + (int64_t) cell0 * p.k_nb1 + d8 * 2);
            pv0 = *(const uint4 *) (vbase + (int64_t) cell0 * p.v_nb1 + d8 * 2);
        }
        pk1 = make_uint4(0, 0, 0, 0);
        pv1 = pk1;
        if (cell1 >= 0) {
            pk1 = *(const uint4 *) (kbase + (int64_t) cell1 * p.k_nb1 + d8 * 2);
            pv1 = *(const uint4 *) (vbase + (int64_t) cell1 * p.v_nb1 + d8 * 2);
        }
        if constexpr (SPARSE) {
            if (use_packed_mask) {
                if (t < BN) {
                    pm_bits = (c0 + t < kv_end) ? (uint8_t) ((uint32_t) idx_list[c0 + t] >> 24) : 0u;
                }
                return;
            }
        }
        // Fallback: First 128 threads load Ms[8][16]
        pm_val = (_Float16) (-INFINITY);
        if (t < NTOK * BN) {
            const int mt = t >> 4;
            const int mc = t & 15;
            const int tok = tok0 + mt;
            const int ci  = c0 + mc;
            if (tok < p.nq && ci < kv_end) {
                const int mcell = SPARSE ? (idx_list[ci] & 0x00FFFFFF) : ci;
                if (mcell >= 0) {
                    pm_val = *(const _Float16 *) (mbase + (int64_t) tok * p.m_nb1 + (int64_t) mcell * 2);
                }
            }
        }
    };

    auto lstore = [&](bool use_packed_mask) {
        const int d8 = lane * 8;
        *(uint4 *) (Ks + w * QS + d8)       = pk0;
        *(uint4 *) (Ks + (w + 8) * QS + d8) = pk1;
        const _Float16 * vh0 = (const _Float16 *) &pv0;
        const _Float16 * vh1 = (const _Float16 *) &pv1;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int vo = vt_off(d8 + e);
            Vt[vo + w]     = vh0[e];
            Vt[vo + w + 8] = vh1[e];
        }
        if constexpr (SPARSE) {
            if (use_packed_mask) {
                if (t < BN) {
                    Ms_bits[t] = pm_bits;
                }
                return;
            }
        }
        if (t < NTOK * BN) {
            Ms[t] = pm_val;
        }
    };

    float m_r = -INFINITY;
    float l_r = 0.0f;
    f8 acc[DVH / 16];
#pragma unroll
    for (int j = 0; j < DVH / 16; ++j) {
        acc[j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
    }

    __syncthreads();
    const int  kv_end          = kv_limit_s;
    const bool use_packed_mask = SPARSE && (packed_mask_s != 0);

    if (kv_end > 0) {
        gload(0, kv_end, use_packed_mask);
        lstore(use_packed_mask);
        __syncthreads();

        for (int c0 = 0; c0 < kv_end; c0 += BN) {
            // Overlap next KV tile's global fetches with current tile's WMMA compute
            if (c0 + BN < kv_end) {
                gload(c0 + BN, kv_end, use_packed_mask);
            }

            // S^T = K @ Q^T: s[i] = S[R][cell c0 + 2*i + hf]
            f8 s = f8{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 4
            for (int kk = 0; kk < D / 16; ++kk) {
                const h16 a = *(const h16 *) (Ks + col * QS + kk * 16);
                const h16 b = *(const h16 *) (Qs + R   * QS + kk * 16);
                s = wmma_f16_f32(a, b, s);
            }

            float mx = -INFINITY;
            if (use_packed_mask) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const bool ok = ((Ms_bits[2 * i + hf] >> tl) & 1u) != 0u;
                    s[i] = ok ? s[i] : -INFINITY;
                    mx = fmaxf(mx, s[i]);
                }
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float mv = (float) Ms[tl * BN + 2 * i + hf];
                    s[i] = (mv == -INFINITY) ? -INFINITY : (s[i] + mv * LOG2E);
                    mx = fmaxf(mx, s[i]);
                }
            }
            mx = fmaxf(mx, swap16f_keep(mx));
            const float mn = fmaxf(m_r, mx);
            const float alpha = (mn == -INFINITY) ? 1.0f : (m_r == -INFINITY ? 0.0f : exp2f(m_r - mn));
            m_r = mn;

            float ps = 0.0f;
            _Float16 ph[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float e = (mn == -INFINITY || s[i] == -INFINITY) ? 0.0f : exp2f(s[i] - mn);
                ps += e;
                ph[i] = (_Float16) e;
            }
            ps += swap16f(ps);
            l_r = l_r * alpha + ps;

            // Pack P^T into B fragment via zero-LDS v_permlanex16_b32
            h16 pb;
#pragma unroll
            for (int i = 0; i < 8; i += 2) {
                const uint32_t own = (uint32_t) __builtin_bit_cast(uint16_t, ph[i])
                                   | ((uint32_t) __builtin_bit_cast(uint16_t, ph[i + 1]) << 16);
                const uint32_t oth = swap16u(own);
                const _Float16 o0 = __builtin_bit_cast(_Float16, (uint16_t) (oth & 0xFFFF));
                const _Float16 o1 = __builtin_bit_cast(_Float16, (uint16_t) (oth >> 16));
                pb[2 * i + 0] = hf ? o0 : ph[i];
                pb[2 * i + 1] = hf ? ph[i] : o0;
                pb[2 * i + 2] = hf ? o1 : ph[i + 1];
                pb[2 * i + 3] = hf ? ph[i + 1] : o1;
            }

            // O^T = V^T @ P^T
#pragma unroll
            for (int j = 0; j < DVH / 16; ++j) {
                acc[j] *= alpha;
                const h16 a = load_vt_frag(Vt + vt_off(dh * DVH + j * 16 + col));
                acc[j] = wmma_f16_f32(a, pb, acc[j]);
            }

            if (c0 + BN < kv_end) {
                __syncthreads();
                lstore(use_packed_mask);
                __syncthreads();
            }
        }
    }

    const int tok = tok0 + tl;
    if (tok < p.nq) {
        const float inv = (l_r > 0.0f) ? __builtin_amdgcn_rcpf(l_r) : 0.0f;
        float * dst = p.o + (((int64_t) stream * p.nq + tok) * p.n_head + kvh * G + gh) * D + dh * DVH;
#pragma unroll
        for (int j = 0; j < DVH / 16; ++j) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                dst[j * 16 + 2 * i + hf] = acc[j][i] * inv;
            }
        }
    }
#else
    GGML_UNUSED(p);
    NO_DEVICE_CODE;
#endif
}

// =================================================================================================
// 3. Decode Split-K Sparse-Gather Attention (D=256, GQA=8, nq <= 4)
// =================================================================================================
constexpr int DEC_NT    = 256;
constexpr int DEC_WARPS = 8;
constexpr int DEC_CHUNK = 64;   // tile size inside each split's loop

struct decode_params {
    const float * q;
    const half  * k;
    const half  * v;
    const half  * mask;
    const int32_t * indices;
    const int32_t * counts;
    float * part_acc;   // [nq * n_stream, n_head_kv, n_splits, G, D]
    float * part_ml;    // [nq * n_stream, n_head_kv, n_splits, G, 2]  (m, l)
    float * o;
    int64_t q_nb1, q_nb2, q_nb3;
    int64_t k_nb1, k_nb2, k_nb3;
    int64_t v_nb1, v_nb2, v_nb3;
    int64_t m_nb1, m_nb3;
    int nq, nkv, n_head, n_head_kv, n_stream, ne13, ne23, ne33;
    int cap, n_splits;
    float scale;
};

__launch_bounds__(DEC_NT, 2)
static __global__ void qsa_decode_splitk_gfx1151(const decode_params p) {
#if defined(RDNA3)
    __shared__ __align__(16) float sQ[G][D];
    __shared__ float sP[G][DEC_CHUNK];
    __shared__ int   sCell[DEC_CHUNK];
    __shared__ float sM[G];
    __shared__ float sL[G];
    __shared__ float sAlpha[G];

    const int split  = blockIdx.x;
    const int kvh    = blockIdx.y;
    const int qs     = blockIdx.z; // stream * nq + tok
    const int stream = qs / p.nq;
    const int tok    = qs % p.nq;

    const int t    = threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;

    const int m_stream = (p.ne33 > 1) ? (stream % p.ne33) : 0;
    const int k_stream = (p.ne13 > 1) ? (stream % p.ne13) : 0;
    const int v_stream = (p.ne23 > 1) ? (stream % p.ne23) : 0;

    const int64_t list_id = (int64_t) m_stream * p.nq + tok;
    const int n_ids = p.counts[list_id];

    const int per_split = (n_ids + p.n_splits - 1) / p.n_splits;
    const int c_begin   = split * per_split;
    const int c_end     = min(c_begin + per_split, n_ids);

    const int64_t slot = ((int64_t) qs * p.n_head_kv + kvh) * p.n_splits + split;

    if (c_begin >= c_end) {
        if (t < G) {
            p.part_ml[(slot * G + t) * 2 + 0] = -INFINITY;
            p.part_ml[(slot * G + t) * 2 + 1] = 0.0f;
        }
        return;
    }

    // Load 8 GQA query vectors into LDS (scaled by scale * LOG2E)
    const float qscale = p.scale * LOG2E;
    {
        // 256 threads load 8 * 256 = 2048 floats = 512 float4s -> 2 float4s/thread
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int idx4 = pass * 256 + t;
            const int h  = idx4 >> 6;        // 0..7
            const int d4 = (idx4 & 63) << 2; // 0..252 step 4
            const float * qsrc = (const float *) ((const char *) p.q
                + (int64_t) stream * p.q_nb3
                + (int64_t) (kvh * G + h) * p.q_nb2
                + (int64_t) tok * p.q_nb1);
            float4 qv = *(const float4 *) (qsrc + d4);
            qv.x *= qscale; qv.y *= qscale; qv.z *= qscale; qv.w *= qscale;
            *(float4 *) (&sQ[h][d4]) = qv;
        }
    }
    if (t < G) {
        sM[t] = -INFINITY;
        sL[t] = 0.0f;
    }
    __syncthreads();

    const int32_t * idx_list = p.indices + list_id * p.cap;
    const char * kbase = (const char *) p.k + (int64_t) k_stream * p.k_nb3 + (int64_t) kvh * p.k_nb2;
    const char * vbase = (const char *) p.v + (int64_t) v_stream * p.v_nb3 + (int64_t) kvh * p.v_nb2;
    const half * mrow  = (const half *) ((const char *) p.mask + (int64_t) m_stream * p.m_nb3 + (int64_t) tok * p.m_nb1);

    // Preload this thread's query elements for scoring (8 floats per GQA head for lane*8 .. lane*8+7)
    // Wait: keep sQ in LDS (broadcast/no bank conflict) to save VGPRs; thread t owns dim t for V acc[G].
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) {
        acc[h] = 0.0f;
    }

    for (int c0 = c_begin; c0 < c_end; c0 += DEC_CHUNK) {
        const int n_here = min(DEC_CHUNK, c_end - c0);
        if (t < DEC_CHUNK) {
            sCell[t] = (t < n_here) ? idx_list[c0 + t] : -1;
        }
        __syncthreads();

        // Phase A: 8 warps score up to 64 cells; 1 warp = 1 cell, 32 lanes * 8 halfs (uint4) = 512B coalesced burst!
        for (int c = warp; c < n_here; c += DEC_WARPS) {
            const int cell = sCell[c];
            if (cell < 0) {
                if (lane < G) sP[lane][c] = -INFINITY;
                continue;
            }
            const uint4 raw = *(const uint4 *) (kbase + (int64_t) cell * p.k_nb1 + lane * 16);
            const half2 * h2 = (const half2 *) &raw;
            const float2 k0 = __half22float2(h2[0]);
            const float2 k1 = __half22float2(h2[1]);
            const float2 k2 = __half22float2(h2[2]);
            const float2 k3 = __half22float2(h2[3]);

            const float mv = __half2float(mrow[cell]);
            const float mb = (mv == -INFINITY) ? -INFINITY : (mv * LOG2E);

#pragma unroll
            for (int h = 0; h < G; ++h) {
                const float4 qa = *(const float4 *) (&sQ[h][lane * 8]);
                const float4 qb = *(const float4 *) (&sQ[h][lane * 8 + 4]);
                float d0 = fmaf(k0.x, qa.x, k0.y * qa.y);
                float d1 = fmaf(k1.x, qa.z, k1.y * qa.w);
                d0 = fmaf(k2.x, qb.x, fmaf(k2.y, qb.y, d0));
                d1 = fmaf(k3.x, qb.z, fmaf(k3.y, qb.w, d1));
                const float s = wave_sum32(d0 + d1);
                if (lane == 0) {
                    sP[h][c] = (mb == -INFINITY) ? -INFINITY : (s + mb);
                }
            }
        }
        __syncthreads();

        // Phase B: online softmax update per GQA head (warp w owns head w, 32 lanes cover 64 cells = 2 cells/lane)
        {
            const int h = warp;
            const float a = (lane < n_here) ? sP[h][lane] : -INFINITY;
            const float b = (lane + 32 < n_here) ? sP[h][lane + 32] : -INFINITY;
            const float mx = wave_max32(fmaxf(a, b));
            const float m_old = sM[h];
            const float m_new = fmaxf(m_old, mx);
            const float alpha = (m_new == -INFINITY) ? 1.0f : (m_old == -INFINITY ? 0.0f : exp2f(m_old - m_new));
            const float ea = (lane < n_here && a > -INFINITY) ? exp2f(a - m_new) : 0.0f;
            const float eb = (lane + 32 < n_here && b > -INFINITY) ? exp2f(b - m_new) : 0.0f;
            if (lane < n_here)      sP[h][lane]      = ea;
            if (lane + 32 < n_here) sP[h][lane + 32] = eb;
            const float l_add = wave_sum32(ea + eb);
            if (lane == 0) {
                sM[h]     = m_new;
                sL[h]     = sL[h] * alpha + l_add;
                sAlpha[h] = alpha;
            }
        }
        __syncthreads();

        // Rescale V accumulators
#pragma unroll
        for (int h = 0; h < G; ++h) {
            acc[h] *= sAlpha[h];
        }

        // Phase C: accumulate V (256 threads = 256 dims, 100% coalesced 512B reads across warp)
        for (int c = 0; c < n_here; ++c) {
            const int cell = sCell[c];
            if (cell < 0) continue;
            const float v = __half2float(*(const half *) (vbase + (int64_t) cell * p.v_nb1 + t * 2));
#pragma unroll
            for (int h = 0; h < G; ++h) {
                acc[h] = fmaf(sP[h][c], v, acc[h]);
            }
        }
        __syncthreads();
    }

    // Write partial outputs
#pragma unroll
    for (int h = 0; h < G; ++h) {
        p.part_acc[(slot * G + h) * D + t] = acc[h];
    }
    if (t < G) {
        p.part_ml[(slot * G + t) * 2 + 0] = sM[t];
        p.part_ml[(slot * G + t) * 2 + 1] = sL[t];
    }
#else
    GGML_UNUSED(p);
    NO_DEVICE_CODE;
#endif
}

__launch_bounds__(256, 2)
static __global__ void qsa_decode_combine_gfx1151(const decode_params p) {
#if defined(RDNA3)
    const int head   = blockIdx.x; // 0..n_head-1
    const int qs     = blockIdx.y; // stream * nq + tok
    const int stream = qs / p.nq;
    const int tok    = qs % p.nq;
    const int kvh    = head / G;
    const int gh     = head % G;
    const int d      = threadIdx.x; // 0..255

    const int64_t base_slot = ((int64_t) qs * p.n_head_kv + kvh) * p.n_splits;

    float m_max = -INFINITY;
    for (int s = 0; s < p.n_splits; ++s) {
        const float ms = p.part_ml[((base_slot + s) * G + gh) * 2 + 0];
        m_max = fmaxf(m_max, ms);
    }

    float acc = 0.0f;
    float l_sum = 0.0f;
    if (m_max > -INFINITY) {
        for (int s = 0; s < p.n_splits; ++s) {
            const int64_t sl = base_slot + s;
            const float ms = p.part_ml[(sl * G + gh) * 2 + 0];
            const float ls = p.part_ml[(sl * G + gh) * 2 + 1];
            if (ls > 0.0f && ms > -INFINITY) {
                const float w = exp2f(ms - m_max);
                l_sum += ls * w;
                acc = fmaf(p.part_acc[(sl * G + gh) * D + d], w, acc);
            }
        }
    }

    const float inv = (l_sum > 0.0f) ? __builtin_amdgcn_rcpf(l_sum) : 0.0f;
    p.o[(((int64_t) stream * p.nq + tok) * p.n_head + head) * D + d] = acc * inv;
#else
    GGML_UNUSED(p);
    NO_DEVICE_CODE;
#endif
}

#endif // defined(GGML_USE_HIP)

} // namespace fa1151_qsa

bool ggml_cuda_flash_attn_ext_gfx1151_sparse(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
#if defined(GGML_USE_HIP)
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_RDNA3(cc)) {
        return false;
    }

    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    if (!Q || !K || !V || !mask || dst->src[4] != nullptr || dst->src[5] != nullptr) {
        return false;
    }
    if (Q->type != GGML_TYPE_F32 || K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16 ||
        mask->type != GGML_TYPE_F16 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (Q->ne[0] != 256 || V->ne[0] != 256 || K->ne[0] != 256) {
        return false;
    }
    if (K->ne[2] <= 0 || Q->ne[2] % K->ne[2] != 0 || Q->ne[2] / K->ne[2] != 8) {
        return false;
    }
    if (mask->ne[0] != K->ne[1] || mask->ne[1] < Q->ne[1] || mask->ne[2] != 1) {
        return false;
    }
    if (Q->nb[0] != 4 || K->nb[0] != 2 || V->nb[0] != 2 || mask->nb[0] != 2) {
        return false;
    }
    if (Q->nb[1] % 16 != 0 || K->nb[1] % 16 != 0 || V->nb[1] % 16 != 0 || !ggml_is_contiguous(dst)) {
        return false;
    }

    float scale = 1.0f;
    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&scale,         (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    const int32_t n_kv_max_query = ggml_get_op_params_i32(dst, 4);

    if (max_bias != 0.0f || logit_softcap != 0.0f || n_kv_max_query <= 0) {
        return false;
    }

    const int nq       = (int) Q->ne[1];
    const int nkv      = (int) K->ne[1];
    const int n_head   = (int) Q->ne[2];
    const int n_hkv    = (int) K->ne[2];
    const int n_stream = (int) Q->ne[3];
    const int ne33     = (int) mask->ne[3];

    if (nkv <= 0 || nq <= 0 || n_stream <= 0) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    const int64_t s31 = mask->nb[1] / sizeof(half);
    const int64_t s33 = mask->nb[3] / sizeof(half);
    const bool vec8 = (nkv % 8 == 0) && (s31 % 8 == 0) && (s33 % 8 == 0) && (((uintptr_t) mask->data) % 16 == 0);

    // Decode path (nq <= 4): sparse gather + Split-K
    if (nq <= 4) {
        if (nkv < 2048 || n_kv_max_query >= nkv) {
            return false; // small KV: existing tile/mma dense kernel is already tiny
        }
        const int cap = (int) std::min<int64_t>(nkv, n_kv_max_query);
        const size_t n_lists = (size_t) nq * ne33;

        ggml_cuda_pool_alloc<int32_t> sparse_buf(ctx.pool(), n_lists * (size_t) cap + n_lists);
        int32_t * indices = sparse_buf.get();
        int32_t * counts  = indices + n_lists * (size_t) cap;

        const dim3 cgrid(nq, ne33, 1);
        const dim3 cblk(256, 1, 1);
        if (vec8) {
            fa1151_qsa::compact_mask_gfx1151<1, false, true><<<cgrid, cblk, 0, stream>>>(
                (const half *) mask->data, indices, counts, nkv, nq, cap, s31, s33);
        } else {
            fa1151_qsa::compact_mask_gfx1151<1, false, false><<<cgrid, cblk, 0, stream>>>(
                (const half *) mask->data, indices, counts, nkv, nq, cap, s31, s33);
        }

        // Choose n_splits to fill 40 CUs nicely while keeping >= 64 cells per split
        const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
        const int base_blocks = nq * n_stream * n_hkv;
        int n_splits = std::max(1, (2 * nsm + base_blocks - 1) / base_blocks);
        const int max_splits = std::max(1, (cap + 63) / 64);
        n_splits = std::min(n_splits, std::min(max_splits, 32));

        const size_t total_slots = (size_t) nq * n_stream * n_hkv * n_splits;
        const size_t acc_floats  = total_slots * fa1151_qsa::G * fa1151_qsa::D;
        const size_t ml_floats   = total_slots * fa1151_qsa::G * 2;
        ggml_cuda_pool_alloc<float> scratch(ctx.pool(), acc_floats + ml_floats);

        fa1151_qsa::decode_params dp{};
        dp.q         = (const float *) Q->data;
        dp.k         = (const half  *) K->data;
        dp.v         = (const half  *) V->data;
        dp.mask      = (const half  *) mask->data;
        dp.indices   = indices;
        dp.counts    = counts;
        dp.part_acc  = scratch.get();
        dp.part_ml   = scratch.get() + acc_floats;
        dp.o         = (float *) dst->data;
        dp.q_nb1     = Q->nb[1]; dp.q_nb2 = Q->nb[2]; dp.q_nb3 = Q->nb[3];
        dp.k_nb1     = K->nb[1]; dp.k_nb2 = K->nb[2]; dp.k_nb3 = K->nb[3];
        dp.v_nb1     = V->nb[1]; dp.v_nb2 = V->nb[2]; dp.v_nb3 = V->nb[3];
        dp.m_nb1     = mask->nb[1]; dp.m_nb3 = mask->nb[3];
        dp.nq        = nq;
        dp.nkv       = nkv;
        dp.n_head    = n_head;
        dp.n_head_kv = n_hkv;
        dp.n_stream  = n_stream;
        dp.ne13      = (int) K->ne[3];
        dp.ne23      = (int) V->ne[3];
        dp.ne33      = ne33;
        dp.cap       = cap;
        dp.n_splits  = n_splits;
        dp.scale     = scale;

        fa1151_qsa::qsa_decode_splitk_gfx1151<<<dim3(n_splits, n_hkv, nq * n_stream), dim3(fa1151_qsa::DEC_NT), 0, stream>>>(dp);
        fa1151_qsa::qsa_decode_combine_gfx1151<<<dim3(n_head, nq * n_stream), dim3(256), 0, stream>>>(dp);
        CUDA_CHECK(cudaGetLastError());
        return true;
    }

    // Prefill path (nq > 4): sparse WMMA when nkv >= 4096 and sparse budget < nkv/2; small dense stays on upstream fattn-mma-f16.
    const bool use_sparse = (nkv >= 4096) && ((int64_t) n_kv_max_query * 2 <= nkv);
    if (!use_sparse) {
        return false;
    }
    const int n_groups = (nq + fa1151_qsa::NTOK - 1) / fa1151_qsa::NTOK;

    ggml_cuda_pool_alloc<int32_t> sparse_buf(ctx.pool());
    int32_t * indices = nullptr;
    int32_t * counts  = nullptr;
    int cap = nkv;

    if (use_sparse) {
        cap = (int) std::min<int64_t>(nkv, (int64_t) fa1151_qsa::NTOK * n_kv_max_query);
        const size_t n_lists = (size_t) n_groups * ne33;
        sparse_buf.alloc(n_lists * (size_t) cap + n_lists);
        indices = sparse_buf.get();
        counts  = indices + n_lists * (size_t) cap;

        const dim3 cgrid(n_groups, ne33, 1);
        const dim3 cblk(256, 1, 1);
        const bool oob = (nq % fa1151_qsa::NTOK) != 0;
        if (vec8) {
            if (oob) {
                fa1151_qsa::compact_mask_gfx1151<fa1151_qsa::NTOK, true, true><<<cgrid, cblk, 0, stream>>>(
                    (const half *) mask->data, indices, counts, nkv, nq, cap, s31, s33);
            } else {
                fa1151_qsa::compact_mask_gfx1151<fa1151_qsa::NTOK, false, true><<<cgrid, cblk, 0, stream>>>(
                    (const half *) mask->data, indices, counts, nkv, nq, cap, s31, s33);
            }
        } else {
            if (oob) {
                fa1151_qsa::compact_mask_gfx1151<fa1151_qsa::NTOK, true, false><<<cgrid, cblk, 0, stream>>>(
                    (const half *) mask->data, indices, counts, nkv, nq, cap, s31, s33);
            } else {
                fa1151_qsa::compact_mask_gfx1151<fa1151_qsa::NTOK, false, false><<<cgrid, cblk, 0, stream>>>(
                    (const half *) mask->data, indices, counts, nkv, nq, cap, s31, s33);
            }
        }
    }

    fa1151_qsa::prefill_params pp{};
    pp.q         = (const float *) Q->data;
    pp.k         = (const half  *) K->data;
    pp.v         = (const half  *) V->data;
    pp.mask      = (const half  *) mask->data;
    pp.indices   = indices;
    pp.counts    = counts;
    pp.o         = (float *) dst->data;
    pp.q_nb1     = Q->nb[1]; pp.q_nb2 = Q->nb[2]; pp.q_nb3 = Q->nb[3];
    pp.k_nb1     = K->nb[1]; pp.k_nb2 = K->nb[2]; pp.k_nb3 = K->nb[3];
    pp.v_nb1     = V->nb[1]; pp.v_nb2 = V->nb[2]; pp.v_nb3 = V->nb[3];
    pp.m_nb1     = mask->nb[1]; pp.m_nb3 = mask->nb[3];
    pp.nq        = nq;
    pp.nkv       = nkv;
    pp.n_head    = n_head;
    pp.n_head_kv = n_hkv;
    pp.n_stream  = n_stream;
    pp.ne13      = (int) K->ne[3];
    pp.ne23      = (int) V->ne[3];
    pp.ne33      = ne33;
    pp.cap       = cap;
    pp.scale     = scale;

    const dim3 pgrid(n_groups, n_hkv, n_stream);
    const dim3 pblk(fa1151_qsa::NT, 1, 1);
    if (use_sparse) {
        fa1151_qsa::flash_attn_prefill_gfx1151<true><<<pgrid, pblk, 0, stream>>>(pp);
    } else {
        fa1151_qsa::flash_attn_prefill_gfx1151<false><<<pgrid, pblk, 0, stream>>>(pp);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
#else
    GGML_UNUSED_VARS(ctx, dst);
    return false;
#endif
}
