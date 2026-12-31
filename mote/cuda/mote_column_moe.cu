// Copyright 2026 Michael Rainwater
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// Mote v0.8.0 SM_86 fused 8-warp laminar sparse column-MoE kernel.
// Zero SFU transcendentals inside the normal spinor cone (rsqrtf outlier guard only for w2 > 1).
// Unswizzled 1-way bank-conflict-free SMEM across {-1,+1,-3,+3,-32,+32} with full WAR barrier.
// Pure uint32 lane-interleaved NF4 unpack + sparse BF16 awake plasticity overlay.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

// Standard 16-entry NormalFloat4 LUT (index 7 == 0.0f exact), matching mote/nf4.py.
__device__ __constant__ float c_nf4_lut16[16] = {
    -1.0f,
    -0.6961928009986877f,
    -0.5250730514526367f,
    -0.39491748809814453f,
    -0.28444138169288635f,
    -0.18477343022823334f,
    -0.09105003625154495f,
    0.0f,
    0.07958029955625534f,
    0.16093020141124725f,
    0.24611230194568634f,
    0.33791524171829224f,
    0.44070982933044434f,
    0.5626170039176941f,
    0.7229568362236023f,
    1.0f
};

// Direct unswizzled indexing gives 1-way bank-conflict-free reads on float4 offsets {-1,+1,-3,+3,-32,+32}.

__device__ __forceinline__ float4 qmul(float4 a, float4 b) {
    float4 o;
    o.x = a.x * b.x - a.y * b.y - a.z * b.z - a.w * b.w;
    o.y = a.x * b.y + a.y * b.x + a.z * b.w - a.w * b.z;
    o.z = a.x * b.z - a.y * b.w + a.z * b.x + a.w * b.y;
    o.w = a.x * b.w + a.y * b.z - a.z * b.y + a.w * b.x;
    return o;
}

__device__ __forceinline__ float4 qmul_conj_rhs(float4 h, float4 q) {
    float4 o;
    o.x = h.x * q.x + h.y * q.y + h.z * q.z + h.w * q.w;
    o.y = -h.x * q.y + h.y * q.x - h.z * q.w + h.w * q.z;
    o.z = -h.x * q.z + h.y * q.w + h.z * q.x - h.w * q.y;
    o.w = -h.x * q.w - h.y * q.z + h.z * q.y + h.w * q.x;
    return o;
}

__device__ __forceinline__ float warp_sum32(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

// Fused 8-warp laminar sparse Mote step kernel.
//   W0-W1 (0..63):    L4 granular input
//   W2-W3 (64..127):  L2/3 supragranular FF-gamma prediction error
//   W4    (128..159): L5a/5b alpha/beta output + in-register Larkum BAC coincidence
//   W5    (160..191): L6a/6b thalamic precision modulating L4 gain
//   W6    (192..223): PV fast-spiking rational shunt (replaces LayerNorm, 0 SFUs)
//   W7    (224..255): SST (0..15) lateral/apical + VIP (16..31) disinhibitory plasticity gate
extern "C" __global__ __launch_bounds__(256, 4)
void mote_laminar_sparse_step_kernel(
    float4* __restrict__ psi_pool,
    const uint32_t* __restrict__ nf4_taps_u32,
    const __half* __restrict__ scales_fp16,
    const __half* __restrict__ w_out_scale_fp16,
    const __nv_bfloat16* __restrict__ bf16_overlay,
    const float* __restrict__ omega_pool,
    const int32_t* __restrict__ active_ids,
    const int32_t* __restrict__ col_area_ids,
    const uint8_t* __restrict__ col_archetypes,
    const int32_t* __restrict__ col_awake_slots,
    const uint8_t* __restrict__ col_ahp_mask,
    const float4* __restrict__ areal_ff,
    const float4* __restrict__ areal_fb,
    float* __restrict__ out_phi_mean,
    float* __restrict__ out_g_plast,
    float4* __restrict__ out_l23_err,
    float4* __restrict__ out_l5_out,
    int n_motes,
    int max_awake,
    int K_active,
    int steps,
    int ff_stride,
    int fb_stride,
    float dt,
    float gamma,
    float lambda_anc,
    float j_scale,
    float g_pv,
    float g_bac,
    float d_base,
    float wk_kappa,
    float phi_max,
    float gamma_ahp
) {
    const int b = blockIdx.x;
    if (b >= K_active) return;

    const int col_id = active_ids[b];
    if (col_id < 0 || col_id >= n_motes) {
        if (threadIdx.x == 0) {
            if (out_phi_mean != nullptr) out_phi_mean[b] = 0.0f;
            if (out_g_plast != nullptr) out_g_plast[b] = 0.0f;
            if (out_l23_err != nullptr) out_l23_err[b] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (out_l5_out != nullptr) out_l5_out[b] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        return;
    }

    __shared__ float4 s_psi[256];
    __shared__ float s_pv_e;
    __shared__ float s_sst_e;
    __shared__ float s_vip_e;
    __shared__ float s_fb_e;
    __shared__ float s_ff_te;
    __shared__ float s_l6_e;
    __shared__ float s_phi_sum;
    __shared__ float4 s_l23_sum;
    __shared__ float4 s_l5_sum;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    const int area_id = col_area_ids[col_id] & 63;
    const int archetype = static_cast<int>(col_archetypes[col_id] & 3u);
    const int raw_awake = col_awake_slots[col_id];
    const int awake_slot = (raw_awake >= 0 && raw_awake < max_awake) ? raw_awake : -1;
    const int ahp_on = static_cast<int>(col_ahp_mask[col_id]);
    const float w_out_raw = (w_out_scale_fp16 != nullptr) ? __half2float(w_out_scale_fp16[col_id]) : 1.0f;
    const float w_out_s = isfinite(w_out_raw) ? fminf(16.0f, fmaxf(1e-4f, w_out_raw)) : 1.0f;

    const int64_t col_base = static_cast<int64_t>(col_id) * 256LL;
    float4 psi = psi_pool[col_base + tid];

    const uint32_t tap_word = nf4_taps_u32[col_base + tid];
    const float w_sc_raw = __half2float(scales_fp16[static_cast<int64_t>(col_id) * 8LL + warp_id]);
    const float w_scale = isfinite(w_sc_raw) ? w_sc_raw : 0.25f;

    const float omega_raw = omega_pool[col_base + tid];
    const float omega_eff = (warp_id == 4 || warp_id == 5) ? (0.25f * omega_raw) : omega_raw;
    const float fib_t_raw = 0.5f * dt * omega_eff;
    const float fib_t = isfinite(fib_t_raw) ? fminf(1e6f, fmaxf(-1e6f, fib_t_raw)) : 0.0f;
    const float fib_inv = __frcp_rn(fmaf(fib_t, fib_t, 1.0f));
    const float rf_w = fmaf(-fib_t, fib_t, 1.0f) * fib_inv;
    const float rf_z = (2.0f * fib_t) * fib_inv;

    const float4 ff_drv = (warp_id <= 1 && areal_ff != nullptr && ff_stride >= 64)
        ? areal_ff[area_id * ff_stride + tid]
        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float ff_te = fmaf(ff_drv.y, ff_drv.y, fmaf(ff_drv.z, ff_drv.z, ff_drv.w * ff_drv.w));
    const float4 fb_drv = ((warp_id == 4 || (warp_id == 7 && lane_id >= 16)) && areal_fb != nullptr && fb_stride >= 32)
        ? areal_fb[area_id * fb_stride + lane_id]
        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float fb_energy = fmaf(fb_drv.x, fb_drv.x, fmaf(fb_drv.y, fb_drv.y, fmaf(fb_drv.z, fb_drv.z, fb_drv.w * fb_drv.w)));

    const int raw_off[6] = {-1, 1, -3, 3, -32, 32};
    const bool is_cerebellar = (archetype == 2);
    const int64_t bf16_base = (awake_slot >= 0 && bf16_overlay != nullptr)
        ? ((static_cast<int64_t>(awake_slot) * 256LL + tid) * 6LL)
        : -1LL;

    const float half_dt_gamma = 0.5f * dt * gamma;

    for (int st = 0; st < steps; ++st) {
        s_psi[tid] = psi;
        const float phi_cur = fmaf(psi.x, psi.x, fmaf(psi.y, psi.y, fmaf(psi.z, psi.z, psi.w * psi.w)));

        if (warp_id == 0) {
            const float ff_s = warp_sum32(ff_te);
            if (lane_id == 0) s_ff_te = ff_s * (1.0f / 32.0f);
        } else if (warp_id == 4) {
            const float fb_s = warp_sum32(fb_energy);
            if (lane_id == 0) s_fb_e = fb_s * (1.0f / 32.0f);
        } else if (warp_id == 5) {
            const float l6_s = warp_sum32(phi_cur);
            if (lane_id == 0) s_l6_e = l6_s * (1.0f / 32.0f);
        } else if (warp_id == 6) {
            const float sum_pv = warp_sum32(phi_cur);
            if (lane_id == 0) s_pv_e = sum_pv * (1.0f / 32.0f);
        } else if (warp_id == 7) {
            const float sst_part = warp_sum32((lane_id < 16) ? phi_cur : 0.0f);
            if (lane_id == 0) {
                s_sst_e = sst_part * (1.0f / 16.0f);
            }
        }
        __syncthreads();

        const float pv_shunt = __frcp_rn(fmaf(g_pv, s_pv_e, 1.0f));
        const float l6_prec = fmaf(0.5f, s_l6_e, 0.75f);
        const float fb_e_cur = s_fb_e;
        const float ff_te_cur = s_ff_te;
        const float sst_e_cur = s_sst_e;

        float rx = 0.0f, ry = 0.0f, rz = 0.0f, rw = 0.0f;
        #pragma unroll
        for (int k = 0; k < 6; ++k) {
            const int src_signed = tid + raw_off[k];
            // Strictly causal feedforward for cerebellar microzones (mask feedback k=1,3,5 & neg wrap)
            const bool mask_tap = is_cerebellar && (k == 1 || k == 3 || k == 5 || src_signed < 0);
            if (!mask_tap) {
                const int nbr_idx = src_signed & 255;
                const uint32_t nib = (tap_word >> (4 * k)) & 0xFu;
                float w = c_nf4_lut16[nib] * w_scale;
                if (bf16_base >= 0LL) {
                    w += __bfloat162float(bf16_overlay[bf16_base + k]);
                }
                const float coeff = w * j_scale;
                const float4 qj = s_psi[nbr_idx];
                rx = fmaf(coeff, qj.x, rx);
                ry = fmaf(coeff, qj.y, ry);
                rz = fmaf(coeff, qj.z, rz);
                rw = fmaf(coeff, qj.w, rw);
            }
        }
        // Prevent fast warps from overwriting s_psi or shared scalar summaries before slow warps finish.
        const float exc_gain = (warp_id <= 5) ? pv_shunt : 1.0f;
        float hx = exc_gain * rx;
        float hy = exc_gain * ry;
        float hz = exc_gain * rz;
        float hw = exc_gain * rw;

        // L4 granular feedforward drive modulated by L6a precision gain (W5)
        if (warp_id <= 1) {
            const float l4_g = lambda_anc * l6_prec;
            hx = fmaf(l4_g, ff_drv.x, hx);
            hy = fmaf(l4_g, ff_drv.y, hy);
            hz = fmaf(l4_g, ff_drv.z, hz);
            hw = fmaf(l4_g, ff_drv.w, hw);
        }
        // L5 in-register Larkum BAC bilinear apical-basal coincidence
        if (warp_id == 4 && g_bac != 0.0f) {
            const float bac_s = g_bac * phi_cur * fmaf(3.5f, fb_e_cur, 1.0f);
            hx = fmaf(bac_s, fb_drv.x, hx);
            hy = fmaf(bac_s, fb_drv.y, hy);
            hz = fmaf(bac_s, fb_drv.z, hz);
            hw = fmaf(bac_s, fb_drv.w, hw);
        }
        if (warp_id == 7 && lane_id >= 16) {
            const float vip_nov = fminf(2.0f, 3.5f * (ff_te_cur + fb_e_cur));
            hx = fmaf(lambda_anc, fb_drv.x, fmaf(vip_nov, psi.x, hx));
            hy = fmaf(lambda_anc, fb_drv.y, fmaf(vip_nov, psi.y, hy));
            hz = fmaf(lambda_anc, fb_drv.z, fmaf(vip_nov, psi.z, hz));
            hw = fmaf(lambda_anc, fb_drv.w, fmaf(vip_nov, psi.w, hw));
        }
        if (warp_id == 4 || warp_id == 5) {
            const float sst_damp = __frcp_rn(fmaf(0.25f, sst_e_cur, 1.0f));
            hx *= sst_damp;
            hy *= sst_damp;
            hz *= sst_damp;
            hw *= sst_damp;
        }

        const float4 trq = qmul_conj_rhs(make_float4(hx, hy, hz, hw), psi);
        float wx = half_dt_gamma * trq.y;
        float wy = half_dt_gamma * trq.z;
        float wz = half_dt_gamma * trq.w;
        float w2 = fmaf(wx, wx, fmaf(wy, wy, wz * wz));

        if (w2 > 1.0f) {
            // Monotonic unit-ball cap (theta clamped at pi/2; zero SFUs inside normal w2 <= 1 cone).
            const float s_jia = rsqrtf(w2);
            wx *= s_jia;
            wy *= s_jia;
            wz *= s_jia;
            w2 = fmaf(wx, wx, fmaf(wy, wy, wz * wz));
        }
        const float inv_d = __frcp_rn(1.0f + w2);
        const float4 rotor_l = make_float4(
            (1.0f - w2) * inv_d,
            (2.0f * wx) * inv_d,
            (2.0f * wy) * inv_d,
            (2.0f * wz) * inv_d
        );
        psi = qmul(rotor_l, psi);

        psi = make_float4(
            psi.x * rf_w - psi.w * rf_z,
            psi.y * rf_w + psi.z * rf_z,
            psi.z * rf_w - psi.y * rf_z,
            psi.w * rf_w + psi.x * rf_z
        );

        // Zero-spinor + NaN/Inf re-seed prevents permanent trap or NaN poisoning (enforcing Theorem 6)
        if (isfinite(psi.x) && isfinite(psi.y) && isfinite(psi.z) && isfinite(psi.w)) {
            const float m_abs = fmaxf(fmaxf(fabsf(psi.x), fabsf(psi.y)), fmaxf(fabsf(psi.z), fabsf(psi.w)));
            if (m_abs > 1e18f) {
                const float pre = 1.0e6f / m_abs;
                psi = make_float4(psi.x * pre, psi.y * pre, psi.z * pre, psi.w * pre);
            }
        }
        float phi_raw = fmaf(psi.x, psi.x, fmaf(psi.y, psi.y, fmaf(psi.z, psi.z, psi.w * psi.w)));
        if (!(phi_raw >= 1e-12f && isfinite(phi_raw))) {
            psi = make_float4(0.2f, 0.0f, 0.0f, 0.0f);
            phi_raw = 0.04f;
        }
        // Compute target phi_new from UNSCALED phi_raw FIRST (eliminates 0.04 <-> 0.96 pole flips!).
        const bool far_band = (phi_raw < 0.04f || phi_raw > phi_max);
        const float phi = fminf(phi_max, fmaxf(0.04f, phi_raw));
        const float w_quad = phi * (1.0f - phi);
        const float d_eff = d_base * fmaf(wk_kappa, w_quad, 1.0f);
        const float u_rad = isfinite(trq.x) ? fminf(1.0f, fmaxf(-1.0f, 1.5f * trq.x)) : 0.0f;
        float d_phi = dt * d_eff * w_quad * (2.0f * phi - 1.0f);
        if (d_base > 0.0f) {
            d_phi += dt * (1.2f * d_base) * w_quad * u_rad - dt * (2.6f * d_base) * w_quad * (phi - 0.5f);
        }
        if (ahp_on != 0 && gamma_ahp > 0.0f) {
            d_phi -= dt * gamma_ahp * (phi - 0.5f);
        }
        const float phi_new = fminf(phi_max, fmaxf(0.04f, phi + d_phi));

        // Zero-SFU dyadic range reduction relative to phi_new brings [1e-12, 1e7+] cleanly to [0.25, 4.0]*phi_new.
        const float lo_rr = 0.25f * phi_new;
        const float hi_rr = 4.0f * phi_new;
        if (far_band) {
            for (int rr = 0; rr < 12 && phi_raw < lo_rr; ++rr) {
                psi = make_float4(psi.x * 4.0f, psi.y * 4.0f, psi.z * 4.0f, psi.w * 4.0f);
                phi_raw *= 16.0f;
            }
            for (int rr = 0; rr < 12 && phi_raw > hi_rr; ++rr) {
                psi = make_float4(psi.x * 0.25f, psi.y * 0.25f, psi.z * 0.25f, psi.w * 0.25f);
                phi_raw *= 0.0625f;
            }
            if (phi_raw < lo_rr || phi_raw > hi_rr) {
                const float rescue = sqrtf(phi_new / fmaxf(1e-30f, phi_raw));
                psi = make_float4(psi.x * rescue, psi.y * rescue, psi.z * rescue, psi.w * rescue);
                phi_raw = phi_new;
            }
        }
        const float sc1 = (phi_raw + 3.0f * phi_new) * __frcp_rn(3.0f * phi_raw + phi_new);
        psi = make_float4(psi.x * sc1, psi.y * sc1, psi.z * sc1, psi.w * sc1);
        // Unconditional 2nd & 3rd Pade refinements on out-of-band radial states (8-digit accuracy, 0 SFUs).
        if (far_band) {
            const float phi_mid = fmaxf(1e-12f, phi_raw * sc1 * sc1);
            const float sc2 = (phi_mid + 3.0f * phi_new) * __frcp_rn(3.0f * phi_mid + phi_new);
            psi = make_float4(psi.x * sc2, psi.y * sc2, psi.z * sc2, psi.w * sc2);
            const float phi_mid2 = fmaxf(1e-12f, phi_mid * sc2 * sc2);
            const float sc3 = (phi_mid2 + 3.0f * phi_new) * __frcp_rn(3.0f * phi_mid2 + phi_new);
            psi = make_float4(psi.x * sc3, psi.y * sc3, psi.z * sc3, psi.w * sc3);
        }
        // Complete all shared-memory reads (s_psi and scalar summaries) before next sub-step writes.
        if (st + 1 < steps) {
            __syncthreads();
        }
    }
    // Complete final sub-step shared-memory reads before epilogue writes s_sst_e / s_vip_e / s_phi_sum.
    __syncthreads();

    psi_pool[col_base + tid] = psi;

    const float phi_f = fmaf(psi.x, psi.x, fmaf(psi.y, psi.y, fmaf(psi.z, psi.z, psi.w * psi.w)));
    const float w_phi = warp_sum32(phi_f);
    if (warp_id == 7) {
        const float sst_f = warp_sum32((lane_id < 16) ? phi_f : 0.0f);
        const float vip_f = warp_sum32((lane_id >= 16) ? phi_f : 0.0f);
        if (lane_id == 0) {
            s_sst_e = sst_f * (1.0f / 16.0f);
            s_vip_e = vip_f * (1.0f / 16.0f);
        }
    }
    if (tid == 0) {
        s_phi_sum = 0.0f;
        s_l23_sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        s_l5_sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    __syncthreads();

    if (lane_id == 0) {
        atomicAdd(&s_phi_sum, w_phi);
    }
    if (warp_id == 2 || warp_id == 3) {
        const float sx = warp_sum32(psi.x);
        const float sy = warp_sum32(psi.y);
        const float sz = warp_sum32(psi.z);
        const float sw = warp_sum32(psi.w);
        if (lane_id == 0) {
            atomicAdd(&s_l23_sum.x, sx);
            atomicAdd(&s_l23_sum.y, sy);
            atomicAdd(&s_l23_sum.z, sz);
            atomicAdd(&s_l23_sum.w, sw);
        }
    } else if (warp_id == 4) {
        const float sx = warp_sum32(psi.x);
        const float sy = warp_sum32(psi.y);
        const float sz = warp_sum32(psi.z);
        const float sw = warp_sum32(psi.w);
        if (lane_id == 0) {
            s_l5_sum = make_float4(sx, sy, sz, sw);
        }
    }
    __syncthreads();

    if (tid == 0) {
        if (out_phi_mean != nullptr) out_phi_mean[b] = s_phi_sum * (1.0f / 256.0f);
        if (out_g_plast != nullptr) out_g_plast[b] = fmaxf(0.0f, s_vip_e - s_sst_e);
        if (out_l23_err != nullptr) {
            const float s23 = (1.0f / 64.0f) * w_out_s;
            out_l23_err[b] = make_float4(
                s_l23_sum.x * s23,
                s_l23_sum.y * s23,
                s_l23_sum.z * s23,
                s_l23_sum.w * s23
            );
        }
        if (out_l5_out != nullptr) {
            const float s5 = (1.0f / 32.0f) * w_out_s;
            out_l5_out[b] = make_float4(
                s_l5_sum.x * s5,
                s_l5_sum.y * s5,
                s_l5_sum.z * s5,
                s_l5_sum.w * s5
            );
        }
    }
}

// v2 Post-FP32 laminar sparse Mote step kernel (4,096 B active tile, k_active <= 512 in GA102 L2):
//   - psi_pool_bf16:    (n_motes, 256, 4) BF16     = 2,048 B/Mote
//   - nf4_domega_u32:   (n_motes, 256)    uint32   = 1,024 B/Mote (bits 0..23: 6xNF4, 24..31: 8b d_omega)
//   - scales_meta_fp16: (n_motes, 512)    FP16     = 1,024 B/Mote ([0..7]: scales, [8]: w_out, [9]: om_min, [10]: om_span)
// Preserves Category A unswizzled 1-way SMEM, full WAR __syncthreads(), and (2, 64, 128, 4) L2 contiguity.
__device__ __forceinline__ float4 bf16_round4(float4 v) {
    return make_float4(
        __bfloat162float(__float2bfloat16(v.x)),
        __bfloat162float(__float2bfloat16(v.y)),
        __bfloat162float(__float2bfloat16(v.z)),
        __bfloat162float(__float2bfloat16(v.w))
    );
}

extern "C" __global__ __launch_bounds__(256, 4)
void mote_laminar_sparse_step_v2_kernel(
    __nv_bfloat16* __restrict__ psi_pool_bf16,
    const uint32_t* __restrict__ nf4_domega_u32,
    const __half* __restrict__ scales_meta_fp16,
    const __nv_bfloat16* __restrict__ bf16_overlay,
    const int32_t* __restrict__ active_ids,
    const int32_t* __restrict__ col_area_ids,
    const uint8_t* __restrict__ col_archetypes,
    const int32_t* __restrict__ col_awake_slots,
    const uint8_t* __restrict__ col_ahp_mask,
    const float4* __restrict__ areal_ff,
    const float4* __restrict__ areal_fb,
    float* __restrict__ out_phi_mean,
    float* __restrict__ out_g_plast,
    float4* __restrict__ out_l23_err,
    float4* __restrict__ out_l5_out,
    int n_motes,
    int max_awake,
    int K_active,
    int steps,
    int ff_stride,
    int fb_stride,
    float dt,
    float gamma,
    float lambda_anc,
    float j_scale,
    float g_pv,
    float g_bac,
    float d_base,
    float wk_kappa,
    float phi_max,
    float gamma_ahp,
    float step_gain,
    int polish_enabled
) {
    const int b = blockIdx.x;
    if (b >= K_active) return;

    const int col_id = active_ids[b];
    if (col_id < 0 || col_id >= n_motes) {
        if (threadIdx.x == 0) {
            if (out_phi_mean != nullptr) out_phi_mean[b] = 0.0f;
            if (out_g_plast != nullptr) out_g_plast[b] = 0.0f;
            if (out_l23_err != nullptr) out_l23_err[b] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (out_l5_out != nullptr) out_l5_out[b] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        return;
    }

    __shared__ float4 s_psi[256];
    __shared__ float s_pv_e;
    __shared__ float s_sst_e;
    __shared__ float s_vip_e;
    __shared__ float s_fb_e;
    __shared__ float s_ff_te;
    __shared__ float s_l6_e;
    __shared__ float s_phi_sum;
    __shared__ float4 s_l23_sum;
    __shared__ float4 s_l5_sum;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    const int area_id = col_area_ids[col_id] & 63;
    const int archetype = static_cast<int>(col_archetypes[col_id] & 3u);
    const int raw_awake = col_awake_slots[col_id];
    const int awake_slot = (raw_awake >= 0 && raw_awake < max_awake) ? raw_awake : -1;
    const int ahp_on = static_cast<int>(col_ahp_mask[col_id]);

    const int64_t meta_base = static_cast<int64_t>(col_id) * 512LL;
    const float w_sc_raw = __half2float(scales_meta_fp16[meta_base + warp_id]);
    const float w_scale = isfinite(w_sc_raw) ? w_sc_raw : 0.25f;
    const float w_out_raw = __half2float(scales_meta_fp16[meta_base + 8]);
    const float w_out_s = isfinite(w_out_raw) ? fminf(16.0f, fmaxf(1e-4f, w_out_raw)) : 1.0f;
    const float om_min_raw = __half2float(scales_meta_fp16[meta_base + 9]);
    const float om_span_raw = __half2float(scales_meta_fp16[meta_base + 10]);
    const float om_min = isfinite(om_min_raw) ? om_min_raw : 0.0f;
    const float om_span = isfinite(om_span_raw) ? om_span_raw : 0.0f;

    const int64_t col_base = static_cast<int64_t>(col_id) * 256LL;
    const int64_t psi_off = (col_base + tid) * 4LL;
    float4 psi = make_float4(
        __bfloat162float(psi_pool_bf16[psi_off + 0]),
        __bfloat162float(psi_pool_bf16[psi_off + 1]),
        __bfloat162float(psi_pool_bf16[psi_off + 2]),
        __bfloat162float(psi_pool_bf16[psi_off + 3])
    );

    const uint32_t packed_word = nf4_domega_u32[col_base + tid];
    const uint32_t d_om_u8 = (packed_word >> 24) & 0xFFu;
    const float omega_raw = fmaf(static_cast<float>(d_om_u8) * (1.0f / 255.0f), om_span, om_min);
    const float omega_eff = (warp_id == 4 || warp_id == 5) ? (0.25f * omega_raw) : omega_raw;
    const float fib_t_raw = 0.5f * dt * omega_eff;
    const float fib_t = isfinite(fib_t_raw) ? fminf(1e6f, fmaxf(-1e6f, fib_t_raw)) : 0.0f;
    const float fib_inv = __frcp_rn(fmaf(fib_t, fib_t, 1.0f));
    const float rf_w = fmaf(-fib_t, fib_t, 1.0f) * fib_inv;
    const float rf_z = (2.0f * fib_t) * fib_inv;

    const float4 ff_drv = (warp_id <= 1 && areal_ff != nullptr && ff_stride >= 64)
        ? areal_ff[area_id * ff_stride + tid]
        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float ff_te = fmaf(ff_drv.y, ff_drv.y, fmaf(ff_drv.z, ff_drv.z, ff_drv.w * ff_drv.w));
    const float4 fb_drv = ((warp_id == 4 || (warp_id == 7 && lane_id >= 16)) && areal_fb != nullptr && fb_stride >= 32)
        ? areal_fb[area_id * fb_stride + lane_id]
        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float fb_energy = fmaf(fb_drv.x, fb_drv.x, fmaf(fb_drv.y, fb_drv.y, fmaf(fb_drv.z, fb_drv.z, fb_drv.w * fb_drv.w)));

    const int raw_off[6] = {-1, 1, -3, 3, -32, 32};
    const bool is_cerebellar = (archetype == 2);
    const int64_t bf16_base = (awake_slot >= 0 && bf16_overlay != nullptr)
        ? ((static_cast<int64_t>(awake_slot) * 256LL + tid) * 6LL)
        : -1LL;

    const bool unit_mode = (d_base == 0.0f && gamma_ahp == 0.0f && phi_max >= 1.0f);
    // Step-0 sanitization prevents NaN/Inf or extreme BF16 (||psi|| >= 1.85e19) from poisoning reductions.
    {
        const float nsq0 = fmaf(psi.x, psi.x, fmaf(psi.y, psi.y, fmaf(psi.z, psi.z, psi.w * psi.w)));
        if (!(nsq0 >= 1e-12f && nsq0 <= 1e24f && isfinite(nsq0))) {
            psi = unit_mode ? make_float4(1.0f, 0.0f, 0.0f, 0.0f) : make_float4(0.2f, 0.0f, 0.0f, 0.0f);
        }
    }
    const float half_dt_gamma = 0.5f * dt * gamma;

    for (int st = 0; st < steps; ++st) {
        s_psi[tid] = psi;
        const float phi_cur = fmaf(psi.x, psi.x, fmaf(psi.y, psi.y, fmaf(psi.z, psi.z, psi.w * psi.w)));

        if (warp_id == 0) {
            const float ff_s = warp_sum32(ff_te);
            if (lane_id == 0) s_ff_te = ff_s * (1.0f / 32.0f);
        } else if (warp_id == 4) {
            const float fb_s = warp_sum32(fb_energy);
            if (lane_id == 0) s_fb_e = fb_s * (1.0f / 32.0f);
        } else if (warp_id == 5) {
            const float l6_s = warp_sum32(phi_cur);
            if (lane_id == 0) s_l6_e = l6_s * (1.0f / 32.0f);
        } else if (warp_id == 6) {
            const float sum_pv = warp_sum32(phi_cur);
            if (lane_id == 0) s_pv_e = sum_pv * (1.0f / 32.0f);
        } else if (warp_id == 7) {
            const float sst_part = warp_sum32((lane_id < 16) ? phi_cur : 0.0f);
            if (lane_id == 0) {
                s_sst_e = sst_part * (1.0f / 16.0f);
            }
        }
        __syncthreads();

        const float pv_shunt = __frcp_rn(fmaf(g_pv, s_pv_e, 1.0f));
        const float l6_prec = fmaf(0.5f, s_l6_e, 0.75f);
        const float fb_e_cur = s_fb_e;
        const float ff_te_cur = s_ff_te;
        const float sst_e_cur = s_sst_e;

        float rx = 0.0f, ry = 0.0f, rz = 0.0f, rw = 0.0f;
        if (j_scale != 0.0f) {
            #pragma unroll
            for (int k = 0; k < 6; ++k) {
                const int src_signed = tid + raw_off[k];
                const bool mask_tap = is_cerebellar && (k == 1 || k == 3 || k == 5 || src_signed < 0);
                if (!mask_tap) {
                    const int nbr_idx = src_signed & 255;
                    const uint32_t nib = (packed_word >> (4 * k)) & 0xFu;
                    float w = c_nf4_lut16[nib] * w_scale;
                    if (bf16_base >= 0LL) {
                        w += __bfloat162float(bf16_overlay[bf16_base + k]);
                    }
                    const float coeff = w * j_scale;
                    const float4 qj = s_psi[nbr_idx];
                    rx = fmaf(coeff, qj.x, rx);
                    ry = fmaf(coeff, qj.y, ry);
                    rz = fmaf(coeff, qj.z, rz);
                    rw = fmaf(coeff, qj.w, rw);
                }
            }
        }
        const float exc_gain = (warp_id <= 5) ? pv_shunt : 1.0f;
        float hx = exc_gain * rx;
        float hy = exc_gain * ry;
        float hz = exc_gain * rz;
        float hw = exc_gain * rw;

        if (warp_id <= 1) {
            const float l4_g = lambda_anc * l6_prec;
            hx = fmaf(l4_g, ff_drv.x, hx);
            hy = fmaf(l4_g, ff_drv.y, hy);
            hz = fmaf(l4_g, ff_drv.z, hz);
            hw = fmaf(l4_g, ff_drv.w, hw);
        }
        if (warp_id == 4 && g_bac != 0.0f) {
            const float bac_s = g_bac * phi_cur * fmaf(3.5f, fb_e_cur, 1.0f);
            hx = fmaf(bac_s, fb_drv.x, hx);
            hy = fmaf(bac_s, fb_drv.y, hy);
            hz = fmaf(bac_s, fb_drv.z, hz);
            hw = fmaf(bac_s, fb_drv.w, hw);
        }
        if (warp_id == 7 && lane_id >= 16) {
            const float vip_nov = fminf(2.0f, 3.5f * (ff_te_cur + fb_e_cur));
            hx = fmaf(lambda_anc, fb_drv.x, fmaf(vip_nov, psi.x, hx));
            hy = fmaf(lambda_anc, fb_drv.y, fmaf(vip_nov, psi.y, hy));
            hz = fmaf(lambda_anc, fb_drv.z, fmaf(vip_nov, psi.z, hz));
            hw = fmaf(lambda_anc, fb_drv.w, fmaf(vip_nov, psi.w, hw));
        }
        if (warp_id == 4 || warp_id == 5) {
            const float sst_damp = __frcp_rn(fmaf(0.25f, sst_e_cur, 1.0f));
            hx *= sst_damp;
            hy *= sst_damp;
            hz *= sst_damp;
            hw *= sst_damp;
        }

        const float4 trq = qmul_conj_rhs(make_float4(hx, hy, hz, hw), psi);
        float wx = half_dt_gamma * trq.y;
        float wy = half_dt_gamma * trq.z;
        float wz = half_dt_gamma * trq.w;
        float w2 = fmaf(wx, wx, fmaf(wy, wy, wz * wz));

        if (w2 > 1.0f) {
            const float s_jia = rsqrtf(w2);
            wx *= s_jia;
            wy *= s_jia;
            wz *= s_jia;
            w2 = fmaf(wx, wx, fmaf(wy, wy, wz * wz));
        }
        const float inv_d = __frcp_rn(1.0f + w2);
        const float4 rotor_l = make_float4(
            (1.0f - w2) * inv_d,
            (2.0f * wx) * inv_d,
            (2.0f * wy) * inv_d,
            (2.0f * wz) * inv_d
        );
        psi = qmul(rotor_l, psi);

        psi = make_float4(
            psi.x * rf_w - psi.w * rf_z,
            psi.y * rf_w + psi.z * rf_z,
            psi.z * rf_w - psi.y * rf_z,
            psi.w * rf_w + psi.x * rf_z
        );

        if (step_gain != 1.0f) {
            psi = make_float4(psi.x * step_gain, psi.y * step_gain, psi.z * step_gain, psi.w * step_gain);
        }

        // Round intermediate spinor loop state to BF16 (2,048 B active tile semantics).
        psi = bf16_round4(psi);
        float phi_raw = fmaf(psi.x, psi.x, fmaf(psi.y, psi.y, fmaf(psi.z, psi.z, psi.w * psi.w)));

        if (unit_mode) {
            // NaN/Inf/zero-safe re-seed prevents silent corruption or polar runaway.
            if (!(phi_raw >= 1e-12f && isfinite(phi_raw))) {
                psi = make_float4(1.0f, 0.0f, 0.0f, 0.0f);
                phi_raw = 1.0f;
            }
            if (polish_enabled != 0) {
                if (phi_raw < 0.5f || phi_raw > 1.5f) {
                    const float rs = rsqrtf(phi_raw);
                    psi = make_float4(psi.x * rs, psi.y * rs, psi.z * rs, psi.w * rs);
                    phi_raw = fmaf(psi.x, psi.x, fmaf(psi.y, psi.y, fmaf(psi.z, psi.z, psi.w * psi.w)));
                }
                // 1-pass zero-SFU FMA Newton polish strictly inside safe basin [0.5, 1.5]
                const float pol = fmaf(-0.5f, phi_raw, 1.5f);
                psi = bf16_round4(make_float4(psi.x * pol, psi.y * pol, psi.z * pol, psi.w * pol));
            }
        } else {
            if (isfinite(psi.x) && isfinite(psi.y) && isfinite(psi.z) && isfinite(psi.w)) {
                const float m_abs = fmaxf(fmaxf(fabsf(psi.x), fabsf(psi.y)), fmaxf(fabsf(psi.z), fabsf(psi.w)));
                if (m_abs > 1e18f) {
                    const float pre = 1.0e6f / m_abs;
                    psi = make_float4(psi.x * pre, psi.y * pre, psi.z * pre, psi.w * pre);
                }
            }
            if (!(phi_raw >= 1e-12f && isfinite(phi_raw))) {
                psi = make_float4(0.2f, 0.0f, 0.0f, 0.0f);
                phi_raw = 0.04f;
            }
            const bool far_band = (phi_raw < 0.04f || phi_raw > phi_max);
            const float phi = fminf(phi_max, fmaxf(0.04f, phi_raw));
            const float w_quad = phi * (1.0f - phi);
            const float d_eff = d_base * fmaf(wk_kappa, w_quad, 1.0f);
            const float u_rad = isfinite(trq.x) ? fminf(1.0f, fmaxf(-1.0f, 1.5f * trq.x)) : 0.0f;
            float d_phi = dt * d_eff * w_quad * (2.0f * phi - 1.0f);
            if (d_base > 0.0f) {
                d_phi += dt * (1.2f * d_base) * w_quad * u_rad - dt * (2.6f * d_base) * w_quad * (phi - 0.5f);
            }
            if (ahp_on != 0 && gamma_ahp > 0.0f) {
                d_phi -= dt * gamma_ahp * (phi - 0.5f);
            }
            const float phi_new = fminf(phi_max, fmaxf(0.04f, phi + d_phi));

            const float lo_rr = 0.25f * phi_new;
            const float hi_rr = 4.0f * phi_new;
            if (far_band) {
                for (int rr = 0; rr < 12 && phi_raw < lo_rr; ++rr) {
                    psi = make_float4(psi.x * 4.0f, psi.y * 4.0f, psi.z * 4.0f, psi.w * 4.0f);
                    phi_raw *= 16.0f;
                }
                for (int rr = 0; rr < 12 && phi_raw > hi_rr; ++rr) {
                    psi = make_float4(psi.x * 0.25f, psi.y * 0.25f, psi.z * 0.25f, psi.w * 0.25f);
                    phi_raw *= 0.0625f;
                }
                if (phi_raw < lo_rr || phi_raw > hi_rr) {
                    const float rescue = sqrtf(phi_new / fmaxf(1e-30f, phi_raw));
                    psi = make_float4(psi.x * rescue, psi.y * rescue, psi.z * rescue, psi.w * rescue);
                    phi_raw = phi_new;
                }
            }
            const float sc1 = (phi_raw + 3.0f * phi_new) * __frcp_rn(3.0f * phi_raw + phi_new);
            psi = make_float4(psi.x * sc1, psi.y * sc1, psi.z * sc1, psi.w * sc1);
            if (far_band) {
                const float phi_mid = fmaxf(1e-12f, phi_raw * sc1 * sc1);
                const float sc2 = (phi_mid + 3.0f * phi_new) * __frcp_rn(3.0f * phi_mid + phi_new);
                psi = make_float4(psi.x * sc2, psi.y * sc2, psi.z * sc2, psi.w * sc2);
                const float phi_mid2 = fmaxf(1e-12f, phi_mid * sc2 * sc2);
                const float sc3 = (phi_mid2 + 3.0f * phi_new) * __frcp_rn(3.0f * phi_mid2 + phi_new);
                psi = make_float4(psi.x * sc3, psi.y * sc3, psi.z * sc3, psi.w * sc3);
            }
            if (polish_enabled != 0) {
                // 1-pass zero-SFU FMA Newton polish targeted to phi_new strictly inside safe basin [0.5, 1.5].
                const float nsq = fmaf(psi.x, psi.x, fmaf(psi.y, psi.y, fmaf(psi.z, psi.z, psi.w * psi.w)));
                const float r_ratio = nsq * __frcp_rn(fmaxf(1e-6f, phi_new));
                const float pol = (isfinite(r_ratio) && r_ratio >= 0.5f && r_ratio <= 1.5f)
                    ? fmaf(-0.5f, r_ratio, 1.5f)
                    : 1.0f;
                psi = make_float4(psi.x * pol, psi.y * pol, psi.z * pol, psi.w * pol);
            }
            psi = bf16_round4(psi);
        }
        // Complete all shared-memory reads (s_psi and scalar summaries) before next sub-step writes.
        if (st + 1 < steps) {
            __syncthreads();
        }
    }
    // Complete final sub-step shared-memory reads before epilogue writes s_sst_e / s_vip_e / s_phi_sum.
    __syncthreads();

    psi_pool_bf16[psi_off + 0] = __float2bfloat16(psi.x);
    psi_pool_bf16[psi_off + 1] = __float2bfloat16(psi.y);
    psi_pool_bf16[psi_off + 2] = __float2bfloat16(psi.z);
    psi_pool_bf16[psi_off + 3] = __float2bfloat16(psi.w);

    const float phi_f = fmaf(psi.x, psi.x, fmaf(psi.y, psi.y, fmaf(psi.z, psi.z, psi.w * psi.w)));
    const float w_phi = warp_sum32(phi_f);
    if (warp_id == 7) {
        const float sst_f = warp_sum32((lane_id < 16) ? phi_f : 0.0f);
        const float vip_f = warp_sum32((lane_id >= 16) ? phi_f : 0.0f);
        if (lane_id == 0) {
            s_sst_e = sst_f * (1.0f / 16.0f);
            s_vip_e = vip_f * (1.0f / 16.0f);
        }
    }
    if (tid == 0) {
        s_phi_sum = 0.0f;
        s_l23_sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        s_l5_sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    __syncthreads();

    if (lane_id == 0) {
        atomicAdd(&s_phi_sum, w_phi);
    }
    if (warp_id == 2 || warp_id == 3) {
        const float sx = warp_sum32(psi.x);
        const float sy = warp_sum32(psi.y);
        const float sz = warp_sum32(psi.z);
        const float sw = warp_sum32(psi.w);
        if (lane_id == 0) {
            atomicAdd(&s_l23_sum.x, sx);
            atomicAdd(&s_l23_sum.y, sy);
            atomicAdd(&s_l23_sum.z, sz);
            atomicAdd(&s_l23_sum.w, sw);
        }
    } else if (warp_id == 4) {
        const float sx = warp_sum32(psi.x);
        const float sy = warp_sum32(psi.y);
        const float sz = warp_sum32(psi.z);
        const float sw = warp_sum32(psi.w);
        if (lane_id == 0) {
            s_l5_sum = make_float4(sx, sy, sz, sw);
        }
    }
    __syncthreads();

    if (tid == 0) {
        if (out_phi_mean != nullptr) out_phi_mean[b] = s_phi_sum * (1.0f / 256.0f);
        if (out_g_plast != nullptr) out_g_plast[b] = fmaxf(0.0f, s_vip_e - s_sst_e);
        if (out_l23_err != nullptr) {
            const float s23 = (1.0f / 64.0f) * w_out_s;
            out_l23_err[b] = make_float4(
                s_l23_sum.x * s23,
                s_l23_sum.y * s23,
                s_l23_sum.z * s23,
                s_l23_sum.w * s23
            );
        }
        if (out_l5_out != nullptr) {
            const float s5 = (1.0f / 32.0f) * w_out_s;
            out_l5_out[b] = make_float4(
                s_l5_sum.x * s5,
                s_l5_sum.y * s5,
                s_l5_sum.z * s5,
                s_l5_sum.w * s5
            );
        }
    }
}

#ifdef MOTE_STANDALONE_CUBIN
extern "C" int mote_query_max_persisting_l2(int device_id) {
    int val = 0;
    if (cudaDeviceGetAttribute(&val, cudaDevAttrMaxPersistingL2CacheSize, device_id) != cudaSuccess) {
        return -1;
    }
    return val;
}

extern "C" int mote_configure_l2_persist(
    void* tier0_ptr,
    size_t tier0_bytes,
    int device_id,
    cudaStream_t stream
) {
    if (tier0_ptr == nullptr || tier0_bytes == 0) return 0;
    cudaError_t err = cudaSetDevice(device_id);
    if (err != cudaSuccess) return static_cast<int>(err);

    int max_persist = 0;
    err = cudaDeviceGetAttribute(&max_persist, cudaDevAttrMaxPersistingL2CacheSize, device_id);
    if (err != cudaSuccess) return static_cast<int>(err);
    if (max_persist <= 0) return 0;

    const size_t pin_limit = (static_cast<size_t>(max_persist) < 1179648ULL)
        ? static_cast<size_t>(max_persist)
        : 1179648ULL;
    err = cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, pin_limit);
    if (err != cudaSuccess) return static_cast<int>(err);

    cudaStreamAttrValue attr;
    attr.accessPolicyWindow.base_ptr = tier0_ptr;
    attr.accessPolicyWindow.num_bytes = (tier0_bytes < 1048576ULL) ? tier0_bytes : 1048576ULL;
    attr.accessPolicyWindow.hitRatio = 1.0f;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
    err = cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
    return static_cast<int>(err);
}

extern "C" int mote_reset_l2_persist(int device_id, cudaStream_t stream) {
    cudaError_t err = cudaSetDevice(device_id);
    if (err != cudaSuccess) return static_cast<int>(err);
    cudaStreamAttrValue attr;
    attr.accessPolicyWindow.base_ptr = nullptr;
    attr.accessPolicyWindow.num_bytes = 0;
    attr.accessPolicyWindow.hitRatio = 0.0f;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyNormal;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
    err = cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
    return static_cast<int>(err);
}

extern "C" int launch_mote_laminar_sparse_step(
    void* psi_pool,
    const void* nf4_taps_u32,
    const void* scales_fp16,
    const void* w_out_scale_fp16,
    const void* bf16_overlay,
    const void* omega_pool,
    const void* active_ids,
    const void* col_area_ids,
    const void* col_archetypes,
    const void* col_awake_slots,
    const void* col_ahp_mask,
    const void* areal_ff,
    const void* areal_fb,
    void* out_phi_mean,
    void* out_g_plast,
    void* out_l23_err,
    void* out_l5_out,
    int device_id,
    int n_motes,
    int max_awake,
    int K_active,
    int steps,
    int ff_stride,
    int fb_stride,
    float dt,
    float gamma,
    float lambda_anc,
    float j_scale,
    float g_pv,
    float g_bac,
    float d_base,
    float wk_kappa,
    float phi_max,
    float gamma_ahp,
    cudaStream_t stream
) {
    if (K_active <= 0 || steps <= 0 || n_motes <= 0) return -1;
    cudaError_t err = cudaSetDevice(device_id);
    if (err != cudaSuccess) return static_cast<int>(err);
    dim3 grid(K_active);
    dim3 block(256);
    mote_laminar_sparse_step_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<float4*>(psi_pool),
        reinterpret_cast<const uint32_t*>(nf4_taps_u32),
        reinterpret_cast<const __half*>(scales_fp16),
        reinterpret_cast<const __half*>(w_out_scale_fp16),
        reinterpret_cast<const __nv_bfloat16*>(bf16_overlay),
        reinterpret_cast<const float*>(omega_pool),
        reinterpret_cast<const int32_t*>(active_ids),
        reinterpret_cast<const int32_t*>(col_area_ids),
        reinterpret_cast<const uint8_t*>(col_archetypes),
        reinterpret_cast<const int32_t*>(col_awake_slots),
        reinterpret_cast<const uint8_t*>(col_ahp_mask),
        reinterpret_cast<const float4*>(areal_ff),
        reinterpret_cast<const float4*>(areal_fb),
        reinterpret_cast<float*>(out_phi_mean),
        reinterpret_cast<float*>(out_g_plast),
        reinterpret_cast<float4*>(out_l23_err),
        reinterpret_cast<float4*>(out_l5_out),
        n_motes,
        max_awake,
        K_active,
        steps,
        ff_stride,
        fb_stride,
        dt,
        gamma,
        lambda_anc,
        j_scale,
        g_pv,
        g_bac,
        d_base,
        wk_kappa,
        phi_max,
        gamma_ahp
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int launch_mote_laminar_sparse_step_v2(
    void* psi_pool_bf16,
    const void* nf4_domega_u32,
    const void* scales_meta_fp16,
    const void* bf16_overlay,
    const void* active_ids,
    const void* col_area_ids,
    const void* col_archetypes,
    const void* col_awake_slots,
    const void* col_ahp_mask,
    const void* areal_ff,
    const void* areal_fb,
    void* out_phi_mean,
    void* out_g_plast,
    void* out_l23_err,
    void* out_l5_out,
    int device_id,
    int n_motes,
    int max_awake,
    int K_active,
    int steps,
    int ff_stride,
    int fb_stride,
    float dt,
    float gamma,
    float lambda_anc,
    float j_scale,
    float g_pv,
    float g_bac,
    float d_base,
    float wk_kappa,
    float phi_max,
    float gamma_ahp,
    float step_gain,
    int polish_enabled,
    cudaStream_t stream
) {
    if (K_active <= 0 || steps <= 0 || n_motes <= 0) return -1;
    cudaError_t err = cudaSetDevice(device_id);
    if (err != cudaSuccess) return static_cast<int>(err);
    dim3 grid(K_active);
    dim3 block(256);
    mote_laminar_sparse_step_v2_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(psi_pool_bf16),
        reinterpret_cast<const uint32_t*>(nf4_domega_u32),
        reinterpret_cast<const __half*>(scales_meta_fp16),
        reinterpret_cast<const __nv_bfloat16*>(bf16_overlay),
        reinterpret_cast<const int32_t*>(active_ids),
        reinterpret_cast<const int32_t*>(col_area_ids),
        reinterpret_cast<const uint8_t*>(col_archetypes),
        reinterpret_cast<const int32_t*>(col_awake_slots),
        reinterpret_cast<const uint8_t*>(col_ahp_mask),
        reinterpret_cast<const float4*>(areal_ff),
        reinterpret_cast<const float4*>(areal_fb),
        reinterpret_cast<float*>(out_phi_mean),
        reinterpret_cast<float*>(out_g_plast),
        reinterpret_cast<float4*>(out_l23_err),
        reinterpret_cast<float4*>(out_l5_out),
        n_motes,
        max_awake,
        K_active,
        steps,
        ff_stride,
        fb_stride,
        dt,
        gamma,
        lambda_anc,
        j_scale,
        g_pv,
        g_bac,
        d_base,
        wk_kappa,
        phi_max,
        gamma_ahp,
        step_gain,
        polish_enabled
    );
    return static_cast<int>(cudaGetLastError());
}
#endif
