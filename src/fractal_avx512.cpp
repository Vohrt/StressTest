// AVX-512 multi-row FMA3 fractal kernels (compiled with /arch:AVX512).
#include "fractal_avx512.h"

#include "fractal_kernel.h"

#include <immintrin.h>

#include <algorithm>
#include <cstdint>

namespace cst {
namespace fractal {

namespace {

alignas(64) constexpr float kLaneOffsetsF16[16] = {
    0.f, 1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f,
    8.f, 9.f, 10.f, 11.f, 12.f, 13.f, 14.f, 15.f
};

alignas(64) constexpr double kLaneOffsetsD8[8] = {
    0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0
};

} // namespace

void julia_rows_avx512(const Params& p, const View& v, int y0, int y1,
                       float* out, int stride) {
    const float cxs = static_cast<float>(v.crx);
    const float cys = static_cast<float>(v.cix);
    const float rsx = static_cast<float>(v.rrx);
    const float rsy = static_cast<float>(v.rix);
    const float vcre = static_cast<float>(v.cre);
    const float vcim = static_cast<float>(v.cim);

    const __m512 vcr = _mm512_set1_ps(static_cast<float>(p.cre));
    const __m512 vci = _mm512_set1_ps(static_cast<float>(p.cim));
    const __m512 vcxs = _mm512_set1_ps(cxs);
    const __m512 vcys = _mm512_set1_ps(cys);
    const __m512 four = _mm512_set1_ps(4.0f);
    const __m512 vinv = _mm512_set1_ps(1.0f / static_cast<float>(p.max_iter));
    const __m512 lane_off = _mm512_load_ps(kLaneOffsetsF16);
    const __m512i one_i = _mm512_set1_epi32(1);

    int y = y0;
    // 4-row x 16-column tile (64 pixels in flight), hiding 4-cycle FMA latency.
    for (; y + 4 <= y1; y += 4) {
        const __m512 rxr0 = _mm512_set1_ps(vcre + static_cast<float>(y + 0) * rsx);
        const __m512 rxi0 = _mm512_set1_ps(vcim + static_cast<float>(y + 0) * rsy);
        const __m512 rxr1 = _mm512_set1_ps(vcre + static_cast<float>(y + 1) * rsx);
        const __m512 rxi1 = _mm512_set1_ps(vcim + static_cast<float>(y + 1) * rsy);
        const __m512 rxr2 = _mm512_set1_ps(vcre + static_cast<float>(y + 2) * rsx);
        const __m512 rxi2 = _mm512_set1_ps(vcim + static_cast<float>(y + 2) * rsy);
        const __m512 rxr3 = _mm512_set1_ps(vcre + static_cast<float>(y + 3) * rsx);
        const __m512 rxi3 = _mm512_set1_ps(vcim + static_cast<float>(y + 3) * rsy);

        float* row0 = out + static_cast<size_t>(y + 0 - y0) * stride;
        float* row1 = out + static_cast<size_t>(y + 1 - y0) * stride;
        float* row2 = out + static_cast<size_t>(y + 2 - y0) * stride;
        float* row3 = out + static_cast<size_t>(y + 3 - y0) * stride;

        for (int x = 0; x < p.w; x += 16) {
            const int rem = p.w - x;
            const __mmask16 lane_mask = (rem >= 16)
                ? static_cast<__mmask16>(0xFFFFu)
                : static_cast<__mmask16>((1u << rem) - 1u);
            const __m512 vx = _mm512_add_ps(_mm512_set1_ps(static_cast<float>(x)), lane_off);

            __m512 zr0 = _mm512_fmadd_ps(vx, vcxs, rxr0);
            __m512 zi0 = _mm512_fmadd_ps(vx, vcys, rxi0);
            __m512 zr1 = _mm512_fmadd_ps(vx, vcxs, rxr1);
            __m512 zi1 = _mm512_fmadd_ps(vx, vcys, rxi1);
            __m512 zr2 = _mm512_fmadd_ps(vx, vcxs, rxr2);
            __m512 zi2 = _mm512_fmadd_ps(vx, vcys, rxi2);
            __m512 zr3 = _mm512_fmadd_ps(vx, vcxs, rxr3);
            __m512 zi3 = _mm512_fmadd_ps(vx, vcys, rxi3);

            __m512i cnt0 = _mm512_setzero_si512();
            __m512i cnt1 = _mm512_setzero_si512();
            __m512i cnt2 = _mm512_setzero_si512();
            __m512i cnt3 = _mm512_setzero_si512();

            __mmask16 act0 = lane_mask;
            __mmask16 act1 = lane_mask;
            __mmask16 act2 = lane_mask;
            __mmask16 act3 = lane_mask;

            for (int it = 0; it < p.max_iter; ++it) {
                const __m512 r2_0 = _mm512_fmadd_ps(zr0, zr0, _mm512_mul_ps(zi0, zi0));
                const __m512 r2_1 = _mm512_fmadd_ps(zr1, zr1, _mm512_mul_ps(zi1, zi1));
                const __m512 r2_2 = _mm512_fmadd_ps(zr2, zr2, _mm512_mul_ps(zi2, zi2));
                const __m512 r2_3 = _mm512_fmadd_ps(zr3, zr3, _mm512_mul_ps(zi3, zi3));

                act0 = static_cast<__mmask16>(act0 & _mm512_cmp_ps_mask(r2_0, four, _CMP_LT_OQ));
                act1 = static_cast<__mmask16>(act1 & _mm512_cmp_ps_mask(r2_1, four, _CMP_LT_OQ));
                act2 = static_cast<__mmask16>(act2 & _mm512_cmp_ps_mask(r2_2, four, _CMP_LT_OQ));
                act3 = static_cast<__mmask16>(act3 & _mm512_cmp_ps_mask(r2_3, four, _CMP_LT_OQ));

                if ((act0 | act1 | act2 | act3) == 0) break;

                cnt0 = _mm512_mask_add_epi32(cnt0, act0, cnt0, one_i);
                cnt1 = _mm512_mask_add_epi32(cnt1, act1, cnt1, one_i);
                cnt2 = _mm512_mask_add_epi32(cnt2, act2, cnt2, one_i);
                cnt3 = _mm512_mask_add_epi32(cnt3, act3, cnt3, one_i);

                const __m512 nzr0 = _mm512_fmadd_ps(zr0, zr0, _mm512_fnmadd_ps(zi0, zi0, vcr));
                const __m512 nzr1 = _mm512_fmadd_ps(zr1, zr1, _mm512_fnmadd_ps(zi1, zi1, vcr));
                const __m512 nzr2 = _mm512_fmadd_ps(zr2, zr2, _mm512_fnmadd_ps(zi2, zi2, vcr));
                const __m512 nzr3 = _mm512_fmadd_ps(zr3, zr3, _mm512_fnmadd_ps(zi3, zi3, vcr));

                zi0 = _mm512_fmadd_ps(_mm512_add_ps(zr0, zr0), zi0, vci);
                zi1 = _mm512_fmadd_ps(_mm512_add_ps(zr1, zr1), zi1, vci);
                zi2 = _mm512_fmadd_ps(_mm512_add_ps(zr2, zr2), zi2, vci);
                zi3 = _mm512_fmadd_ps(_mm512_add_ps(zr3, zr3), zi3, vci);

                zr0 = nzr0;
                zr1 = nzr1;
                zr2 = nzr2;
                zr3 = nzr3;
            }

            const __m512 s0 = _mm512_mul_ps(_mm512_cvtepi32_ps(cnt0), vinv);
            const __m512 s1 = _mm512_mul_ps(_mm512_cvtepi32_ps(cnt1), vinv);
            const __m512 s2 = _mm512_mul_ps(_mm512_cvtepi32_ps(cnt2), vinv);
            const __m512 s3 = _mm512_mul_ps(_mm512_cvtepi32_ps(cnt3), vinv);
            if (rem >= 16) {
                _mm512_storeu_ps(row0 + x, s0);
                _mm512_storeu_ps(row1 + x, s1);
                _mm512_storeu_ps(row2 + x, s2);
                _mm512_storeu_ps(row3 + x, s3);
            } else {
                _mm512_mask_storeu_ps(row0 + x, lane_mask, s0);
                _mm512_mask_storeu_ps(row1 + x, lane_mask, s1);
                _mm512_mask_storeu_ps(row2 + x, lane_mask, s2);
                _mm512_mask_storeu_ps(row3 + x, lane_mask, s3);
            }
        }
    }

    // Remaining 1..3 tail rows.
    for (; y < y1; ++y) {
        const __m512 rxr = _mm512_set1_ps(vcre + static_cast<float>(y) * rsx);
        const __m512 rxi = _mm512_set1_ps(vcim + static_cast<float>(y) * rsy);
        float* row = out + static_cast<size_t>(y - y0) * stride;
        for (int x = 0; x < p.w; x += 16) {
            const int rem = p.w - x;
            const __mmask16 lane_mask = (rem >= 16)
                ? static_cast<__mmask16>(0xFFFFu)
                : static_cast<__mmask16>((1u << rem) - 1u);
            const __m512 vx = _mm512_add_ps(_mm512_set1_ps(static_cast<float>(x)), lane_off);
            __m512 zr = _mm512_fmadd_ps(vx, vcxs, rxr);
            __m512 zi = _mm512_fmadd_ps(vx, vcys, rxi);
            __m512i cnt = _mm512_setzero_si512();
            __mmask16 act = lane_mask;
            for (int it = 0; it < p.max_iter; ++it) {
                const __m512 r2 = _mm512_fmadd_ps(zr, zr, _mm512_mul_ps(zi, zi));
                act = static_cast<__mmask16>(act & _mm512_cmp_ps_mask(r2, four, _CMP_LT_OQ));
                if (act == 0) break;
                cnt = _mm512_mask_add_epi32(cnt, act, cnt, one_i);
                const __m512 nzr = _mm512_fmadd_ps(zr, zr, _mm512_fnmadd_ps(zi, zi, vcr));
                zi = _mm512_fmadd_ps(_mm512_add_ps(zr, zr), zi, vci);
                zr = nzr;
            }
            const __m512 s = _mm512_mul_ps(_mm512_cvtepi32_ps(cnt), vinv);
            if (rem >= 16) _mm512_storeu_ps(row + x, s);
            else _mm512_mask_storeu_ps(row + x, lane_mask, s);
        }
    }
}

void mandel_rows_avx512(const Params& p, const View& v, int y0, int y1,
                        float* out, int stride) {
    const __m512d vcxs = _mm512_set1_pd(v.crx);
    const __m512d vcys = _mm512_set1_pd(v.cix);
    const __m512d four = _mm512_set1_pd(4.0);
    const __m256 vinv = _mm256_set1_ps(1.0f / static_cast<float>(p.max_iter));
    const __m512d lane_off = _mm512_load_pd(kLaneOffsetsD8);
    const __m512i one_i64 = _mm512_set1_epi64(1);

    int y = y0;
    // 4-row x 8-column tile (32 FP64 pixels in flight).
    for (; y + 4 <= y1; y += 4) {
        const __m512d rxr0 = _mm512_set1_pd(v.cre + static_cast<double>(y + 0) * v.rrx);
        const __m512d rxi0 = _mm512_set1_pd(v.cim + static_cast<double>(y + 0) * v.rix);
        const __m512d rxr1 = _mm512_set1_pd(v.cre + static_cast<double>(y + 1) * v.rrx);
        const __m512d rxi1 = _mm512_set1_pd(v.cim + static_cast<double>(y + 1) * v.rix);
        const __m512d rxr2 = _mm512_set1_pd(v.cre + static_cast<double>(y + 2) * v.rrx);
        const __m512d rxi2 = _mm512_set1_pd(v.cim + static_cast<double>(y + 2) * v.rix);
        const __m512d rxr3 = _mm512_set1_pd(v.cre + static_cast<double>(y + 3) * v.rrx);
        const __m512d rxi3 = _mm512_set1_pd(v.cim + static_cast<double>(y + 3) * v.rix);

        float* row0 = out + static_cast<size_t>(y + 0 - y0) * stride;
        float* row1 = out + static_cast<size_t>(y + 1 - y0) * stride;
        float* row2 = out + static_cast<size_t>(y + 2 - y0) * stride;
        float* row3 = out + static_cast<size_t>(y + 3 - y0) * stride;

        for (int x = 0; x < p.w; x += 8) {
            const int rem = p.w - x;
            const __mmask8 lane_mask = (rem >= 8)
                ? static_cast<__mmask8>(0xFFu)
                : static_cast<__mmask8>((1u << rem) - 1u);
            const __m512d vx = _mm512_add_pd(_mm512_set1_pd(static_cast<double>(x)), lane_off);

            const __m512d cr0 = _mm512_fmadd_pd(vx, vcxs, rxr0);
            const __m512d ci0 = _mm512_fmadd_pd(vx, vcys, rxi0);
            const __m512d cr1 = _mm512_fmadd_pd(vx, vcxs, rxr1);
            const __m512d ci1 = _mm512_fmadd_pd(vx, vcys, rxi1);
            const __m512d cr2 = _mm512_fmadd_pd(vx, vcxs, rxr2);
            const __m512d ci2 = _mm512_fmadd_pd(vx, vcys, rxi2);
            const __m512d cr3 = _mm512_fmadd_pd(vx, vcxs, rxr3);
            const __m512d ci3 = _mm512_fmadd_pd(vx, vcys, rxi3);

            __m512d zr0 = cr0, zi0 = ci0;
            __m512d zr1 = cr1, zi1 = ci1;
            __m512d zr2 = cr2, zi2 = ci2;
            __m512d zr3 = cr3, zi3 = ci3;

            __m512i cnt0 = _mm512_setzero_si512();
            __m512i cnt1 = _mm512_setzero_si512();
            __m512i cnt2 = _mm512_setzero_si512();
            __m512i cnt3 = _mm512_setzero_si512();

            __mmask8 act0 = lane_mask;
            __mmask8 act1 = lane_mask;
            __mmask8 act2 = lane_mask;
            __mmask8 act3 = lane_mask;

            for (int it = 0; it < p.max_iter; ++it) {
                const __m512d r2_0 = _mm512_fmadd_pd(zr0, zr0, _mm512_mul_pd(zi0, zi0));
                const __m512d r2_1 = _mm512_fmadd_pd(zr1, zr1, _mm512_mul_pd(zi1, zi1));
                const __m512d r2_2 = _mm512_fmadd_pd(zr2, zr2, _mm512_mul_pd(zi2, zi2));
                const __m512d r2_3 = _mm512_fmadd_pd(zr3, zr3, _mm512_mul_pd(zi3, zi3));

                act0 = static_cast<__mmask8>(act0 & _mm512_cmp_pd_mask(r2_0, four, _CMP_LT_OQ));
                act1 = static_cast<__mmask8>(act1 & _mm512_cmp_pd_mask(r2_1, four, _CMP_LT_OQ));
                act2 = static_cast<__mmask8>(act2 & _mm512_cmp_pd_mask(r2_2, four, _CMP_LT_OQ));
                act3 = static_cast<__mmask8>(act3 & _mm512_cmp_pd_mask(r2_3, four, _CMP_LT_OQ));

                if ((act0 | act1 | act2 | act3) == 0) break;

                cnt0 = _mm512_mask_add_epi64(cnt0, act0, cnt0, one_i64);
                cnt1 = _mm512_mask_add_epi64(cnt1, act1, cnt1, one_i64);
                cnt2 = _mm512_mask_add_epi64(cnt2, act2, cnt2, one_i64);
                cnt3 = _mm512_mask_add_epi64(cnt3, act3, cnt3, one_i64);

                const __m512d nzr0 = _mm512_fmadd_pd(zr0, zr0, _mm512_fnmadd_pd(zi0, zi0, cr0));
                const __m512d nzr1 = _mm512_fmadd_pd(zr1, zr1, _mm512_fnmadd_pd(zi1, zi1, cr1));
                const __m512d nzr2 = _mm512_fmadd_pd(zr2, zr2, _mm512_fnmadd_pd(zi2, zi2, cr2));
                const __m512d nzr3 = _mm512_fmadd_pd(zr3, zr3, _mm512_fnmadd_pd(zi3, zi3, cr3));

                zi0 = _mm512_fmadd_pd(_mm512_add_pd(zr0, zr0), zi0, ci0);
                zi1 = _mm512_fmadd_pd(_mm512_add_pd(zr1, zr1), zi1, ci1);
                zi2 = _mm512_fmadd_pd(_mm512_add_pd(zr2, zr2), zi2, ci2);
                zi3 = _mm512_fmadd_pd(_mm512_add_pd(zr3, zr3), zi3, ci3);

                zr0 = nzr0;
                zr1 = nzr1;
                zr2 = nzr2;
                zr3 = nzr3;
            }

            const __m256 s0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm512_cvtepi64_epi32(cnt0)), vinv);
            const __m256 s1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm512_cvtepi64_epi32(cnt1)), vinv);
            const __m256 s2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm512_cvtepi64_epi32(cnt2)), vinv);
            const __m256 s3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm512_cvtepi64_epi32(cnt3)), vinv);
            if (rem >= 8) {
                _mm256_storeu_ps(row0 + x, s0);
                _mm256_storeu_ps(row1 + x, s1);
                _mm256_storeu_ps(row2 + x, s2);
                _mm256_storeu_ps(row3 + x, s3);
            } else {
                alignas(32) float tmp[8];
                _mm256_store_ps(tmp, s0); for (int k = 0; k < rem; ++k) row0[x + k] = tmp[k];
                _mm256_store_ps(tmp, s1); for (int k = 0; k < rem; ++k) row1[x + k] = tmp[k];
                _mm256_store_ps(tmp, s2); for (int k = 0; k < rem; ++k) row2[x + k] = tmp[k];
                _mm256_store_ps(tmp, s3); for (int k = 0; k < rem; ++k) row3[x + k] = tmp[k];
            }
        }
    }

    // Remaining 1..3 tail rows.
    for (; y < y1; ++y) {
        const __m512d rxr = _mm512_set1_pd(v.cre + static_cast<double>(y) * v.rrx);
        const __m512d rxi = _mm512_set1_pd(v.cim + static_cast<double>(y) * v.rix);
        float* row = out + static_cast<size_t>(y - y0) * stride;
        for (int x = 0; x < p.w; x += 8) {
            const int rem = p.w - x;
            const __mmask8 lane_mask = (rem >= 8)
                ? static_cast<__mmask8>(0xFFu)
                : static_cast<__mmask8>((1u << rem) - 1u);
            const __m512d vx = _mm512_add_pd(_mm512_set1_pd(static_cast<double>(x)), lane_off);
            const __m512d cr = _mm512_fmadd_pd(vx, vcxs, rxr);
            const __m512d ci = _mm512_fmadd_pd(vx, vcys, rxi);
            __m512d zr = cr, zi = ci;
            __m512i cnt = _mm512_setzero_si512();
            __mmask8 act = lane_mask;
            for (int it = 0; it < p.max_iter; ++it) {
                const __m512d r2 = _mm512_fmadd_pd(zr, zr, _mm512_mul_pd(zi, zi));
                act = static_cast<__mmask8>(act & _mm512_cmp_pd_mask(r2, four, _CMP_LT_OQ));
                if (act == 0) break;
                cnt = _mm512_mask_add_epi64(cnt, act, cnt, one_i64);
                const __m512d nzr = _mm512_fmadd_pd(zr, zr, _mm512_fnmadd_pd(zi, zi, cr));
                zi = _mm512_fmadd_pd(_mm512_add_pd(zr, zr), zi, ci);
                zr = nzr;
            }
            const __m256 s = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm512_cvtepi64_epi32(cnt)), vinv);
            if (rem >= 8) {
                _mm256_storeu_ps(row + x, s);
            } else {
                alignas(32) float tmp[8];
                _mm256_store_ps(tmp, s);
                for (int k = 0; k < rem; ++k) row[x + k] = tmp[k];
            }
        }
    }
}

} // namespace fractal
} // namespace cst
