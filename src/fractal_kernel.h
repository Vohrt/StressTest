#pragma once
// ===========================================================================
// NGFractal kernels, algorithmically and instruction-level aligned with
// AIDA64 8.40.8500 (aida_bench64.dll v4.7.931.8).
//
// Everything below mirrors what aida_bench64.dll's NGFractal method tables
// actually execute (evidence: docs/reverse-engineering.md):
//
//  * Julia    - 1024x1024, 999 iterations, f32 FMA3 pipeline (4-row x 16-lane
//               AVX-512F or 4-row x 8-lane AVX2+FMA3).  z0 = pixel,
//               c = -0.770885 + 0.1i, escape test |z|^2 < 4 evaluated before
//               each update; the pixel counts how many tests held, so interior
//               pixels reach 999.
//  * Mandel   - 1024x1024, 999 iterations, f64 FMA3 pipeline (4-row x 8-lane
//               AVX-512F or 4-row x 4-lane AVX2+FMA3).  z0 = c = pixel with
//               the same escape test.  Pixels with |c| >= 2 fail the very
//               first test and count 0 - the black disc outside the radius-2
//               circle in AIDA64's own frame dumps.
//  * SinJulia - 256x256, 70 iterations, authentic 80-bit x87 extended-precision
//               pipeline (src/sinjulia_x87.asm, matching X87_fcomi_w/fscale at
//               0x527f80).  z0 = pixel, c = 0.98059 + 0.45075i, z' = c*sin(z);
//               the pixel counts completed iterations, stopping when
//               Re(sin z) + Im(sin z) >= 64.0f or |Im z'| >= 708.390625.
//
// View geometry (all three methods): a square window of half-extent `ext`
// centred on (cx, cy) is rasterised from its top-left corner with no
// half-pixel offset, then rotated about the complex origin by pi/400 radians
// per frame.  AIDA64 animates every benchmark frame this way; the per-frame
// throughput is independent of the thread count (each worker renders complete
// frames starting at frame = worker_index and stepping by thread_count).
// ===========================================================================
#include "common.h"
#include "fractal_avx512.h"
#include "simd.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>

extern "C" {

struct SinJuliaRowArgs {
    double xr0;
    double xi0;
    double crx;
    double cix;
    double cre;
    double cim;
    float  inv_iter;
    int    width;
    int    max_iter;
    int    pad;
};

void cst_sinjulia_row_x87(const SinJuliaRowArgs* args, float* out_row);

} // extern "C"

namespace cst {
namespace fractal {

enum class Kind { Julia, Mandel, SinJulia };

struct Params {
    Kind kind;
    int w = 0, h = 0;      // image size, pixels
    int max_iter = 0;      // per-pixel iteration budget
    double cx = 0.0, cy = 0.0;  // view centre in the complex plane
    double ext = 0.0;      // view half-extent (square window)
    double cre = 0.0, cim = 0.0;  // Julia / SinJulia constant
};

// Exact parameters as decoded from the class init functions (float immediates
// are reproduced bit-for-bit; e.g. Julia's extent is the f32 0x3FC51EB8).
inline Params make_params(Kind kind) {
    Params p;
    p.kind = kind;
    switch (kind) {
        case Kind::Julia:
            p.w = 1024; p.h = 1024; p.max_iter = 999;
            p.cx = 0.0; p.cy = 0.0; p.ext = 1.5399999618530273;
            p.cre = -0.7708849906921387;
            p.cim = 0.10000000149011612;
            break;
        case Kind::Mandel:
            p.w = 1024; p.h = 1024; p.max_iter = 999;
            p.cx = -0.5; p.cy = 0.0; p.ext = 1.5;
            break;
        case Kind::SinJulia:
            p.w = 256; p.h = 256; p.max_iter = 70;
            p.cx = 0.0; p.cy = 0.0; p.ext = 0.005;
            p.cre = 0.98059082;   // 0x3FEF60FFFFD50CE2
            p.cim = 0.450746629;  // 0x3FDCD9086395956D
            break;
    }
    return p;
}

// AIDA64 spins the view by pi/400 radians per frame (the f32 constant 0x3C00ADFD;
// the double pipelines use 0x3F8015BF9217271A, printed below).
inline double frame_angle(int frame) {
    return frame * 0.007853981633974483;
}

// Rotated view frame: the top-left corner plus the per-pixel column/row steps,
// expressed in the complex plane.  Pixel (x, y) maps to
// corner + x*colstep + y*rowstep, with rowstep pointing down.
struct View {
    double cre = 0.0, cim = 0.0;  // top-left corner
    double crx = 0.0, cix = 0.0;  // column step
    double rrx = 0.0, rix = 0.0;  // row step
};

inline View make_view(const Params& p, double theta) {
    const double s = p.ext / (p.w * 0.5);          // per-pixel step
    const double x0 = p.cx - (p.w * 0.5) * s;      // unrotated corner, top-left
    const double y0 = p.cy + (p.h * 0.5) * s;
    const double ct = std::cos(theta);
    const double st = std::sin(theta);
    View v;
    v.cre = x0 * ct - y0 * st;
    v.cim = x0 * st + y0 * ct;
    v.crx = s * ct;  v.cix = s * st;
    v.rrx = s * st;  v.rix = -s * ct;
    return v;
}

inline bool avx512_fractal_enabled() {
    static const bool no_avx512 = [] {
        const char* s = std::getenv("CST_NO_AVX512");
        return s != nullptr && s[0] != '\0' && s[0] != '0';
    }();
    return cpu_info().has_avx512f && !no_avx512;
}

inline const char* method_name(Kind kind) {
    switch (kind) {
        case Kind::Julia:
            return avx512_fractal_enabled() ? "AVX512F_4x16_FMA3" : "AVX2_4x8_FMA3";
        case Kind::Mandel:
            return avx512_fractal_enabled() ? "AVX512F_4x8_FMA3" : "AVX2_4x4_FMA3";
        case Kind::SinJulia:
            return "X87_80bit_fcomip_f2xm1";
    }
    return "unknown";
}

// ---------------------------------------------------------------------------
// Julia (AVX2+FMA3): 4-row x 8-column f32 FMA3 pipeline (32 pixels in flight).
// Uses the exact same IEEE-754 FMA evaluation order as julia_rows_avx512 and
// scalar FMA so all widths match bit-for-bit.
// ---------------------------------------------------------------------------
inline void julia_rows_avx2(const Params& p, const View& v, int y0, int y1,
                            float* out, int stride) {
    const float cxs = static_cast<float>(v.crx);
    const float cys = static_cast<float>(v.cix);
    const float rsx = static_cast<float>(v.rrx);
    const float rsy = static_cast<float>(v.rix);
    const float vcre = static_cast<float>(v.cre);
    const float vcim = static_cast<float>(v.cim);

    const __m256 vcr = _mm256_set1_ps(static_cast<float>(p.cre));
    const __m256 vci = _mm256_set1_ps(static_cast<float>(p.cim));
    const __m256 vcxs = _mm256_set1_ps(cxs);
    const __m256 vcys = _mm256_set1_ps(cys);
    const __m256 four = _mm256_set1_ps(4.0f);
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 vinv = _mm256_set1_ps(1.0f / static_cast<float>(p.max_iter));
    const __m256 lane_off = _mm256_set_ps(7.f, 6.f, 5.f, 4.f, 3.f, 2.f, 1.f, 0.f);
    const __m256 all_true = _mm256_castsi256_ps(_mm256_set1_epi32(-1));

    int y = y0;
    for (; y + 4 <= y1; y += 4) {
        const __m256 rxr0 = _mm256_set1_ps(vcre + static_cast<float>(y + 0) * rsx);
        const __m256 rxi0 = _mm256_set1_ps(vcim + static_cast<float>(y + 0) * rsy);
        const __m256 rxr1 = _mm256_set1_ps(vcre + static_cast<float>(y + 1) * rsx);
        const __m256 rxi1 = _mm256_set1_ps(vcim + static_cast<float>(y + 1) * rsy);
        const __m256 rxr2 = _mm256_set1_ps(vcre + static_cast<float>(y + 2) * rsx);
        const __m256 rxi2 = _mm256_set1_ps(vcim + static_cast<float>(y + 2) * rsy);
        const __m256 rxr3 = _mm256_set1_ps(vcre + static_cast<float>(y + 3) * rsx);
        const __m256 rxi3 = _mm256_set1_ps(vcim + static_cast<float>(y + 3) * rsy);

        float* row0 = out + static_cast<size_t>(y + 0 - y0) * stride;
        float* row1 = out + static_cast<size_t>(y + 1 - y0) * stride;
        float* row2 = out + static_cast<size_t>(y + 2 - y0) * stride;
        float* row3 = out + static_cast<size_t>(y + 3 - y0) * stride;

        for (int x = 0; x < p.w; x += 8) {
            const __m256 vx = _mm256_add_ps(_mm256_set1_ps(static_cast<float>(x)), lane_off);

            __m256 zr0 = _mm256_fmadd_ps(vx, vcxs, rxr0);
            __m256 zi0 = _mm256_fmadd_ps(vx, vcys, rxi0);
            __m256 zr1 = _mm256_fmadd_ps(vx, vcxs, rxr1);
            __m256 zi1 = _mm256_fmadd_ps(vx, vcys, rxi1);
            __m256 zr2 = _mm256_fmadd_ps(vx, vcxs, rxr2);
            __m256 zi2 = _mm256_fmadd_ps(vx, vcys, rxi2);
            __m256 zr3 = _mm256_fmadd_ps(vx, vcxs, rxr3);
            __m256 zi3 = _mm256_fmadd_ps(vx, vcys, rxi3);

            __m256 cnt0 = _mm256_setzero_ps();
            __m256 cnt1 = _mm256_setzero_ps();
            __m256 cnt2 = _mm256_setzero_ps();
            __m256 cnt3 = _mm256_setzero_ps();

            __m256 act0 = all_true, act1 = all_true, act2 = all_true, act3 = all_true;

            for (int it = 0; it < p.max_iter; ++it) {
                const __m256 r2_0 = _mm256_fmadd_ps(zr0, zr0, _mm256_mul_ps(zi0, zi0));
                const __m256 r2_1 = _mm256_fmadd_ps(zr1, zr1, _mm256_mul_ps(zi1, zi1));
                const __m256 r2_2 = _mm256_fmadd_ps(zr2, zr2, _mm256_mul_ps(zi2, zi2));
                const __m256 r2_3 = _mm256_fmadd_ps(zr3, zr3, _mm256_mul_ps(zi3, zi3));

                act0 = _mm256_and_ps(act0, _mm256_cmp_ps(r2_0, four, _CMP_LT_OQ));
                act1 = _mm256_and_ps(act1, _mm256_cmp_ps(r2_1, four, _CMP_LT_OQ));
                act2 = _mm256_and_ps(act2, _mm256_cmp_ps(r2_2, four, _CMP_LT_OQ));
                act3 = _mm256_and_ps(act3, _mm256_cmp_ps(r2_3, four, _CMP_LT_OQ));

                const __m256 any01 = _mm256_or_ps(act0, act1);
                const __m256 any23 = _mm256_or_ps(act2, act3);
                if (_mm256_movemask_ps(_mm256_or_ps(any01, any23)) == 0) break;

                cnt0 = _mm256_add_ps(cnt0, _mm256_and_ps(act0, one));
                cnt1 = _mm256_add_ps(cnt1, _mm256_and_ps(act1, one));
                cnt2 = _mm256_add_ps(cnt2, _mm256_and_ps(act2, one));
                cnt3 = _mm256_add_ps(cnt3, _mm256_and_ps(act3, one));

                const __m256 nzr0 = _mm256_fmadd_ps(zr0, zr0, _mm256_fnmadd_ps(zi0, zi0, vcr));
                const __m256 nzr1 = _mm256_fmadd_ps(zr1, zr1, _mm256_fnmadd_ps(zi1, zi1, vcr));
                const __m256 nzr2 = _mm256_fmadd_ps(zr2, zr2, _mm256_fnmadd_ps(zi2, zi2, vcr));
                const __m256 nzr3 = _mm256_fmadd_ps(zr3, zr3, _mm256_fnmadd_ps(zi3, zi3, vcr));

                zi0 = _mm256_fmadd_ps(_mm256_add_ps(zr0, zr0), zi0, vci);
                zi1 = _mm256_fmadd_ps(_mm256_add_ps(zr1, zr1), zi1, vci);
                zi2 = _mm256_fmadd_ps(_mm256_add_ps(zr2, zr2), zi2, vci);
                zi3 = _mm256_fmadd_ps(_mm256_add_ps(zr3, zr3), zi3, vci);

                zr0 = nzr0; zr1 = nzr1; zr2 = nzr2; zr3 = nzr3;
            }

            const __m256 s0 = _mm256_mul_ps(cnt0, vinv);
            const __m256 s1 = _mm256_mul_ps(cnt1, vinv);
            const __m256 s2 = _mm256_mul_ps(cnt2, vinv);
            const __m256 s3 = _mm256_mul_ps(cnt3, vinv);
            const int rem = p.w - x;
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

    for (; y < y1; ++y) {
        const __m256 rxr = _mm256_set1_ps(vcre + static_cast<float>(y) * rsx);
        const __m256 rxi = _mm256_set1_ps(vcim + static_cast<float>(y) * rsy);
        float* row = out + static_cast<size_t>(y - y0) * stride;
        for (int x = 0; x < p.w; x += 8) {
            const __m256 vx = _mm256_add_ps(_mm256_set1_ps(static_cast<float>(x)), lane_off);
            __m256 zr = _mm256_fmadd_ps(vx, vcxs, rxr);
            __m256 zi = _mm256_fmadd_ps(vx, vcys, rxi);
            __m256 cnt = _mm256_setzero_ps();
            __m256 act = all_true;
            for (int it = 0; it < p.max_iter; ++it) {
                const __m256 r2 = _mm256_fmadd_ps(zr, zr, _mm256_mul_ps(zi, zi));
                act = _mm256_and_ps(act, _mm256_cmp_ps(r2, four, _CMP_LT_OQ));
                if (_mm256_movemask_ps(act) == 0) break;
                cnt = _mm256_add_ps(cnt, _mm256_and_ps(act, one));
                const __m256 nzr = _mm256_fmadd_ps(zr, zr, _mm256_fnmadd_ps(zi, zi, vcr));
                zi = _mm256_fmadd_ps(_mm256_add_ps(zr, zr), zi, vci);
                zr = nzr;
            }
            const __m256 s = _mm256_mul_ps(cnt, vinv);
            const int rem = p.w - x;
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

// ---------------------------------------------------------------------------
// Mandel (AVX2+FMA3): 4-row x 4-column f64 FMA3 pipeline (16 pixels in flight).
// ---------------------------------------------------------------------------
inline void mandel_rows_avx2(const Params& p, const View& v, int y0, int y1,
                             float* out, int stride) {
    const __m256d vcxs = _mm256_set1_pd(v.crx);
    const __m256d vcys = _mm256_set1_pd(v.cix);
    const __m256d four = _mm256_set1_pd(4.0);
    const __m256d one = _mm256_set1_pd(1.0);
    const float inv_iter = 1.0f / static_cast<float>(p.max_iter);
    const __m256d lane_off = _mm256_set_pd(3.0, 2.0, 1.0, 0.0);
    const __m256d all_true = _mm256_castsi256_pd(_mm256_set1_epi64x(-1));

    int y = y0;
    for (; y + 4 <= y1; y += 4) {
        const __m256d rxr0 = _mm256_set1_pd(v.cre + static_cast<double>(y + 0) * v.rrx);
        const __m256d rxi0 = _mm256_set1_pd(v.cim + static_cast<double>(y + 0) * v.rix);
        const __m256d rxr1 = _mm256_set1_pd(v.cre + static_cast<double>(y + 1) * v.rrx);
        const __m256d rxi1 = _mm256_set1_pd(v.cim + static_cast<double>(y + 1) * v.rix);
        const __m256d rxr2 = _mm256_set1_pd(v.cre + static_cast<double>(y + 2) * v.rrx);
        const __m256d rxi2 = _mm256_set1_pd(v.cim + static_cast<double>(y + 2) * v.rix);
        const __m256d rxr3 = _mm256_set1_pd(v.cre + static_cast<double>(y + 3) * v.rrx);
        const __m256d rxi3 = _mm256_set1_pd(v.cim + static_cast<double>(y + 3) * v.rix);

        float* row0 = out + static_cast<size_t>(y + 0 - y0) * stride;
        float* row1 = out + static_cast<size_t>(y + 1 - y0) * stride;
        float* row2 = out + static_cast<size_t>(y + 2 - y0) * stride;
        float* row3 = out + static_cast<size_t>(y + 3 - y0) * stride;

        for (int x = 0; x < p.w; x += 4) {
            const __m256d vx = _mm256_add_pd(_mm256_set1_pd(static_cast<double>(x)), lane_off);

            const __m256d cr0 = _mm256_fmadd_pd(vx, vcxs, rxr0);
            const __m256d ci0 = _mm256_fmadd_pd(vx, vcys, rxi0);
            const __m256d cr1 = _mm256_fmadd_pd(vx, vcxs, rxr1);
            const __m256d ci1 = _mm256_fmadd_pd(vx, vcys, rxi1);
            const __m256d cr2 = _mm256_fmadd_pd(vx, vcxs, rxr2);
            const __m256d ci2 = _mm256_fmadd_pd(vx, vcys, rxi2);
            const __m256d cr3 = _mm256_fmadd_pd(vx, vcxs, rxr3);
            const __m256d ci3 = _mm256_fmadd_pd(vx, vcys, rxi3);

            __m256d zr0 = cr0, zi0 = ci0;
            __m256d zr1 = cr1, zi1 = ci1;
            __m256d zr2 = cr2, zi2 = ci2;
            __m256d zr3 = cr3, zi3 = ci3;

            __m256d cnt0 = _mm256_setzero_pd();
            __m256d cnt1 = _mm256_setzero_pd();
            __m256d cnt2 = _mm256_setzero_pd();
            __m256d cnt3 = _mm256_setzero_pd();

            __m256d act0 = all_true, act1 = all_true, act2 = all_true, act3 = all_true;

            for (int it = 0; it < p.max_iter; ++it) {
                const __m256d r2_0 = _mm256_fmadd_pd(zr0, zr0, _mm256_mul_pd(zi0, zi0));
                const __m256d r2_1 = _mm256_fmadd_pd(zr1, zr1, _mm256_mul_pd(zi1, zi1));
                const __m256d r2_2 = _mm256_fmadd_pd(zr2, zr2, _mm256_mul_pd(zi2, zi2));
                const __m256d r2_3 = _mm256_fmadd_pd(zr3, zr3, _mm256_mul_pd(zi3, zi3));

                act0 = _mm256_and_pd(act0, _mm256_cmp_pd(r2_0, four, _CMP_LT_OQ));
                act1 = _mm256_and_pd(act1, _mm256_cmp_pd(r2_1, four, _CMP_LT_OQ));
                act2 = _mm256_and_pd(act2, _mm256_cmp_pd(r2_2, four, _CMP_LT_OQ));
                act3 = _mm256_and_pd(act3, _mm256_cmp_pd(r2_3, four, _CMP_LT_OQ));

                const __m256d any01 = _mm256_or_pd(act0, act1);
                const __m256d any23 = _mm256_or_pd(act2, act3);
                if (_mm256_movemask_pd(_mm256_or_pd(any01, any23)) == 0) break;

                cnt0 = _mm256_add_pd(cnt0, _mm256_and_pd(act0, one));
                cnt1 = _mm256_add_pd(cnt1, _mm256_and_pd(act1, one));
                cnt2 = _mm256_add_pd(cnt2, _mm256_and_pd(act2, one));
                cnt3 = _mm256_add_pd(cnt3, _mm256_and_pd(act3, one));

                const __m256d nzr0 = _mm256_fmadd_pd(zr0, zr0, _mm256_fnmadd_pd(zi0, zi0, cr0));
                const __m256d nzr1 = _mm256_fmadd_pd(zr1, zr1, _mm256_fnmadd_pd(zi1, zi1, cr1));
                const __m256d nzr2 = _mm256_fmadd_pd(zr2, zr2, _mm256_fnmadd_pd(zi2, zi2, cr2));
                const __m256d nzr3 = _mm256_fmadd_pd(zr3, zr3, _mm256_fnmadd_pd(zi3, zi3, cr3));

                zi0 = _mm256_fmadd_pd(_mm256_add_pd(zr0, zr0), zi0, ci0);
                zi1 = _mm256_fmadd_pd(_mm256_add_pd(zr1, zr1), zi1, ci1);
                zi2 = _mm256_fmadd_pd(_mm256_add_pd(zr2, zr2), zi2, ci2);
                zi3 = _mm256_fmadd_pd(_mm256_add_pd(zr3, zr3), zi3, ci3);

                zr0 = nzr0; zr1 = nzr1; zr2 = nzr2; zr3 = nzr3;
            }

            alignas(32) double out_d[4];
            const int rem = (p.w - x < 4) ? (p.w - x) : 4;
            _mm256_store_pd(out_d, cnt0); for (int k = 0; k < rem; ++k) row0[x + k] = static_cast<float>(out_d[k]) * inv_iter;
            _mm256_store_pd(out_d, cnt1); for (int k = 0; k < rem; ++k) row1[x + k] = static_cast<float>(out_d[k]) * inv_iter;
            _mm256_store_pd(out_d, cnt2); for (int k = 0; k < rem; ++k) row2[x + k] = static_cast<float>(out_d[k]) * inv_iter;
            _mm256_store_pd(out_d, cnt3); for (int k = 0; k < rem; ++k) row3[x + k] = static_cast<float>(out_d[k]) * inv_iter;
        }
    }

    for (; y < y1; ++y) {
        const __m256d rxr = _mm256_set1_pd(v.cre + static_cast<double>(y) * v.rrx);
        const __m256d rxi = _mm256_set1_pd(v.cim + static_cast<double>(y) * v.rix);
        float* row = out + static_cast<size_t>(y - y0) * stride;
        for (int x = 0; x < p.w; x += 4) {
            const __m256d vx = _mm256_add_pd(_mm256_set1_pd(static_cast<double>(x)), lane_off);
            const __m256d cr = _mm256_fmadd_pd(vx, vcxs, rxr);
            const __m256d ci = _mm256_fmadd_pd(vx, vcys, rxi);
            __m256d zr = cr, zi = ci;
            __m256d cnt = _mm256_setzero_pd();
            __m256d act = all_true;
            for (int it = 0; it < p.max_iter; ++it) {
                const __m256d r2 = _mm256_fmadd_pd(zr, zr, _mm256_mul_pd(zi, zi));
                act = _mm256_and_pd(act, _mm256_cmp_pd(r2, four, _CMP_LT_OQ));
                if (_mm256_movemask_pd(act) == 0) break;
                cnt = _mm256_add_pd(cnt, _mm256_and_pd(act, one));
                const __m256d nzr = _mm256_fmadd_pd(zr, zr, _mm256_fnmadd_pd(zi, zi, cr));
                zi = _mm256_fmadd_pd(_mm256_add_pd(zr, zr), zi, ci);
                zr = nzr;
            }
            alignas(32) double out_d[4];
            _mm256_store_pd(out_d, cnt);
            const int rem = (p.w - x < 4) ? (p.w - x) : 4;
            for (int k = 0; k < rem; ++k)
                row[x + k] = static_cast<float>(out_d[k]) * inv_iter;
        }
    }
}

// ---------------------------------------------------------------------------
// SinJulia: authentic 80-bit x87 extended-precision row kernel (sinjulia_x87.asm),
// matching AIDA64's X87_fcomi_w/fscale (0x527f80).
// ---------------------------------------------------------------------------
inline void sinjulia_row(const Params& p, const View& v, int y, float* row) {
    SinJuliaRowArgs args;
    args.xr0 = v.cre + static_cast<double>(y) * v.rrx;
    args.xi0 = v.cim + static_cast<double>(y) * v.rix;
    args.crx = v.crx;
    args.cix = v.cix;
    args.cre = p.cre;
    args.cim = p.cim;
    args.inv_iter = 1.0f / static_cast<float>(p.max_iter);
    args.width = p.w;
    args.max_iter = p.max_iter;
    args.pad = 0;
    cst_sinjulia_row_x87(&args, row);
}

inline void julia_row(const Params& p, const View& v, int y, float* row) {
    if (avx512_fractal_enabled()) julia_rows_avx512(p, v, y, y + 1, row, p.w);
    else julia_rows_avx2(p, v, y, y + 1, row, p.w);
}

inline void mandel_row(const Params& p, const View& v, int y, float* row) {
    if (avx512_fractal_enabled()) mandel_rows_avx512(p, v, y, y + 1, row, p.w);
    else mandel_rows_avx2(p, v, y, y + 1, row, p.w);
}

// ---------------------------------------------------------------------------
// Dispatch helpers.
// ---------------------------------------------------------------------------
inline void render_row(const Params& p, const View& v, int y, float* row) {
    switch (p.kind) {
        case Kind::Julia:    julia_row(p, v, y, row); break;
        case Kind::Mandel:   mandel_row(p, v, y, row); break;
        case Kind::SinJulia: sinjulia_row(p, v, y, row); break;
    }
}

// Renders rows [y0, y1) into `out`, which holds row y0 first (`stride` floats
// per row).  Julia and Mandel use 4-row 2D FMA3 tiles across [y0, y1).
inline void render_rows(const Params& p, const View& v, int y0, int y1,
                        float* out, int stride) {
    if (y0 >= y1) return;
    switch (p.kind) {
        case Kind::Julia:
            if (avx512_fractal_enabled()) julia_rows_avx512(p, v, y0, y1, out, stride);
            else julia_rows_avx2(p, v, y0, y1, out, stride);
            break;
        case Kind::Mandel:
            if (avx512_fractal_enabled()) mandel_rows_avx512(p, v, y0, y1, out, stride);
            else mandel_rows_avx2(p, v, y0, y1, out, stride);
            break;
        case Kind::SinJulia:
            for (int y = y0; y < y1; ++y)
                sinjulia_row(p, v, y, out + static_cast<size_t>(y - y0) * stride);
            break;
    }
}

// Renders one full frame at the given animation frame index.
inline void render_frame(const Params& p, int frame, float* out, int stride) {
    const View v = make_view(p, frame_angle(frame));
    render_rows(p, v, 0, p.h, out, stride);
}

} // namespace fractal
} // namespace cst
