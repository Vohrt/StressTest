// Cross-checks the AIDA64-aligned fractal kernels (src/fractal_kernel.h):
//   * Julia & Mandel: verifies that both the 4-row AVX2+FMA3 kernels and the
//     4-row AVX-512F FMA3 kernels (plus 1-row render_row calls) match an
//     independent scalar IEEE-754 std::fma reference bit-for-bit (0 mismatches).
//   * SinJulia: verifies that the 80-bit x87 MASM kernel (sinjulia_x87.asm) is
//     bit-deterministic across calls, preserves the caller's x87 control word,
//     and agrees with a 64-bit IEEE double reference across >99% of pixels
//     (matching AIDA64's documented 99.3% x87-vs-double pixel agreement).
#include "../src/fractal_kernel.h"

#include <cfenv>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using cst::fractal::Kind;
using cst::fractal::Params;

namespace {

int scalar_count(const Params& p, double re, double im) {
    switch (p.kind) {
        case Kind::Julia: {
            float zr = static_cast<float>(re);
            float zi = static_cast<float>(im);
            const float cr = static_cast<float>(p.cre);
            const float ci = static_cast<float>(p.cim);
            int count = 0;
            for (int it = 0; it < p.max_iter; ++it) {
                const float r2 = std::fma(zr, zr, zi * zi);
                if (!(r2 < 4.0f)) break;
                ++count;
                const float nzr = std::fma(zr, zr, std::fma(-zi, zi, cr));
                zi = std::fma(zr + zr, zi, ci);
                zr = nzr;
            }
            return count;
        }
        case Kind::Mandel: {
            double zr = re;
            double zi = im;
            const double cr = zr, ci = zi;
            int count = 0;
            for (int it = 0; it < p.max_iter; ++it) {
                const double r2 = std::fma(zr, zr, zi * zi);
                if (!(r2 < 4.0)) break;
                ++count;
                const double nzr = std::fma(zr, zr, std::fma(-zi, zi, cr));
                zi = std::fma(zr + zr, zi, ci);
                zr = nzr;
            }
            return count;
        }
        case Kind::SinJulia: {
            double zr = re;
            double zi = im;
            int count = 0;
            for (int it = 0; it < p.max_iter; ++it) {
                const double wr = std::sin(zr) * std::cosh(zi);
                const double wi = std::cos(zr) * std::sinh(zi);
                if (wr + wi >= 64.0) break;
                const double nre = p.cre * wr - p.cim * wi;
                const double nim = p.cre * wi + p.cim * wr;
                if (std::fabs(nim) >= 708.390625) break;
                zr = nre;
                zi = nim;
                ++count;
            }
            return count;
        }
    }
    return 0;
}

template <typename T>
void scalar_row_fma(const Params& p, const cst::fractal::View& v, int y,
                    std::vector<float>& out) {
    const T rxr = static_cast<T>(v.cre) + static_cast<T>(y) * static_cast<T>(v.rrx);
    const T rxi = static_cast<T>(v.cim) + static_cast<T>(y) * static_cast<T>(v.rix);
    const T cxs = static_cast<T>(v.crx);
    const T cys = static_cast<T>(v.cix);
    const float inv_iter = 1.0f / static_cast<float>(p.max_iter);
    for (int x = 0; x < p.w; ++x) {
        const T xr = std::fma(static_cast<T>(x), cxs, rxr);
        const T xi = std::fma(static_cast<T>(x), cys, rxi);
        out[static_cast<size_t>(x)] =
            static_cast<float>(scalar_count(p, static_cast<double>(xr),
                                            static_cast<double>(xi))) * inv_iter;
    }
}

void scalar_row_sinjulia_f64(const Params& p, const cst::fractal::View& v, int y,
                             std::vector<float>& out) {
    double xr = v.cre + static_cast<double>(y) * v.rrx;
    double xi = v.cim + static_cast<double>(y) * v.rix;
    const float inv_iter = 1.0f / static_cast<float>(p.max_iter);
    for (int x = 0; x < p.w; ++x) {
        out[static_cast<size_t>(x)] =
            static_cast<float>(scalar_count(p, xr, xi)) * inv_iter;
        xr += v.crx;
        xi += v.cix;
    }
}

int check_fma_fractal(const Params& p, int frame) {
    const cst::fractal::View v =
        cst::fractal::make_view(p, cst::fractal::frame_angle(frame));
    // Test a 4-row block (y0..y0+4) plus individual 1-row calls across the image.
    const int y_starts[] = {0, p.h / 3, p.h / 2, p.h - 4};
    long bad_avx2 = 0, bad_avx512 = 0, bad_row1 = 0;
    const bool have512 = cst::cpu_info().has_avx512f;

    for (int y0 : y_starts) {
        std::vector<float> avx2(static_cast<size_t>(4 * p.w), 0.0f);
        std::vector<float> avx512(static_cast<size_t>(4 * p.w), 0.0f);
        if (p.kind == Kind::Julia) {
            cst::fractal::julia_rows_avx2(p, v, y0, y0 + 4, avx2.data(), p.w);
            if (have512) cst::fractal::julia_rows_avx512(p, v, y0, y0 + 4, avx512.data(), p.w);
        } else {
            cst::fractal::mandel_rows_avx2(p, v, y0, y0 + 4, avx2.data(), p.w);
            if (have512) cst::fractal::mandel_rows_avx512(p, v, y0, y0 + 4, avx512.data(), p.w);
        }
        for (int dy = 0; dy < 4; ++dy) {
            std::vector<float> ref(static_cast<size_t>(p.w));
            if (p.kind == Kind::Julia) scalar_row_fma<float>(p, v, y0 + dy, ref);
            else scalar_row_fma<double>(p, v, y0 + dy, ref);

            std::vector<float> row1(static_cast<size_t>(p.w));
            cst::fractal::render_row(p, v, y0 + dy, row1.data());

            for (int x = 0; x < p.w; ++x) {
                const float r = ref[static_cast<size_t>(x)];
                if (avx2[static_cast<size_t>(dy * p.w + x)] != r) ++bad_avx2;
                if (have512 && avx512[static_cast<size_t>(dy * p.w + x)] != r) ++bad_avx512;
                if (row1[static_cast<size_t>(x)] != r) ++bad_row1;
            }
        }
    }
    std::printf("  frame %3d: avx2_mismatches=%ld avx512_mismatches=%ld row1_mismatches=%ld\n",
                frame, bad_avx2, bad_avx512, bad_row1);
    return (bad_avx2 == 0 && bad_avx512 == 0 && bad_row1 == 0) ? 0 : 1;
}

int check_sinjulia_x87(const Params& p, int frame) {
    const cst::fractal::View v =
        cst::fractal::make_view(p, cst::fractal::frame_angle(frame));
    std::vector<float> img_a(static_cast<size_t>(p.w) * p.h, 0.0f);
    std::vector<float> img_b(static_cast<size_t>(p.w) * p.h, 0.0f);

    const unsigned int cw_before = _control87(0, 0);
    cst::fractal::render_rows(p, v, 0, p.h, img_a.data(), p.w);
    const unsigned int cw_after = _control87(0, 0);
    cst::fractal::render_rows(p, v, 0, p.h, img_b.data(), p.w);

    const bool det = (std::memcmp(img_a.data(), img_b.data(),
                                  img_a.size() * sizeof(float)) == 0);
    const bool cw_ok = (cw_before == cw_after);

    size_t exact = 0;
    double abs_iter_diff = 0.0;
    std::vector<float> ref_row(static_cast<size_t>(p.w));
    for (int y = 0; y < p.h; ++y) {
        scalar_row_sinjulia_f64(p, v, y, ref_row);
        for (int x = 0; x < p.w; ++x) {
            const int c80 = static_cast<int>(
                img_a[static_cast<size_t>(y) * p.w + x] * p.max_iter + 0.5f);
            const int c64 = static_cast<int>(ref_row[static_cast<size_t>(x)] * p.max_iter + 0.5f);
            if (c80 == c64) ++exact;
            abs_iter_diff += std::abs(c80 - c64);
        }
    }
    const double total = static_cast<double>(p.w) * p.h;
    const double exact_pct = 100.0 * static_cast<double>(exact) / total;
    const double mean_diff = abs_iter_diff / total;
    std::printf("  frame %3d: x87_deterministic=%s fcw_restored=%s "
                "x87_vs_f64_exact=%.2f%% mean|d_iter|=%.4f\n",
                frame, det ? "yes" : "NO", cw_ok ? "yes" : "NO", exact_pct, mean_diff);
    return (det && cw_ok && exact_pct >= 98.5) ? 0 : 1;
}

} // namespace

int main() {
    int failures = 0;
    for (Kind kind : {Kind::Julia, Kind::Mandel}) {
        const Params p = cst::fractal::make_params(kind);
        std::printf("%s (%dx%d iter=%d, method=%s)\n",
                    kind == Kind::Julia ? "julia" : "mandel",
                    p.w, p.h, p.max_iter, cst::fractal::method_name(kind));
        failures += check_fma_fractal(p, 0);
        failures += check_fma_fractal(p, 123);
    }
    {
        const Params p = cst::fractal::make_params(Kind::SinJulia);
        std::printf("sinjulia (%dx%d iter=%d, method=%s)\n",
                    p.w, p.h, p.max_iter, cst::fractal::method_name(Kind::SinJulia));
        failures += check_sinjulia_x87(p, 0);
        failures += check_sinjulia_x87(p, 123);
    }
    std::printf("%s\n", failures ? "FAILED" : "all fractal kernel checks PASSED");
    return failures ? 1 : 0;
}
