// Time each ray-trace kernel width in isolation (AVX2 /arch:AVX2 vs AVX-512
// /arch:AVX512 in raytrace_avx512.cpp) and verify byte-identical output.
//
//   bench_kernels.exe [seconds] [f32|f64]
#include "../src/common.h"
#include "../src/raytrace.h"
#include "../src/raytrace_kernel.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

template <typename V>
double time_avx2(const cst::rt::Scene& sc, const cst::rt::Config& cfg, double seconds,
                 std::vector<typename cst::rt::detail::VT<V>::scalar>& buf) {
    using T = cst::rt::detail::VT<V>;
    using S = typename T::scalar;
    const int W = cfg.width, H = cfg.height;

    uint64_t rays = 0;
    cst::rt::detail::Tracer<V>::trace_lines(sc, cfg, buf.data(), W, H, 0, 1,
                                            static_cast<S>(0), rays);
    const auto t0 = Clock::now();
    uint64_t total = 0;
    for (;;) {
        for (int y = 0; y < H; y += 32) {
            const int y1 = (y + 32 < H) ? y + 32 : H;
            uint64_t r = 0;
            cst::rt::detail::Tracer<V>::trace_lines(sc, cfg, buf.data(), W, H, y, y1,
                                                    static_cast<S>(0), r);
            total += r;
        }
        const double el = std::chrono::duration<double>(Clock::now() - t0).count();
        if (el >= seconds) break;
    }
    const double el = std::chrono::duration<double>(Clock::now() - t0).count();
    return static_cast<double>(total) / el / 1000.0;   // KRay/s
}

double time_f16_avx512(const cst::rt::Scene& sc, const cst::rt::Config& cfg, double seconds,
                       std::vector<float>& buf) {
    const int W = cfg.width, H = cfg.height;
    (void)cst::rt::trace_lines_f16_avx512(sc, cfg, buf.data(), W, H, 0, 1, 0.0f);
    const auto t0 = Clock::now();
    uint64_t total = 0;
    for (;;) {
        for (int y = 0; y < H; y += 32) {
            const int y1 = (y + 32 < H) ? y + 32 : H;
            total += cst::rt::trace_lines_f16_avx512(sc, cfg, buf.data(), W, H, y, y1, 0.0f);
        }
        const double el = std::chrono::duration<double>(Clock::now() - t0).count();
        if (el >= seconds) break;
    }
    const double el = std::chrono::duration<double>(Clock::now() - t0).count();
    return static_cast<double>(total) / el / 1000.0;   // KRay/s
}

double time_d8_avx512(const cst::rt::Scene& sc, const cst::rt::Config& cfg, double seconds,
                      std::vector<double>& buf) {
    const int W = cfg.width, H = cfg.height;
    (void)cst::rt::trace_lines_d8_avx512(sc, cfg, buf.data(), W, H, 0, 1, 0.0);
    const auto t0 = Clock::now();
    uint64_t total = 0;
    for (;;) {
        for (int y = 0; y < H; y += 32) {
            const int y1 = (y + 32 < H) ? y + 32 : H;
            total += cst::rt::trace_lines_d8_avx512(sc, cfg, buf.data(), W, H, y, y1, 0.0);
        }
        const double el = std::chrono::duration<double>(Clock::now() - t0).count();
        if (el >= seconds) break;
    }
    const double el = std::chrono::duration<double>(Clock::now() - t0).count();
    return static_cast<double>(total) / el / 1000.0;   // KRay/s
}

} // namespace

int main(int argc, char** argv) {
    const double seconds = argc > 1 ? std::atof(argv[1]) : 2.0;
    const bool f64 = (argc > 2 && std::strcmp(argv[2], "f64") == 0);
    const bool have512 = cst::cpu_info().has_avx512f && cst::cpu_info().has_avx512dq;

    cst::rt::Config cfg;
    cfg.width = 1024;
    cfg.height = 1024;
    cfg.ss = 1;
    cfg.depth = 15;
    cfg.scene = 0;
    const cst::rt::Scene sc = cst::rt::make_scene(cfg.scene, cfg.seed);

    const size_t n = static_cast<size_t>(cfg.width) * cfg.height * 3;
    std::printf("workload 1024x1024 ss=1 depth=15 scene=0, %.1f s per kernel, 1 thread\n\n",
                seconds);

    if (!f64) {
        std::vector<float> b8(n, 0.0f);
        std::printf("  F8  (AVX2    4x2 =  8 x float) : %9.1f KRay/s\n",
                    time_avx2<cst::simd::F8>(sc, cfg, seconds, b8));
        if (have512) {
            std::vector<float> b16(n, 0.0f);
            std::printf("  F16 (AVX-512 4x4 = 16 x float) : %9.1f KRay/s\n",
                        time_f16_avx512(sc, cfg, seconds, b16));
            const bool exact = (std::memcmp(b8.data(), b16.data(), n * sizeof(float)) == 0);
            std::printf("  byte-identical output          : %s\n", exact ? "yes" : "NO (MISMATCH)");
            if (!exact) return 1;
        }
    } else {
        std::vector<double> b4(n, 0.0);
        std::printf("  D4  (AVX2    2x2 = 4 x double) : %9.1f KRay/s\n",
                    time_avx2<cst::simd::D4>(sc, cfg, seconds, b4));
        if (have512) {
            std::vector<double> b8(n, 0.0);
            std::printf("  D8  (AVX-512 4x2 = 8 x double) : %9.1f KRay/s\n",
                        time_d8_avx512(sc, cfg, seconds, b8));
            const bool exact = (std::memcmp(b4.data(), b8.data(), n * sizeof(double)) == 0);
            std::printf("  byte-identical output          : %s\n", exact ? "yes" : "NO (MISMATCH)");
            if (!exact) return 1;
        }
    }
    return 0;
}
