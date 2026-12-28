#include "bench_fp.h"
#include "common.h"
#include "cst.h"
#include "fractal_kernel.h"
#include "raytrace.h"
#include "simd.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

namespace cst {
namespace {

// ===========================================================================
// Ray-Trace
//
// One work unit == one traced primary ray.  AIDA64 reports this test in
// kilo-rays/second (its internal key is literally "RayTraceKiloRayPerSec"),
// so unit_scale converts rays/s to KRay/s.
// ===========================================================================
class RayTraceBench : public Benchmark {
public:
    explicit RayTraceBench(bool f64) : f64_(f64) {}

    BenchInfo info() const override {
        BenchInfo i;
        i.test = f64_ ? "f64ray" : "f32ray";
        i.label = f64_ ? "FP64 Ray-Trace" : "FP32 Ray-Trace";
        i.unit = "KRay/s";
        i.group = "FPU";
        i.unit_scale = 1e-3;
        const bool avx512 = rt::avx512_selected();
        i.description = f64_
            ? (avx512 ? "Double-precision analytic ray tracer, 4x2 tile / 8 rays (AVX-512)"
                      : "Double-precision analytic ray tracer, 2x2 tile / 4 rays (AVX2+FMA)")
            : (avx512 ? "Single-precision analytic ray tracer, 4x4 tile / 16 rays (AVX-512)"
                      : "Single-precision analytic ray tracer, 4x2 tile / 8 rays (AVX2+FMA)");
        return i;
    }

    void prepare(int threads) override {
        threads_ = std::max(1, threads);
        healthy_.store(true, std::memory_order_relaxed);
        cfg_.width = 1024;
        cfg_.height = 1024;
        cfg_.ss = 1;
        cfg_.depth = 15;     // reflection budget of the reference kernel
        cfg_.scene = 0;      // reference layout: floor + three glossy spheres
        cfg_.seed = 0x5eed1234ull;

        // A small ring of pre-built, immutable scenes.  Rebuilding the scene
        // inside run_once() would race with the other workers, so we build them
        // all up front and just rotate which one a repetition uses.
        scenes_.clear();
        scenes_.reserve(kSceneRing);
        for (int i = 0; i < kSceneRing; ++i) {
            scenes_.push_back(rt::make_scene(cfg_.scene, cfg_.seed + 0x9E3779B9ull * i));
        }

        const size_t pixels = static_cast<size_t>(cfg_.width) * cfg_.height * 3;
        if (f64_) {
            f64buf_.assign(static_cast<size_t>(threads_) * pixels, 0.0);
            f64canon_.assign(pixels, 0.0);
        } else {
            f32buf_.assign(static_cast<size_t>(threads_) * pixels, 0.0f);
            f32canon_.assign(pixels, 0.0f);
        }
        rep_.assign(static_cast<size_t>(threads_), 0);
    }

    // Repetition-to-repetition variation comes from a deterministic rotation
    // over the scene ring plus a per-worker sub-pixel jitter.  Because
    // lcm(kSceneRing=8, 16) == 16, every 16th repetition (rep = 0, 16, 32, ...)
    // traces scenes_[0] at jitter == 0.0: rep 0 copies the worker's disjoint
    // scanline chunks into canon_ (a cheap memcpy, no duplicate ray trace), and
    // later rep % 16 == 0 passes verify bit-exact agreement on that worker.
    double run_once(int worker, int thread_count, double min_seconds) override {
        (void)min_seconds;
        const int W = cfg_.width, H = cfg_.height;
        const size_t row_elems = static_cast<size_t>(W) * 3;
        uint64_t rays = 0;
        const uint64_t rep = rep_[static_cast<size_t>(worker)];
        const rt::Scene& scene = scenes_[static_cast<size_t>(rep % kSceneRing)];
        const double jitter = static_cast<double>(rep % 16) * 0.001953125;

        const int chunk = 4;
        for (int y0 = worker * chunk; y0 < H; y0 += thread_count * chunk) {
            const int y1 = std::min(y0 + chunk, H);
            const size_t off = static_cast<size_t>(y0) * row_elems;
            const size_t cnt = static_cast<size_t>(y1 - y0) * row_elems;
            if (f64_) {
                double* buf = f64buf_.data() + static_cast<size_t>(worker) * W * H * 3;
                rays += rt::trace_frame_jittered_f64(scene, cfg_, buf, y0, y1, jitter);
                if (rep == 0) {
                    std::memcpy(f64canon_.data() + off, buf + off, cnt * sizeof(double));
                } else if ((rep % 16) == 0) {
                    if (std::memcmp(f64canon_.data() + off, buf + off, cnt * sizeof(double)) != 0)
                        healthy_.store(false, std::memory_order_relaxed);
                }
            } else {
                float* buf = f32buf_.data() + static_cast<size_t>(worker) * W * H * 3;
                rays += rt::trace_frame_jittered_f32(scene, cfg_, buf, y0, y1,
                                                     static_cast<float>(jitter));
                if (rep == 0) {
                    std::memcpy(f32canon_.data() + off, buf + off, cnt * sizeof(float));
                } else if ((rep % 16) == 0) {
                    if (std::memcmp(f32canon_.data() + off, buf + off, cnt * sizeof(float)) != 0)
                        healthy_.store(false, std::memory_order_relaxed);
                }
            }
        }

        rep_[static_cast<size_t>(worker)] = rep + 1;
        return static_cast<double>(rays);
    }

    uint64_t digest() const override {
        const size_t pixels = static_cast<size_t>(cfg_.width) * cfg_.height * 3;
        if (f64_) return hash_bytes(f64canon_.data(), pixels * sizeof(double));
        return hash_bytes(f32canon_.data(), pixels * sizeof(float));
    }
    bool has_digest() const override { return true; }
    bool workers_healthy() const override { return healthy_.load(std::memory_order_relaxed); }

    // Fingerprint of a complete frame traced from scratch, on one thread, from
    // the canonical scene.  Independent of thread count and worker buffers.
    uint64_t full_digest() const override {
        const size_t pixels = static_cast<size_t>(cfg_.width) * cfg_.height * 3;
        if (f64_) {
            std::vector<double> verify(pixels, 0.0);
            rt::trace_frame_jittered_f64(scenes_[0], cfg_, verify.data(), 0, cfg_.height, 0.0);
            return hash_bytes(verify.data(), pixels * sizeof(double));
        }
        std::vector<float> verify(pixels, 0.0f);
        rt::trace_frame_jittered_f32(scenes_[0], cfg_, verify.data(), 0, cfg_.height, 0.0);
        return hash_bytes(verify.data(), pixels * sizeof(float));
    }
    bool has_full_digest() const override { return true; }

    void release() override {
        f64buf_.clear(); f64buf_.shrink_to_fit();
        f32buf_.clear(); f32buf_.shrink_to_fit();
        f64canon_.clear(); f64canon_.shrink_to_fit();
        f32canon_.clear(); f32canon_.shrink_to_fit();
    }

    std::string params() const override {
        return "res=" + std::to_string(cfg_.width) + "x" + std::to_string(cfg_.height) +
               " ss=" + std::to_string(cfg_.ss) +
               " depth=" + std::to_string(cfg_.depth) +
               " spheres=" + std::to_string(scenes_.empty() ? 0 : scenes_[0].sphere_count) +
               " method=" + (f64_ ? rt::f64_method_name() : rt::f32_method_name());
    }

private:
    static constexpr int kSceneRing = 8;
    bool f64_;
    int threads_ = 1;
    rt::Config cfg_;
    std::vector<rt::Scene> scenes_;
    std::vector<uint64_t> rep_;
    std::atomic<bool> healthy_{true};
    std::vector<double> f64buf_;
    std::vector<float> f32buf_;
    std::vector<double> f64canon_;
    std::vector<float> f32canon_;
};

// ===========================================================================
// Fractals (Julia / Mandel / SinJulia)
//
// Algorithmically and instruction-level aligned with AIDA64's NGFractal kernels
// (see docs/reverse-engineering.md and src/fractal_kernel.h):
//   julia    - f32 FMA3, 1024x1024, 999 iterations, z' = z^2 + c, z0 = pixel,
//              c = -0.770885 + 0.1i
//   mandel   - f64 FMA3, 1024x1024, 999 iterations, z' = z^2 + c, z0 = c = pixel
//   sinjulia - 80-bit x87 extended precision (MASM), 256x256, 70 iterations,
//              z' = c * sin(z), c = 0.98059 + 0.45075i
//
// Like aida_bench64.dll's worker loop (0x4a1da0), every worker renders ALL
// rows [0, h) of a complete frame into its private W*H buffer, starting at
// frame = worker and advancing by thread_count on each pass.
// ===========================================================================

class FractalBench : public Benchmark {
public:
    explicit FractalBench(fractal::Kind kind) : p_(fractal::make_params(kind)) {}

    BenchInfo info() const override {
        BenchInfo i;
        i.unit = "MPixel/s";
        i.group = "FPU";
        i.unit_scale = 1e-6;   // pixels -> megapixels
        switch (p_.kind) {
            case fractal::Kind::Julia: i.test = "julia"; i.label = "FPU Julia"; break;
            case fractal::Kind::Mandel: i.test = "mandel"; i.label = "FPU Mandel"; break;
            case fractal::Kind::SinJulia: i.test = "sinjulia"; i.label = "FPU SinJulia"; break;
        }
        i.description = (p_.kind == fractal::Kind::SinJulia)
            ? "z' = c*sin(z) Julia variant, 80-bit x87 extended-precision transcendentals"
            : (p_.kind == fractal::Kind::Julia
                   ? "Escape-time iteration z' = z^2 + c, 2D-tiled f32 FMA3 pipeline"
                   : "Escape-time iteration z' = z^2 + c, 2D-tiled f64 FMA3 pipeline, z0 = c = pixel");
        return i;
    }

    void prepare(int threads) override {
        threads_ = std::max(1, threads);
        healthy_.store(true, std::memory_order_relaxed);
        buf_.assign(static_cast<size_t>(threads_) * p_.w * p_.h, 0.0f);
        rep_.assign(static_cast<size_t>(threads_), 0);

        // Precompute canonical midline hash so workers can self-check their
        // FMA/x87 execution units periodically during sustained runs.
        std::vector<float> mid(static_cast<size_t>(p_.w));
        const fractal::View v0 = fractal::make_view(p_, 0.0);
        fractal::render_row(p_, v0, p_.h / 2, mid.data());
        expected_mid_hash_ = hash_bytes(mid.data(), mid.size() * sizeof(float));
    }

    double run_once(int worker, int thread_count, double min_seconds) override {
        (void)min_seconds;
        const int pass = rep_[static_cast<size_t>(worker)]++;
        const int frame = worker + pass * std::max(1, thread_count);
        const fractal::View view = fractal::make_view(p_, fractal::frame_angle(frame));
        float* img = buf_.data() + static_cast<size_t>(worker) * p_.w * p_.h;
        fractal::render_rows(p_, view, 0, p_.h, img, p_.w);

        // Periodic per-core self-check (1 row every 8 frames = ~0.01% overhead).
        if ((pass & 7) == 0) {
            float check_row[1024];
            if (p_.w <= 1024) {
                const fractal::View v0 = fractal::make_view(p_, 0.0);
                fractal::render_row(p_, v0, p_.h / 2, check_row);
                const uint64_t h = hash_bytes(check_row, static_cast<size_t>(p_.w) * sizeof(float));
                if (h != expected_mid_hash_)
                    healthy_.store(false, std::memory_order_relaxed);
            }
        }
        return static_cast<double>(p_.w) * static_cast<double>(p_.h);
    }

    uint64_t digest() const override {
        const int rows = 8 < p_.h ? 8 : p_.h;
        std::vector<float> slice(static_cast<size_t>(rows) * p_.w);
        const fractal::View view = fractal::make_view(p_, 0.0);
        fractal::render_rows(p_, view, 0, rows, slice.data(), p_.w);
        return hash_bytes(slice.data(), slice.size() * sizeof(float));
    }
    bool has_digest() const override { return true; }
    bool workers_healthy() const override { return healthy_.load(std::memory_order_relaxed); }

    uint64_t full_digest() const override {
        std::vector<float> img(static_cast<size_t>(p_.w) * p_.h);
        const fractal::View view = fractal::make_view(p_, 0.0);
        fractal::render_rows(p_, view, 0, p_.h, img.data(), p_.w);
        return hash_bytes(img.data(), img.size() * sizeof(float));
    }
    bool has_full_digest() const override { return true; }

    void release() override {
        buf_.clear();
        buf_.shrink_to_fit();
    }

    std::string params() const override {
        std::string s = "res=" + std::to_string(p_.w) + "x" + std::to_string(p_.h) +
                        " iter=" + std::to_string(p_.max_iter) +
                        " rot=pi/400/frame";
        if (p_.kind == fractal::Kind::Julia) {
            s += " precision=fp32 c=-0.770885+0.1i";
        } else if (p_.kind == fractal::Kind::Mandel) {
            s += " precision=fp64 z0=c=pixel";
        } else {
            s += " precision=x87-80bit z'=c*sin(z) c=0.980591+0.450747i";
        }
        s += std::string(" method=") + fractal::method_name(p_.kind);
        return s;
    }

private:
    fractal::Params p_;
    int threads_ = 1;
    std::vector<float> buf_;
    std::vector<int> rep_;
    uint64_t expected_mid_hash_ = 0;
    std::atomic<bool> healthy_{true};
};

} // namespace

Benchmark* make_bench_f64ray() { static RayTraceBench b(true); return &b; }
Benchmark* make_bench_f32ray() { static RayTraceBench b(false); return &b; }
Benchmark* make_bench_julia() { static FractalBench b(fractal::Kind::Julia); return &b; }
Benchmark* make_bench_mandel() { static FractalBench b(fractal::Kind::Mandel); return &b; }
Benchmark* make_bench_sinjulia() { static FractalBench b(fractal::Kind::SinJulia); return &b; }

} // namespace cst
