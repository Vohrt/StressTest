// AVX-512 multi-row FMA3 fractal kernels isolated in a /arch:AVX512 TU.
//
// Mirrors AIDA64's 2D-tiled AVX-512F Julia (4x16 f32 = 64 pixels/step) and
// Mandel (4x8 f64 = 32 pixels/step) kernels so four independent rows hide the
// FMA loop-carried latency chain while matching the AVX2+FMA3 and scalar FMA
// paths bit-for-bit.
#pragma once

namespace cst {
namespace fractal {

struct Params;
struct View;

void julia_rows_avx512(const Params& p, const View& v, int y0, int y1,
                       float* out, int stride);

void mandel_rows_avx512(const Params& p, const View& v, int y0, int y1,
                        float* out, int stride);

} // namespace fractal
} // namespace cst
