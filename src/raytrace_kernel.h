// Internal ray-tracer core: vector traits and the 2D-tiled templated kernel.
//
// One tracer drives four hardware widths - 2x2 double (D4) and 4x2 float (F8)
// on AVX2+FMA3, and 4x2 double (D8) / 4x4 float (F16) on AVX-512 - through a
// small trait layer.  The kernel mirrors the structure of AIDA64's compiled
// Base512_AVX512F ray-trace kernel (CodeDump_RayTrace_X64_01070.bin):
//
//   * primary rays are grouped into coherent 2D pixel tiles (4x4 for F16,
//     4x2 for F8/D8, 2x2 for D4) directly into the destination framebuffer;
//   * active ray masks propagate through nearest(), occluded() and recursive
//     trace() bounces so missed/inactive lanes never execute phantom bounces;
//   * sphere sweeps check any(disc >= 0) before calling vsqrt, track only
//     (tbest, hit_idx) inside the hot loop to keep all live vectors in hardware
//     registers without ZMM stack spills, exit immediately on sky misses, and
//     gather winning sphere material fields once after the sweep;
//   * each white point light gets an early-exiting shadow ray;
//   * shading is Lambert diffuse plus a vectorised pow() Phong highlight;
//   * one reflected ray per bounce, recursively weighted by the mirror term,
//     until the depth budget runs out.
#pragma once

#include "raytrace.h"
#include "simd.h"

#include <intrin.h>
#include <cstdint>
#include <cstring>

namespace cst {
namespace rt {
namespace detail {

inline int ctz64(uint64_t m) {
    unsigned long idx = 0;
    _BitScanForward64(&idx, m);
    return static_cast<int>(idx);
}

// ---------------------------------------------------------------------------
// Hardware traits
// ---------------------------------------------------------------------------
template <typename V> struct VT;

// ---- 4 x double (AVX2, 2x2 tile) ------------------------------------------
template <> struct VT<simd::D4> {
    using scalar = double;
    using V = simd::D4;
    using M = simd::D4;
    using I = __m256i;
    static constexpr int lanes = 4;
    static constexpr int tile_w = 2;
    static constexpr int tile_h = 2;

    static V set1(scalar s) { return V(s); }
    static V zero() { return V::zero(); }
    static M mask_full() { return M(_mm256_castsi256_pd(_mm256_set1_epi64x(-1))); }
    static M mask_zero() { return V::zero(); }
    static M mask_from_bits(unsigned bits) {
        const __m256i b = _mm256_set1_epi64x(static_cast<int64_t>(bits));
        const __m256i bit = _mm256_set_epi64x(8, 4, 2, 1);
        return M(_mm256_castsi256_pd(_mm256_cmpeq_epi64(_mm256_and_si256(b, bit), bit)));
    }
    static V load(const scalar* p) { return V::load(p); }
    static void store(scalar* p, V a) { a.store(p); }

    static I set1_idx(int i) { return _mm256_set1_epi64x(i); }
    static I select_idx(M m, I a, I b) {
        return _mm256_castpd_si256(
            _mm256_blendv_pd(_mm256_castsi256_pd(b), _mm256_castsi256_pd(a), m.v));
    }
    static M eq_idx(I a, int i) {
        return M(_mm256_castsi256_pd(_mm256_cmpeq_epi64(a, _mm256_set1_epi64x(i))));
    }

    static V add(V a, V b) { return simd::add(a, b); }
    static V sub(V a, V b) { return simd::sub(a, b); }
    static V mul(V a, V b) { return simd::mul(a, b); }
    static V div(V a, V b) { return simd::div(a, b); }
    static V madd(V a, V b, V c) { return simd::madd(a, b, c); }
    static V msub(V a, V b, V c) { return simd::msub(a, b, c); }
    static V minv(V a, V b) { return simd::minv(a, b); }
    static V maxv(V a, V b) { return simd::maxv(a, b); }
    static V sqrtv(V a) { return simd::sqrtv(a); }
    static V absv(V a) { return simd::absv(a); }
    static V powv(V x, V y) { return simd::powv(x, y); }

    static M lt(V a, V b) { return simd::cmp_lt(a, b); }
    static M gt(V a, V b) { return simd::cmp_gt(a, b); }
    static M ge(V a, V b) { return simd::cmp_ge(a, b); }
    static M eq(V a, V b) { return M(_mm256_cmp_pd(a.v, b.v, _CMP_EQ_OQ)); }
    static M and_(M a, M b) { return simd::mask_and(a, b); }
    static M or_(M a, M b) { return M(_mm256_or_pd(a.v, b.v)); }
    static M andnot(M a, M b) { return M(_mm256_andnot_pd(a.v, b.v)); }  // ~a & b
    static V select(M m, V a, V b) { return simd::select(m, a, b); }
    static bool any(M m) { return simd::any_true(m); }
    static bool all(M m) { return _mm256_movemask_pd(m.v) == 0xF; }
};

// ---- 8 x float (AVX2, 4x2 tile) -------------------------------------------
template <> struct VT<simd::F8> {
    using scalar = float;
    using V = simd::F8;
    using M = simd::F8;
    using I = __m256i;
    static constexpr int lanes = 8;
    static constexpr int tile_w = 4;
    static constexpr int tile_h = 2;

    static V set1(scalar s) { return V(s); }
    static V zero() { return V::zero(); }
    static M mask_full() { return M(_mm256_castsi256_ps(_mm256_set1_epi32(-1))); }
    static M mask_zero() { return V::zero(); }
    static M mask_from_bits(unsigned bits) {
        const __m256i b = _mm256_set1_epi32(static_cast<int>(bits));
        const __m256i bit = _mm256_set_epi32(128, 64, 32, 16, 8, 4, 2, 1);
        return M(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(b, bit), bit)));
    }
    static V load(const scalar* p) { return V::load(p); }
    static void store(scalar* p, V a) { a.store(p); }

    static I set1_idx(int i) { return _mm256_set1_epi32(i); }
    static I select_idx(M m, I a, I b) {
        return _mm256_castps_si256(
            _mm256_blendv_ps(_mm256_castsi256_ps(b), _mm256_castsi256_ps(a), m.v));
    }
    static M eq_idx(I a, int i) {
        return M(_mm256_castsi256_ps(_mm256_cmpeq_epi32(a, _mm256_set1_epi32(i))));
    }

    static V add(V a, V b) { return simd::add(a, b); }
    static V sub(V a, V b) { return simd::sub(a, b); }
    static V mul(V a, V b) { return simd::mul(a, b); }
    static V div(V a, V b) { return simd::div(a, b); }
    static V madd(V a, V b, V c) { return simd::madd(a, b, c); }
    static V msub(V a, V b, V c) { return simd::msub(a, b, c); }
    static V minv(V a, V b) { return simd::minv(a, b); }
    static V maxv(V a, V b) { return simd::maxv(a, b); }
    static V sqrtv(V a) { return simd::sqrtv(a); }
    static V absv(V a) { return simd::absv(a); }
    static V powv(V x, V y) { return simd::powv(x, y); }

    static M lt(V a, V b) { return simd::cmp_lt(a, b); }
    static M gt(V a, V b) { return simd::cmp_gt(a, b); }
    static M ge(V a, V b) { return simd::cmp_ge(a, b); }
    static M eq(V a, V b) { return M(_mm256_cmp_ps(a.v, b.v, _CMP_EQ_OQ)); }
    static M and_(M a, M b) { return simd::mask_and(a, b); }
    static M or_(M a, M b) { return M(_mm256_or_ps(a.v, b.v)); }
    static M andnot(M a, M b) { return M(_mm256_andnot_ps(a.v, b.v)); }
    static V select(M m, V a, V b) { return simd::select(m, a, b); }
    static bool any(M m) { return simd::any_true(m); }
    static bool all(M m) { return _mm256_movemask_ps(m.v) == 0xFF; }
};

// ---- 16 x float (AVX-512F, 4x4 tile) --------------------------------------
template <> struct VT<simd::F16> {
    using scalar = float;
    using V = simd::F16;
    using M = __mmask16;
    using I = __m512i;
    static constexpr int lanes = 16;
    static constexpr int tile_w = 4;
    static constexpr int tile_h = 4;

    static V set1(scalar s) { return V(s); }
    static V zero() { return V::zero(); }
    static M mask_full() { return static_cast<M>(0xFFFFu); }
    static M mask_zero() { return static_cast<M>(0); }
    static M mask_from_bits(unsigned bits) { return static_cast<M>(bits & 0xFFFFu); }
    static V load(const scalar* p) { return V::load(p); }
    static void store(scalar* p, V a) { a.store(p); }

    static I set1_idx(int i) { return _mm512_set1_epi32(i); }
    static I select_idx(M m, I a, I b) { return _mm512_mask_blend_epi32(m, b, a); }
    static M eq_idx(I a, int i) { return _mm512_cmpeq_epi32_mask(a, _mm512_set1_epi32(i)); }

    static V add(V a, V b) { return simd::add(a, b); }
    static V sub(V a, V b) { return simd::sub(a, b); }
    static V mul(V a, V b) { return simd::mul(a, b); }
    static V div(V a, V b) { return simd::div(a, b); }
    static V madd(V a, V b, V c) { return simd::madd(a, b, c); }
    static V msub(V a, V b, V c) { return simd::msub(a, b, c); }
    static V minv(V a, V b) { return simd::minv(a, b); }
    static V maxv(V a, V b) { return simd::maxv(a, b); }
    static V sqrtv(V a) { return simd::sqrtv(a); }
    static V absv(V a) { return simd::absv(a); }
    static V powv(V x, V y) { return simd::powv(x, y); }

    static M lt(V a, V b) { return _mm512_cmp_ps_mask(a.v, b.v, _CMP_LT_OQ); }
    static M gt(V a, V b) { return _mm512_cmp_ps_mask(a.v, b.v, _CMP_GT_OQ); }
    static M ge(V a, V b) { return _mm512_cmp_ps_mask(a.v, b.v, _CMP_GE_OQ); }
    static M eq(V a, V b) { return _mm512_cmp_ps_mask(a.v, b.v, _CMP_EQ_OQ); }
    static M and_(M a, M b) { return static_cast<M>(a & b); }
    static M or_(M a, M b) { return static_cast<M>(a | b); }
    static M andnot(M a, M b) { return static_cast<M>((~a) & b); }
    static V select(M m, V a, V b) { return V(_mm512_mask_blend_ps(m, b.v, a.v)); }
    static bool any(M m) { return m != 0; }
    static bool all(M m) { return m == 0xFFFFu; }
};

// ---- 8 x double (AVX-512F/DQ, 4x2 tile) -----------------------------------
template <> struct VT<simd::D8> {
    using scalar = double;
    using V = simd::D8;
    using M = __mmask8;
    using I = __m512i;
    static constexpr int lanes = 8;
    static constexpr int tile_w = 4;
    static constexpr int tile_h = 2;

    static V set1(scalar s) { return V(s); }
    static V zero() { return V::zero(); }
    static M mask_full() { return static_cast<M>(0xFFu); }
    static M mask_zero() { return static_cast<M>(0); }
    static M mask_from_bits(unsigned bits) { return static_cast<M>(bits & 0xFFu); }
    static V load(const scalar* p) { return V::load(p); }
    static void store(scalar* p, V a) { a.store(p); }

    static I set1_idx(int i) { return _mm512_set1_epi64(i); }
    static I select_idx(M m, I a, I b) { return _mm512_mask_blend_epi64(m, b, a); }
    static M eq_idx(I a, int i) { return _mm512_cmpeq_epi64_mask(a, _mm512_set1_epi64(i)); }

    static V add(V a, V b) { return simd::add(a, b); }
    static V sub(V a, V b) { return simd::sub(a, b); }
    static V mul(V a, V b) { return simd::mul(a, b); }
    static V div(V a, V b) { return simd::div(a, b); }
    static V madd(V a, V b, V c) { return simd::madd(a, b, c); }
    static V msub(V a, V b, V c) { return simd::msub(a, b, c); }
    static V minv(V a, V b) { return simd::minv(a, b); }
    static V maxv(V a, V b) { return simd::maxv(a, b); }
    static V sqrtv(V a) { return simd::sqrtv(a); }
    static V absv(V a) { return simd::absv(a); }
    static V powv(V x, V y) { return simd::powv(x, y); }

    static M lt(V a, V b) { return _mm512_cmp_pd_mask(a.v, b.v, _CMP_LT_OQ); }
    static M gt(V a, V b) { return _mm512_cmp_pd_mask(a.v, b.v, _CMP_GT_OQ); }
    static M ge(V a, V b) { return _mm512_cmp_pd_mask(a.v, b.v, _CMP_GE_OQ); }
    static M eq(V a, V b) { return _mm512_cmp_pd_mask(a.v, b.v, _CMP_EQ_OQ); }
    static M and_(M a, M b) { return static_cast<M>(a & b); }
    static M or_(M a, M b) { return static_cast<M>(a | b); }
    static M andnot(M a, M b) { return static_cast<M>((~a) & b); }
    static V select(M m, V a, V b) { return V(_mm512_mask_blend_pd(m, b.v, a.v)); }
    static bool any(M m) { return m != 0; }
    static bool all(M m) { return m == 0xFFu; }
};

// ---------------------------------------------------------------------------
// Scene fields narrowed to the kernel's scalar type once per call.
// ---------------------------------------------------------------------------
template <typename S> struct PackedScene {
    static constexpr int kMaxSpheres = 64;
    int count = 0;
    S cx[kMaxSpheres], cy[kMaxSpheres], cz[kMaxSpheres];
    S r2[kMaxSpheres], invr[kMaxSpheres];
    S alb_r[kMaxSpheres], alb_g[kMaxSpheres], alb_b[kMaxSpheres];
    S shin[kMaxSpheres], refl[kMaxSpheres];
    S lx[4], ly[4], lz[4];
    int light_count = 0;
    S near_clip = 0;

    void pack(const Scene& sc) {
        count = sc.sphere_count < kMaxSpheres ? sc.sphere_count : kMaxSpheres;
        for (int i = 0; i < count; ++i) {
            cx[i] = static_cast<S>(sc.sx[i]);
            cy[i] = static_cast<S>(sc.sy[i]);
            cz[i] = static_cast<S>(sc.sz[i]);
            r2[i] = static_cast<S>(sc.sr2[i]);
            invr[i] = static_cast<S>(sc.invr[i]);
            alb_r[i] = static_cast<S>(sc.cr[i]);
            alb_g[i] = static_cast<S>(sc.cg[i]);
            alb_b[i] = static_cast<S>(sc.cb[i]);
            shin[i] = static_cast<S>(sc.shininess[i]);
            refl[i] = static_cast<S>(sc.mirror[i]);
        }
        light_count = sc.light_count < 4 ? sc.light_count : 4;
        for (int i = 0; i < light_count; ++i) {
            lx[i] = static_cast<S>(sc.lx[i]);
            ly[i] = static_cast<S>(sc.ly[i]);
            lz[i] = static_cast<S>(sc.lz[i]);
        }
        near_clip = static_cast<S>(sc.near_clip);
    }
};

// ---------------------------------------------------------------------------
// The 2D-tiled tracer
// ---------------------------------------------------------------------------
template <typename V> struct Tracer {
    using T = VT<V>;
    using S = typename T::scalar;
    using M = typename T::M;
    using I = typename T::I;
    static constexpr int L = T::lanes;
    static constexpr int TW = T::tile_w;
    static constexpr int TH = T::tile_h;
    static_assert(TW * TH == L, "2D tile area must equal SIMD vector width");

    struct Hit {
        V px, py, pz;                  // surface point
        V nx, ny, nz;                  // unit normal
        V rx, ry, rz;                  // unit reflection direction
        V alb_r, alb_g, alb_b;         // albedo
        V shin;                        // Phong exponent
        V refl;                        // mirror weight (0 where nothing was hit)
        M mask;                        // active lanes that hit something
    };

    // Brute-force nearest-hit sweep with early disc<0 skip before sqrt and
    // deferred sphere material gather (matching AIDA64 0x8d9..0x8e4 & 0x3bc..0x490).
    static Hit nearest(const PackedScene<S>& ps, M active,
                       V ox, V oy, V oz, V dx, V dy, V dz,
                       V a4, V inv2a) {
        const V zero = T::zero();
        const V one = T::set1(static_cast<S>(1));
        const V near_c = T::set1(ps.near_clip);
        V tbest = T::set1(static_cast<S>(1e30));
        I hit_idx = T::set1_idx(-1);
        M hit = T::mask_zero();
        uint64_t touched = 0;

        for (int i = 0; i < ps.count; ++i) {
            const V ocx = T::sub(ox, T::set1(ps.cx[i]));
            const V ocy = T::sub(oy, T::set1(ps.cy[i]));
            const V ocz = T::sub(oz, T::set1(ps.cz[i]));
            const V r2 = T::set1(ps.r2[i]);
            const V b = T::madd(ocx, dx, T::madd(ocy, dy, T::mul(ocz, dz)));
            const V bb = T::add(b, b);
            const V c = T::sub(T::madd(ocx, ocx, T::madd(ocy, ocy, T::mul(ocz, ocz))), r2);
            const V disc = T::msub(bb, bb, T::mul(a4, c));
            const M ok = T::and_(active, T::ge(disc, zero));
            if (!T::any(ok)) continue;   // skip vsqrt when every active ray missed

            const V sq = T::sqrtv(T::maxv(disc, zero));
            const V tm = T::mul(T::sub(zero, T::add(bb, sq)), inv2a);
            const V tp = T::mul(T::sub(sq, bb), inv2a);
            const M beyond = T::and_(T::gt(tm, one), T::gt(tp, one));
            const M before = T::and_(T::lt(tm, near_c), T::lt(tp, near_c));
            const M win = T::andnot(T::or_(beyond, before), ok);
            if (!T::any(win)) continue;

            const V ca = T::select(T::lt(tp, near_c), tm, tp);
            const V cb = T::select(T::lt(tm, near_c), tp, tm);
            const V th = T::minv(ca, cb);
            const M take = T::and_(win, T::lt(th, tbest));
            if (!T::any(take)) continue;

            tbest = T::select(take, th, tbest);
            hit_idx = T::select_idx(take, T::set1_idx(i), hit_idx);
            hit = T::or_(hit, take);
            touched |= (1ull << i);
        }

        Hit h;
        h.mask = hit;
        if (!T::any(hit)) return h;    // sky miss: skip material gather + N/R div+sqrt

        // Coherent 2D tiles almost always hit a single sphere (touched has 1 bit
        // set -> pure broadcast, zero blends); silhouette tiles blend only the
        // 2..3 spheres actually touched.
        const int first = ctz64(touched);
        touched &= (touched - 1);
        V cx_h = T::set1(ps.cx[first]);
        V cy_h = T::set1(ps.cy[first]);
        V cz_h = T::set1(ps.cz[first]);
        V invr_h = T::set1(ps.invr[first]);
        V ar = T::set1(ps.alb_r[first]);
        V ag = T::set1(ps.alb_g[first]);
        V ab = T::set1(ps.alb_b[first]);
        V sh = T::set1(ps.shin[first]);
        V rf = T::set1(ps.refl[first]);

        while (touched != 0) {
            const int i = ctz64(touched);
            touched &= (touched - 1);
            const M m = T::eq_idx(hit_idx, i);
            cx_h = T::select(m, T::set1(ps.cx[i]), cx_h);
            cy_h = T::select(m, T::set1(ps.cy[i]), cy_h);
            cz_h = T::select(m, T::set1(ps.cz[i]), cz_h);
            invr_h = T::select(m, T::set1(ps.invr[i]), invr_h);
            ar = T::select(m, T::set1(ps.alb_r[i]), ar);
            ag = T::select(m, T::set1(ps.alb_g[i]), ag);
            ab = T::select(m, T::set1(ps.alb_b[i]), ab);
            sh = T::select(m, T::set1(ps.shin[i]), sh);
            rf = T::select(m, T::set1(ps.refl[i]), rf);
        }

        const V px = T::select(hit, T::madd(tbest, dx, ox), zero);
        const V py = T::select(hit, T::madd(tbest, dy, oy), zero);
        const V pz = T::select(hit, T::madd(tbest, dz, oz), zero);

        const V ocx = T::sub(ox, cx_h);
        const V ocy = T::sub(oy, cy_h);
        const V ocz = T::sub(oz, cz_h);
        const V invr_m = T::select(hit, invr_h, zero);
        const V nx = T::mul(T::select(hit, T::madd(tbest, dx, ocx), zero), invr_m);
        const V ny = T::mul(T::select(hit, T::madd(tbest, dy, ocy), zero), invr_m);
        const V nz = T::mul(T::select(hit, T::madd(tbest, dz, ocz), zero), invr_m);

        // Reflection direction: D - 2 (N.D) N, normalised.
        const V dn = T::madd(dx, nx, T::madd(dy, ny, T::mul(dz, nz)));
        const V two_dn = T::add(dn, dn);
        V rx = T::sub(dx, T::mul(two_dn, nx));
        V ry = T::sub(dy, T::mul(two_dn, ny));
        V rz = T::sub(dz, T::mul(two_dn, nz));
        const V rl2 = T::madd(rx, rx, T::madd(ry, ry, T::mul(rz, rz)));
        const V tiny = T::set1(static_cast<S>(1e-30));
        const M rdef = T::gt(rl2, tiny);
        const V rinv = T::select(rdef, T::div(one, T::sqrtv(T::maxv(rl2, tiny))), zero);
        rx = T::mul(rx, rinv);
        ry = T::mul(ry, rinv);
        rz = T::mul(rz, rinv);

        h.px = px; h.py = py; h.pz = pz;
        h.nx = nx; h.ny = ny; h.nz = nz;
        h.rx = rx; h.ry = ry; h.rz = rz;
        h.alb_r = T::select(hit, ar, zero);
        h.alb_g = T::select(hit, ag, zero);
        h.alb_b = T::select(hit, ab, zero);
        h.shin = T::select(hit, sh, zero);
        h.refl = T::select(hit, rf, zero);
        return h;
    }

    // Shadow-ray sweep: returns the subset of `active` lanes that remain
    // unoccluded (visible to the point light).  Exits as soon as all active
    // lanes are blocked and skips vsqrt whenever disc < 0 across unoccluded rays.
    static M visible_to_light(const PackedScene<S>& ps, M active,
                              V ox, V oy, V oz, V dx, V dy, V dz,
                              V a4, V inv2a) {
        const V zero = T::zero();
        const V one = T::set1(static_cast<S>(1));
        const V near_c = T::set1(ps.near_clip);
        M unocc = active;
        for (int i = 0; i < ps.count; ++i) {
            const V ocx = T::sub(ox, T::set1(ps.cx[i]));
            const V ocy = T::sub(oy, T::set1(ps.cy[i]));
            const V ocz = T::sub(oz, T::set1(ps.cz[i]));
            const V r2 = T::set1(ps.r2[i]);
            const V b = T::madd(ocx, dx, T::madd(ocy, dy, T::mul(ocz, dz)));
            const V bb = T::add(b, b);
            const V c = T::sub(T::madd(ocx, ocx, T::madd(ocy, ocy, T::mul(ocz, ocz))), r2);
            const V disc = T::msub(bb, bb, T::mul(a4, c));
            const M ok = T::and_(unocc, T::ge(disc, zero));
            if (!T::any(ok)) continue;

            const V sq = T::sqrtv(T::maxv(disc, zero));
            const V tm = T::mul(T::sub(zero, T::add(bb, sq)), inv2a);
            const V tp = T::mul(T::sub(sq, bb), inv2a);
            const M beyond = T::and_(T::gt(tm, one), T::gt(tp, one));
            const M before = T::and_(T::lt(tm, near_c), T::lt(tp, near_c));
            const M blocked = T::andnot(T::or_(beyond, before), ok);
            unocc = T::andnot(blocked, unocc);
            if (!T::any(unocc)) break;
        }
        return unocc;
    }

    // Recursive radiance estimate for the active rays in the 2D tile.
    static void trace(const PackedScene<S>& ps, int max_depth, M active,
                      V ox, V oy, V oz, V dx, V dy, V dz, int depth,
                      V& cr, V& cg, V& cb) {
        const V zero = T::zero();
        cr = zero; cg = zero; cb = zero;
        if (depth >= max_depth || !T::any(active)) return;

        const V one = T::set1(static_cast<S>(1));
        const V tiny = T::set1(static_cast<S>(1e-30));
        const V a = T::madd(dx, dx, T::madd(dy, dy, T::mul(dz, dz)));
        const V a2 = T::add(a, a);
        const V a4 = T::add(a2, a2);
        const V inv2a = T::select(active, T::div(one, T::select(active, a2, one)), zero);
        const Hit h = nearest(ps, active, ox, oy, oz, dx, dy, dz, a4, inv2a);

        if (!T::any(h.mask)) return;
        for (int li = 0; li < ps.light_count; ++li) {
            const V lx = T::sub(T::set1(ps.lx[li]), h.px);
            const V ly = T::sub(T::set1(ps.ly[li]), h.py);
            const V lz = T::sub(T::set1(ps.lz[li]), h.pz);
            const V la = T::madd(lx, lx, T::madd(ly, ly, T::mul(lz, lz)));
            const V la2 = T::add(la, la);
            const V la4 = T::add(la2, la2);
            const V linv2a = T::select(h.mask, T::div(one, T::select(h.mask, la2, one)), zero);
            const M vis = visible_to_light(ps, h.mask, h.px, h.py, h.pz, lx, ly, lz, la4, linv2a);
            if (!T::any(vis)) continue;
            const V linv = T::select(T::gt(la, tiny),
                                     T::div(one, T::sqrtv(T::maxv(la, tiny))), zero);
            const V ux = T::mul(lx, linv);
            const V uy = T::mul(ly, linv);
            const V uz = T::mul(lz, linv);
            const V diff = T::maxv(T::madd(ux, h.nx, T::madd(uy, h.ny, T::mul(uz, h.nz))), zero);
            const V sdot = T::maxv(T::madd(ux, h.rx, T::madd(uy, h.ry, T::mul(uz, h.rz))), zero);
            const V spec = T::powv(sdot, h.shin);
            cr = T::add(cr, T::select(vis, T::add(T::mul(h.alb_r, diff), spec), zero));
            cg = T::add(cg, T::select(vis, T::add(T::mul(h.alb_g, diff), spec), zero));
            cb = T::add(cb, T::select(vis, T::add(T::mul(h.alb_b, diff), spec), zero));
        }

        // One reflection ray per bounce, propagating only lanes with refl > 0.
        const M refl = T::and_(h.mask, T::gt(h.refl, zero));
        if (T::any(refl)) {
            const V k = T::set1(static_cast<S>(1000));
            V sr, sg, sb;
            trace(ps, max_depth, refl, h.px, h.py, h.pz,
                  T::mul(h.rx, k), T::mul(h.ry, k), T::mul(h.rz, k),
                  depth + 1, sr, sg, sb);
            cr = T::select(refl, T::madd(h.refl, sr, cr), cr);
            cg = T::select(refl, T::madd(h.refl, sg, cg), cg);
            cb = T::select(refl, T::madd(h.refl, sb, cb), cb);
        }
    }

    // 2D-tiled scanline driver: traces TW x TH tiles directly into `buf` with
    // zero heap allocations.  Handles partial edge/single-row calls cleanly.
    static void trace_lines(const Scene& sc, const Config& cfg, S* buf, int W, int H,
                            int y0, int y1, S jitter, uint64_t& rays_out) {
        const int depth_limit = cfg.depth < 1 ? 1 : cfg.depth;
        const int SS = cfg.ss > 0 ? cfg.ss : 1;
        const int samples = SS * SS;

        const V vW = T::set1(static_cast<S>(W));
        const V vH = T::set1(static_cast<S>(H));
        const V ndcx = T::set1(static_cast<S>(sc.ndc_x));
        const V ndcy = T::set1(static_cast<S>(sc.ndc_y));
        const V vone = T::set1(static_cast<S>(1));
        const V vzero = T::zero();
        const V invs = T::set1(static_cast<S>(1) / static_cast<S>(samples));

        const V d0x = T::set1(static_cast<S>(sc.eye[0] + sc.focal * sc.fwd[0]));
        const V d0y = T::set1(static_cast<S>(sc.eye[1] + sc.focal * sc.fwd[1]));
        const V d0z = T::set1(static_cast<S>(sc.eye[2] + sc.focal * sc.fwd[2]));
        const V krx = T::set1(static_cast<S>(sc.ray_scale * sc.right[0]));
        const V kry = T::set1(static_cast<S>(sc.ray_scale * sc.right[1]));
        const V krz = T::set1(static_cast<S>(sc.ray_scale * sc.right[2]));
        const V kux = T::set1(static_cast<S>(sc.ray_scale * sc.up[0]));
        const V kuy = T::set1(static_cast<S>(sc.ray_scale * sc.up[1]));
        const V kuz = T::set1(static_cast<S>(sc.ray_scale * sc.up[2]));
        const V ex = T::set1(static_cast<S>(sc.eye[0]));
        const V ey = T::set1(static_cast<S>(sc.eye[1]));
        const V ez = T::set1(static_cast<S>(sc.eye[2]));

        alignas(64) S xs[L], ys[L], r_lane[L], g_lane[L], b_lane[L];
        uint64_t rays = 0;

        PackedScene<S> ps;
        ps.pack(sc);

        for (int y = y0; y < y1; y += TH) {
            const int rows_here = (y + TH <= y1) ? TH : (y1 - y);
            for (int x0 = 0; x0 < W; x0 += TW) {
                const int cols_here = (x0 + TW <= W) ? TW : (W - x0);
                const bool full_tile = (rows_here == TH && cols_here == TW);

                unsigned valid_bits = 0;
                int valid_count = 0;
                for (int ry = 0; ry < TH; ++ry) {
                    const int py = (ry < rows_here) ? (y + ry) : y;
                    for (int rx = 0; rx < TW; ++rx) {
                        const int k = ry * TW + rx;
                        const int px = (rx < cols_here) ? (x0 + rx) : x0;
                        xs[k] = static_cast<S>(px);
                        if (ry < rows_here && rx < cols_here) {
                            valid_bits |= (1u << k);
                            ++valid_count;
                        }
                        (void)py;
                    }
                }
                const M tile_mask = full_tile ? T::mask_full() : T::mask_from_bits(valid_bits);
                const V vx = T::load(xs);

                V accr = vzero, accg = vzero, accb = vzero;
                for (int si = 0; si < samples; ++si) {
                    const S jx = static_cast<S>(si % SS) / static_cast<S>(SS);
                    const S jy = static_cast<S>(si / SS) / static_cast<S>(SS);
                    for (int ry = 0; ry < TH; ++ry) {
                        const int py = (ry < rows_here) ? (y + ry) : y;
                        const S y_val = static_cast<S>(py + 1 + jitter + jy);
                        for (int rx = 0; rx < TW; ++rx) ys[ry * TW + rx] = y_val;
                    }
                    const V sxv = T::sub(T::div(T::add(vx, T::set1(static_cast<S>(1 + jitter + jx))), vW), ndcx);
                    const V syv = T::sub(ndcy, T::div(T::load(ys), vH));
                    const V dx = T::madd(sxv, krx, T::madd(syv, kux, d0x));
                    const V dy = T::madd(sxv, kry, T::madd(syv, kuy, d0y));
                    const V dz = T::madd(sxv, krz, T::madd(syv, kuz, d0z));
                    V cr, cg, cb;
                    trace(ps, depth_limit, tile_mask, ex, ey, ez, dx, dy, dz, 0, cr, cg, cb);
                    accr = T::add(accr, cr);
                    accg = T::add(accg, cg);
                    accb = T::add(accb, cb);
                    rays += static_cast<uint64_t>(valid_count);
                }

                const V r0 = T::minv(T::maxv(T::mul(accr, invs), vzero), vone);
                const V g0 = T::minv(T::maxv(T::mul(accg, invs), vzero), vone);
                const V b0 = T::minv(T::maxv(T::mul(accb, invs), vzero), vone);
                T::store(r_lane, r0);
                T::store(g_lane, g0);
                T::store(b_lane, b0);

                for (int ry = 0; ry < rows_here; ++ry) {
                    S* dst = buf + (static_cast<size_t>(y + ry) * W + x0) * 3;
                    for (int rx = 0; rx < cols_here; ++rx) {
                        const int k = ry * TW + rx;
                        dst[rx * 3 + 0] = r_lane[k];
                        dst[rx * 3 + 1] = g_lane[k];
                        dst[rx * 3 + 2] = b_lane[k];
                    }
                }
            }
        }
        rays_out = rays;
    }
};

} // namespace detail

// ---------------------------------------------------------------------------
// AVX-512 kernel entry points (implemented in raytrace_avx512.cpp under
// /arch:AVX512).
// ---------------------------------------------------------------------------
uint64_t trace_lines_f16_avx512(const Scene& sc, const Config& cfg, float* buf,
                                int width, int height, int y0, int y1, float jitter);
uint64_t trace_lines_d8_avx512(const Scene& sc, const Config& cfg, double* buf,
                               int width, int height, int y0, int y1, double jitter);

} // namespace rt
} // namespace cst
