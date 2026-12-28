// AVX-512 VAES-512 and Keccak-f[1600] kernels, compiled with /arch:AVX512.
#include "crypto_kernels.h"

#include <immintrin.h>

#include <cstdint>
#include <cstring>

namespace cst {
namespace crypto_avx512 {

namespace {

constexpr int kAesRounds = 14;
constexpr int kAesRoundKeys = kAesRounds + 1;
constexpr size_t kUnroll512 = 8;   // 8 ZMM registers = 512 bytes (32 AES blocks) per step

constexpr size_t kSha3RateBytes = 72;
constexpr size_t kSha3OutBytes = 64;

alignas(64) const uint64_t kKecThetaM1[8] = {4, 0, 1, 2, 3, 5, 6, 7};
alignas(64) const uint64_t kKecThetaP1[8] = {1, 2, 3, 4, 0, 5, 6, 7};
alignas(64) const uint64_t kKecChi1[8] = {1, 2, 3, 4, 0, 5, 6, 7};
alignas(64) const uint64_t kKecChi2[8] = {2, 3, 4, 0, 1, 5, 6, 7};
alignas(64) const uint64_t kKecIdx01[5][8] = {
    {0, 9, 0, 0, 0, 0, 0, 0},
    {3, 12, 0, 0, 0, 0, 0, 0},
    {1, 10, 0, 0, 0, 0, 0, 0},
    {4, 8, 0, 0, 0, 0, 0, 0},
    {2, 11, 0, 0, 0, 0, 0, 0},
};
alignas(64) const uint64_t kKecIdx23[5][8] = {
    {0, 0, 2, 11, 0, 0, 0, 0},
    {0, 0, 0, 9, 0, 0, 0, 0},
    {0, 0, 3, 12, 0, 0, 0, 0},
    {0, 0, 1, 10, 0, 0, 0, 0},
    {0, 0, 4, 8, 0, 0, 0, 0},
};
alignas(64) const uint64_t kKecIdxJoin[8] = {0, 1, 10, 11, 0, 0, 0, 0};
alignas(64) const uint64_t kKecIdxL4[5][8] = {
    {0, 1, 2, 3, 12, 0, 0, 0},
    {0, 1, 2, 3, 10, 0, 0, 0},
    {0, 1, 2, 3, 8, 0, 0, 0},
    {0, 1, 2, 3, 11, 0, 0, 0},
    {0, 1, 2, 3, 9, 0, 0, 0},
};
alignas(64) const uint64_t kKecRot[5][8] = {
    {0, 44, 43, 21, 14, 0, 0, 0},
    {28, 20, 3, 45, 61, 0, 0, 0},
    {1, 6, 25, 8, 18, 0, 0, 0},
    {27, 36, 10, 15, 56, 0, 0, 0},
    {62, 55, 39, 41, 2, 0, 0, 0},
};

constexpr uint64_t kRoundConstants24[24] = {
    0x0000000000000001ull, 0x0000000000008082ull, 0x800000000000808aull, 0x8000000080008000ull,
    0x000000000000808bull, 0x0000000080000001ull, 0x8000000080008081ull, 0x8000000000008009ull,
    0x000000000000008aull, 0x0000000000000088ull, 0x0000000080008009ull, 0x000000008000000aull,
    0x000000008000808bull, 0x800000000000008bull, 0x8000000000008089ull, 0x8000000000008003ull,
    0x8000000000008002ull, 0x8000000000000080ull, 0x000000000000800aull, 0x800000008000000aull,
    0x8000000080008081ull, 0x8000000000008080ull, 0x0000000080000001ull, 0x8000000080008008ull
};

inline void kec512_permute(__m512i r[5], uint64_t rc) {
    const __m512i t1 = _mm512_ternarylogic_epi64(r[0], r[1], r[2], 0x96);
    const __m512i t2 = _mm512_xor_si512(r[3], r[4]);
    const __m512i c = _mm512_xor_si512(t1, t2);
    const __m512i p1 = _mm512_permutexvar_epi64(_mm512_load_si512(kKecThetaP1),
                                                _mm512_rol_epi64(c, 1));
    const __m512i m1 = _mm512_permutexvar_epi64(_mm512_load_si512(kKecThetaM1), c);
    const __m512i d = _mm512_xor_si512(p1, m1);
    r[0] = _mm512_xor_si512(r[0], d);
    r[1] = _mm512_xor_si512(r[1], d);
    r[2] = _mm512_xor_si512(r[2], d);
    r[3] = _mm512_xor_si512(r[3], d);
    r[4] = _mm512_xor_si512(r[4], d);

    __m512i b[5];
    for (int y = 0; y < 5; ++y) {
        const __m512i u01 =
            _mm512_permutex2var_epi64(r[0], _mm512_load_si512(kKecIdx01[y]), r[1]);
        const __m512i u23 =
            _mm512_permutex2var_epi64(r[2], _mm512_load_si512(kKecIdx23[y]), r[3]);
        const __m512i u =
            _mm512_permutex2var_epi64(u01, _mm512_load_si512(kKecIdxJoin), u23);
        const __m512i g =
            _mm512_permutex2var_epi64(u, _mm512_load_si512(kKecIdxL4[y]), r[4]);
        b[y] = _mm512_rolv_epi64(g, _mm512_load_si512(kKecRot[y]));
    }

    __m512i n[5];
    const __m512i chi1 = _mm512_load_si512(kKecChi1);
    const __m512i chi2 = _mm512_load_si512(kKecChi2);
    for (int y = 0; y < 5; ++y) {
        n[y] = _mm512_ternarylogic_epi64(b[y],
                                         _mm512_permutexvar_epi64(chi1, b[y]),
                                         _mm512_permutexvar_epi64(chi2, b[y]), 0xD2);
    }
    r[0] = _mm512_mask_xor_epi64(n[0], 0x01, n[0],
                                 _mm512_set1_epi64(static_cast<int64_t>(rc)));
    r[1] = n[1];
    r[2] = n[2];
    r[3] = n[3];
    r[4] = n[4];
}

inline void kec512_f1600(__m512i r[5]) {
    for (int round = 0; round < 24; ++round) kec512_permute(r, kRoundConstants24[round]);
}

inline void kec512_f1600_x2(__m512i a[5], __m512i b[5]) {
    for (int round = 0; round < 24; ++round) {
        kec512_permute(a, kRoundConstants24[round]);
        kec512_permute(b, kRoundConstants24[round]);
    }
}

inline void kec512_absorb72(__m512i r[5], const uint8_t* blk) {
    // 72 bytes = 40 bytes (5 x 64-bit lanes of row 0) + 32 bytes (4 x 64-bit lanes of row 1).
    // Use masked 64-bit loads so reading the 72-byte padded stack block never over-reads past byte 72.
    r[0] = _mm512_xor_si512(r[0], _mm512_maskz_loadu_epi64(0x1F, blk));
    r[1] = _mm512_xor_si512(r[1], _mm512_maskz_loadu_epi64(0x0F, blk + 40));
}

inline void kec512_squeeze(const __m512i r[5], uint8_t out[kSha3OutBytes]) {
    alignas(64) uint8_t state[128];
    _mm512_store_si512(state, r[0]);
    _mm512_store_si512(state + 64, r[1]);
    std::memcpy(out, state, 40);
    std::memcpy(out + 40, state + 64, 24);
}

inline void kec512_pad_block(const uint8_t* msg, size_t rem, uint8_t blk[kSha3RateBytes]) {
    std::memset(blk, 0, kSha3RateBytes);
    if (rem) std::memcpy(blk, msg, rem);
    blk[rem] = 0x06;
    blk[kSha3RateBytes - 1] |= 0x80;
}

} // namespace

void aes256_ecb_encrypt_vaes512(uint8_t* dst, const uint8_t* src, size_t n,
                                const uint8_t rk_bytes[15 * 16]) {
    __m512i rk[kAesRoundKeys];
    for (int r = 0; r < kAesRoundKeys; ++r) {
        const __m128i k128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rk_bytes + 16 * r));
        rk[r] = _mm512_broadcast_i32x4(k128);
    }

    for (size_t off = 0; off + kUnroll512 * 64 <= n; off += kUnroll512 * 64) {
        __m512i v[kUnroll512];
        for (size_t i = 0; i < kUnroll512; ++i) {
            v[i] = _mm512_xor_si512(
                _mm512_loadu_si512(reinterpret_cast<const void*>(src + off + i * 64)), rk[0]);
        }
        for (int r = 1; r < kAesRounds; ++r) {
            const __m512i k = rk[r];
            for (size_t i = 0; i < kUnroll512; ++i) v[i] = _mm512_aesenc_epi128(v[i], k);
        }
        const __m512i kl = rk[kAesRounds];
        for (size_t i = 0; i < kUnroll512; ++i) v[i] = _mm512_aesenclast_epi128(v[i], kl);
        for (size_t i = 0; i < kUnroll512; ++i) {
            _mm512_storeu_si512(reinterpret_cast<void*>(dst + off + i * 64), v[i]);
        }
    }
}

void sha3_512_avx512(const uint8_t* msg, size_t len, uint8_t out[64]) {
    __m512i r[5];
    for (int y = 0; y < 5; ++y) r[y] = _mm512_setzero_si512();
    size_t off = 0;
    while (len - off >= kSha3RateBytes) {
        kec512_absorb72(r, msg + off);
        kec512_f1600(r);
        off += kSha3RateBytes;
    }
    alignas(64) uint8_t blk[kSha3RateBytes];
    kec512_pad_block(msg + off, len - off, blk);
    kec512_absorb72(r, blk);
    kec512_f1600(r);
    kec512_squeeze(r, out);
}

void sha3_512_x2_avx512(const uint8_t* msg0, const uint8_t* msg1, size_t len,
                        uint8_t out0[64], uint8_t out1[64]) {
    __m512i a[5], b[5];
    for (int y = 0; y < 5; ++y) {
        a[y] = _mm512_setzero_si512();
        b[y] = _mm512_setzero_si512();
    }
    size_t off = 0;
    while (len - off >= kSha3RateBytes) {
        kec512_absorb72(a, msg0 + off);
        kec512_absorb72(b, msg1 + off);
        kec512_f1600_x2(a, b);
        off += kSha3RateBytes;
    }
    alignas(64) uint8_t blk0[kSha3RateBytes], blk1[kSha3RateBytes];
    kec512_pad_block(msg0 + off, len - off, blk0);
    kec512_pad_block(msg1 + off, len - off, blk1);
    kec512_absorb72(a, blk0);
    kec512_absorb72(b, blk1);
    kec512_f1600_x2(a, b);
    kec512_squeeze(a, out0);
    kec512_squeeze(b, out1);
}

} // namespace crypto_avx512
} // namespace cst
