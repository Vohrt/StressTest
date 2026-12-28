// AVX-512 crypto kernels isolated in their own /arch:AVX512 translation unit.
//
// Like raytrace_avx512.cpp and mem_kernels_avx512.cpp, keeping 512-bit ZMM
// intrinsics in a dedicated /arch:AVX512 translation unit prevents MSVC from
// splitting __m512i values into 256-bit halves and spilling them under
// /arch:AVX2, while runtime CPUID dispatch keeps the rest of the binary safe on
// CPUs without AVX-512.
#pragma once

#include <cstddef>
#include <cstdint>

namespace cst {
namespace crypto_avx512 {

// 512-bit EVEX VAES-256 ECB encryption (8 ZMM registers = 32 blocks / 512 B per
// iteration, matching AIDA64's NGAES_VAES_EVEX_ZMM_16).
// Requires cpu_info().has_vaes512; `n` must be a multiple of 512 bytes (caller
// handles any < 512 B tail).
void aes256_ecb_encrypt_vaes512(uint8_t* dst, const uint8_t* src, size_t n,
                                const uint8_t rk_bytes[15 * 16]);

// AVX-512 Keccak-f[1600] SHA3-512 sponge (1 message and 2-way interleaved).
// Requires cpu_info().has_avx512f.
void sha3_512_avx512(const uint8_t* msg, size_t len, uint8_t out[64]);
void sha3_512_x2_avx512(const uint8_t* msg0, const uint8_t* msg1, size_t len,
                        uint8_t out0[64], uint8_t out1[64]);

} // namespace crypto_avx512
} // namespace cst
