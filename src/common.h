// Threading, affinity and timing helpers.
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace cst {

// Monotonic seconds since process start (high resolution).
double now_seconds();

// Process-wide CPU brand string + core/thread counts + ISA flags.
struct CpuInfo {
    std::string brand;
    int physical_cores = 0;
    int logical_cores = 0;
    uint64_t l2_bytes = 0;
    uint64_t l3_bytes = 0;
    bool has_ssse3 = false;
    bool has_sse42 = false;
    bool has_avx2 = false;
    bool has_fma = false;
    bool has_avx512f = false;
    bool has_avx512dq = false;
    bool has_avx512bw = false;
    bool has_avx512vl = false;
    bool has_aes = false;
    bool has_vaes = false;      // 256-bit VEX VAES (AVX2 + VAES, e.g. VAES_YMM_8)
    bool has_vaes512 = false;   // 512-bit EVEX VAES (AVX-512F + VAES, e.g. VAES_EVEX_ZMM_16)
    bool has_sha_ni = false;
    std::string isa_summary() const;
};
const CpuInfo& cpu_info();

// Run `body(worker_index)` on `threads` worker threads and join them all.
// `threads <= 1` runs inline on the calling thread while preserving and
// restoring the caller's thread affinity.
void run_workers(int threads, const std::function<void(int)>& body);

// Pin the calling thread to logical processor `logical_index` across processor
// groups (best effort).
void pin_thread_to_processor(int logical_index);

// Deterministic PRNG (splitmix64) so every run uses identical data.
uint64_t splitmix64(uint64_t& state);

// Fill `count` doubles with deterministic values in [-1, 1].
void fill_doubles(double* dst, size_t count, uint64_t seed);

// Digest helpers.
uint64_t hash_bytes(const void* data, size_t bytes, uint64_t seed = 0xcbf29ce484222325ull);

// Test hook: when the environment variable CST_TEST_CORRUPT is set to a
// non-zero value, reference fingerprints are perturbed by one bit at check time
// (never when recording a reference).
bool test_corruption_enabled();

// Applies the hook above to a computed fingerprint during verification.
uint64_t corrupt_if_testing(uint64_t digest);

} // namespace cst
