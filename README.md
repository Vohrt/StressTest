# CpuStressTest

A Windows x64 CPU, FPU, and Memory benchmark and sustained stress-testing tool written in C++17/C++20 (plus an x64 MASM x87 kernel for `SinJulia`). It re-implements the 15 workload families of AIDA64's CPU / FPU / Memory benchmark suite from public specifications and static/dynamic analysis of `aida_bench64.dll` (see [docs/reverse-engineering.md](docs/reverse-engineering.md)), adding a **sustained wall-clock mode** with synchronized per-second round sampling, drift statistics, and deterministic output verification.

It contains no FinalWire code and uses no third-party algorithmic libraries—all kernels (including 2D-tiled SIMD ray tracing, 2D-tiled FMA3/AVX-512 fractals, 80-bit x87 extended-precision `SinJulia`, AES-256 VAES-256/512, SHA3-512, level-9 DEFLATE/Inflate, N-Queens, 10-stage image pipelines, and non-temporal memory sweeps) are implemented directly in `src/`.

---

## 1. Architecture & Solution Layout

One executable (`build\cst.exe`, Windows GUI subsystem) serves both front ends:

* **WinUI 3 GUI** (`cst`, `cst gui`, or `cst --gui`): unpackaged, self-contained Windows App SDK desktop interface (`gui\`).
* **Command Line** (`cst list ...`, `cst run ...`): attaches to the parent console or inherited pipes (`gui\App.xaml.cpp`) and dispatches to `cst::cli_main` (`src\main.cpp`).

Both front ends call `cst::run_session` (`src\session.cpp`) in-process; the GUI never spawns a child process or parses console text.

### Visual Studio Solution (`CpuStressTest.sln`)

The solution targets `x64` (`Release` and `Debug`) using toolset `v145` and enforces a one-way static-library dependency graph:

```text
cst (WinUI 3 shell + wWinMain entry dispatch, C++20)
 └── cst_engine (measurement session, round barrier, benchmark registry, CLI parser)
      ├── bench_fp     (f32ray, f64ray, julia, mandel, sinjulia; includes /arch:AVX512 TUs + MASM x87)
      ├── bench_crypto (aes, sha3, zlib; includes /arch:AVX512 TU for VAES-512 & Keccak-f[1600])
      ├── bench_image  (photoworxx, queen, checkmate)
      └── bench_memory (memread, memwrite, memcopy, memlat; includes /arch:AVX512 TU)
           └── cst_core (Benchmark interface, timing, CPUID + XGETBV, multi-group affinity, hashing, calibration, reference store)
```

Standalone targets in the solution:

* `selftest_crypto`, `selftest_image`, `selftest_memory`: module correctness self-tests that link directly against `bench_crypto.lib`, `bench_image.lib`, and `bench_memory.lib` (plus `cst_core.lib`).
* `fractal_dump`: standalone frame dumper (`tools\fractal_dump.cpp`, linked against `bench_fp.lib` + `cst_core.lib`) for comparing fractal iteration counts against AIDA64 frame captures.

### Directory Map

```text
CpuStressTest.sln              Visual Studio x64 solution (app / engine / benchmarks / tests / tools)
build.ps1                      MSBuild wrapper script (/restore /m)
reference.txt                  Recorded 64-bit golden output fingerprints (12 verified workloads)
calibration.txt                Optional AIDA64 score rescaling table
src/
  cst.h                        Core types: Result, BenchInfo, Benchmark interface (run_once, digest, full_digest, workers_healthy, release)
  common.{h,cpp}               steady_clock timer, CPUID + XGETBV ISA detection, thread pool, multi-group affinity & RAII restore, FNV-1a, splitmix64
  session.{h,cpp}              Shared measurement loop, round phase barrier, verification, reporting, CSV writer
  registry.cpp                 15-benchmark registry (ordered CPU -> FPU -> Memory)
  main.cpp / cli.h             CLI argument parser/validator and cst::cli_main entry
  calibration.{h,cpp}          calibration.txt loader and index scaling
  reference.{h,cpp}            reference.txt loader/saver and fingerprint comparison
  simd.h                       SIMD math wrappers (AVX2 D4/F8, AVX-512 D8/F16, vectorized polynomial powv)
  raytrace.{h,cpp}             4-sphere reference scene, pinhole camera, and AVX-512 / AVX2+FMA3 dispatch
  raytrace_kernel.h            2D-tiled batch ray-tracer with disc<0 early-out and deferred sphere gather
  raytrace_avx512.cpp          AVX-512 ray-trace instantiations (compiled with /arch:AVX512)
  fractal_kernel.h             Julia / Mandel 4-row AVX2+FMA3 kernels and runtime dispatch
  fractal_avx512.{h,cpp}       Julia (4x16 f32) and Mandel (4x8 f64) AVX-512F FMA3 kernels (/arch:AVX512)
  sinjulia_x87.asm             MASM x64 80-bit x87 extended-precision SinJulia kernel (f2xm1 + fsincos + fcomip)
  bench_fp.{h,cpp}             RayTraceBench and FractalBench implementations
  bench_crypto.{h,cpp}         AES-256 ECB (scalar / AES-NI / VAES-256 / VAES-512), SHA3-512, and level-9 DEFLATE/Inflate
  crypto_kernels.{h,_avx512.cpp} AVX-512 VAES-512 ECB and 1x/2x Keccak-f[1600] kernels (/arch:AVX512)
  bench_image.{h,cpp}          PhotoWorxx 10-stage pipeline, 10x10 Queen SIMD scan, 16x16 CheckMate chunk walker
  bench_memory.{h,cpp}         Memory Read/Write/Copy (pre-faulted 64 KiB-aligned buffers) and Memory Latency pointer chase
  mem_kernels.h                Shared interface and sampled read-back constants for memory sweeps
  mem_kernels_avx512.cpp       AVX-512 non-temporal memory sweeps (compiled with /arch:AVX512)
  selftest_*.cpp               Entry points for selftest_crypto, selftest_image, and selftest_memory
gui/
  App.xaml.{h,cpp}             Custom wWinMain (GUI vs CLI dispatch, console attach, repo working-dir discovery)
  MainWindow.xaml.{h,cpp}      WinUI 3 table, run/stop session hooks, DPI-aware minimum window sizing
  Settings.{h,cpp}             %LOCALAPPDATA%\CpuStressTestGui\settings.ini persistence
vs/
  CppSettings.props            Shared C++17 engine flags (/O2 /arch:AVX2 /fp:precise /MD) and build\ output layout
  *.vcxproj                    Per-component MSBuild projects (with MASM build customizations in bench_fp)
tools/                         PE32+ static analysis scripts, cross-check utilities, and GUI UI-Automation smoke test
docs/
  reverse-engineering.md       Static/dynamic analysis notes of aida_bench64.dll (v4.7.931.8 / AIDA64 8.40.8500)
  aida/aida_image.bin          Captured 1024x1024 BGRA reference framebuffer for verify_compare
```

---

## 2. Building

### Prerequisites

* Windows 10/11 x64
* Visual Studio with the Desktop development with C++ workload (`PlatformToolset` is set to `v145`, Visual Studio 18 / MSVC 14.44+, including `ml64.exe` for `sinjulia_x87.asm`)
* NuGet access on first build to restore `Microsoft.WindowsAppSDK` (`2.4.0`) and `Microsoft.Windows.CppWinRT` (`2.0.250303.1`)

### Build Commands

```powershell
.\build.ps1                       # Release|x64 build of CpuStressTest.sln -> build\
.\build.ps1 -Configuration Debug  # Debug|x64 build -> build\debug\
.\build.ps1 -SelfTests            # Build only selftest_crypto, selftest_image, selftest_memory
```

### Build Flags & Output Isolation

* **Engine & benchmarks** (`vs\CppSettings.props`): `C++17`, `/O2` (Release), `/fp:precise`, `/arch:AVX2`, `/MD` (`/MDd` in Debug), no precompiled headers.
* **Dedicated `/arch:AVX512` translation units**: `src\raytrace_avx512.cpp`, `src\fractal_avx512.cpp`, `src\crypto_kernels_avx512.cpp`, and `src\mem_kernels_avx512.cpp` are compiled with `/arch:AVX512` so MSVC keeps 512-bit `__m512` / `__m512d` / `__m512i` values in native ZMM registers rather than splitting them into 256-bit halves under `/arch:AVX2`. All four files are entered exclusively behind runtime CPUID + `XGETBV` checks, keeping the binary safe on non-AVX-512 x64 CPUs.
* **MASM x87 extended precision**: `src\sinjulia_x87.asm` is assembled via `masm.props`/`masm.targets` in `bench_fp.vcxproj`, switching the x87 control word to 64-bit mantissa (`PC = 11b`) for the duration of each row and restoring the caller's x87 control word on return.
* **Release vs. Debug separation**: Release binaries go to `build\` (`build\lib\` for static libraries); Debug binaries go to `build\debug\` (`build\lib\debug\`) so Debug builds never overwrite `build\cst.exe` or invalidate floating-point fingerprints in `reference.txt`.
* **Self-contained runtime**: `cst.vcxproj` sets `WindowsPackageType=None` and `WindowsAppSDKSelfContained=true`, copying the Windows App Runtime DLLs, `.pri` resources, and locale folders into `build\`.

---

## 3. Implemented Workloads

Workloads are registered in `src\registry.cpp` in the following order:

| ID | Label | Group | Unit | Default Threads | Implementation Summary |
|---|---|---|---|---|---|
| `queen` | CPU Queen | CPU | `kPos/s` | All logical | 10×10 N-Queens: enumerates all `10! = 3,628,800` column permutations via Heap's algorithm (`_mm_shuffle_epi8` swaps) and screens diagonals with 5 cyclic byte-lane rotations (no pruning, 724 solutions/pass). |
| `checkmate` | CPU CheckMate | CPU | `MP/s` | All logical | 16×16 N-Queens: walks the unpruned `16!` permutation space in `16! / 6 = 3,487,131,648,000` 3-rank chunks (13-rank factoradic prefix + branch-free evaluation of `3! = 6` tail completions, +6 positions/chunk). |
| `zlib` | CPU ZLib | CPU | `MB/s` | All logical | Custom RFC 1950/1951 DEFLATE compressor at level-9 settings (`32 KiB` window, `chain=4096`, `lazy=258`, `nice=258`, `good=32`) over a 32 MiB triangular-dword (`NGPack`) buffer per worker in 32 KiB `Z_SYNC_FLUSH` steps (`10^6` B/s). |
| `aes` | CPU AES | CPU | `MiB/s` | All logical | AES-256 ECB encryption over an 8 MiB `src` -> 8 MiB `dst` buffer pair per worker (`2^20` B/s). Dispatches 512-bit EVEX `VAES-512` (32 blocks / 512 B per iter), 256-bit VEX `VAES-256` (16 blocks / 256 B per iter), `AES-NI` (8 blocks / 128 B per iter), or scalar S-box table. |
| `sha3` | CPU SHA3 | CPU | `MiB/s` | All logical | SHA3-512 (72-byte rate) over independent 8 KiB messages per worker (`2^20` B/s). Dispatches 2-way interleaved AVX-512 Keccak-f[1600] (5 ZMM registers/state) or unrolled scalar 64-bit Keccak-f[1600]. |
| `photoworxx` | CPU PhotoWorxx | CPU | `MPixel/s` | All logical | 10-stage `NGImage2D` 32-bit BGRA pipeline (`SWRandom`, `Rot90`, `Rot180`, `Diff`, `RGB2YUV`, `VP8YUV`, `Pattern`, `Access`, `Fill`, `Move`) over disjoint 64-byte-aligned worker slices; runs all 10 stages in equal mini-windows per call and reports the arithmetic sum of the 10 stage rates. |
| `julia` | FPU Julia | FPU | `MPixel/s` | All logical | Escape-time fractal `z' = z^2 + c` (`c = -0.770885 + 0.1i`), 1024×1024, max 999 iterations, 4-row 2D-tiled `float` FMA3 (`4×16` AVX-512F or `4×8` AVX2+FMA3), full frame per worker (`frame = worker + pass * N`, rotated `pi/400` rad/frame). |
| `mandel` | FPU Mandel | FPU | `MPixel/s` | All logical | Mandelbrot `z' = z^2 + c` (`z0 = c = pixel`), 1024×1024, max 999 iterations, 4-row 2D-tiled `double` FMA3 (`4×8` AVX-512F or `4×4` AVX2+FMA3), full frame per worker (`frame = worker + pass * N`, rotated `pi/400` rad/frame). |
| `sinjulia` | FPU SinJulia | FPU | `MPixel/s` | All logical | Transcendental fractal `z' = c * sin(z)` (`c = 0.98059082 + 0.450746629i`), 256×256, max 70 iterations, authentic 80-bit x87 extended-precision MASM kernel (`f2xm1` + direct `REAL10` `2^k` + `fsincos` + `fcomip`), full frame per worker. |
| `f32ray` | FP32 Ray-Trace | FPU | `KRay/s` | All logical | Analytic 2D-tiled SIMD ray tracer (`float`), 1024×1024, `ss=1`, max depth 15, 4 spheres + 2 point lights, `[5e-6, 1]` segment window, Lambert + vectorized `powv()` Phong + 1 reflection ray/bounce. Auto-selects `4×4` AVX-512 (`F16`) when AVX-512F/DQ is available, else `4×2` AVX2+FMA3 (`F8`). |
| `f64ray` | FP64 Ray-Trace | FPU | `KRay/s` | All logical | Double-precision twin of `f32ray` (`double`), auto-selects `4×2` AVX-512 (`D8`) when AVX-512F/DQ is available, else `2×2` AVX2+FMA3 (`D4`). 1 work unit = 1 primary ray (`10^3` rays/s). |
| `memread` | Memory Read | Memory | `MB/s` | All logical | Sequential non-temporal read sweep over a pre-faulted 96 MiB, 64 KiB-aligned `w[j]=j` ramp buffer per thread (AVX-512 8×64 B `vmovntdqa` or AVX2 16×32 B), folding XOR + 64-bit sum (`10^6` B/s). |
| `memwrite` | Memory Write | Memory | `MB/s` | All logical | Sequential non-temporal zero-register store sweep (`vmovntdq`) over a pre-faulted 96 MiB, 64 KiB-aligned buffer per thread, followed by `_mm_sfence()` and a 4 KiB-per-MiB sampled read-back fold (`10^6` B/s). |
| `memcopy` | Memory Copy | Memory | `MB/s` | All logical | Non-temporal load + store copy from a pre-faulted 48 MiB zeroed source to a 48 MiB destination per thread, plus `_mm_sfence()` and sampled destination read-back (`10^6` B/s, counting source bytes copied). |
| `memlat` | Memory Latency | Memory | `ns` | `1` (single-core) | Single-threaded dependent-load pointer chase (`4,194,304` 32-bit indices, 128 B stride, 512 MiB total, 4 KiB pages shuffled inside 8 MiB windows, 1 line/page/pass). Lower is better (`elapsed * 1e9 / loads`). |

### Environment Overrides

* `CST_NO_AVX512=1` (or `CST_FORCE_AVX2=1`): Forces the AVX2+FMA3 kernels for `f32ray`, `f64ray`, `julia`, and `mandel` on AVX-512 hosts (both widths produce bit-identical frames).
* `CST_TEST_CORRUPT=1`: Flips bit 0 of every verified benchmark's computed reference fingerprint at check time (never when recording `--accept-reference`), allowing end-to-end validation of the score-0 rejection path.

---

## 4. Usage

### Command Line

```text
cst                              (no arguments: launch WinUI 3 GUI)
cst gui | cst --gui              (launch WinUI 3 GUI)
cst list [--tsv]                 (list all 15 benchmarks; --tsv emits machine-readable rows)
cst run [<target>] [options]     (<target>: all, single id, or comma-separated ids e.g. f64ray,memlat)
```

| Option | Default | Description |
|---|---|---|
| `--target <spec>` | `all` | Alternative to positional `<target>` (`all`, `f64ray`, `f64ray,memread`, etc.) |
| `--mode single\|sustained` | `single` | `single` runs one `--seconds` window; `sustained` samples synchronized ~1-second rounds for `--minutes` |
| `--seconds N` | `15` | Positive duration in seconds for `single` mode |
| `--minutes N` | `20` | Positive duration in minutes for `sustained` mode |
| `--threads N` | `0` | Worker thread count (`0` = benchmark default, i.e., `1` for `memlat` and all logical CPUs for others; values above logical CPU count are clamped with a warning) |
| `--reference FILE` | `reference.txt` | Path to golden fingerprint file |
| `--accept-reference` | off | Record this run's `full_digest()` fingerprints into `--reference` |
| `--no-verify` | off | Waive reference and in-run digest mismatches so scores are never forced to `0` |
| `--calibration FILE` | `calibration.txt` | Path to AIDA64 index scale file |
| `--emit-calibration FILE` | off | Write a calibration template for the resolved target benchmarks before running |
| `--csv FILE` | off | Write per-round samples (`test,round,t_seconds,reps,work,throughput,unit`); multi-test runs prefix `<id>-` onto the filename basename |
| `--quiet` | off | Suppress `>> running <label> ...` progress lines |

#### Exit Codes

| Code | Meaning |
|---|---|
| `0` | All requested benchmarks completed and passed verification |
| `1` | Invalid CLI command or option value (prints error and usage) |
| `2` | Unknown benchmark ID in target |
| `3` | At least one benchmark failed verification (reference mismatch or in-run worker instability) and scored `0` |
| `4` | Run cancelled (`SessionHooks::cancel`) |
| `5` | Unhandled exception caught by `cli_main` (e.g., memory allocation failure) |

#### Console Redirection Note (Windows PowerShell 5.1)

Because `cst.exe` uses `/SubSystem:Windows`, Windows PowerShell 5.1's native `>` redirection operator does not wait on its stdout pipe and produces an empty file. When capturing CLI output from PowerShell, use one of:

```powershell
cmd /c "build\cst.exe run f64ray --seconds 5 > run.txt"
build\cst.exe run f64ray --seconds 5 | Tee-Object -FilePath run.txt
build\cst.exe run f64ray --seconds 5 --csv f64ray.csv
```

### WinUI 3 GUI

When started in GUI mode, `cst.exe` walks up to 4 parent directories from the executable path to locate `reference.txt` and sets the working directory to the repository root (`use_repository_directory()` in `gui\App.xaml.cpp`).

* **Selection & Execution**: Click any row or checkbox to toggle selection (locked while a run is active); **全选** / **全不选** toggle all rows; **运行选中** runs checked rows; **全部运行** runs all 15 workloads; **停止** requests cancellation after the active repetition completes.
* **Modes & Threads**: Toggle **单项** (`1..7200` seconds) or **持续** (`0.5..1440` minutes), and set **线程** (`0..logical_cores`). In sustained mode, the status column appends spread (`±sd%`), drift (`first 1/3 -> last 1/3`), and direction-aware verdict (**稳定** / **轻微衰减** / **降频** / **上升（异常）**, inverted appropriately for `ns` latency), with sample count, mean, and `p5`/`p95` in a tooltip.
* **Reference & Verification**: **记录为参考…** prompts with a confirmation `ContentDialog` before running with `accept_reference=true` for that single run. Neither **记录为参考…** nor **跳过校验** is persisted to `settings.ini`.
* **Working-Set Hygiene**: After each benchmark finishes verification, `Benchmark::release()` frees multi-hundred-MiB/GiB working buffers so long multi-test runs and idle GUI sessions retain minimal memory.

---

## 5. Verification, Sustained Statistics & Calibration

### Output Verification (`reference.txt`)

Three complementary checks detect unstable CPU cores or DRAM errors:

1. **`full_digest()` (Golden Reference Check, 12 of 15 benchmarks)**:
   * Implemented by `queen`, `checkmate`, `zlib`, `aes`, `sha3`, `photoworxx`, `julia`, `mandel`, `sinjulia`, `f32ray`, `f64ray`, and `memlat` (omitted on `memread`, `memwrite`, `memcopy`).
   * Re-executes or re-scans the canonical workload after timed measurement completes and compares its 64-bit fingerprint against `reference.txt`. Fingerprints for `aes` and `sha3` are ISA-invariant across scalar, AES-NI, VAES-256, and VAES-512 / AVX-512 paths.
   * On mismatch (`ReferenceCheck::Status::Mismatch`), reported `value` and `index` are forced to `0` (matching AIDA64's zeroing behavior when a kernel fails its error check) and `run_session` returns exit code `3`.
2. **`workers_healthy()` (Per-Worker In-Run Self-Check, all 15 benchmarks)**:
   * Every worker thread checks its own deterministic output tags, solution counts, Hamiltonian cycle closure, or periodic FMA/x87 probe rows lock-free during `run_once()`, catching transient single-core errors during long sustained runs.
3. **`digest()` (Synchronized Round-Boundary Digest, all 15 benchmarks)**:
   * Evaluated at the per-round phase barrier while all worker threads are quiescent, verifying round-to-round output invariance without cross-thread data races.

### Sustained-Mode Drift Verdict

In sustained mode (`--mode sustained`), `summarize_samples(samples, higher_is_better)` (`src\session.cpp`) requires at least 3 round samples and compares the mean of the first third (`head`) against the mean of the last third (`tail`), `drift% = (tail - head) / head * 100`:

* **Throughput metrics (`higher_is_better = true`)**:
  * `drift% <= -5.0%`: `THROTTLING (throughput falls over the run)` (`降频`)
  * `-5.0% < drift% <= -2.0%`: `mild decay` (`轻微衰减`)
  * `-2.0% < drift% < +5.0%`: `stable` (`稳定`)
  * `drift% >= +5.0%`: `increasing (unusual: check background load)` (`上升（异常）`)
* **Latency metrics (`higher_is_better = false`, e.g. `memlat` in `ns`)**:
  * `drift% >= +5.0%`: `THROTTLING (latency rises over the run)` (`降频/延迟劣化`)
  * `+2.0% <= drift% < +5.0%`: `mild latency rise` (`轻微劣化`)
  * `-5.0% < drift% < +2.0%`: `stable` (`稳定`)
  * `drift% <= -5.0%`: `improving (latency falls: check background load)` (`下降（异常）`)

### AIDA64 Index Calibration (`calibration.txt`)

By default, `calibration.txt` contains template values (`scale = 1.0`, `reference = 0.0`). `Calibration::load` ignores any entry whose `reference <= 0.0` or `scale <= 0.0`, displaying `[uncalibrated]` in the CLI and `未校准` in the GUI. To calibrate a test on a given host:

```text
# test          scale        reference    unit
f64ray          0.985000     199000.0     KRay/s
```

where `scale = aida64_score / cst_measured_value` and `reference = aida64_score`.

---

## 6. Self-Tests & Regression Tools

Run the built-in module self-tests after building:

```powershell
.\build\selftest_crypto.exe   # AES-256 FIPS-197 KAT + NI/VAES-256/VAES-512 cross-check, SHA3-512 KAT + AVX-512 cross-check, DEFLATE/Inflate round-trips
.\build\selftest_image.exe    # 8x8/10x10/16x16 N-Queens & CheckMate factoradic slice/rank checks, PhotoWorxx stage transforms
.\build\selftest_memory.exe   # 64 KiB alignment, read/write/copy round-trips & folded digests, 512 MiB Hamiltonian latency cycle
```

Run the WinUI 3 GUI smoke test (backs up and restores `%LOCALAPPDATA%\CpuStressTestGui\settings.ini` and `reference.txt`):

```powershell
powershell -ExecutionPolicy Bypass -File tools\gui_smoke.ps1
```

Additional standalone verification utilities and PE analysis scripts are documented in [tools/README.md](tools/README.md).
