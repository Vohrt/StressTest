# Tools & Standalone Regression Checks

This directory holds three groups of utilities:

1. **Independent kernel verification & micro-benchmarks** (C++ / Python)
2. **WinUI 3 GUI UI-Automation smoke test** (`gui_smoke.ps1`)
3. **Static PE32+ & code-dump analysis scripts** used during the `aida_bench64.dll` investigation ([docs/reverse-engineering.md](../docs/reverse-engineering.md))

Run `.\build.ps1` from the repository root first so `build\` and `build\lib\*.lib` exist (`fractal_dump.exe` is built automatically as part of `CpuStressTest.sln`). For standalone C++ tools below, initialize a 64-bit MSVC environment (`vcvars64.bat`):

```powershell
$vc = (Get-ChildItem "$env:ProgramFiles\Microsoft Visual Studio\*\*\VC\Auxiliary\Build\vcvars64.bat" | Select-Object -First 1).FullName
```

---

## 1. DEFLATE / Inflate Cross-Check Against CPython `zlib`

* **`gen_zlib_ref.py`** -> generates **`zlib_ref.h`** (9 test vectors compressed by Python's `zlib.compress(..., 6)`).
* **`verify_inflate.cpp`**: includes `src/bench_crypto.cpp` directly (linking `crypto_kernels_avx512.obj` + `cst_core.lib`) and decodes all 9 streams in `zlib_ref.h` using `cst::deflate::inflate()`, checking byte-for-byte equality.
* **`verify_compress.cpp`** + **`validate_zlib.py`**: compresses 30 input sizes (`0..100,000` bytes, passed via `CST_N`) with `cst::deflate::Deflator` and verifies that Python's `zlib.decompress()` decodes every stream to the exact input length (exits `0` on `0` failures).

```powershell
# 1) CPython zlib -> CST inflate
python tools\gen_zlib_ref.py
cmd /c "call `"$vc`" >nul && cl /nologo /std:c++17 /O2 /MD /fp:precise /arch:AVX2 /EHsc /D_CRT_SECURE_NO_WARNINGS /I src /I tools tools\verify_inflate.cpp build\vs\obj_bench_crypto\Release\crypto_kernels_avx512.obj build\lib\cst_core.lib /Fe:build\verify_inflate.exe /Fo:build\vs\verify_inflate.obj"
.\build\verify_inflate.exe        # expect: "0/9 cases failed"

# 2) CST Deflator -> CPython zlib
cmd /c "call `"$vc`" >nul && cl /nologo /std:c++17 /O2 /MD /fp:precise /arch:AVX2 /EHsc /D_CRT_SECURE_NO_WARNINGS /I src tools\verify_compress.cpp build\vs\obj_bench_crypto\Release\crypto_kernels_avx512.obj build\lib\cst_core.lib /Fe:build\verify_compress.exe /Fo:build\vs\verify_compress.obj"
python tools\validate_zlib.py     # expect: "failures: 0"
```

---

## 2. Fractal Kernel Verification & Frame Dumping

* **`verify_fractal.cpp`** (links `bench_fp.lib` + `cst_core.lib`):
  * For `julia` (`f32`) and `mandel` (`f64`): verifies that both the 4-row `AVX2+FMA3` tiles and the 4-row `AVX-512F` FMA3 tiles (plus 1-row `render_row` calls) match an independent scalar IEEE-754 `std::fma` reference with **0 pixel mismatches** across frames `0` and `123`.
  * For `sinjulia` (`sinjulia_x87.asm`): verifies bit-determinism across calls, confirms caller x87 FPU control-word restoration (`_control87`), and checks pixel iteration agreement (`>= 98.5%` exact) against a 64-bit `double` reference.
* **`fractal_dump.cpp`** (built by `CpuStressTest.sln` into `build\fractal_dump.exe`): renders one full frame of `julia`, `mandel`, or `sinjulia` and writes `<prefix>.bin` (raw `uint32_t` iteration counts, top-down) and `<prefix>.pgm` (8-bit grayscale preview).

```powershell
cmd /c "call `"$vc`" >nul && cl /nologo /std:c++17 /O2 /MD /fp:precise /arch:AVX2 /EHsc /D_CRT_SECURE_NO_WARNINGS /I src tools\verify_fractal.cpp build\lib\bench_fp.lib build\lib\cst_core.lib /Fe:build\verify_fractal.exe /Fo:build\vs\verify_fractal.obj"
.\build\verify_fractal.exe        # expect: "all fractal kernel checks PASSED"

New-Item -ItemType Directory -Force build\out | Out-Null
.\build\fractal_dump.exe julia 0 build\out\julia_f0
```

---

## 3. Ray-Tracer Verification & Micro-Benchmarks

Link `verify_rt.cpp`, `verify_compare.cpp`, and `bench_kernels.cpp` against `build\lib\bench_fp.lib` and `build\lib\cst_core.lib` (built by `.\build.ps1`) so `raytrace_avx512.obj` retains its `/arch:AVX512` compilation flags:

* **`verify_rt.cpp`**: renders a `320×240` (`ss=2, depth=8, scene=2`) FP64 image and prints `min`, `max`, `mean`, `nonzero` channel count, and 8 centre-row RGB samples.
* **`verify_compare.cpp`**: renders the `1024×1024` (`ss=1, depth=15, scene=0`) reference frame (`f64` by default, or `f32` when passed as `argv[2]`), vertically flips the captured AIDA64 bottom-up framebuffer (`docs\aida\aida_image.bin`), and prints per-channel mean absolute error (`mean|d| ~ 1.3/255`, `93.8%` of pixels `<= 2` levels when read as BGRA).
* **`bench_kernels.cpp`**: single-threaded kernel-width micro-benchmark comparing `/arch:AVX2` 2D tiles (`4×2` `F8`, `2×2` `D4`) against `/arch:AVX512` 2D tiles (`4×4` `F16`, `4×2` `D8` in `raytrace_avx512.cpp`), printing throughput in `KRay/s` and returning non-zero if `std::memcmp` detects any byte difference between AVX2 and AVX-512 outputs.
* **`fma_burn.cpp`**: standalone multi-threaded AVX-512 FP64 FMA thermal/power reference loop (`fma_burn.exe [threads] [seconds]`, requires an AVX-512F CPU).

```powershell
# Ray-trace image sanity check
cmd /c "call `"$vc`" >nul && cl /nologo /std:c++17 /O2 /MD /fp:precise /arch:AVX2 /EHsc /D_CRT_SECURE_NO_WARNINGS /I src tools\verify_rt.cpp build\lib\bench_fp.lib build\lib\cst_core.lib /Fe:build\verify_rt.exe /Fo:build\vs\verify_rt.obj"
.\build\verify_rt.exe

# Compare against captured AIDA64 framebuffer
cmd /c "call `"$vc`" >nul && cl /nologo /std:c++17 /O2 /MD /fp:precise /arch:AVX2 /EHsc /D_CRT_SECURE_NO_WARNINGS /I src tools\verify_compare.cpp build\lib\bench_fp.lib build\lib\cst_core.lib /Fe:build\verify_compare.exe /Fo:build\vs\verify_compare.obj"
.\build\verify_compare.exe docs\aida\aida_image.bin f32 0

# AVX2 vs AVX-512 ray-trace width micro-benchmark & byte-identity check
cmd /c "call `"$vc`" >nul && cl /nologo /std:c++17 /O2 /MD /fp:precise /arch:AVX2 /EHsc /D_CRT_SECURE_NO_WARNINGS /I src tools\bench_kernels.cpp build\lib\bench_fp.lib build\lib\cst_core.lib /Fe:build\bench_kernels.exe /Fo:build\vs\bench_kernels.obj"
.\build\bench_kernels.exe 2 f32
.\build\bench_kernels.exe 2 f64

# Pure AVX-512 FP64 FMA power/thermal baseline
cmd /c "call `"$vc`" >nul && cl /nologo /std:c++17 /O2 /MD /arch:AVX512 /EHsc tools\fma_burn.cpp /Fe:build\fma_burn.exe /Fo:build\vs\fma_burn.obj"
.\build\fma_burn.exe 8 10
```

---

## 4. WinUI 3 GUI Smoke Test (`gui_smoke.ps1`)

Launches `build\cst.exe` in GUI mode and drives six checks via `.NET` Windows UI Automation:

1. Main window discovery
2. Empty selection refusal (`SelectNoneButton` -> `RunButton` -> status hint)
3. Single-workload run & verification (`checkmate`, 2 seconds)
4. Sustained run start & `StopButton` cancellation
5. `RecordRefButton` confirmation dialog cancel (`取消` must not start a run)
6. `RecordRefButton` confirmation dialog accept (`运行并记录` runs and rewrites `reference.txt`)

Both `%LOCALAPPDATA%\CpuStressTestGui\settings.ini` and `reference.txt` are backed up before launching and restored in `finally`.

```powershell
powershell -ExecutionPolicy Bypass -File tools\gui_smoke.ps1
```

---

## 5. Static PE32+ & Kernel Dump Analysis Scripts

These Python scripts inspect `aida_bench64.dll` and dumped AIDA64 kernels:

| Script | Purpose | Path / Dependency Notes |
|---|---|---|
| `pedump.py` | Minimal PE32+ reader (`PEFile`: sections, RVA/VA/file-offset mapping, `.pdata` function ranges, `find_ascii`). CLI accepts `<path-to-pe>` as `sys.argv[1]`. | Standard library only (`struct`, `dataclasses`). |
| `inspect_kernel.py` | Disassembles `docs/aida/CodeDump_RayTrace_X64_01070.bin` (or `sys.argv[1]`), counting `zmm`/`ymm`/`xmm` usage, `ps` vs. `pd` opcodes, and RIP-relative operands. | Uses `iced_x86` when installed and falls back automatically to `capstone`. |
| `inventory.py` | Counts ASCII strings per PE section and searches benchmark keyword offsets in `aida_bench64.dll`. | Hardcodes local `aida_bench64.dll` path. |
| `entropy.py` | Computes per-4 KiB Shannon entropy, zero-byte ratio, `.rsrc` preview, and VEX/EVEX byte-pattern frequencies. | Hardcodes local `aida_bench64.dll` path. |
| `params.py` | Extracts `.rdata` parameter keys (`RayTrace*`, `MinRunTime`, `NGPack`, `MTMBW`, etc.). | Hardcodes local `aida_bench64.dll` path and `.rdata` offsets. |
| `benchstrings.py` | Scans `.rdata` for benchmark, fractal, cipher, and memory identifier strings. | Hardcodes local `aida_bench64.dll` path. |
| `raystrings.py` | Extracts all `Ray`-related strings and benchmark descriptors from `.rdata`. | Hardcodes local `aida_bench64.dll` path. |
