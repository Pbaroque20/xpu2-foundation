# Validating XPU2

How an engineer checks that XPU2 renders what it must. One tool, [`validate.py`](validate.py), runs each check and
writes a report: `<out>/index.html`, with each check's `result.json` and pictures beside it. It exits 0 when every
check run passed, 1 when one failed, 2 when one could not run, so it can gate a build.

XPU2 holds itself to its documented gates ([ASYNC_RESULTS.md](ASYNC_RESULTS.md), "Quality gates"). Its lanes share
their random numbers, so a CPU-lane pixel and a GPU pixel follow the same path unless their arithmetic parts them: the
**device split (VER-3)** must agree within 0.0001 on every 8x8 block's mean. Against MoonRay XPU, the renderer XPU2
implements and falls back to, which draws other random numbers, XPU2 must **converge**: at 1024 samples a pixel no
pixel past 0.08 and no 8x8 block's mean past 0.015. Bit-for-bit agreement is the stricter level the kit also measures
(`--rule exact`). The checks below test the gates from four sides.

## The app, and the scenes

- **XPU2 Bench** (`python xpu2_bench_app.py`): `validate.py` and `benchmark.py` with a window, a page in the browser
  served on this machine alone (127.0.0.1, standard library only). It remembers its fields (`~/.xpu2_bench_app.json`),
  makes or opens a scene suite, runs the ticked checks on the ticked groups, and shows each result with its report.
  It reads files only from its output and suite folders.
- **The test scenes** (`python make_test_suite.py <folder> --moonray <MoonRay folder>`): about 200 MoonRay scenes in
  31 groups made from the repository's recipes: the benchmark's two (`prepare_large_sampling.py`) and the feature
  generators in `feature_tests/` that need nothing but the suite's own textures (made here: a colour checker, a grey
  pattern, a sky). Left out: VDB scenes (they need VDB files) and generators that build on scene folders kept outside
  the repository. Each scene keeps its own picture size (`--size scene`).

## Running it

```
python validate.py all --runtime <runtime-xpu2> --scene <scene.rdlb> [--scene <more.rdla>] --out <folder>
                       [--moonray <folder with moonray.exe>] [--spp 8] [--size 640x360] [--threads 0]
```

- `--runtime`: a built runtime (`moonray_xpu2.exe`, its libraries and GPU programs). The GPU programs must be
  compiled for it (`--compile`, or `moonray_xpu2.exe --compile-shaders`); their caches follow `OPTIX_CACHE_PATH` and
  `XPU2_SHADER_MARKS` from the environment.
- `--scene`: the scene's files in order, as the session takes them (a `.rdlb` is handed over in shared memory).
  validate.py adds its own settings last: the picture's size and a fixed number of samples a pixel for every pixel
  (no adaptive stop), so that every run renders the same work.
- Use the toolchain's Python (`toolchain/msys64/ucrt64/bin/python.exe`), not the Microsoft Store one: programs the
  Store's Python starts see their own private application data, and the session finds no compiled GPU programs.

## The checks

| Check | What it renders or reads | Passes when |
|---|---|---|
| `parity` | The same frame on the CPU lane alone, the GPU alone, and both | every 8x8 block mean within 0.0001 (VER-3); exact rule: identical value for value |
| `determinism` | Both lanes twice; the CPU lane at one thread and at all | each pair is identical |
| `reference` | XPU2 and MoonRay XPU (`--moonray`), at 1024 samples a pixel | no pixel past 0.08, no 8x8 block mean past 0.015; exact rule: identical at one thread |
| `flags` | The built code: `objdump -d` of `moonray_xpu2.exe` and `xpu2*.dll`; the GPU programs' PTX | no fused multiply-add and no approximate reciprocal in CPU code every processor runs |

Each comparison reports the values that are identical, the pixels that differ, the largest difference, the first
differing pixels (x, y from the top left) and a heat map (`heat-<a>-<b>.png`: black identical; dark red about 1e-7,
white 1 or more, on a log scale).

**Rules and diagnostics.** `--rule gates` (the default) applies the documented gates; `--rule exact` asks every value
to be the same. Either way each comparison also reports a z-test: each 16x16 block's mean luminance difference against
its standard error, past |z| 4.5 a bias, mapped in `bias-<a>-<b>.png` (red where the first is brighter, blue darker).
It is a diagnostic, not a gate: it takes the differences for independent noise, which XPU2's lanes are not (they share
their random numbers), so it let pass what VER-3 caught (below). The relative-MSE gate (no worse than XPU at 64 samples
against a 1024-sample XPU reference) is `feature_tests/feature_compare.py`'s, scene by scene, with its noise floor.

**`parity` and the split.** In `both`, the card may finish a quick frame before the CPU lane takes any of it. The run's
`cpu_rects` (the most work rectangles the CPU lane held at once) says whether it took part; at 0 the report notes that
the split was not exercised. Use a larger `--size` or more `--spp`.

**`flags` in detail.** A fused multiply-add (`vfmadd...`) rounds once where `a * b + c` rounds twice, so its last bit
can differ, and over a path's bounces a pixel visibly. XPU2's CPU code is built `-fno-fast-math -ffp-contract=off`
(and processors without FMA have none to use); its GPU code `--fmad=false`. The check reports per function:

- *CPU, code every processor runs*: any fused multiply-add or approximate reciprocal (`rcpps`, `rsqrtps`, which also
  give different answers on Intel and AMD processors) fails.
- *CPU, an instruction set's own variant* (a function named `..._avx2`, `..._avx512...`, one of several built side by
  side and chosen by the processor at run time): reported apart. Both lanes share its result on one machine, but the
  same scene can render differently on a machine that runs the variant.
- *GPU*: `fma.rn` and `.approx` instructions are counted per function, not failed. Built `--fmad=false`, every
  `fma.rn` is an explicit `fmaf()` or CUDA's own maths; the CPU lane must compute those functions alike, which the
  `parity` check is the test of.

## Findings, 28 November 2026

The first run of the kit, on the build of that day (RTX 3090, i7-4930K: AVX, no AVX2 or FMA):

- **flags**: no fused multiply-add in CPU code every processor runs. 1,862 in the texture compressor's AVX2 variants
  (Intel's ISPC BC1/BC3 compressor, `CompressBlocksBC*_ispc_avx2`), which an AVX2 processor would run: compressed
  textures, and so pictures, may differ between AVX and AVX2 machines. 314 approximate reciprocals in that
  compressor's SSE and AVX variants, which every machine runs: compressed textures may differ between Intel and AMD
  processors. 2 approximate reciprocals in XPU2's own tessellation (`polyTessellateHere`, `xpu2_geom.dll`):
  `build_geom.py` takes MoonRay's compile flags, `-ffast-math` among them, without the session's `-fno-fast-math`.
- **parity** on the dragon-and-sea scene, 640x360 x 16 samples (every frame finished). The GPU and both lanes are
  identical, but in `both` the CPU lane took no part (the card finished first), here and at every size tried: the split
  itself is untested, and why the scheduler gives the CPU lane nothing is open. The CPU lane against the GPU: 45,711 of
  230,400 pixels differ (19.8%), the largest 0.047.
  (An earlier run at 1280x720 x 64 showed 52%: its CPU frame had been stopped by the 900 s timeout, short of its
  samples, and compared all the same. validate.py now refuses a frame that did not finish.)
- **The cause found** (test-results/cpu-lane-simd): `differenceOfProducts` (`shade_material.h`) calls `fmaf` twice a
  shading hit. On a processor without FMA3 the C runtime (ucrtbase) computes it in software, slowly (232 ns a call,
  59% of the CPU lane's time) and **not correctly rounded** (753,117 wrong of 17.5 million, against `__float128`),
  while the GPU's `fma.rn` is exact. Fixed: an exact `fmaf` of XPU2's own (`exactFmaf`: product in double, sum rounded
  to odd, one rounding to float; 3.5 ns, 0 wrong).
- **After the fix**, the same check: the CPU lane against the GPU, **218 pixels differ (0.09%)**, and the CPU lane
  renders the frame in 45.6 s against 104.9 s (2.3x). **VER-3 still fails**, unchanged by the fix: 13 of 10,800 8x8
  block channels past 0.0001, the largest 0.00073. The 218 are single pixels scattered over the sea and the dragon,
  each a path that turned another way on a last bit: one such pixel moves its block's mean by its difference over 64.
  Their likely source is the rest of the maths the lanes take from different libraries (`sinf`, `expf`, `powf`...:
  Windows' on the CPU, CUDA's on the card): XPU2's own versions (RHIZOME.md section 7, step 3) would serve one machine
  as well as a swarm.
- **determinism**: passed: both lanes twice identical; the CPU lane at 1 thread and at 12 identical.
