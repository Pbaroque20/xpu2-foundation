# Third-party components

The plugin's original project code is licensed under the Apache License 2.0 (see `LICENSE` and `NOTICE`; up to release 0.5.7.1 it was MIT). It uses
Modo's installed `lx`, `lxifc`, `lxu`, `modo`, and PySide2 APIs. No Modo SDK or
Foundry binaries are included in the plugin ZIP.

MoonRay is a separate open-source project under Apache-2.0:
https://github.com/OpenMoonRay/openmoonray

For local testing, a community native Windows binary archive was downloaded from:
https://github.com/scrubjay/YUpBlender/releases/tag/v5.3-yup-alpha

Asset: `openmoonray_win64_runtime.zip`
Size: 456503125 bytes
Published SHA-256, verified against the downloaded file:
`863393434dee030218b7b9bd1ab5038b9af51309f33d00e90b67985da26302a2`

This historical community runtime is not included in the plugin distribution. It includes multiple
third-party dependencies and must retain their applicable license notices if
redistributed. No provenance or official support claim is made for the community
build. A checksum match verifies the downloaded release asset, not its correctness
or compatibility. It failed the real render test on this computer.

Thanks to scrubjay for publishing that community Windows build of MoonRay with YUpBlender; it helped the early
testing of this plugin. None of its code or files are part of the plugin or of its runtime, which is built from
the OpenMoonRay sources listed below.

The source-port patches reference OpenMoonRay files bearing Apache-2.0 notices;
those notices are retained. Upstream source checkouts and downloads are excluded
from the plugin package.

The independent source build additionally uses official ISPC v1.31.0 runtime
sources, whose BSD license is retained in `upstream/ispc-runtime/LICENSE.txt`,
log4cplus REL_2_1_2 and Random123 v1.14.0 with their source license files intact.
Pinned origins and checksums are recorded in `patches/native-windows/sources.json`.
MSYS2/UCRT64 compiler and library packages remain in `toolchain/msys64`, together
with their installed license files under the relevant `share/licenses` directories.
The compiler toolchain is not included in the kit ZIP. Runtime dependency DLLs are supplied in the separate runtime ZIP.
The development release packages the separately built native source-port outputs with staged dependencies and their license notices.

XPU development uses official NVIDIA CUDA 12.8 components and OptiX 7.6 headers.
Pinned archive checksums and the OptiX Git commit are in
`patches/native-windows/xpu-sources.json`. NVIDIA licenses remain in their local
component directories and staged XPU runtime `licenses` folder. They are not
relicensed under the plugin's license. No NVIDIA binaries are committed to this repo.

## Development release 0.3.40

The runtime release asset contains the staged `xpu-adaptive-buckets-0332` build,
not the historical community archive described above. Plugin source and the
geometry adapter are supplied separately in the kit asset. No Modo application,
SDK headers, CUDA toolkit, or NVIDIA driver is distributed.

The runtime ZIP retains CUDA/OptiX notices and includes collected upstream and
MSYS2 dependency license files under `runtime/licenses`. Dependency package
metadata and source locations are recorded under `runtime/provenance`; native
port source pins are also in `patches/native-windows/sources.json` in this repo.
Third-party components retain their own licenses; the plugin's Apache 2.0 license does
not relicense them. Bundled example assets retain their accompanying notices.

Release checksums identify the packaged files. They do not certify production
readiness or compatibility with a clean Windows installation.

## MoonLightIPR

MoonLightIPR, the GPU preview engine, is not third-party software: it was created by Raphael Tobar and is
released under this project's Apache License 2.0. It is not a DreamWorks Animation product and is not affiliated
with or endorsed by DreamWorks Animation. It runs on NVIDIA OptiX and CUDA, whose notices are above.

MoonLightIPR's velvet lobe reads two tables taken unchanged from OpenMoonRay (`moonlightipr/src/device/velvet_tables.h`),
Copyright 2023-2024 DreamWorks Animation LLC, under the Apache License 2.0; they keep that notice . See `moonlightipr/NOTICE.md`.

MoonLightIPR's kernel draws its samples from OpenQMC (https://github.com/AcademySoftwareFoundation/openqmc), an
Academy Software Foundation project, version 0.7.1: the headers of its Owen-scrambled Sobol sampler are kept
unchanged in `moonlightipr/third_party/openqmc` and compiled into `MoonLightIPRKernel.ptx`. Copyright Contributors
to the OpenQMC Project, under the Apache License 2.0, with NVIDIA's covenant not to assert patents; both texts ship
in the kit as `runtime/moonlightipr/licenses/OpenQMC-LICENSE.txt` and `OpenQMC-LICENSE-NVIDIA.txt`. Thanks to Framestore and
the OpenQMC contributors for it.

## ISPC Texture Compressor

XPU2's texture overflow mode, and MoonLightIPR's textures, are compressed with Intel's ISPC Texture Compressor (https://github.com/GameTechDev/ISPCTextureCompressor,
commit 79ddbc9; `upstream/ISPCTextureCompressor`, which Git ignores). `ispc_texcomp.cpp` and `kernel.ispc` are compiled unchanged into
`moonray_xpu2.exe` and `moonlightipr_session.exe`, and `xpu2/interactive/bc6h_core.h` is generated from the format's layouts in `kernel.ispc`.

Copyright 2017 Intel Corporation. MIT License: permission is hereby granted, free of charge, to any person obtaining a copy of this
software and associated documentation files, to deal in the Software without restriction, including without limitation the rights to use,
copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, subject to the copyright notice and this
permission notice being included in all copies or substantial portions of the Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY
OF ANY KIND. The whole text is in the kit, in `licenses/ISPCTextureCompressor-LICENSE.txt`.

## meshoptimizer

The realtime previews' mesh simplification uses meshoptimizer by Arseny Kapoulkine (zeux), version 0.22, under the MIT
License: https://github.com/zeux/meshoptimizer. Its simplifier, index generator and allocator (`allocator.cpp`,
`indexgenerator.cpp`, `simplifier.cpp`, with `meshoptimizer.h`) are compiled unchanged into the geometry adapter,
`bin/MoonRayGeometry.lx`, which `native-modo/simplify.cpp` (`MR_simplify`) calls, and into XPU2's preview session for its coarse first pass
(`xpu2/interactive/xpu2_meshopt.cc`, called by `coarse_geometry.h`). Its sources are not committed here
(`upstream/meshoptimizer`, from the v0.22 release, is ignored by Git). Its copyright and license notice ship with the kit
in `licenses/meshoptimizer-LICENSE.md`: Copyright (c) 2016-2024 Arseny Kapoulkine. Thanks to zeux for it.

## Ocean: Jerry Tessendorf's "Simulating Ocean Water"

The MoonShine graph's Ocean and Ocean Foam nodes are based on Jerry Tessendorf's research paper "Simulating Ocean
Water" (SIGGRAPH course notes, 2001, revised 2004): a Phillips spectrum of waves driven by the wind, summed by FFT into a
tile that repeats seamlessly, the crests made choppy by a sideways push, and the foam from where that push folds the
surface over (its Jacobian). The kit's implementation (`moonray_modo/ocean.py`, and `native-port/modo_ocean.cpp`,
shipped as `bin/modo_ocean.dll`) was written for this project from the paper and is under this project's Apache License 2.0;
it includes no code from the paper or from elsewhere. Credit and thanks to Jerry Tessendorf for the paper.

The cascades, the swell and the crest glow (the Ocean Crest node) are this project's own extensions, not part of the
paper. The crest glow was inspired by Alexander Alekseev's "Seascape" shader (2014,
https://www.shadertoy.com/view/Ms2SD1, CC BY-NC-SA 3.0), which brightens the water where the waves stand high; the kit
shares none of that shader's code. Credit and thanks to Alexander Alekseev for the idea.
