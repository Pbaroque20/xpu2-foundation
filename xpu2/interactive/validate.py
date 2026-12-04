# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Raphael Tobar
"""XPU2's validation kit: the checks an engineer runs to see that XPU2 renders what it must, each with a report.

    validate.py <check> --runtime <runtime-xpu2 folder> --scene <scene.rdla|.rdlb> [--scene ...] --out <folder> [options]

Checks (exit code 0: passed; 1: failed; 2: could not run):

  parity       The same frame on the CPU lane alone (XPU2_SESSION_MODE=0), the graphics card alone (1) and both (2).
               XPU2's lanes must agree bit for bit (rhea/DESIGN.md; xpu2-exact-parity): any differing value fails.
  determinism  The same frame twice on both lanes, and on the CPU lane at one thread and at all of them: identical.
  reference    XPU2 against MoonRay XPU (--moonray <folder with moonray.exe>), the renderer it implements and falls back
               to. At one thread (--threads 1, the default here) MoonRay is deterministic and must match; at more it
               varies run to run, so differences are reported, not failed (--strict to fail them).
  flags        The built code itself: no fused multiply-add on the CPU (vfmadd and its kin: rounding once, not twice,
               changes the last bit; XPU2's GPU code is built --fmad=false), no fast-math reciprocal approximations
               (vrcpps, vrsqrtps), and the GPU programs' fma instructions counted (explicit fmaf() only).
  all          Every check above that its options allow.

Each check writes <out>/<check>/result.json, its pictures (PNG heat maps of the differences, brightest = largest) and
<out>/index.html, a page of every check run into <out>.

Options: --spp N (samples a pixel, 8), --size WxH (640x360), --threads N (0: all), --env KEY=VALUE (to the session),
--compile (compile the runtime's GPU programs first: moonray_xpu2.exe --compile-shaders), --timeout s (900 a render).
The GPU programs' caches follow OPTIX_CACHE_PATH and XPU2_SHADER_MARKS from the environment, as the session does."""
import argparse
import html
import itertools
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import time
import zlib
from array import array
from pathlib import Path

HERE = Path(__file__).resolve().parent
HARNESS = HERE / 'session_harness.py'
FMA = re.compile(r'\bv?f(n)?m(add|sub)(132|213|231)?[sp][sd]\b|\bvfmaddsub|\bvfmsubadd')
APPROX = re.compile(r'\bv?(rcp|rsqrt)(ps|ss)\b')


# --- pictures -------------------------------------------------------------------------------------------------------

def read_pfm(path):
    """width, height, channels, values (rows bottom first, as PFM keeps them)."""
    data = Path(path).read_bytes()
    parts = data.split(b'\n', 3)
    channels = 3 if parts[0].strip() == b'PF' else 1
    w, h = map(int, parts[1].split())
    a = array('f')
    a.frombytes(parts[3][:w * h * channels * 4])
    if float(parts[2]) > 0:  # big-endian
        a.byteswap()
    return w, h, channels, a


def write_png(path, w, h, rgb):
    """rgb: bytes, rows top first."""
    rows = b''.join(b'\x00' + rgb[y * w * 3:(y + 1) * w * 3] for y in range(h))

    def chunk(kind, data):
        return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data) & 0xffffffff)
    Path(path).write_bytes(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0)) +
                           chunk(b'IDAT', zlib.compress(rows, 6)) + chunk(b'IEND', b''))


def compare(a, b, name_a, name_b, heat=None):
    """Two frames value by value: identical values, differing pixels, the largest difference and where the first
    differing pixels are (x, y from the top left); a heat map of each pixel's largest difference where asked."""
    wa, ha, ca, va = a
    wb, hb, cb, vb = b
    if (wa, ha, ca) != (wb, hb, cb):
        return {'a': name_a, 'b': name_b, 'error': 'sizes differ: %dx%dx%d against %dx%dx%d' % (wa, ha, ca, wb, hb, cb)}
    n = wa * ha
    same, worst, first, pixel = 0, 0.0, [], [0.0] * n
    for p in range(n):
        d = 0.0
        for c in range(ca):
            x, y = va[p * ca + c], vb[p * ca + c]
            if x == y or (x != x and y != y):  # equal, or both not a number
                same += 1
                continue
            diff = abs(x - y) if x == x and y == y else float('inf')
            d = max(d, diff)
        pixel[p] = d
        if d > 0:
            worst = max(worst, d)
            if len(first) < 10:
                first.append([p % wa, ha - 1 - p // wa, d])
    differing = sum(1 for d in pixel if d > 0)
    out = {'a': name_a, 'b': name_b, 'values': n * ca, 'identical_values': same, 'differing_pixels': differing,
           'largest_difference': worst, 'first_differing_pixels': first, 'identical': differing == 0}
    if heat and differing:
        # log scale: 1e-7 dark red to 1 or more white; identical black
        rgb = bytearray(n * 3)
        for p, d in enumerate(pixel):
            if d <= 0:
                continue
            t = 1.0 if d == float('inf') else min(1.0, max(0.0, (_log10(d) + 7.0) / 7.0))
            v = int(80 + 175 * t)
            q = (ha - 1 - p // wa) * wa + p % wa
            rgb[q * 3:q * 3 + 3] = bytes((v, int(255 * max(0.0, t - 0.5) * 2), int(255 * max(0.0, t - 0.8) * 5)))
        write_png(heat, wa, ha, bytes(rgb))
        out['heat_map'] = Path(heat).name
    if differing:
        out['blocks'] = block_means(a, b)
        out['statistical'] = statistical(a, b, picture=str(heat).replace('heat-', 'bias-') if heat else None)
    return out


# XPU2's documented gates (interactive/ASYNC_RESULTS.md, "Quality gates"): the device split (VER-3) agrees within
# 0.0001 on every 8x8 block's mean, each channel; against MoonRay XPU at 1024 samples, no pixel past 0.08 and no 8x8
# block's mean past 0.015.
VER3_BLOCK = 1e-4
CONVERGED_PIXEL, CONVERGED_BLOCK, CONVERGED_SPP = 0.08, 0.015, 1024


def block_means(a, b, block=8, limit=VER3_BLOCK):
    """The largest difference of an 8x8 block's mean (each channel) and how many block channels are past limit."""
    wa, ha, ca, va = a
    vb = b[3]
    worst, over, n = 0.0, 0, 0
    for j in range(0, ha, block):
        for i in range(0, wa, block):
            for ch in range(ca):
                s, k = 0.0, 0
                for y in range(j, min(ha, j + block)):
                    row = y * wa
                    for x in range(i, min(wa, i + block)):
                        p = (row + x) * ca + ch
                        d = va[p] - vb[p]
                        if d == d:
                            s += d
                            k += 1
                if k:
                    m = abs(s / k)
                    worst = max(worst, m)
                    over += m > limit
                    n += 1
    return {'block': block, 'block_channels': n, 'largest_block_mean_difference': worst, 'over_ver3': over}


def statistical(a, b, block=16, limit=4.5, picture=None):
    """Whether two frames differ only by noise: each block x block square's mean luminance difference against its
    standard error (z). A lane whose paths part from the other's at a rounding gets other noise, not other light: its
    blocks' z stay small. One that is brighter or darker somewhere (a bias) shows there. |z| over limit (4.5: a few
    thousand blocks would see 3 by chance) fails. A map where asked: red a block brighter in a, blue darker."""
    import math
    wa, ha, ca, va = a
    _, _, _, vb = b
    lum = (lambda v, p: 0.2126 * v[p * 3] + 0.7152 * v[p * 3 + 1] + 0.0722 * v[p * 3 + 2]) if ca == 3 else (lambda v, p: v[p])
    bx, by = (wa + block - 1) // block, (ha + block - 1) // block
    zs, worst, flagged, total_d, total_n = [], 0.0, 0, 0.0, 0
    for j in range(by):
        for i in range(bx):
            ds = []
            for y in range(j * block, min(ha, (j + 1) * block)):
                for x in range(i * block, min(wa, (i + 1) * block)):
                    p = y * wa + x
                    d = lum(va, p) - lum(vb, p)
                    if d == d and abs(d) != float('inf'):
                        ds.append(d)
            n = len(ds)
            if n < 2:
                zs.append(0.0)
                continue
            mean = sum(ds) / n
            var = sum((d - mean) ** 2 for d in ds) / (n - 1)
            z = 0.0 if var == 0 else mean / math.sqrt(var / n)
            zs.append(z)
            total_d += sum(ds)
            total_n += n
            worst = max(worst, abs(z))
            flagged += abs(z) > limit
    out = {'block': block, 'blocks': len(zs), 'z_limit': limit, 'blocks_over_limit': flagged, 'largest_z': round(worst, 2),
           'mean_difference': total_d / total_n if total_n else 0.0, 'imperceptible': flagged == 0}
    if picture:
        rgb = bytearray(wa * ha * 3)
        for y in range(ha):
            for x in range(wa):
                z = zs[(((ha - 1 - y) // block) * bx) + x // block]  # PFM rows bottom first; the PNG top first
                t = min(1.0, abs(z) / limit)
                v = int(255 * t)
                rgb[(y * wa + x) * 3:(y * wa + x) * 3 + 3] = bytes((v, 0, 0) if z > 0 else (0, 0, v))
        write_png(picture, wa, ha, bytes(rgb))
        out['bias_map'] = Path(picture).name
    return out


def _log10(x):
    import math
    return math.log10(x) if x > 0 else -30.0


def preview(src, dst):
    """A frame's own picture as PNG (exposure 1, sRGB-ish gamma), rows top first."""
    w, h, c, v = src
    rgb = bytearray(w * h * 3)
    for y in range(h):
        for x in range(w):
            p = (h - 1 - y) * w + x
            for k in range(3):
                s = v[p * c + (k if c == 3 else 0)]
                s = 0.0 if s != s else max(0.0, min(1.0, s))
                rgb[(y * w + x) * 3 + k] = int(255 * s ** (1 / 2.2))
    write_png(dst, w, h, bytes(rgb))


# --- rendering ------------------------------------------------------------------------------------------------------

def settings(folder, a):
    """XPU2's own settings for a check's frame: the picture's size, and its samples (the session's sampler control:
    every pixel the same samples, no adaptive stop), so that every run renders the same work."""
    path = folder / 'validate-settings.rdla'
    # The picture's size: given, or the scene's own (--size scene: a test suite's scenes keep theirs).
    size = '' if a.size is None else '["image_width"] = %d, ["image_height"] = %d, ' % tuple(a.size)
    # MoonRay's pixel_samples is a side of the pixel's square of samples (8: 64 a pixel; the generator's grid-8 and
    # grid-32); XPU2's sampler control takes the count. The count is rounded to a square for MoonRay.
    side = max(1, int(round(a.spp ** 0.5)))
    path.write_text('SceneVariables { %s["enable_dof"] = false, ["pixel_samples"] = %d }\n'
                    'UserData("/modo/xpu2/generations") {\n  ["float_key"] = "xpu2_generations",\n'
                    '  ["float_values_0"] = {2, 1, %d, 1, 0, 0, 0, 1, 1},\n}\n' % (size, side, side * side),
                    encoding='utf-8')
    return path


def render(a, folder, exe, env, threads=None, mode='xpu'):
    """One frame by the kit's session protocol (session_harness.py); its frame and report. None where it did not render."""
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    args = [sys.executable, str(HARNESS), '--exe', str(exe), '--output', str(folder), '--timeout', str(a.timeout), '--mode', mode]
    if any(s.suffix.lower() == '.rdlb' for s in a.scene):
        args.append('--memory-binary')
    for s in list(a.scene) + [settings(folder, a)]:
        args += ['--scene', str(s)]
    for k, v in env.items():
        args += ['--env', '%s=%s' % (k, v)]
    t = a.threads if threads is None else threads
    if t:
        args += ['--threads', str(t)]
    began = time.perf_counter()
    r = subprocess.run(args, capture_output=True, text=True, timeout=a.timeout + 120)
    (folder / 'harness.log').write_text(r.stdout + '\n' + r.stderr, encoding='utf-8', errors='replace')
    report = {}
    if (folder / 'report.json').is_file():
        report = json.loads((folder / 'report.json').read_text(encoding='utf-8'))
    frames = sorted(folder.glob('frame-*.pfm'), key=lambda p: [int(t) if t.isdigit() else t for t in re.split(r'(\d+)', p.name)])
    frames = [f for f in frames if re.fullmatch(r'frame-\d+\.pfm', f.name)]
    info = {'folder': str(folder), 'seconds': round(time.perf_counter() - began, 1), 'exit_code': r.returncode,
            'fallback': report.get('fallback'), 'tiles': report.get('tiles'),
            # the CPU lane's share: the most work rectangles it took at once (0: it took no part)
            'cpu_rects': report.get('worker_rects_max')}
    # A frame stopped before its end (the timeout) has fewer samples than asked: never compared as if finished.
    finished = any(kind == 'DONE' for _, kind, _ in report.get('events', []))
    if not frames or r.returncode != 0 or report.get('fallback') or not finished:
        info['error'] = report.get('fallback') or ('no frame' if not frames else 'exit code %d' % r.returncode if r.returncode
                                                  else 'the frame did not finish within %d s (--timeout)' % a.timeout)
        return None, info
    frame = read_pfm(frames[-1])
    preview(frame, folder / 'frame.png')
    return frame, info


def xpu2_env(a, mode):
    env = {'XPU2_SESSION_RT_ENGINE': 'xpu2', 'XPU2_SESSION_MODE': str(mode)}
    for kv in a.env:
        k, _, v = kv.partition('=')
        env[k] = v
    return env


# --- checks ---------------------------------------------------------------------------------------------------------

def check_parity(a, out):
    exe = a.runtime / 'moonray_xpu2.exe'
    lanes = {'cpu': 0, 'gpu': 1, 'both': 2}
    frames, runs = {}, {}
    for name, mode in lanes.items():
        frames[name], runs[name] = render(a, out / name, exe, xpu2_env(a, mode))
    pairs = [compare(frames[x], frames[y], x, y, out / ('heat-%s-%s.png' % (x, y)))
             for x, y in itertools.combinations(lanes, 2) if frames[x] and frames[y]]
    missing = [n for n in lanes if not frames[n]]
    # The documented gate (VER-3): the lanes share their random numbers, so where they part it is their arithmetic,
    # not noise; every 8x8 block's mean within 0.0001. The exact rule: every value.
    agree = (lambda p: p.get('identical') or p.get('blocks', {}).get('largest_block_mean_difference', 1) <= VER3_BLOCK) \
        if a.rule == 'gates' else (lambda p: p.get('identical'))
    passed = not missing and all(agree(p) for p in pairs)
    note = None
    if frames['both'] and not runs['both'].get('cpu_rects'):
        # A quick frame is the graphics card's alone: the split between the lanes was not tried.
        note = ('the CPU lane took no part in "both" (the card finished first): the split was not exercised; '
                'try a larger --size or more --spp')
    return {'check': 'parity', 'rule': a.rule, 'passed': passed, 'could_not_run': missing, 'runs': runs, 'comparisons': pairs,
            'note': note}


def check_determinism(a, out):
    exe = a.runtime / 'moonray_xpu2.exe'
    runs, pairs = {}, []
    f1, runs['both-1'] = render(a, out / 'both-1', exe, xpu2_env(a, 2))
    f2, runs['both-2'] = render(a, out / 'both-2', exe, xpu2_env(a, 2))
    if f1 and f2:
        pairs.append(compare(f1, f2, 'both-1', 'both-2', out / 'heat-both.png'))
    c1, runs['cpu-1-thread'] = render(a, out / 'cpu-1-thread', exe, xpu2_env(a, 0), threads=1)
    cn, runs['cpu-all-threads'] = render(a, out / 'cpu-all-threads', exe, xpu2_env(a, 0), threads=0)
    if c1 and cn:
        pairs.append(compare(c1, cn, 'cpu-1-thread', 'cpu-all-threads', out / 'heat-threads.png'))
    missing = [k for k, v in runs.items() if v.get('error')]
    return {'check': 'determinism', 'passed': not missing and all(p.get('identical') for p in pairs), 'could_not_run': missing,
            'runs': runs, 'comparisons': pairs}


def check_reference(a, out):
    if not a.moonray:
        return {'check': 'reference', 'passed': None, 'skipped': 'no --moonray folder (MoonRay XPU, moonray.exe)'}
    threads = a.threads or 1
    if a.rule == 'gates':
        # The documented convergence gate is set at 1024 samples a pixel: both rendered so (at any thread count).
        import copy
        a = copy.copy(a)
        a.spp, threads = max(a.spp, CONVERGED_SPP), a.threads
    x, rx = render(a, out / 'xpu2', a.runtime / 'moonray_xpu2.exe', xpu2_env(a, 2), threads=threads)
    m, rm = render(a, out / 'moonray-xpu', Path(a.moonray) / 'moonray.exe', {}, threads=threads, mode='xpu')
    result = {'check': 'reference', 'threads': threads, 'spp': a.spp, 'runs': {'xpu2': rx, 'moonray-xpu': rm}}
    if not (x and m):
        return dict(result, passed=False, could_not_run=[k for k, v in result['runs'].items() if v.get('error')])
    c = compare(x, m, 'xpu2', 'moonray-xpu', out / 'heat-reference.png')
    if a.rule == 'gates':
        pixel = c.get('largest_difference', 0.0)
        block = c.get('blocks', {}).get('largest_block_mean_difference', 0.0)
        result.update(comparisons=[c], passed=bool(c.get('identical') or (pixel <= CONVERGED_PIXEL and block <= CONVERGED_BLOCK)),
                      gate={'pixel': [pixel, CONVERGED_PIXEL], 'block_mean': [block, CONVERGED_BLOCK]},
                      note='The relative-MSE gate (no worse than XPU at 64 samples against a 1024-sample XPU reference) is '
                           'not run here: feature_tests/feature_compare.py measures error against MoonRay with its noise floor.')
        return result
    strict = a.strict or threads == 1
    result.update(comparisons=[c], passed=c.get('identical') if strict else True,
                  note=None if strict else 'MoonRay XPU varies run to run above one thread: differences reported, not failed')
    return result


def check_flags(a, out):
    objdump = shutil.which('objdump') or str(Path(sys.executable).parent / 'objdump.exe')
    cpu = []
    for f in sorted(a.runtime.glob('*')):
        if not (f.name.lower() == 'moonray_xpu2.exe' or re.match(r'xpu2.*\.dll$', f.name.lower())):
            continue
        r = subprocess.run([objdump, '-d', '--no-show-raw-insn', str(f)], capture_output=True, text=True, errors='replace')
        if r.returncode != 0:
            cpu.append({'file': f.name, 'error': (r.stderr or '')[-300:]})
            continue
        # Per function. A function of an instruction set's own variant (ISPC's and others' _avx2, _avx512... built
        # beside the others, one chosen by the processor at run time) runs only on processors with it: counted apart,
        # as a difference between machines, not between XPU2's lanes on one machine.
        per = {}
        function = ''
        for line in r.stdout.splitlines():
            m = re.match(r'^[0-9a-f]+ <(.+)>:$', line)
            if m:
                function = m.group(1)
                continue
            kind = 'fma' if FMA.search(line) else 'approx' if APPROX.search(line) else None
            if kind:
                per.setdefault(function, {'fma': 0, 'approx': 0})[kind] += 1
        variant = re.compile(r'_(avx2|avx512\w*|avx2vnni|skx|knl)\b|_avx2_|avx512', re.I)
        everywhere = {k: v for k, v in per.items() if not variant.search(k)}
        some = {k: v for k, v in per.items() if variant.search(k)}
        top = lambda d, key: [[k, v[key]] for k, v in sorted(d.items(), key=lambda kv: -kv[1][key]) if v[key]][:15]
        cpu.append({'file': f.name,
                    'fma_instructions': sum(v['fma'] for v in everywhere.values()),
                    'approximate_reciprocals': sum(v['approx'] for v in everywhere.values()),
                    'fma_in': top(everywhere, 'fma'), 'approximate_in': top(everywhere, 'approx'),
                    'variant_fma_instructions': sum(v['fma'] for v in some.values()),
                    'variant_approximate_reciprocals': sum(v['approx'] for v in some.values()),
                    'variant_fma_in': top(some, 'fma')})
    gpu = []
    for f in sorted(a.runtime.rglob('*.ptx')):
        text = f.read_text(encoding='utf-8', errors='replace')
        # Per function (.func / .entry): which of XPU2's own functions (or CUDA's maths within them) hold them.
        per, function = {}, '(top level)'
        for line in text.splitlines():
            m = re.match(r'^\s*(?:\.visible\s+|\.weak\s+)?\.(?:func|entry)\s+(?:\([^)]*\)\s*)?([\w$]+)', line)
            if m:
                function = m.group(1)
            for kind, pattern in (('fma', r'\bfma\.rn\.f(32|64)\b'), ('approx', r'\.approx\.')):
                if re.search(pattern, line):
                    per.setdefault(function, {'fma': 0, 'approx': 0})[kind] += 1
        top = lambda key: [[k, v[key]] for k, v in sorted(per.items(), key=lambda kv: -kv[1][key]) if v[key]][:10]
        gpu.append({'file': str(f.relative_to(a.runtime)), 'fma_rn': sum(v['fma'] for v in per.values()),
                    'approx': sum(v['approx'] for v in per.values()), 'fma_in': top('fma'), 'approx_in': top('approx')})
    passed = all(c.get('fma_instructions', 1) == 0 and c.get('approximate_reciprocals', 1) == 0 for c in cpu) and bool(cpu)
    return {'check': 'flags', 'passed': passed, 'cpu': cpu, 'gpu': gpu,
            'note': 'CPU: a fused multiply-add or approximate reciprocal in code every processor runs fails; in an '
                    "instruction set's own variant (_avx2...) it is reported: the same scene may differ between machines. "
                    'GPU: counted per function only; XPU2 is built --fmad=false, so each fma.rn is an explicit fmaf() or '
                    "CUDA's own maths, which the CPU lane must compute alike."}


CHECKS = {'parity': check_parity, 'determinism': check_determinism, 'reference': check_reference, 'flags': check_flags}


# --- the page -------------------------------------------------------------------------------------------------------

def page(out):
    rows = []
    for name in CHECKS:
        f = out / name / 'result.json'
        if not f.is_file():
            continue
        r = json.loads(f.read_text(encoding='utf-8'))
        state = 'skipped' if r.get('passed') is None else ('passed' if r['passed'] else 'FAILED')
        body = []
        for c in r.get('comparisons', []):
            line = '%s vs %s: ' % (c['a'], c['b'])
            if 'error' in c:
                line += c['error']
            else:
                line += 'identical' if c['identical'] else ('%d pixels differ, largest difference %.3g, first at %s' %
                                                           (c['differing_pixels'], c['largest_difference'],
                                                            ', '.join('(%d, %d)' % (p[0], p[1]) for p in c['first_differing_pixels'][:3])))
            st = c.get('statistical')
            if st:
                line += ('; statistically: %s (%d of %d %dx%d blocks over |z| %.1f, largest |z| %.2f, mean difference %.3g)' % (
                    'imperceptible' if st['imperceptible'] else 'BIASED', st['blocks_over_limit'], st['blocks'], st['block'],
                    st['block'], st['z_limit'], st['largest_z'], st['mean_difference']))
            img = ('<br><img src="%s/%s" alt="heat map">' % (name, c['heat_map'])) if c.get('heat_map') else ''
            if st and st.get('bias_map'):
                img += ' <img src="%s/%s" alt="bias map">' % (name, st['bias_map'])
            body.append('<li>%s%s</li>' % (html.escape(line), img))
        for c in r.get('cpu', []):
            body.append('<li>%s: %s fused multiply-adds, %s approximate reciprocals%s</li>' % (
                html.escape(c['file']), c.get('fma_instructions', '?'), c.get('approximate_reciprocals', '?'),
                (' (in %s)' % html.escape(', '.join(c['fma_in'][:5]))) if c.get('fma_in') else ''))
        for c in r.get('gpu', []):
            body.append('<li>%s: %d fma.rn, %d .approx (GPU, counted)</li>' % (html.escape(c['file']), c['fma_rn'], c['approx']))
        for k in ('could_not_run', 'skipped', 'note'):
            if r.get(k):
                body.append('<li><em>%s: %s</em></li>' % (k.replace('_', ' '), html.escape(str(r[k]))))
        rows.append('<section><h2>%s: <span class="%s">%s</span></h2><ul>%s</ul></section>' % (
            name, state.lower(), state, ''.join(body)))
    (out / 'index.html').write_text(
        '<!doctype html><meta charset="utf-8"><title>XPU2 validation</title><style>body{font:14px system-ui;margin:24px;'
        'max-width:960px}img{max-width:100%;image-rendering:pixelated;border:1px solid #888}.passed{color:#1a7f37}'
        '.failed{color:#cf222e}.skipped{color:#888}</style><h1>XPU2 validation</h1><p>' + html.escape(time.strftime('%Y-%m-%d %H:%M')) +
        '</p>' + ''.join(rows), encoding='utf-8')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    p.add_argument('check', choices=list(CHECKS) + ['all'])
    p.add_argument('--runtime', type=Path, required=True, help='the runtime-xpu2 folder (moonray_xpu2.exe)')
    p.add_argument('--scene', type=Path, action='append', default=[], help='scene files, in order (not needed for flags)')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--moonray', type=Path, help='a folder with MoonRay XPU (moonray.exe): the reference check')
    p.add_argument('--spp', type=int, default=8)
    p.add_argument('--size', default='640x360', help="WxH, or 'scene': the scene's own")
    p.add_argument('--threads', type=int, default=0)
    p.add_argument('--env', action='append', default=[])
    p.add_argument('--strict', action='store_true', help='reference: fail differences at any thread count')
    p.add_argument('--rule', choices=('gates', 'exact'), default='gates',
                   help="parity and reference: gates (the default: XPU2's documented gates, ASYNC_RESULTS.md: the lanes' "
                        '8x8 block means within 0.0001; against MoonRay XPU at 1024 samples, pixels within 0.08 and 8x8 '
                        'block means within 0.015) or exact (every value the same). The z-test and bias map are reported '
                        'as diagnostics either way.')
    p.add_argument('--compile', action='store_true', help='compile the GPU programs first')
    p.add_argument('--timeout', type=float, default=900)
    a = p.parse_args(argv)
    a.size = None if a.size.lower() == 'scene' else tuple(int(v) for v in a.size.lower().split('x'))
    a.runtime = a.runtime.resolve()
    if not (a.runtime / 'moonray_xpu2.exe').is_file():
        p.error('no moonray_xpu2.exe in %s' % a.runtime)
    a.out.mkdir(parents=True, exist_ok=True)
    names = list(CHECKS) if a.check == 'all' else [a.check]
    if any(n != 'flags' for n in names) and not a.scene:
        p.error('--scene is needed for %s' % ', '.join(n for n in names if n != 'flags'))
    if a.compile:
        env = dict(os.environ, RDL2_DSO_PATH=str(a.runtime), PATH=str(a.runtime) + os.pathsep + os.environ.get('PATH', ''))
        r = subprocess.run([str(a.runtime / 'moonray_xpu2.exe'), '--compile-shaders'], env=env, capture_output=True, text=True)
        (a.out / 'compile.log').write_text(r.stdout + r.stderr, encoding='utf-8', errors='replace')
        if r.returncode != 0:
            print('GPU programs did not compile: see', a.out / 'compile.log')
            return 2
    worst = 0
    for n in names:
        folder = a.out / n
        folder.mkdir(exist_ok=True)
        print('%s ...' % n, flush=True)
        r = CHECKS[n](a, folder)
        (folder / 'result.json').write_text(json.dumps(r, indent=1), encoding='utf-8')
        state = 'skipped' if r.get('passed') is None else ('passed' if r['passed'] else 'FAILED')
        print('%s: %s' % (n, state), flush=True)
        if r.get('passed') is False:
            worst = max(worst, 2 if r.get('could_not_run') and not r.get('comparisons') else 1)
        page(a.out)
    print('report:', a.out / 'index.html')
    return worst


if __name__ == '__main__':
    sys.exit(main())
