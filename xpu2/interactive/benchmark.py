# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Raphael Tobar
"""XPU2's benchmark: MoonRay XPU and XPU2 on the same scenes, on this machine, timed and held to XPU2's quality gates.

    benchmark.py --runtime <runtime-xpu2 folder> --moonray <folder with moonray.exe> --out <folder>
                 [--scenes gallery-dense workshop-detail] [--scene file.rdla ...] [--threads 12 1]
                 [--spp 64] [--ref-spp 1024] [--repeats 3] [--warmups 1]

The scenes: by default the published benchmark's two (ASYNC_RESULTS.md: gallery-dense, workshop-detail), made here by
their generator (prepare_large_sampling.py: geometry and textures from a fixed recipe, so every machine renders the
same scene); or any scene files given with --scene, in the order the session takes them.

Each renderer runs through the same session protocol the host uses (session_harness.py): MoonRay XPU (moonray.exe,
--mode xpu) and XPU2 (moonray_xpu2.exe, both lanes). A frame's time is from the scene applied to the frame done: its
preparation and its rendering, what someone waits for once the scene is loaded. Each case renders --warmups untimed,
then --repeats timed; the median is reported, with the spread.

A timing counts only if its images pass XPU2's documented gates (ASYNC_RESULTS.md, "Quality gates"):
  - quality: at --spp, XPU2's relative MSE against MoonRay XPU's --ref-spp image is at or below MoonRay XPU's own at
    --spp (relative MSE: the sum of squared RGB errors over the sum of the reference's squared RGB);
  - convergence: at --ref-spp, XPU2 against MoonRay XPU: no pixel past 0.08, no 8x8 block mean past 0.015.

It writes <out>/benchmark.json and <out>/index.html: the machine, each case's times and speed-up, the gates, and the
pictures. Exit code 0: every case timed and passed; 1: a gate failed; 2: a case could not run."""
import argparse
import html
import json
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import validate as v  # noqa: E402


def machine():
    """The processor, its cores, the graphics cards and the system, for the report."""
    info = {'system': platform.platform(), 'python': platform.python_version()}
    try:
        r = subprocess.run(['powershell', '-NoProfile', '-Command',
                            '(Get-CimInstance Win32_Processor | Select-Object -First 1 Name,NumberOfCores,NumberOfLogicalProcessors | ConvertTo-Json)'],
                           capture_output=True, text=True, timeout=60)
        p = json.loads(r.stdout)
        info['processor'] = '%s, %d cores, %d threads' % (p['Name'].strip(), p['NumberOfCores'], p['NumberOfLogicalProcessors'])
    except Exception:
        info['processor'] = platform.processor()
    try:
        r = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total,driver_version', '--format=csv,noheader'],
                           capture_output=True, text=True, timeout=60)
        info['graphics'] = [l.strip() for l in r.stdout.splitlines() if l.strip()]
    except Exception:
        info['graphics'] = []
    return info


def make_scenes(names, moonray, out):
    """The published benchmark's scenes by their generator: each an input.rdla and its textures (made by MoonRay's
    oiiotool from the generator's own patterns)."""
    import prepare_large_sampling as gen
    made = {}
    for name in names:
        config = gen.CASES[name]
        d = out / 'scenes' / name
        assets = d / 'textures'
        assets.mkdir(parents=True, exist_ok=True)
        paths = []
        for i in range(8):
            size = 1024 if config['fine_panels'] and i >= 6 else 512
            pfm, tx = assets / ('map%d.pfm' % i), assets / ('map%d.tx' % i)
            if not tx.is_file():
                gen.texture(pfm, size, i)
                r = subprocess.run([str(moonray / 'oiiotool.exe'), str(pfm), '-d', 'float', '--otex', str(tx)],
                                   capture_output=True, text=True, cwd=str(assets),
                                   env=dict(__import__('os').environ, PATH=str(moonray) + ';' + __import__('os').environ.get('PATH', '')))
                if r.returncode != 0:
                    raise RuntimeError('oiiotool failed for %s: %s' % (tx, r.stderr[-400:]))
            paths.append(tx)
        text, _ = gen.scene(config, paths)
        (d / 'input.rdla').write_text(text, encoding='utf-8')
        made[name] = {'scenes': [d / 'input.rdla'], 'size': (config['width'], config['height'])}
    return made


def frame_time(info):
    """A frame's time from the session's events: from the scene applied to the frame done."""
    report = json.loads((Path(info['folder']) / 'report.json').read_text(encoding='utf-8'))
    applied = [t for t, kind, g in report['events'] if kind == 'APPLIED']
    done = [t for t, kind, g in report['events'] if kind == 'DONE']
    return round(done[-1] - applied[0], 3) if applied and done else None


def rel_mse(img, ref):
    _, _, c, a = img
    b = ref[3]
    num = den = 0.0
    for i in range(len(b)):
        if c == 4 and i % 4 == 3:
            continue
        x, r = a[i], b[i]
        if x == x and r == r:
            num += (x - r) ** 2
            den += r * r
    return num / den if den else float('inf')


class Args:
    """validate.render's options for one renderer's run."""

    def __init__(self, a, scenes, size, spp, threads):
        self.scene, self.size, self.spp, self.threads = scenes, size, spp, threads
        self.timeout, self.env = a.timeout, []


def run(a, case, renderer, spp, threads, folder):
    o = Args(a, case['scenes'], case['size'], spp, threads)
    if renderer == 'xpu2':
        return v.render(o, folder, a.runtime / 'moonray_xpu2.exe', v.xpu2_env(o, 2))
    return v.render(o, folder, a.moonray / 'moonray.exe', {}, mode='xpu')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    p.add_argument('--runtime', type=Path, required=True, help='the runtime-xpu2 folder (moonray_xpu2.exe)')
    p.add_argument('--moonray', type=Path, required=True, help="MoonRay XPU's folder (moonray.exe, oiiotool.exe)")
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--scenes', nargs='+', default=['gallery-dense', 'workshop-detail'])
    p.add_argument('--scene', type=Path, action='append', default=[], help='your own scene instead (its files, in order)')
    p.add_argument('--size', default='640x360', help="WxH for --scene, or 'scene': the scene's own")
    p.add_argument('--threads', type=int, nargs='+', default=[12, 1])
    p.add_argument('--spp', type=int, default=64)
    p.add_argument('--ref-spp', type=int, default=1024)
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--warmups', type=int, default=1)
    p.add_argument('--timeout', type=float, default=3600)
    a = p.parse_args(argv)
    a.runtime, a.moonray = a.runtime.resolve(), a.moonray.resolve()
    a.out.mkdir(parents=True, exist_ok=True)
    for f in (a.runtime / 'moonray_xpu2.exe', a.moonray / 'moonray.exe'):
        if not f.is_file():
            p.error('missing %s' % f)
    if a.scene:
        size = None if a.size.lower() == 'scene' else tuple(int(x) for x in (a.size or '640x360').lower().split('x'))
        cases = {a.scene[0].stem: {'scenes': [s.resolve() for s in a.scene], 'size': size}}
    else:
        cases = make_scenes(a.scenes, a.moonray, a.out)
    result = {'machine': machine(), 'started': time.strftime('%Y-%m-%d %H:%M'), 'spp': a.spp, 'ref_spp': a.ref_spp,
              'repeats': a.repeats, 'warmups': a.warmups, 'cases': {}}
    worst = 0
    for name, case in cases.items():
        r = result['cases'][name] = {'size': list(case['size']) if case['size'] else 'scene', 'threads': {}}
        base = a.out / 'runs' / name
        print('%s: reference (MoonRay XPU, %d samples)' % (name, a.ref_spp), flush=True)
        ref, ref_info = run(a, case, 'moonray', a.ref_spp, 0, base / 'reference-moonray')
        x_ref, x_ref_info = run(a, case, 'xpu2', a.ref_spp, 0, base / 'reference-xpu2')
        if not (ref and x_ref):
            r['error'] = ref_info.get('error') or x_ref_info.get('error')
            worst = 2
            continue
        c = v.compare(x_ref, ref, 'xpu2', 'moonray', base / 'heat-converged.png')
        pixel = c.get('largest_difference', 0.0)
        block = c.get('blocks', {}).get('largest_block_mean_difference', 0.0)
        r['convergence'] = {'largest_pixel': pixel, 'pixel_limit': v.CONVERGED_PIXEL, 'largest_block_mean': block,
                            'block_limit': v.CONVERGED_BLOCK, 'passed': c.get('identical') or (pixel <= v.CONVERGED_PIXEL and block <= v.CONVERGED_BLOCK)}
        for threads in a.threads:
            t = r['threads'][str(threads)] = {}
            errors = {}
            for renderer in ('moonray', 'xpu2'):
                times, last = [], None
                for k in range(a.warmups + a.repeats):
                    label = '%s-t%d-%s%d' % (renderer, threads, 'warm' if k < a.warmups else 'run', k)
                    print('%s: %s' % (name, label), flush=True)
                    img, info = run(a, case, renderer, a.spp, threads, base / label)
                    if not img:
                        t[renderer] = {'error': info.get('error')}
                        break
                    if k >= a.warmups:
                        times.append(frame_time(info))
                    last = img
                if last is None:
                    worst = 2
                    continue
                errors[renderer] = rel_mse(last, ref)
                good = [x for x in times if x is not None]
                t[renderer] = {'seconds': good, 'median': statistics.median(good) if good else None,
                               'spread': (max(good) - min(good)) / statistics.median(good) if len(good) > 1 else 0.0,
                               'rel_mse': errors[renderer]}
            if 'moonray' in errors and 'xpu2' in errors:
                t['quality_passed'] = errors['xpu2'] <= errors['moonray']
                mx, mm = t['xpu2'].get('median'), t['moonray'].get('median')
                if mx and mm:
                    t['xpu2_shorter'] = 1.0 - mx / mm
                    t['speedup'] = mm / mx
        passed = r['convergence']['passed'] and all(t.get('quality_passed') for t in r['threads'].values())
        r['passed'] = passed
        if not passed:
            worst = max(worst, 1)
        (a.out / 'benchmark.json').write_text(json.dumps(result, indent=1, default=str), encoding='utf-8')
        page(a.out, result)
    (a.out / 'benchmark.json').write_text(json.dumps(result, indent=1, default=str), encoding='utf-8')
    page(a.out, result)
    print('report:', a.out / 'index.html')
    return worst


def page(out, result):
    m = result['machine']
    rows = []
    for name, r in result['cases'].items():
        if r.get('error'):
            rows.append('<tr><td>%s</td><td colspan="7">could not run: %s</td></tr>' % (html.escape(name), html.escape(str(r['error']))))
            continue
        for threads, t in r['threads'].items():
            mo, xo = t.get('moonray', {}), t.get('xpu2', {})
            f = lambda s: ('%.3f s' % s) if s else '-'
            rows.append('<tr><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td></tr>' % (
                html.escape(name), threads, f(mo.get('median')), f(xo.get('median')),
                ('%.1f%%' % (100 * t['xpu2_shorter'])) if 'xpu2_shorter' in t else '-',
                ('%.2fx' % t['speedup']) if 'speedup' in t else '-',
                ('%.5f / %.5f' % (xo.get('rel_mse', 0), mo.get('rel_mse', 0))) if 'rel_mse' in xo and 'rel_mse' in mo else '-',
                '<span class="%s">%s</span>' % (('passed', 'passed') if t.get('quality_passed') else ('failed', 'FAILED'))))
    conv = ''.join('<li>%s: largest pixel %.4f (limit %.2f), largest 8x8 block mean %.4f (limit %.3f): <span class="%s">%s</span></li>' % (
        html.escape(n), r['convergence']['largest_pixel'], r['convergence']['pixel_limit'], r['convergence']['largest_block_mean'],
        r['convergence']['block_limit'], 'passed' if r['convergence']['passed'] else 'failed',
        'passed' if r['convergence']['passed'] else 'FAILED') for n, r in result['cases'].items() if 'convergence' in r)
    (out / 'index.html').write_text(
        '<!doctype html><meta charset="utf-8"><title>XPU2 benchmark</title><style>body{font:14px system-ui;margin:24px;max-width:1000px}'
        'table{border-collapse:collapse}td,th{border-bottom:1px solid #ccc;padding:4px 10px;text-align:right}td:first-child,th:first-child'
        '{text-align:left}.passed{color:#1a7f37}.failed{color:#cf222e}</style><h1>MoonRay XPU and XPU2</h1>'
        '<p>%s<br>%s<br>%s<br>%s; %d samples a pixel timed (%d warm-up, %d timed, median), %d for the reference</p>'
        '<h2>Frame time (scene applied to frame done)</h2><table><tr><th>Scene</th><th>Threads</th><th>MoonRay XPU</th><th>XPU2</th>'
        '<th>XPU2 shorter</th><th>Speed-up</th><th>Relative MSE XPU2 / XPU</th><th>Quality gate</th></tr>%s</table>'
        '<h2>Convergence at %d samples</h2><ul>%s</ul>' % (
            html.escape(m.get('processor', '')), html.escape(', '.join(m.get('graphics', []))), html.escape(m.get('system', '')),
            html.escape(result['started']), result['spp'], result['warmups'], result['repeats'], result['ref_spp'], ''.join(rows),
            result['ref_spp'], conv), encoding='utf-8')


if __name__ == '__main__':
    sys.exit(main())
