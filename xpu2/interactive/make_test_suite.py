# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Raphael Tobar
"""XPU2's test scenes: MoonRay scenes every machine can make for itself, to render with MoonRay XPU and XPU2 and compare.

    make_test_suite.py <out folder> --moonray <MoonRay folder (oiiotool.exe)> [--samples 8]

It makes the textures the scenes use (from patterns written here: no files to download), then the scenes:
  - benchmark/: the published benchmark's two scenes (gallery-dense, workshop-detail; prepare_large_sampling.py);
  - one folder for each feature generator in feature_tests/ that needs nothing beyond these textures: lights, mesh
    lights, many lights, light filters and cookies, materials' outputs (AOVs), visibility, presence, subdivision
    surfaces and their displacement, polygon displacement, instancing, points and curves, motion blur, volumes
    (emissive, mapped, cut out, their depths and light paths), random-walk subsurface, the bake camera.
Each scene's outputs are written beside it as <scene>.exr. <out>/manifest.json lists every scene with its files, its
group and what it tests; validate.py and benchmark.py take it (--suite), and so does the app (xpu2_bench_app.py).

--samples is MoonRay's pixel_samples: a side of the pixel's square of samples (8: 64 a pixel). Generators that fail
are listed in the manifest with their error, not fatal. Left out: VDB scenes (they need VDB files), and generators that
build on scene folders kept outside the repository (camera, display filter, glass) or on the host's own runtime."""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from array import array
from pathlib import Path

HERE = Path(__file__).resolve().parent
FT = HERE / 'feature_tests'

# Each generator and its arguments beyond the folder: {tex} a colour texture, {gray} a grey one, {hdri} an
# environment, {side} pixel samples (a side). The order matters: some read a sibling's files (lt/tex.tx).
GENERATORS = [
    ('lt', 'make_light_scenes.py', ['{tex}', '{hdri}', '{side}'], 'Lights: rect, disk, sphere, spot, distant, environment, textured'),
    ('lt2', 'make_light_scenes2.py', ['{tex}', '{side}'], 'More lights: mesh lights and their textures'),
    ('meshlight-map', 'make_meshlight_map_scenes.py', ['{tex}', '{side}'], 'Mesh lights with a map shader'),
    ('many-lights', 'make_many_lights.py', ['{side}'], '48 small lights: the light tree'),
    ('filter', 'make_filter_scenes.py', [], 'Light filters: barn doors, cookies, decay, intensity, rods, combine'),
    ('cookie1', 'make_cookie1_scenes.py', [], 'Cookie light filters, version 1'),
    ('aov', 'make_aov_scenes.py', ['{side}'], 'Outputs: every material and state output into one file'),
    ('aov2', 'make_aov_scenes2.py', ['{side}'], 'More outputs'),
    ('vis', 'make_vis_scenes.py', ['{side}'], 'Visibility: camera, shadow, diffuse, glossy, mirror, transmission'),
    ('presence', 'make_presence_scenes.py', ['{side}'], 'Presence (cut-outs) and alpha'),
    ('subd', 'make_subd_scenes.py', [], 'Subdivision surfaces: creases, corners, boundaries, UVs'),
    ('subd-primvar', 'make_subd_primvar_scenes.py', [], 'Subdivision surfaces: primitive attributes, the dicing camera'),
    ('subd-motion', 'make_subd_motion_scenes.py', [], 'Subdivision surfaces under motion blur'),
    ('displace', 'make_displace_scenes.py', ['{gray}'], 'Displaced subdivision surfaces and moving displaced meshes'),
    ('poly-displace', 'make_poly_displace_scenes.py', ['{gray}'], "Displaced polygon meshes (MoonRay's PolyMesh)"),
    ('instance', 'make_instance_scenes.py', [], 'Instancing'),
    ('instance-subd', 'make_instance_subd_scenes.py', [], 'Instanced subdivision surfaces and displaced prototypes'),
    ('points', 'make_points_scenes.py', [], 'Points'),
    ('points-more', 'make_points_more_scenes.py', [], 'More points and curves'),
    ('curve-motion', 'make_curve_motion_scenes.py', [], 'Curves under motion blur'),
    ('motion', 'make_motion_scenes.py', [], 'Motion blur: camera, meshes, lights'),
    ('motion-more', 'make_motion_more_scenes.py', [], 'More motion blur'),
    ('motion-instances', 'make_motion_instances_scenes.py', [], 'Motion blur on instanced points and curves'),
    ('emissive', 'make_emissive_scenes.py', [], 'Emissive volumes'),
    ('mapped-volume', 'make_mapped_volume_scenes.py', [], 'Heterogeneous volumes (bound attributes)'),
    ('cutout', 'make_cutout_scenes.py', [], 'Volume cut-outs (holdouts)'),
    ('volume-depth', 'make_volume_depth_scenes.py', [], 'State outputs through volumes'),
    ('volume-lpe', 'make_volume_lpe_scenes.py', [], 'Light path expressions through volumes'),
    ('sss', 'make_sssball.py', [], 'Random-walk subsurface'),
    ('bake', 'make_bake_scenes.py', [], 'The bake camera'),
]


def pfm(path, w, h, pixel):
    """A PFM (rows bottom first) from pixel(x, y) -> (r, g, b)."""
    a = array('f')
    for y in range(h - 1, -1, -1):
        for x in range(w):
            a.extend(pixel(x, y))
    path.write_bytes(b'PF\n%d %d\n-1.0\n' % (w, h) + a.tobytes())


def textures(out, moonray):
    """The suite's textures: a colour checker with a gradient, a grey bump pattern, and a sky (an environment)."""
    import math
    lt = out / 'lt'
    lt.mkdir(parents=True, exist_ok=True)
    made = {}
    recipes = {
        'tex': (512, 512, lambda x, y: (((x // 64 + y // 64) % 2) * 0.7 + 0.15 * x / 512, 0.2 + 0.6 * y / 512, 0.35 + 0.3 * ((x // 64) % 3) / 2)),
        'gray': (512, 512, lambda x, y: (0.5 + 0.5 * math.sin(x / 512 * 12 * math.pi) * math.cos(y / 512 * 8 * math.pi),) * 3),
        'hdri': (1024, 512, lambda x, y: tuple(max(0.0, c) for c in (
            0.25 + 0.9 * (1 - y / 512) + (6.0 if (x - 700) ** 2 + (y - 120) ** 2 < 400 else 0.0),
            0.35 + 0.8 * (1 - y / 512) + (5.5 if (x - 700) ** 2 + (y - 120) ** 2 < 400 else 0.0),
            0.55 + 0.6 * (1 - y / 512) + (5.0 if (x - 700) ** 2 + (y - 120) ** 2 < 400 else 0.0)))),
    }
    env = dict(os.environ, PATH=str(moonray) + os.pathsep + os.environ.get('PATH', ''))
    for name, (w, h, f) in recipes.items():
        src, tx = lt / (name + '.pfm'), lt / (name + '.tx')
        if not tx.is_file():
            pfm(src, w, h, f)
            r = subprocess.run([str(moonray / 'oiiotool.exe'), str(src), '-d', 'float', '--otex', str(tx)],
                               capture_output=True, text=True, env=env)
            if r.returncode != 0:
                raise RuntimeError('oiiotool: %s' % (r.stderr or r.stdout)[-400:])
        made[name] = tx.as_posix()
    return made


def first_line(path):
    text = path.read_text(encoding='utf-8', errors='replace')
    m = re.search(r'"""(.*?)(?:\n|""")', text, re.S)
    return m.group(1).strip() if m else ''


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    p.add_argument('out', type=Path)
    p.add_argument('--moonray', type=Path, required=True)
    p.add_argument('--samples', type=int, default=8, help="MoonRay's pixel_samples: a side (8: 64 a pixel)")
    p.add_argument('--only', nargs='*', default=None, help='only these groups (folder names)')
    a = p.parse_args(argv)
    out, moonray = a.out.resolve(), a.moonray.resolve()
    out.mkdir(parents=True, exist_ok=True)
    assets = textures(out, moonray)
    values = dict(assets, side=str(a.samples))
    manifest = {'samples_side': a.samples, 'textures': assets, 'groups': [], 'scenes': []}
    # The published benchmark's scenes.
    if a.only is None or 'benchmark' in a.only:
        import benchmark
        try:
            made = benchmark.make_scenes(['gallery-dense', 'workshop-detail'], moonray, out / 'benchmark')
            for name, case in made.items():
                manifest['scenes'].append({'name': 'benchmark/' + name, 'group': 'benchmark', 'files': [str(f) for f in case['scenes']],
                                           'size': list(case['size']), 'about': 'The published benchmark scene ' + name})
            manifest['groups'].append({'group': 'benchmark', 'about': "The published benchmark's two scenes", 'scenes': len(made)})
        except Exception as e:  # noqa: BLE001
            manifest['groups'].append({'group': 'benchmark', 'error': str(e)})
    for group, script, extra, about in GENERATORS:
        if a.only is not None and group not in a.only:
            continue
        folder = out / group
        folder.mkdir(parents=True, exist_ok=True)
        args = [sys.executable, str(FT / script), str(folder)] + [x.format(**values) for x in extra]
        if script == 'make_sssball.py':  # (it takes the scene's file, not a folder)
            args[2] = str(folder / 'sssball.rdla')
        print('%s: %s' % (group, script), flush=True)
        r = subprocess.run(args, capture_output=True, text=True, cwd=str(folder))
        entry = {'group': group, 'generator': 'feature_tests/' + script, 'about': about or first_line(FT / script)}
        if r.returncode != 0:
            entry['error'] = (r.stderr or r.stdout)[-600:]
            manifest['groups'].append(entry)
            continue
        scenes = sorted(folder.glob('*.rdla'))
        for s in scenes:
            # Its outputs written beside it, by its own name (the generators leave OUTPUT for a harness to fill).
            text = s.read_text(encoding='utf-8', errors='replace')
            if 'OUTPUT' in text:
                s.write_text(text.replace('"OUTPUT"', '"%s"' % (folder / (s.stem + '.exr')).as_posix()), encoding='utf-8')
            manifest['scenes'].append({'name': '%s/%s' % (group, s.stem), 'group': group, 'files': [str(s)], 'about': about})
        entry['scenes'] = len(scenes)
        manifest['groups'].append(entry)
    # The generators' scratch folders beside them.
    for tmp in FT.glob('_*_tmp'):
        shutil.rmtree(tmp, ignore_errors=True)
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=1), encoding='utf-8')
    ok = [g for g in manifest['groups'] if 'error' not in g]
    print('%d scenes in %d groups; %d groups failed: %s' % (len(manifest['scenes']), len(ok), len(manifest['groups']) - len(ok),
                                                           ', '.join(g['group'] for g in manifest['groups'] if 'error' in g) or 'none'))
    print('manifest:', out / 'manifest.json')
    return 0 if len(ok) == len(manifest['groups']) else 1


if __name__ == '__main__':
    sys.exit(main())
