# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Raphael Tobar
"""XPU2 Bench: the validation kit and the benchmark as an app. A small local server and a page in the browser.

    python xpu2_bench_app.py [--port 8765] [--no-browser]

On the page: the XPU2 runtime (runtime-xpu2), MoonRay XPU's folder, a test suite (made here from make_test_suite.py, or
one made before), the scenes and checks to run, and the samples. Run renders each scene through validate.py's checks
(parity, determinism, reference, flags) and benchmark.py, shows their output as it comes, and fills a grid: a scene a
row, a check a column, each cell its result and a link to its report. Everything it writes goes under the output
folder; the page reads files from there alone. Standard library only, so it runs wherever Python does.

The fields are remembered between runs (~/.xpu2_bench_app.json)."""
import argparse
import json
import os
import subprocess
import sys
import threading
import time
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
SETTINGS = Path.home() / '.xpu2_bench_app.json'
CHECKS = ['parity', 'determinism', 'reference', 'flags', 'benchmark']


class Job:
    """One run: its log, its results, the process under way (stopped by Stop)."""

    def __init__(self, kind):
        self.kind, self.log, self.results, self.done, self.stopped = kind, [], {}, False, False
        self.proc, self.started, self.lock = None, time.time(), threading.Lock()

    def say(self, line):
        with self.lock:
            self.log.append(line.rstrip('\n'))

    def run(self, args, env=None):
        """A tool, its output into the log as it comes; its exit code (None when stopped)."""
        if self.stopped:
            return None
        self.say('$ ' + ' '.join(str(a) for a in args))
        self.proc = subprocess.Popen([str(a) for a in args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                     errors='replace', env=env, cwd=str(HERE))
        for line in self.proc.stdout:
            self.say(line)
        code = self.proc.wait()
        self.proc = None
        return None if self.stopped else code

    def stop(self):
        self.stopped = True
        p = self.proc
        if p and p.poll() is None:
            p.terminate()


JOBS, CURRENT = {}, {'id': None}


def load_settings():
    try:
        return json.loads(SETTINGS.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}


def save_settings(values):
    try:
        SETTINGS.write_text(json.dumps(values, indent=1), encoding='utf-8')
    except OSError:
        pass


def tool_env(cfg):
    env = dict(os.environ)
    for key in ('OPTIX_CACHE_PATH', 'XPU2_SHADER_MARKS'):
        if cfg.get(key):
            env[key] = cfg[key]
    env.pop('PYTHONHOME', None), env.pop('PYTHONPATH', None)
    return env


def make_suite(job, cfg):
    code = job.run([sys.executable, HERE / 'make_test_suite.py', cfg['suite'], '--moonray', cfg['moonray'],
                    '--samples', str(cfg.get('suite_samples', 8))], tool_env(cfg))
    job.results['suite'] = {'exit_code': code}
    job.done = True


def run_checks(job, cfg):
    """Each chosen scene through each chosen check; flags once (it reads the build, not a scene)."""
    manifest = json.loads((Path(cfg['suite']) / 'manifest.json').read_text(encoding='utf-8'))
    scenes = [s for s in manifest['scenes'] if s['name'] in set(cfg['scenes'])]
    out, env = Path(cfg['out']), tool_env(cfg)
    out.mkdir(parents=True, exist_ok=True)
    py, validate, bench = sys.executable, HERE / 'validate.py', HERE / 'benchmark.py'
    common = ['--runtime', cfg['runtime'], '--spp', str(cfg.get('spp', 64))]
    if 'flags' in cfg['checks']:
        folder = out / '_build'
        code = job.run([py, validate, 'flags', '--runtime', cfg['runtime'], '--out', folder], env)
        job.results['_build'] = {'flags': result_of(folder / 'flags' / 'result.json', code, folder / 'index.html')}
    for s in scenes:
        if job.stopped:
            break
        key = s['name']
        folder = out / key.replace('/', '__')
        row = job.results.setdefault(key, {})
        size = ['--size', 'x'.join(map(str, s['size']))] if s.get('size') else ['--size', 'scene']
        files = [x for f in s['files'] for x in ('--scene', f)]
        for check in ('parity', 'determinism', 'reference'):
            if check not in cfg['checks'] or job.stopped:
                continue
            extra = ['--moonray', cfg['moonray']] if check == 'reference' else []
            code = job.run([py, validate, check, *common, *files, *size, *extra, '--out', folder], env)
            row[check] = result_of(folder / check / 'result.json', code, folder / 'index.html')
        if 'benchmark' in cfg['checks'] and not job.stopped:
            bfolder = folder / 'benchmark'
            code = job.run([py, bench, '--runtime', cfg['runtime'], '--moonray', cfg['moonray'], '--out', bfolder,
                            *files, *size, '--spp', str(cfg.get('spp', 64)), '--ref-spp', str(cfg.get('ref_spp', 1024)),
                            '--threads', *[str(t) for t in cfg.get('threads', [12])], '--repeats', str(cfg.get('repeats', 3)),
                            '--warmups', str(cfg.get('warmups', 1))], env)
            row['benchmark'] = bench_result(bfolder, code)
    job.done = True


def result_of(path, code, report):
    if code is None:
        return {'state': 'stopped'}
    try:
        r = json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {'state': 'error', 'exit_code': code, 'report': str(report)}
    state = 'skipped' if r.get('passed') is None else ('passed' if r['passed'] else 'failed')
    detail = ''
    for c in r.get('comparisons', []):
        b = c.get('blocks', {})
        if c.get('identical'):
            detail = 'identical'
        elif b:
            detail = 'block mean %.2g' % b.get('largest_block_mean_difference', 0)
    if r.get('could_not_run'):
        state, detail = 'error', 'could not run: ' + ', '.join(r['could_not_run'])
    return {'state': state, 'detail': detail, 'report': str(report)}


def bench_result(folder, code):
    if code is None:
        return {'state': 'stopped'}
    try:
        r = json.loads((folder / 'benchmark.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {'state': 'error', 'exit_code': code, 'report': str(folder / 'index.html')}
    speed = []
    for case in r.get('cases', {}).values():
        for threads, t in case.get('threads', {}).items():
            if 'speedup' in t:
                speed.append('%sT %.2fx' % (threads, t['speedup']))
    passed = all(c.get('passed') for c in r.get('cases', {}).values()) and r.get('cases')
    return {'state': 'passed' if passed else 'failed', 'detail': ', '.join(speed), 'report': str(folder / 'index.html')}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body, kind='application/json'):
        data = body if isinstance(body, bytes) else (json.dumps(body) if kind == 'application/json' else body).encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(data)

    def body(self):
        n = int(self.headers.get('Content-Length', 0) or 0)
        return json.loads(self.rfile.read(n) or b'{}')

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        q = urllib.parse.parse_qs(u.query)
        if u.path == '/':
            return self.send(200, PAGE, 'text/html; charset=utf-8')
        if u.path == '/api/settings':
            return self.send(200, load_settings())
        if u.path == '/api/suite':
            try:
                return self.send(200, json.loads((Path(q['path'][0]) / 'manifest.json').read_text(encoding='utf-8')))
            except (OSError, ValueError, KeyError):
                return self.send(404, {'error': 'no manifest.json there'})
        if u.path == '/api/job':
            job = JOBS.get(q.get('id', [''])[0])
            if not job:
                return self.send(404, {'error': 'no such run'})
            since = int(q.get('since', ['0'])[0])
            with job.lock:
                return self.send(200, {'kind': job.kind, 'log': job.log[since:], 'next': len(job.log), 'results': job.results,
                                       'done': job.done, 'stopped': job.stopped, 'seconds': round(time.time() - job.started)})
        if u.path == '/file':
            # Only what a run wrote: files under the output folders and the suite in the remembered settings.
            path = Path(q.get('path', [''])[0]).resolve()
            roots = [Path(v).resolve() for k, v in load_settings().items() if k in ('out', 'suite') and v]
            if not any(path == r or r in path.parents for r in roots) or not path.is_file():
                return self.send(404, {'error': 'not found'})
            kind = {'.html': 'text/html; charset=utf-8', '.png': 'image/png', '.json': 'application/json'}.get(path.suffix, 'text/plain')
            data = path.read_bytes()
            if path.suffix == '.html':  # its pictures and links through /file too
                base = path.parent
                data = re_link(data.decode('utf-8', errors='replace'), base).encode('utf-8')
            return self.send(200, data, kind)
        self.send(404, {'error': 'not found'})

    def do_POST(self):
        u = urllib.parse.urlparse(self.path)
        if u.path in ('/api/run', '/api/make-suite'):
            cfg = self.body()
            save_settings({**load_settings(), **{k: v for k, v in cfg.items() if k != 'scenes'}})
            if CURRENT['id'] and not JOBS[CURRENT['id']].done:
                return self.send(409, {'error': 'a run is under way'})
            job = Job('suite' if u.path == '/api/make-suite' else 'checks')
            jid = str(int(time.time() * 1000))
            JOBS[jid], CURRENT['id'] = job, jid
            target = make_suite if job.kind == 'suite' else run_checks

            def go():
                try:
                    target(job, cfg)
                except Exception as e:  # noqa: BLE001
                    job.say('error: %s' % e)
                    job.done = True
            threading.Thread(target=go, daemon=True).start()
            return self.send(200, {'id': jid})
        if u.path == '/api/stop':
            job = JOBS.get(CURRENT['id'] or '')
            if job:
                job.stop()
            return self.send(200, {'stopped': bool(job)})
        self.send(404, {'error': 'not found'})


def re_link(text, base):
    import re

    def fix(m):
        attr, ref = m.group(1), m.group(2)
        if ref.startswith(('http:', 'https:', '#', '/', 'data:')):
            return m.group(0)
        return '%s="/file?path=%s"' % (attr, urllib.parse.quote(str((base / ref).resolve())))
    return re.sub(r'(src|href)="([^"]+)"', fix, text)


PAGE = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>XPU2 Bench</title>
<style>
:root{--bg:#f6f7f9;--panel:#fff;--text:#1d2129;--muted:#636c78;--line:#dde1e6;--accent:#2f6fde;--ok:#1a7f37;--bad:#cf222e;--warn:#9a6700;--code:#eef1f5}
@media (prefers-color-scheme:dark){:root{--bg:#15181d;--panel:#1d2128;--text:#e4e7ec;--muted:#98a1ad;--line:#2f353e;--accent:#6ea0ff;--ok:#4ac26b;--bad:#ff7b72;--warn:#d29922;--code:#11141a}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px/1.45 system-ui,Segoe UI,sans-serif}
header{padding:16px 24px;border-bottom:1px solid var(--line);display:flex;gap:16px;align-items:baseline;flex-wrap:wrap}
header h1{font-size:18px;margin:0}header span{color:var(--muted)}
main{display:grid;grid-template-columns:minmax(300px,380px) 1fr;gap:16px;padding:16px 24px}
@media (max-width:860px){main{grid-template-columns:1fr;padding:16px}}
section{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:14px;margin-bottom:16px}
h2{font-size:14px;margin:0 0 10px}label{display:block;color:var(--muted);font-size:12px;margin:8px 0 3px}
input[type=text],input[type=number]{width:100%;padding:6px 8px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--text);font:inherit}
.row{display:flex;gap:8px}.row>*{flex:1}
button{padding:7px 14px;border-radius:6px;border:1px solid var(--line);background:var(--bg);color:var(--text);font:inherit;cursor:pointer}
button.primary{background:var(--accent);border-color:var(--accent);color:#fff}button:disabled{opacity:.5;cursor:default}
.checks label,.groups label{display:flex;gap:6px;align-items:center;color:var(--text);font-size:13px;margin:3px 0}
.groups{max-height:340px;overflow:auto;border:1px solid var(--line);border-radius:6px;padding:6px 8px}
.groups small{color:var(--muted);margin-left:auto}
pre{background:var(--code);border-radius:6px;padding:10px;height:260px;overflow:auto;margin:0;font:12px/1.4 ui-monospace,Consolas,monospace;white-space:pre-wrap}
table{border-collapse:collapse;width:100%;font-size:13px}th,td{border-bottom:1px solid var(--line);padding:5px 8px;text-align:left;vertical-align:top}
.cell a{color:inherit}.passed{color:var(--ok)}.failed{color:var(--bad)}.error{color:var(--warn)}.skipped,.stopped{color:var(--muted)}
.cell small{display:block;color:var(--muted)}#status{color:var(--muted)}.scroll{overflow-x:auto}
</style></head><body>
<header><h1>XPU2 Bench</h1><span>MoonRay XPU and XPU2: validation against the documented gates, and timing</span></header>
<main>
<div>
<section><h2>Renderers</h2>
<label>XPU2 runtime (folder with moonray_xpu2.exe)</label><input type="text" id="runtime">
<label>MoonRay XPU (folder with moonray.exe and oiiotool.exe)</label><input type="text" id="moonray">
<label>GPU program cache (OPTIX_CACHE_PATH, optional)</label><input type="text" id="OPTIX_CACHE_PATH">
<label>Shader marks (XPU2_SHADER_MARKS, optional)</label><input type="text" id="XPU2_SHADER_MARKS">
</section>
<section><h2>Scenes</h2>
<label>Test suite folder</label><input type="text" id="suite">
<div class="row" style="margin-top:8px"><button id="open">Open suite</button><button id="make">Make suite here</button></div>
<label>Scene groups</label><div class="groups" id="groups"><span style="color:var(--muted)">Open or make a suite.</span></div>
</section>
<section><h2>Run</h2>
<div class="checks" id="checks"></div>
<div class="row"><div><label>Samples a pixel</label><input type="number" id="spp" value="64"></div>
<div><label>Reference samples</label><input type="number" id="ref_spp" value="1024"></div></div>
<div class="row"><div><label>Benchmark threads</label><input type="text" id="threads" value="12 1"></div>
<div><label>Timed runs</label><input type="number" id="repeats" value="3"></div></div>
<label>Output folder</label><input type="text" id="out">
<div class="row" style="margin-top:10px"><button class="primary" id="run">Run</button><button id="stop" disabled>Stop</button></div>
</section>
</div>
<div>
<section><h2>Results <span id="status"></span></h2><div class="scroll"><table id="grid"><tr><td style="color:var(--muted)">No run yet.</td></tr></table></div></section>
<section><h2>Output</h2><pre id="log"></pre></section>
</div>
</main>
<script>
const CHECKS = %CHECKS%;
const ABOUT = {parity:'CPU lane, GPU and both: device-split gate', determinism:'repeats and thread counts identical',
  reference:'against MoonRay XPU: convergence gate', flags:'the build: no FMA or fast-math on the CPU', benchmark:'time against MoonRay XPU, gated'};
const $ = id => document.getElementById(id);
let manifest = null, job = null, since = 0, timer = null;
$('checks').innerHTML = CHECKS.map(c => `<label><input type="checkbox" value="${c}" ${c!=='reference'&&c!=='benchmark'?'checked':''}> ${c} <small style="color:var(--muted)">${ABOUT[c]}</small></label>`).join('');
const fields = ['runtime','moonray','OPTIX_CACHE_PATH','XPU2_SHADER_MARKS','suite','spp','ref_spp','threads','repeats','out'];
fetch('/api/settings').then(r => r.json()).then(s => { for (const f of fields) if (s[f] !== undefined) $(f).value = Array.isArray(s[f]) ? s[f].join(' ') : s[f];
  if (s.checks) document.querySelectorAll('#checks input').forEach(i => i.checked = s.checks.includes(i.value));
  if (s.suite) openSuite(); });
function cfg() {
  const c = {}; for (const f of fields) c[f] = $(f).value.trim();
  c.spp = +c.spp || 64; c.ref_spp = +c.ref_spp || 1024; c.repeats = +c.repeats || 3;
  c.threads = c.threads.split(/[\s,]+/).filter(Boolean).map(Number);
  c.checks = [...document.querySelectorAll('#checks input:checked')].map(i => i.value);
  c.scenes = manifest ? manifest.scenes.filter(s => document.querySelector(`#groups input[value="${CSS.escape(s.group)}"]`)?.checked).map(s => s.name) : [];
  return c;
}
async function openSuite() {
  const r = await fetch('/api/suite?path=' + encodeURIComponent($('suite').value.trim()));
  if (!r.ok) { $('groups').innerHTML = '<span class="error">No manifest.json in that folder. Make a suite there first.</span>'; return; }
  manifest = await r.json();
  const counts = {}; for (const s of manifest.scenes) counts[s.group] = (counts[s.group] || 0) + 1;
  $('groups').innerHTML = manifest.groups.map(g => g.error
    ? `<label class="error">${g.group}: failed to make<small>${g.generator || ''}</small></label>`
    : `<label title="${(g.about||'').replace(/"/g,'&quot;')}"><input type="checkbox" value="${g.group}" ${g.group==='benchmark'?'checked':''}> ${g.group}<small>${counts[g.group]||0}</small></label>`).join('');
}
$('open').onclick = openSuite;
async function start(url) {
  const r = await fetch(url, {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(cfg())});
  const j = await r.json(); if (!r.ok) { alert(j.error); return; }
  job = j.id; since = 0; $('log').textContent = ''; $('run').disabled = $('make').disabled = true; $('stop').disabled = false;
  timer = setInterval(poll, 700); poll();
}
$('run').onclick = () => { const c = cfg(); if (!c.runtime || !c.out || (!c.scenes.length && !c.checks.includes('flags'))) { alert('Set the runtime, the output folder and at least one scene group.'); return; } start('/api/run'); };
$('make').onclick = () => { if (!$('suite').value.trim() || !$('moonray').value.trim()) { alert('Set the suite folder and MoonRay XPU\'s folder.'); return; } start('/api/make-suite'); };
$('stop').onclick = () => fetch('/api/stop', {method:'POST'});
const esc = s => String(s).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
async function poll() {
  const r = await fetch(`/api/job?id=${job}&since=${since}`); const j = await r.json();
  if (j.log.length) { const pre = $('log'); pre.textContent += j.log.join('\n') + '\n'; pre.scrollTop = pre.scrollHeight; }
  since = j.next; $('status').textContent = j.done ? (j.stopped ? '(stopped)' : '(done, ' + j.seconds + ' s)') : '(running, ' + j.seconds + ' s)';
  if (j.kind === 'checks') grid(j.results);
  if (j.done) { clearInterval(timer); $('run').disabled = $('make').disabled = false; $('stop').disabled = true; if (j.kind === 'suite') openSuite(); }
}
function grid(results) {
  const rows = Object.keys(results); if (!rows.length) return;
  const cols = CHECKS.filter(c => rows.some(r => results[r][c]));
  $('grid').innerHTML = '<tr><th>Scene</th>' + cols.map(c => `<th>${c}</th>`).join('') + '</tr>' + rows.map(r =>
    `<tr><td>${esc(r === '_build' ? 'the build' : r)}</td>` + cols.map(c => { const x = results[r][c]; if (!x) return '<td></td>';
      const link = x.report ? `<a href="/file?path=${encodeURIComponent(x.report)}" target="_blank">${x.state}</a>` : x.state;
      return `<td class="cell ${x.state}">${link}<small>${esc(x.detail || '')}</small></td>`; }).join('') + '</tr>').join('');
}
</script></body></html>'''.replace('%CHECKS%', json.dumps(CHECKS))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--port', type=int, default=8765)
    p.add_argument('--no-browser', action='store_true')
    a = p.parse_args(argv)
    server = ThreadingHTTPServer(('127.0.0.1', a.port), Handler)  # this machine alone
    url = 'http://127.0.0.1:%d/' % a.port
    print('XPU2 Bench at', url, '(Ctrl+C to close)', flush=True)
    if not a.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
