"""Pixel parity check: studio face renderer (web/face.js, run in headless Chrome) vs the Python reference (zang_ai/face/render.py).

    .venv/bin/python tools/check_face_parity.py                 # starts its own studio on :8792 if none is listening
    .venv/bin/python tools/check_face_parity.py --port 8792 --random 100 --seed 1 --save out/parity   # save diff PNGs of the worst cases

Cases: all emotions (240 and 96 px), ring modes 1/2/3, status icons (battery / wifi), screens 1-9, gaze / blink / wink, and N random
parameter sets (every parameter drawn from its faces.json range). The JS side renders in the page (import('/web/face.js')); the
reference comes from POST /api/face/reference (raw RGB). A case passes when mean |diff| <= 1.0 grey level and >= 99.9 % of its
pixels are within 8 levels on every channel. Also checks that bounding-box culling is exact (culled == unculled, bit for bit) and
reports ms per frame at 96 and 240 px. Exit code 0 only if every case passes.
Chrome's debug port is 9334 (tools/screenshot.py uses 9333); never uses 8790.
"""
import argparse
import asyncio
import base64
import json
import os
import random
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

import numpy as np
import websockets

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MEAN_MAX, WITHIN_MIN, TOL = 1.0, 0.999, 8


def listening(port):
    with socket.socket() as s:
        s.settimeout(0.3)
        return s.connect_ex(("127.0.0.1", port)) == 0


def http_json(url, body=None):
    req = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=60).read())


def build_cases(lib, n_random, seed):
    emos = [e["name"] for e in lib["emotions"]]
    cases = []
    add = lambda group, name, **kw: cases.append(dict(group=group, name=name, size=kw.pop("size", 240), **kw))  # noqa: E731
    for e in emos:
        add("emotions", e, emotion=e)
    for e in emos:
        add("emotions@96", e, emotion=e, size=96)
    for mode in (1, 2, 3):
        for lvl, ph, e in ((0.0, 0.0, "neutral"), (0.5, 0.3, "happy"), (1.0, 0.77, "listening"), (0.2, 0.55, "sleepy")):
            add("ring", f"mode{mode} lvl{lvl} ph{ph} {e}", emotion=e, params=dict(ring_mode=mode, ring_level=lvl, ring_phase=ph))
    for batt in (1.0, 0.5, 0.19, 0.0):
        for wifi in (0, 1, 2, 3):
            add("status", f"batt{batt} wifi{wifi}", emotion="neutral", params=dict(status=1, battery=batt, wifi=wifi))
    add("status", "status + ring + heart", emotion="love", params=dict(status=1, battery=0.6, wifi=2, ring_mode=3, ring_level=0.7))
    for scr in range(1, 10):
        for prog, ph, clk, batt in ((0.0, 0.0, 0, 0.1), (0.4, 0.3, 754, 0.5), (1.0, 0.8, 1439, 1.0), (0.73, 0.55, 1234, 0.05)):
            add("screens", f"screen{scr} prog{prog} ph{ph} clk{clk} batt{batt}", emotion="neutral",
                params=dict(screen=scr, progress=prog, ring_phase=ph, clock_min=clk, battery=batt, hue=40 + 30 * scr))
    for gx, gy in ((0, 0), (20, 0), (-20, 10), (15, -15), (-30, 25)):
        for blink in (1.0, 0.5, 0.3, 0.05):
            add("gaze/blink", f"gaze({gx},{gy}) blink{blink}", emotion="neutral", params=dict(gaze_x=gx, gaze_y=gy), blink=blink)
    for e in ("wink", "happy", "angry", "sad"):
        for blink in (1.0, 0.05):
            add("gaze/blink", f"wink {e} blink{blink}", emotion=e, params=dict(_wink=1, gaze_x=8, gaze_y=-4), blink=blink)
    rng = random.Random(seed)
    ints = {"symbol", "ring_mode", "status", "wifi", "clock_min"}
    for i in range(n_random):
        prm = {}
        for p in lib["params"]:
            v = rng.uniform(p["min"], p["max"])
            prm[p["name"]] = int(round(v)) if p["name"] in ints else round(v, 3)
        prm["screen"] = rng.randint(1, 9) if rng.random() < 0.15 else 0
        prm["status"] = int(rng.random() < 0.4)
        prm["ring_mode"] = rng.choice([0, 0, 1, 2, 3])
        prm["_wink"] = int(rng.random() < 0.25)
        add("random", f"#{i}", emotion=rng.choice(emos), params=prm, blink=rng.choice([1.0, 1.0, 0.05, rng.uniform(0.05, 1)]),
            size=rng.choice([96, 160, 240, 240]))
    return cases


def compare(js, ref):
    d = np.abs(js.astype(int) - ref.astype(int))
    return float(d.mean()), float((d.max(axis=2) <= TOL).mean()), int(d.max())


JS_SETUP = """
(async () => {
  const m = await import('/web/face.js');
  const lib = new m.FaceLib(await (await fetch('/api/faces')).json());
  const b64 = (u8) => { let s = ''; for (let i = 0; i < u8.length; i += 0x8000) s += String.fromCharCode.apply(null, u8.subarray(i, i + 0x8000)); return btoa(s); };
  window.__run = (c) => {
    const p = lib.resolve(c.emotion, c.params || {});
    const blink = c.blink ?? 1;
    const D = m.renderFaceRGBA(p, c.size, blink, true);
    const U = m.renderFaceRGBA(p, c.size, blink, false);
    let cull = 0;
    for (let i = 0; i < D.length; i++) cull = Math.max(cull, Math.abs(D[i] - U[i]));
    const rgb = new Uint8Array(c.size * c.size * 3);
    for (let i = 0, j = 0; i < D.length; i += 4) { rgb[j++] = D[i]; rgb[j++] = D[i + 1]; rgb[j++] = D[i + 2]; }
    return { rgb: b64(rgb), cullDiff: cull };
  };
  window.__time = (size, reps, cull) => {
    const names = lib.names, out = {};
    const sets = names.map((n) => lib.resolve(n));
    sets.push(lib.resolve('listening', { ring_mode: 3, ring_level: 0.6, status: 1, battery: 0.7, wifi: 2 }));
    sets.push(lib.resolve('joy', { mouth_open: 0.7, ring_mode: 2, ring_phase: 0.3 }));
    for (let r = 0; r < 2; r++) for (const p of sets) m.renderFaceRGBA(p, size, 1, cull);   // warm-up
    const t0 = performance.now();
    for (let r = 0; r < reps; r++) for (const p of sets) m.renderFaceRGBA(p, size, 1, cull);
    out.face = (performance.now() - t0) / (reps * sets.length);
    const scr = [1, 2, 3, 4, 5, 6, 7, 8, 9].map((s) => lib.resolve('neutral', { screen: s, progress: 0.5, ring_phase: 0.3, clock_min: 754, battery: 0.5 }));
    const t1 = performance.now();
    for (let r = 0; r < reps; r++) for (const p of scr) m.renderFaceRGBA(p, size, 1, cull);
    out.screens = (performance.now() - t1) / (reps * scr.length);
    return out;
  };
  window.__ok = true;
})()
"""


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8792, help="studio test port (never the user's 8790)")
    ap.add_argument("--random", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--save", help="directory: write side-by-side PNGs (js | ref | diff x8) of the 5 worst cases")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    if a.port == 8790:
        raise SystemExit("refusing to use 8790 (the user's studio); pass a test port")
    srv = None
    if not listening(a.port):
        print(f"starting a studio on :{a.port} ...")
        srv = subprocess.Popen([sys.executable, "-m", "zang_ai.studio", "--port", str(a.port)], cwd=ROOT,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(240):
            if listening(a.port):
                break
            time.sleep(0.5)
    base = f"http://127.0.0.1:{a.port}"
    chrome = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")
    if not chrome:
        raise SystemExit("needs google-chrome or chromium")
    dbg = 9334
    prof = tempfile.mkdtemp(prefix="zang-shot-parity-")  # "zang-shot-" prefix: `make stop` also cleans this up
    proc = subprocess.Popen([chrome, "--headless=new", f"--remote-debugging-port={dbg}", f"--user-data-dir={prof}", "--window-size=400,300",
                             "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ok_all = False
    try:
        ws_url = None
        for _ in range(100):
            try:
                tabs = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{dbg}/json").read())
                ws_url = next(t["webSocketDebuggerUrl"] for t in tabs if t["type"] == "page")
                break
            except Exception:
                time.sleep(0.1)
        lib = http_json(base + "/api/faces")
        cases = build_cases(lib, a.random, a.seed)
        async with websockets.connect(ws_url, max_size=100_000_000) as ws:
            n = 0

            async def call(method, **params):
                nonlocal n
                n += 1
                await ws.send(json.dumps({"id": n, "method": method, "params": params}))
                while True:
                    msg = json.loads(await ws.recv())
                    if msg.get("id") == n:
                        return msg

            async def ev(expr):
                r = await call("Runtime.evaluate", expression=expr, awaitPromise=True, returnByValue=True)
                res = r.get("result", {})
                if "exceptionDetails" in res:
                    raise RuntimeError(json.dumps(res["exceptionDetails"])[:600])
                return res["result"].get("value")

            await call("Page.enable")
            await call("Page.navigate", url=base + "/api/faces")   # any same-origin document: the module is imported into it
            await asyncio.sleep(1.0)
            await ev(JS_SETUP)
            assert await ev("window.__ok === true")
            results, worst_cull = [], 0
            for c in cases:
                ref = http_json(base + "/api/face/reference", {"emotion": c["emotion"], "params": c.get("params"), "size": c["size"],
                                                               "blink": c.get("blink", 1.0)})
                refimg = np.frombuffer(base64.b64decode(ref["rgb_b64"]), np.uint8).reshape(c["size"], c["size"], 3)
                r = await ev(f"window.__run({json.dumps(c)})")
                js = np.frombuffer(base64.b64decode(r["rgb"]), np.uint8).reshape(c["size"], c["size"], 3)
                mean, within, mx = compare(js, refimg)
                worst_cull = max(worst_cull, r["cullDiff"])
                results.append(dict(c, mean=mean, within=within, max=mx, js=js, ref=refimg))
                if a.verbose:
                    print(f"  {c['group']:<12} {c['name']:<48} mean {mean:6.3f}  within{TOL} {100 * within:7.3f}%  max {mx}")
            print(f"{'group':<14}{'cases':>6}{'worst mean|d|':>15}{'min within8 %':>15}{'worst max|d|':>14}")
            for g in dict.fromkeys(r["group"] for r in results):
                rs = [r for r in results if r["group"] == g]
                print(f"{g:<14}{len(rs):>6}{max(r['mean'] for r in rs):>15.4f}{100 * min(r['within'] for r in rs):>15.3f}{max(r['max'] for r in rs):>14d}")
            bad = [r for r in results if r["mean"] > MEAN_MAX or r["within"] < WITHIN_MIN]
            allmean = float(np.mean([r["mean"] for r in results]))
            allwithin = float(np.mean([r["within"] for r in results]))
            print(f"\nTOTAL {len(results)} cases: mean |diff| {allmean:.4f} (worst case {max(r['mean'] for r in results):.4f}), "
                  f"within {TOL} levels {100 * allwithin:.4f} % (worst case {100 * min(r['within'] for r in results):.4f} %)")
            print(f"culling exact (culled vs unculled, max |diff| over all cases): {worst_cull}")
            for r in sorted(bad, key=lambda r: -r["mean"])[:15]:
                print(f"  FAIL {r['group']} {r['name']} size {r['size']} mean {r['mean']:.3f} within {100 * r['within']:.3f}% max {r['max']}")
                if r["group"] == "random":
                    print("       ", json.dumps({"emotion": r["emotion"], "params": r.get("params"), "blink": r.get("blink", 1)}))
            if a.save:
                from PIL import Image
                os.makedirs(a.save, exist_ok=True)
                for k, r in enumerate(sorted(results, key=lambda r: -r["mean"])[:5]):
                    d = np.clip(np.abs(r["js"].astype(int) - r["ref"].astype(int)) * 8, 0, 255).astype(np.uint8)
                    Image.fromarray(np.hstack([r["js"], r["ref"], d])).save(os.path.join(a.save, f"worst{k}.png"))
            print("\ntiming (ms per frame, mean over all 21 emotions + ring/status/mouth variants; screens = mean of the 9):")
            for size, reps in ((96, 20), (240, 6)):
                t = await ev(f"window.__time({size}, {reps}, true)")
                tn = await ev(f"window.__time({size}, {max(2, reps // 3)}, false)")
                print(f"  {size:>3} px  face {t['face']:6.2f} ms   screens {t['screens']:6.2f} ms   (without culling: face {tn['face']:6.2f}, screens {tn['screens']:6.2f})")
            ok_all = not bad and worst_cull == 0
            print("\nPARITY", "OK" if ok_all else "FAILED")
    finally:
        proc.terminate()
        shutil.rmtree(prof, ignore_errors=True)
        if srv:
            srv.terminate()
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    asyncio.run(main())
