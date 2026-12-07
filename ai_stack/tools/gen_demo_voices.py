"""Render the demo voice lines (config/demo.json "lines") with the offline Piper voices and a cockpit effect.

    .venv/bin/python tools/gen_demo_voices.py              # every line
    .venv/bin/python tools/gen_demo_voices.py --line hello # one line

Two speakers (demo.json "voices"):
  pilot  radio intercom: band-limited 300-3400 Hz, light saturation, squelch click in, roger beep out, faint hiss
  ai     the mech's AI: ring-modulated shimmer, short metallic echoes, a soft chime in

Output: out/sdcard/zang/demo/<line>.wav (16 kHz mono PCM16, what the firmware plays from the SD card) plus
out/sdcard/zang/demo/index.json. The studio serves the same files for its preview. Copy out/sdcard/ to the SD card root.
"""
import argparse
import json
import os
import sys
import wave

import numpy as np
from scipy import signal

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from zang_ai import paths  # noqa: E402
from zang_ai.demo import load  # noqa: E402
from zang_ai.speech import tts  # noqa: E402

RATE = 16000
OUT_DIR = os.path.join(paths.OUT, "sdcard", "zang", "demo")


def _tone(f, dur, sr, amp=0.3):
    t = np.arange(int(dur * sr)) / sr
    env = np.minimum(1.0, np.minimum(t, dur - t) / 0.005)
    return (amp * env * np.sin(2 * np.pi * f * t)).astype(np.float32)


def fx_radio(x, sr, rng):
    sos = signal.butter(4, [300, 3400], "bandpass", fs=sr, output="sos")
    y = signal.sosfilt(sos, x)
    y = np.tanh(y * 3.0) / np.tanh(3.0)                            # handset saturation
    gate = np.convolve(np.abs(y), np.ones(int(0.02 * sr)) / (0.02 * sr), "same") > 0.01
    hiss = signal.sosfilt(sos, rng.standard_normal(len(y))) * 0.012 * (0.3 + 0.7 * gate)
    y = y + hiss
    click = signal.sosfilt(sos, rng.standard_normal(int(0.035 * sr))) * np.linspace(0.6, 0, int(0.035 * sr))
    beep = np.concatenate([_tone(1250, 0.07, sr, 0.25), np.zeros(int(0.02 * sr)), _tone(1650, 0.07, sr, 0.25)])
    return np.concatenate([click, np.zeros(int(0.03 * sr)), y, np.zeros(int(0.04 * sr)), beep]).astype(np.float32)


def fx_robot(x, sr, rng):
    t = np.arange(len(x)) / sr
    y = x * (0.7 + 0.3 * np.sin(2 * np.pi * 55 * t))                # ring-mod shimmer
    out = y.copy()
    for d_ms, g in ((17, 0.45), (31, 0.3), (47, 0.18)):              # small metal room
        d = int(sr * d_ms / 1000)
        out[d:] += g * y[:-d]
    sos = signal.butter(2, [120, 6500], "bandpass", fs=sr, output="sos")
    out = signal.sosfilt(sos, out)
    chime = np.concatenate([_tone(880, 0.09, sr, 0.18), _tone(1320, 0.12, sr, 0.18)])
    return np.concatenate([chime, np.zeros(int(0.05 * sr)), out]).astype(np.float32)


FX = {"radio": fx_radio, "robot": fx_robot}


def write_wav(path, audio, sr):
    n = int(round(len(audio) * RATE / sr))
    pcm = signal.resample_poly(audio, RATE, sr)[:n] if sr != RATE else audio
    pcm = pcm / max(1e-6, np.abs(pcm).max()) * 0.89                 # -1 dBFS peak
    pcm = (np.clip(pcm, -1, 1) * 32767).astype("<i2")
    with wave.open(path + ".tmp", "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm.tobytes())
    os.replace(path + ".tmp", path)
    return len(pcm) / RATE


def render_line(cfg, line, rng):
    sp = cfg["voices"][line["speaker"]]
    s = tts.synthesize(line["text"], sp["model"], rate=sp.get("rate", 1.0), lead_in=0.05)
    return FX[sp["fx"]](np.asarray(s["audio"], np.float32), s["sr"], rng), s["sr"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--line", help="only this line name")
    a = ap.parse_args()
    cfg = load()
    installed = set(tts.voices())
    missing = {v["model"] for k, v in cfg["voices"].items() if not k.startswith("_")} - installed
    if missing:
        sys.exit(f"Piper voices not installed (models/piper): {sorted(missing)}; run `make models`")
    os.makedirs(OUT_DIR, exist_ok=True)
    index_path = os.path.join(OUT_DIR, "index.json")
    index = json.load(open(index_path)) if os.path.exists(index_path) else {}
    index = {k: v for k, v in index.items() if k in {ln["name"] for ln in cfg["lines"]}}
    rng = np.random.default_rng(7)
    for ln in cfg["lines"]:
        if a.line and ln["name"] != a.line:
            continue
        audio, sr = render_line(cfg, ln, rng)
        dur = write_wav(os.path.join(OUT_DIR, ln["name"] + ".wav"), audio, sr)
        index[ln["name"]] = {"file": ln["name"] + ".wav", "seconds": round(dur, 2), "speaker": ln["speaker"],
                             "text": ln["text"]}
        print(f"{ln['name']:13s} {ln['speaker']:5s} {dur:4.1f} s  {ln['text']}")
    with open(index_path, "w", encoding="utf-8") as fh:
        json.dump(index, fh, indent=1)
    print("->", OUT_DIR, "(copy out/sdcard/ to the robot's SD card root)")


if __name__ == "__main__":
    main()
