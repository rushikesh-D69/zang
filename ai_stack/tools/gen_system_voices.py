"""Render Zang's system voice lines (config/system_events.json) with the offline Piper voices, for the robot's SD card.

    .venv/bin/python tools/gen_system_voices.py            # all events, every installed voice
    .venv/bin/python tools/gen_system_voices.py --voice en  # one voice key from system_events.json

Output: out/sdcard/zang/sys/<voice key>/<event>.wav (16 kHz mono PCM16: the firmware plays WAV/PCM directly) plus
out/sdcard/zang/sys/index.json (event -> file, duration, text). Copy out/sdcard/ to the root of the robot's SD card.
"""
import argparse
import json
import os
import sys
import wave

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from zang_ai import paths  # noqa: E402
from zang_ai.speech import tts  # noqa: E402

RATE = 16000


def to_wav(path, audio, sr):
    n = int(round(len(audio) * RATE / sr))
    pcm = np.interp(np.arange(n) * sr / RATE, np.arange(len(audio)), audio)  # resample to 16 kHz
    pcm = (np.clip(pcm, -1, 1) * 32767).astype("<i2")
    with wave.open(path + ".tmp", "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm.tobytes())
    os.replace(path + ".tmp", path)
    return n / RATE


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--voice", help="voice key (en, en_alt, hi); default: all whose model is installed")
    a = ap.parse_args()
    cfg = json.load(open(paths.config("system_events.json"), encoding="utf-8"))
    installed = set(tts.voices())
    keys = [a.voice] if a.voice else list(cfg["voices"])
    root = os.path.join(paths.OUT, "sdcard", "zang", "sys")
    index = {"rate": RATE, "voices": {}}
    for key in keys:
        model = cfg["voices"][key]
        if model not in installed:
            print(f"skip {key}: voice {model} not installed (models/piper)")
            continue
        lang = key.split("_")[0]
        out_dir = os.path.join(root, key)
        os.makedirs(out_dir, exist_ok=True)
        index["voices"][key] = {}
        for ev in cfg["events"]:
            text = ev["say"].get(lang)
            if not text:
                continue
            sp = tts.synthesize(text, model, lead_in=0.05)
            fn = f"{ev['name']}.wav"
            dur = to_wav(os.path.join(out_dir, fn), sp["audio"], sp["sr"])
            index["voices"][key][ev["name"]] = {"file": f"{key}/{fn}", "seconds": round(dur, 2), "text": text}
            print(f"{key:7s} {ev['name']:16s} {dur:4.1f} s  {text}")
    with open(os.path.join(root, "index.json"), "w", encoding="utf-8") as fh:
        json.dump(index, fh, indent=1, ensure_ascii=False)
    print("->", root)


if __name__ == "__main__":
    main()
