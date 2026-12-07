"""Write the demo show to out/sdcard/zang/show/: one .zact per movement (zang_ai/show.py, written with the studio's
exporter), its voice line (Piper + the demo's radio / mech-AI effect) and the playlist show.txt.

    .venv/bin/python tools/gen_show.py              # everything
    .venv/bin/python tools/gen_show.py --no-voice   # motion only (keeps existing .wav files)
    .venv/bin/python tools/gen_show.py --sd /media/$USER/ZANG   # also copy the show folder to a mounted SD card

Layout and playback: firmware/docs/ZLINK.md "Demo show on the SD card". Copy out/sdcard/ to the SD card root.
"""
import argparse
import json
import os
import shutil
import sys
import wave

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from zang_ai import paths  # noqa: E402
from zang_ai.demo import load  # noqa: E402
from zang_ai.motion.export import read_zact, write_zact  # noqa: E402
from zang_ai.robot import RobotModel  # noqa: E402
from zang_ai.show import SHOW_STYLE, Show  # noqa: E402

OUT_DIR = os.path.join(paths.OUT, "sdcard", "zang", "show")


def wav_seconds(path):
    with wave.open(path) as w:
        return w.getnframes() / w.getframerate()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--no-voice", action="store_true", help="do not render the voice lines (keep existing .wav)")
    ap.add_argument("--sd", help="mounted SD card root: copy zang/show/ there as well")
    a = ap.parse_args()
    robot = RobotModel()
    show = Show(robot)
    cfg = load()
    os.makedirs(OUT_DIR, exist_ok=True)
    stale = (".zact", ".tmp") if a.no_voice else (".zact", ".wav", ".tmp")
    for f in os.listdir(OUT_DIR):  # a renamed / removed movement must not linger on the card
        if f.endswith(stale):
            os.remove(os.path.join(OUT_DIR, f))
    if not a.no_voice:
        from gen_demo_voices import render_line, write_wav
        from zang_ai.speech import tts
        missing = {v["model"] for k, v in cfg["voices"].items() if not k.startswith("_")} - set(tts.voices())
        if missing:
            sys.exit(f"Piper voices not installed (models/piper): {sorted(missing)}; run `make models`")
    rng = np.random.default_rng(11)
    playlist, index = ["# Zang demo show: <file>.zact|<title>, played top to bottom in a loop (tools/gen_show.py)"], []
    for i, m in enumerate(show.moves):
        name = show.file_name(i)
        wav = os.path.join(OUT_DIR, name + ".wav")
        voice_s = wav_seconds(wav) if a.no_voice and os.path.exists(wav) else 0.0
        if not a.no_voice:
            audio, sr = render_line(cfg, {"speaker": m["speaker"], "text": m["text"]}, rng)
            voice_s = write_wav(wav, audio, sr)
        have_audio = os.path.exists(wav)
        T, Q, _ = show.build(i, min_seconds=voice_s + 0.4)
        write_zact(os.path.join(OUT_DIR, name + ".zact"), T, Q, name + ".wav" if have_audio else None)
        back = read_zact(os.path.join(OUT_DIR, name + ".zact"))
        assert len(back["t"]) == len(T) and np.allclose(back["q"], Q, atol=2e-4), "zact round trip"
        audio_name = back["audio"]
        playlist.append(f"{name}.zact|{m['title']}")
        index.append({"item": i, "name": m["name"], "file": name + ".zact", "audio": audio_name, "title": m["title"],
                      "speaker": m["speaker"], "text": m["text"], "seconds": round(float(T[-1]), 2),
                      "voice_seconds": round(voice_s or (wav_seconds(wav) if have_audio else 0.0), 2)})
        print(f"{name:16s} {T[-1]:5.1f} s  voice {index[-1]['voice_seconds']:4.1f} s  {m['text']}")
    with open(os.path.join(OUT_DIR, "show.txt"), "w", encoding="ascii", newline="\n") as fh:
        fh.write("\n".join(playlist) + "\n")
    with open(os.path.join(OUT_DIR, "index.json"), "w", encoding="utf-8") as fh:
        json.dump({"style": SHOW_STYLE, "items": index}, fh, indent=1)
    total = sum(x["seconds"] for x in index)
    print(f"-> {OUT_DIR}: {len(index)} movements, {total:.0f} s per loop (copy out/sdcard/ to the SD card root)")
    if a.sd:
        dst = os.path.join(a.sd, "zang", "show")
        if os.path.isdir(dst):
            shutil.rmtree(dst)
        shutil.copytree(OUT_DIR, dst)
        print("copied to", dst)


if __name__ == "__main__":
    main()
