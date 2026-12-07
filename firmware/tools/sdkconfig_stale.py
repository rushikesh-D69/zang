#!/usr/bin/env python3
"""Warn when a build dir's sdkconfig no longer matches the overlay files it is built from.

    sdkconfig_stale.py <build dir> <overlay file> [<overlay file> ...]     (later files win, as in SDKCONFIG_DEFAULTS)

ESP-IDF applies sdkconfig.defaults-style files only to options an existing sdkconfig does not have, so changing an overlay
(pin table, chip revision, long file names) has no effect on a build dir created earlier. This prints every option whose value in
the sdkconfig differs from the overlays. An intentional `menuconfig` edit shows up too: then ignore it; otherwise run
`make demo-clean`. Always exits 0 (a warning, not an error).
"""
import re
import sys


def values(path):
    out = {}
    for line in open(path, encoding="utf-8"):
        m = re.match(r"^(CONFIG_\w+)=(.*)$", line.strip())
        if m:
            out[m.group(1)] = m.group(2).strip('"')
            continue
        m = re.match(r"^# (CONFIG_\w+) is not set$", line.strip())
        if m:
            out[m.group(1)] = "n"
    return out


def main():
    build, overlays = sys.argv[1], sys.argv[2:]
    try:
        have = values(f"{build}/sdkconfig")
    except OSError:
        return 0  # no sdkconfig yet: the overlays will be applied
    want = {}
    for f in overlays:
        try:
            want.update(values(f))
        except OSError:
            pass
    diff = [(k, v, have.get(k, "(absent)")) for k, v in sorted(want.items()) if have.get(k, "n" if v == "n" else None) != v]
    if diff:
        print(f"\n*** WARNING: {build}/sdkconfig differs from the overlays ({', '.join(overlays)}):")
        for k, v, h in diff:
            print(f"    {k}: overlay {v}, sdkconfig {h}")
        print("    A menuconfig edit is fine. Otherwise the build dir is stale (ESP-IDF keeps old values): run `make demo-clean`.\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
