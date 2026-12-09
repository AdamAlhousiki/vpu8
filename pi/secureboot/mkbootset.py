#!/usr/bin/env python3
"""Build a secure-boot-signed *full* VideoCore firmware set (start.elf + fixup.dat)
so the H.264 demos can use MMAL / ril.video_decode on a CS340LX secure-boot Pi.

The cut-down start_cd.elf used by the secure-boot lab has no codecs and caps
gpu_mem at 16 MB, so `mmal` service opens are rejected (CLOSEWAIT).

Steps (only writes inside pi/secureboot/):
  fetch   download start.elf/fixup.dat from the exact firmware release that
          the lab's start_cd.elf came from (raspberrypi/firmware 48606ad)
  patch   apply the lab's factory-key-check patch to start.elf
          (function 0x9b8a8 in start.elf == 0x238ac in start_cd.elf)
  sign    compute 2ndsig.bin / 3rdsig.bin with your firmware key, after first
          proving the key + formula reproduce the 2ndsig.bin already on the card

bootcode.bin and bootsig.bin are not touched (bootsig only covers bootcode.bin).
"""
import argparse
import hashlib
import hmac
import os
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
FW_DIR = os.path.join(HERE, "fw-48606ad")
OUT_DIR = os.path.join(HERE, "out")
FW_COMMIT = "48606ad5e152227db4a26459fc2ba7944b6597a3"

FW_SHA256 = {
    "start.elf": "25ae5bd9fd19fc45f83bf632011e1a3e690f4903b58f73affda236f6210b8700",
    "fixup.dat": "dcbb72ef0e7ed3b991036a1e4b4b61957b16ce6ed5784504cc7ecabe1c780da0",
    "start_cd.elf": "12d64f6748bc4655ccbbdcb1ed86d36271d4ed972947d7a0170ab2972fefa44b",
    "fixup_cd.dat": "35a9e40cb8a7d5a2a962532b5c8e852ff285cebeaecf1b58ca3d3afacce8cb35",
}

# Lab boot/config.txt: the config the card's existing 2ndsig/3rdsig were made over.
LAB_CONFIG = (b"arm_64bit=0\nstart_file=start_cd.elf\nfixup_file=fixup_cd.dat\n"
              b"kernel=kernel.img\nkernel_address=0x8000\nenable_uart=1\n"
              b"core_freq=250\ngpu_mem=16\ndevice_tree=\n")
# Full firmware config: same, but start.elf/fixup.dat and enough GPU memory for MMAL.
FULL_CONFIG = (b"arm_64bit=0\nstart_file=start.elf\nfixup_file=fixup.dat\n"
               b"kernel=kernel.img\nkernel_address=0x8000\nenable_uart=1\n"
               b"core_freq=250\ngpu_mem=64\ndevice_tree=\n")

# Factory-key check in start.elf. Caller at 0x7b45a: bl 0x9b8a8; addcmpbne; mov r0,0x44; bl panic.
CHECK_FN = 0x9B8A8
CHECK_CALLER = 0x7B45A
ORIG_ENTRY = bytes.fromhex("a2039917")   # stm r6-r8,lr,(--sp); add sp,-16
PATCH = bytes.fromhex("10605a00")        # mov r0,1; b r26
CALLER_BYTES = bytes.fromhex("81902702" "008107c000b04400")


def sha256(b):
    return hashlib.sha256(b).hexdigest()


def read(path):
    with open(path, "rb") as f:
        return f.read()


def write(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)


def fw(name):
    data = read(os.path.join(FW_DIR, name))
    if sha256(data) != FW_SHA256[name]:
        sys.exit(f"{name}: hash mismatch; re-run `fetch`")
    return data


def cmd_fetch(_):
    os.makedirs(FW_DIR, exist_ok=True)
    for name, want in FW_SHA256.items():
        path = os.path.join(FW_DIR, name)
        if os.path.exists(path) and sha256(read(path)) == want:
            print(f"ok      {name}")
            continue
        url = f"https://raw.githubusercontent.com/raspberrypi/firmware/{FW_COMMIT}/boot/{name}"
        data = urllib.request.urlopen(url, timeout=60).read()
        if sha256(data) != want:
            sys.exit(f"{name}: downloaded file has wrong sha256")
        write(path, data)
        print(f"fetched {name}")


def cmd_patch(a):
    start = bytearray(fw("start.elf"))
    if bytes(start[CHECK_CALLER:CHECK_CALLER + len(CALLER_BYTES)]) != CALLER_BYTES:
        sys.exit("caller pattern not found at expected offset")
    if bytes(start[CHECK_FN:CHECK_FN + 4]) != ORIG_ENTRY:
        sys.exit("key-check entry bytes not as expected")
    start[CHECK_FN:CHECK_FN + 4] = PATCH
    write(os.path.join(OUT_DIR, "start.elf"), bytes(start))
    write(os.path.join(OUT_DIR, "fixup.dat"), fw("fixup.dat"))
    cfg = FULL_CONFIG
    if a.config:
        cfg = read(a.config).replace(b"start_file=start_cd.elf", b"start_file=start.elf") \
                            .replace(b"fixup_file=fixup_cd.dat", b"fixup_file=fixup.dat")
        if b"\nstart_file=start.elf" not in cfg or b"\nfixup_file=fixup.dat" not in cfg:
            sys.exit("config must set start_file/fixup_file (uncommented)")
    write(os.path.join(OUT_DIR, "config.txt"), cfg)
    print(f"wrote {OUT_DIR}/start.elf (patched @0x{CHECK_FN:x}), fixup.dat, config.txt")


def tag(key, *parts):
    h = hmac.new(key, digestmod=hashlib.sha1)
    for p in parts:
        h.update(p)
    return h.digest()


def cmd_sign(a):
    key_path = os.path.join(a.plan, "firmware.key")
    key = read(key_path)
    if len(key) != 16:
        sys.exit("firmware.key must be 16 raw bytes")
    card = a.card
    # 1. Prove key + formula against what is already on the card.
    have_2nd = read(os.path.join(card, "2ndsig.bin"))
    if tag(key, read(os.path.join(card, "config.txt")), read(os.path.join(card, "start_cd.elf")),
           read(os.path.join(card, "fixup_cd.dat"))) != have_2nd:
        sys.exit("card 2ndsig.bin does not verify with this key + card config.txt; not signing")
    print("verified: existing card 2ndsig.bin matches firmware.key")
    # 2. Sign the full-firmware set.
    cfg = read(os.path.join(OUT_DIR, "config.txt"))
    start = read(os.path.join(OUT_DIR, "start.elf"))
    fixup = read(os.path.join(OUT_DIR, "fixup.dat"))
    kernel = read(os.path.join(card, "kernel.img"))
    write(os.path.join(OUT_DIR, "2ndsig.bin"), tag(key, cfg, start, fixup))
    write(os.path.join(OUT_DIR, "3rdsig.bin"), tag(key, cfg, cfg, kernel))
    print(f"wrote {OUT_DIR}/2ndsig.bin and 3rdsig.bin (kernel.img from {card})")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch").set_defaults(fn=cmd_fetch)
    pp = sub.add_parser("patch")
    pp.add_argument("--config", help="base config.txt; start_file/fixup_file are switched to start.elf/fixup.dat")
    pp.set_defaults(fn=cmd_patch)
    s = sub.add_parser("sign")
    s.add_argument("--plan", required=True, help="lab key-plan dir containing firmware.key")
    s.add_argument("--card", default="/Volumes/MICROSD", help="SD card root (read only)")
    s.set_defaults(fn=cmd_sign)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
