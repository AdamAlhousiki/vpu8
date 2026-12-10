"""Genuine DOOM1.WAD visual asset extractor and compact C header generator.

Extracts authentic 1993 DOOM1.WAD palette, composite wall textures, sprites,
Doomguy HUD faces, STBAR status bar, and STTNUM0..9 digits, packs all indexed
pixel data into a single contiguous blob, LZSS-compresses it with the exact
format decoded by `pi/runtime/lz.h`, verifies bit-exact round-trip
decompression, and emits `pi/firmware/demo_e1m1_hdmi/e1m1_assets.h`.

Usage:
    uv run python -m vpu8.doom_wad.assets [--wad path/to/doom1.wad] [--out path/to/e1m1_assets.h]
"""
from __future__ import annotations

import argparse
import pathlib
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from vpu8.doom_wad.wad import (
    TRANSPARENT_IDX,
    WALL_TEXTURE_NAMES,
    DoomWad,
)
from vpu8.runtime.pi import ROOT_DIR, _lz_encode

DEFAULT_HEADER_PATH = pathlib.Path(ROOT_DIR) / "pi" / "firmware" / "demo_e1m1_hdmi" / "e1m1_assets.h"

# Dark palette brightness factor (~62% = 159/256) for N/S directional shading & distance fog
DARK_SCALE_NUM = 159
DARK_SCALE_SHIFT = 8

WALL_TEX_W = 32
WALL_TEX_H = 32
WALL_TEX_STRIDE = WALL_TEX_W * WALL_TEX_H

# Sprite & HUD specifications: (c_prefix, wad_lump, width, height, mode)
#   mode == "crop_resample": crop transparent border then crisp nearest-neighbor resample
#   mode == "resample":      full-patch crisp nearest-neighbor resample (preserves frame alignment)
#   mode == "center_pad":    place native patch centered on TRANSPARENT_IDX canvas (no horizontal stretch)
SPRITE_SPECS: Tuple[Tuple[str, str, int, int, str], ...] = (
    # Doomguy Pistol (3 frames)
    ("PISGA", "PISGA0", 48, 52, "crop_resample"),
    ("PISGB", "PISGB0", 56, 58, "crop_resample"),
    ("PISFA", "PISFA0", 36, 32, "crop_resample"),
    # Zombieman (idle, pain, corpse)
    ("POSSA", "POSSA1", 32, 42, "crop_resample"),
    ("POSSG", "POSSG1", 32, 42, "crop_resample"),
    ("POSSL", "POSSL0", 36, 16, "crop_resample"),
    # Imp (idle, pain, corpse)
    ("TROOA", "TROOA1", 32, 42, "crop_resample"),
    ("TROOG", "TROOG1", 32, 42, "crop_resample"),
    ("TROOM", "TROOM0", 40, 18, "crop_resample"),
    # Medkit
    ("MEDIA", "MEDIA0", 24, 16, "crop_resample"),
)

FACE_SPECS: Tuple[Tuple[str, str], ...] = (
    ("STFST01", "STFST01"),
    ("STFST11", "STFST11"),
    ("STFST21", "STFST21"),
    ("STFOUCH0", "STFOUCH0"),
    ("STFDEAD0", "STFDEAD0"),
)
FACE_W = 24
FACE_H = 28
FACE_STRIDE = FACE_W * FACE_H

STBAR_W = 320
STBAR_H = 32

DIGIT_W = 14
DIGIT_H = 16
DIGIT_STRIDE = DIGIT_W * DIGIT_H
DIGIT_COUNT = 10


@dataclass
class AssetEntry:
    name: str
    lump: str
    offset: int
    width: int
    height: int
    size: int
    layout: str  # "col-major" or "row-major"


@dataclass
class E1M1AssetPack:
    pal_rgb: List[int]       # 256 x 0x00RRGGBB
    pal_dark_rgb: List[int]  # 256 x 0x00RRGGBB (~62% brightness)
    raw_blob: bytes          # Uncompressed contiguous indexed pixel blob
    lz_blob: bytes           # LZSS-compressed blob matching pi/runtime/lz.h
    entries: List[AssetEntry]
    offsets: Dict[str, int]
    wad_lumps: int

    @property
    def pal_bytes(self) -> int:
        return (len(self.pal_rgb) + len(self.pal_dark_rgb)) * 4

    @property
    def total_embedded_bytes(self) -> int:
        return self.pal_bytes + len(self.lz_blob)


def lz_decode(src: bytes, dst_len: int) -> bytes:
    """Bit-exact Python mirror of `vpu8_lz_decode` in `pi/runtime/lz.h`."""
    out = bytearray(dst_len)
    si = 0
    di = 0
    src_len = len(src)
    while si < src_len and di < dst_len:
        b = src[si]
        si += 1
        if b == 0xA5:
            if si >= src_len:
                raise ValueError("Truncated escape in LZSS stream")
            c = src[si]
            si += 1
            if c == 0:
                out[di] = 0xA5
                di += 1
            else:
                if si + 1 >= src_len:
                    raise ValueError("Truncated match in LZSS stream")
                mlen = c + 3
                dist = src[si] | (src[si + 1] << 8)
                si += 2
                if dist == 0 or dist > di:
                    raise ValueError(f"Invalid LZSS match distance {dist} at di={di}")
                for _ in range(mlen):
                    if di >= dst_len:
                        break
                    out[di] = out[di - dist]
                    di += 1
        else:
            out[di] = b
            di += 1
    if di != dst_len:
        raise ValueError(f"LZSS decode length mismatch: got {di}, expected {dst_len}")
    return bytes(out)


def _pack_palettes(palette: np.ndarray) -> Tuple[List[int], List[int]]:
    """Convert (256, 3) PLAYPAL array into 0x00RRGGBB normal and ~62%-shaded palettes."""
    pal_rgb: List[int] = []
    pal_dark_rgb: List[int] = []
    for i in range(256):
        r, g, b = int(palette[i, 0]), int(palette[i, 1]), int(palette[i, 2])
        pal_rgb.append((r << 16) | (g << 8) | b)
        dr = (r * DARK_SCALE_NUM + (1 << (DARK_SCALE_SHIFT - 1))) >> DARK_SCALE_SHIFT
        dg = (g * DARK_SCALE_NUM + (1 << (DARK_SCALE_SHIFT - 1))) >> DARK_SCALE_SHIFT
        db = (b * DARK_SCALE_NUM + (1 << (DARK_SCALE_SHIFT - 1))) >> DARK_SCALE_SHIFT
        pal_dark_rgb.append((dr << 16) | (dg << 8) | db)
    return pal_rgb, pal_dark_rgb


def _extract_patch_fixed(wad: DoomWad, lump: str, out_w: int, out_h: int, mode: str) -> np.ndarray:
    """Extract a WAD patch to exact (out_h, out_w) uint8 array preserving TRANSPARENT_IDX."""
    if mode == "crop_resample":
        return wad.resample_patch(lump, out_w, out_h, crop_transparent=True)
    if mode == "resample":
        return wad.resample_patch(lump, out_w, out_h, crop_transparent=False)
    if mode == "center_pad":
        patch = wad.decode_patch(lump)
        img = patch.pixels
        h, w = img.shape
        if w == out_w and h == out_h:
            return img.copy()
        if w <= out_w and h <= out_h:
            canvas = np.full((out_h, out_w), TRANSPARENT_IDX, dtype=np.uint8)
            ox = (out_w - w) // 2
            oy = (out_h - h) // 2
            canvas[oy : oy + h, ox : ox + w] = img
            return canvas
        return wad.resample_patch(lump, out_w, out_h, crop_transparent=False)
    raise ValueError(f"Unknown patch mode: {mode}")


def extract_e1m1_assets(wad: DoomWad) -> E1M1AssetPack:
    """Extract all E1M1 visual assets from a genuine DOOM1.WAD and LZSS-compress them."""
    pal_rgb, pal_dark_rgb = _pack_palettes(wad.palette)

    blob = bytearray()
    entries: List[AssetEntry] = []
    offsets: Dict[str, int] = {}

    def append_asset(name: str, lump: str, data: bytes, width: int, height: int, layout: str) -> int:
        assert len(data) == width * height, f"{name}: expected {width * height} B, got {len(data)} B"
        off = len(blob)
        blob.extend(data)
        entries.append(AssetEntry(name, lump, off, width, height, len(data), layout))
        offsets[name] = off
        return off

    # 1. 7 Wall Textures (32x32 each, column-major: tex_idx * 1024 + u * 32 + v)
    offsets["TEX"] = len(blob)
    for tname in WALL_TEXTURE_NAMES:
        tex_vu = wad.decode_wall_texture(tname, WALL_TEX_W, WALL_TEX_H)
        assert tex_vu.shape == (WALL_TEX_H, WALL_TEX_W)
        # Transpose [v, u] -> [u, v] so vertical wall strips on ARM read contiguous bytes
        tex_uv = np.ascontiguousarray(tex_vu.T, dtype=np.uint8)
        append_asset(f"TEX_{tname}", tname, tex_uv.tobytes(), WALL_TEX_W, WALL_TEX_H, "col-major")

    # 2. Sprites: Pistol (3), Zombieman (3), Imp (3), Medkit (1)
    for cname, lump, w, h, mode in SPRITE_SPECS:
        img = _extract_patch_fixed(wad, lump, w, h, mode)
        append_asset(cname, lump, np.ascontiguousarray(img, dtype=np.uint8).tobytes(), w, h, "row-major")

    # 3. Doomguy Faces (5 frames, 24x28 each, contiguous)
    offsets["FACE"] = len(blob)
    for cname, lump in FACE_SPECS:
        img = _extract_patch_fixed(wad, lump, FACE_W, FACE_H, "resample")
        append_asset(cname, lump, np.ascontiguousarray(img, dtype=np.uint8).tobytes(), FACE_W, FACE_H, "row-major")

    # 4. Status Bar (STBAR, 320x32 native 1:1)
    stbar = _extract_patch_fixed(wad, "STBAR", STBAR_W, STBAR_H, "resample")
    append_asset("STBAR", "STBAR", np.ascontiguousarray(stbar, dtype=np.uint8).tobytes(), STBAR_W, STBAR_H, "row-major")

    # 5. DOOM Red HUD Digits (STTNUM0..9, 10 frames, 14x16 each, contiguous)
    offsets["DIGIT"] = len(blob)
    for d in range(DIGIT_COUNT):
        lump = f"STTNUM{d}"
        img = _extract_patch_fixed(wad, lump, DIGIT_W, DIGIT_H, "center_pad")
        append_asset(lump, lump, np.ascontiguousarray(img, dtype=np.uint8).tobytes(), DIGIT_W, DIGIT_H, "row-major")

    raw_blob = bytes(blob)
    lz_blob = _lz_encode(raw_blob)

    # Bit-exact round-trip verification matching pi/runtime/lz.h
    decoded = lz_decode(lz_blob, len(raw_blob))
    if decoded != raw_blob:
        raise RuntimeError("LZSS round-trip verification failed!")

    return E1M1AssetPack(
        pal_rgb=pal_rgb,
        pal_dark_rgb=pal_dark_rgb,
        raw_blob=raw_blob,
        lz_blob=lz_blob,
        entries=entries,
        offsets=offsets,
        wad_lumps=len(wad.lumps),
    )


def _format_u32_array(name: str, values: List[int], per_line: int = 8) -> str:
    lines: List[str] = []
    for i in range(0, len(values), per_line):
        chunk = ", ".join(f"0x{v:06x}u" for v in values[i : i + per_line])
        lines.append(f"    {chunk},")
    return f"static const uint32_t {name}[{len(values)}] = {{\n" + "\n".join(lines) + "\n};\n"


def _format_u8_array(name: str, data: bytes, per_line: int = 16) -> str:
    lines: List[str] = []
    for i in range(0, len(data), per_line):
        chunk = ", ".join(f"0x{b:02x}" for b in data[i : i + per_line])
        lines.append(f"    {chunk},")
    return f"static const uint8_t {name}[{len(data)}] = {{\n" + "\n".join(lines) + "\n};\n"


def generate_e1m1_assets_header(pack: E1M1AssetPack) -> str:
    """Render `pi/firmware/demo_e1m1_hdmi/e1m1_assets.h` C header content."""
    off = pack.offsets
    lines: List[str] = [
        "#pragma once",
        "#include <stdint.h>",
        "",
        "/* Auto-generated by `uv run python -m vpu8.doom_wad.assets` from genuine DOOM1.WAD.",
        f" * Raw asset blob : {len(pack.raw_blob)} bytes",
        f" * LZSS asset blob: {len(pack.lz_blob)} bytes ({100.0 * len(pack.lz_blob) / len(pack.raw_blob):.1f}% of raw)",
        f" * Palettes (x2)  : {pack.pal_bytes} bytes (256 x 0x00RRGGBB normal + ~62% shaded)",
        f" * Total embedded : {pack.total_embedded_bytes} bytes",
        " *",
        " * Decompress `e1m1_asset_lz` into a `uint8_t[E1M1_ASSET_RAW_LEN]` buffer with:",
        " *   vpu8_lz_decode(e1m1_asset_lz, E1M1_ASSET_LZ_LEN, buf, E1M1_ASSET_RAW_LEN);",
        " *",
        " * Pixel layouts inside decompressed buffer:",
        " *   - Wall textures (7 x 32x32): COLUMN-MAJOR `buf[E1M1_TEX_OFF + tex_idx*1024 + u*32 + v]`",
        " *   - Sprites, faces, STBAR, digits: ROW-MAJOR `buf[off + y*W + x]`",
        " *   - Transparent sprite pixel sentinel: `E1M1_TRANSPARENT_IDX` (255u)",
        " */",
        "",
        f"#define E1M1_TRANSPARENT_IDX   {TRANSPARENT_IDX}u",
        f"#define E1M1_ASSET_RAW_LEN     {len(pack.raw_blob)}u",
        f"#define E1M1_ASSET_LZ_LEN      {len(pack.lz_blob)}u",
        "",
        "/* 7 Wall Textures (32x32 column-major: tex_idx = wall_tex_id - 1) */",
        f"#define E1M1_TEX_OFF           {off['TEX']}u",
        f"#define E1M1_TEX_COUNT         {len(WALL_TEXTURE_NAMES)}u",
        f"#define E1M1_TEX_W             {WALL_TEX_W}u",
        f"#define E1M1_TEX_H             {WALL_TEX_H}u",
        f"#define E1M1_TEX_STRIDE        {WALL_TEX_STRIDE}u",
    ]
    for idx, tname in enumerate(WALL_TEXTURE_NAMES):
        lines.append(f"#define E1M1_TEX_{tname:<13} {idx}u")
    for tname in WALL_TEXTURE_NAMES:
        lines.append(f"#define E1M1_TEX_{tname}_OFF   {off[f'TEX_{tname}']}u")

    lines.extend([
        "",
        "/* Doomguy Pistol sprites (row-major, TRANSPARENT_IDX = 255) */",
        f"#define E1M1_PISGA_OFF         {off['PISGA']}u",
        "#define E1M1_PISGA_W           48u",
        "#define E1M1_PISGA_H           52u",
        f"#define E1M1_PISGB_OFF         {off['PISGB']}u",
        "#define E1M1_PISGB_W           56u",
        "#define E1M1_PISGB_H           58u",
        f"#define E1M1_PISFA_OFF         {off['PISFA']}u",
        "#define E1M1_PISFA_W           36u",
        "#define E1M1_PISFA_H           32u",
        "",
        "/* Zombieman sprites (idle, pain, corpse; row-major) */",
        f"#define E1M1_POSSA_OFF         {off['POSSA']}u",
        "#define E1M1_POSSA_W           32u",
        "#define E1M1_POSSA_H           42u",
        f"#define E1M1_POSSG_OFF         {off['POSSG']}u",
        "#define E1M1_POSSG_W           32u",
        "#define E1M1_POSSG_H           42u",
        f"#define E1M1_POSSL_OFF         {off['POSSL']}u",
        "#define E1M1_POSSL_W           36u",
        "#define E1M1_POSSL_H           16u",
        "",
        "/* Imp sprites (idle, pain, corpse; row-major) */",
        f"#define E1M1_TROOA_OFF         {off['TROOA']}u",
        "#define E1M1_TROOA_W           32u",
        "#define E1M1_TROOA_H           42u",
        f"#define E1M1_TROOG_OFF         {off['TROOG']}u",
        "#define E1M1_TROOG_W           32u",
        "#define E1M1_TROOG_H           42u",
        f"#define E1M1_TROOM_OFF         {off['TROOM']}u",
        "#define E1M1_TROOM_W           40u",
        "#define E1M1_TROOM_H           18u",
        "",
        "/* Medkit pickup sprite (row-major) */",
        f"#define E1M1_MEDIA_OFF         {off['MEDIA']}u",
        "#define E1M1_MEDIA_W           24u",
        "#define E1M1_MEDIA_H           16u",
        "",
        "/* Doomguy HUD Faces (5 contiguous 24x28 frames; row-major) */",
        f"#define E1M1_FACE_OFF          {off['FACE']}u",
        f"#define E1M1_FACE_COUNT        {len(FACE_SPECS)}u",
        f"#define E1M1_FACE_W            {FACE_W}u",
        f"#define E1M1_FACE_H            {FACE_H}u",
        f"#define E1M1_FACE_STRIDE       {FACE_STRIDE}u",
        f"#define E1M1_STFST01_OFF       {off['STFST01']}u",
        f"#define E1M1_STFST11_OFF       {off['STFST11']}u",
        f"#define E1M1_STFST21_OFF       {off['STFST21']}u",
        f"#define E1M1_STFOUCH0_OFF      {off['STFOUCH0']}u",
        f"#define E1M1_STFDEAD0_OFF      {off['STFDEAD0']}u",
        "",
        "/* Classic DOOM Status Bar (STBAR, 320x32 native; row-major) */",
        f"#define E1M1_STBAR_OFF         {off['STBAR']}u",
        f"#define E1M1_STBAR_W           {STBAR_W}u",
        f"#define E1M1_STBAR_H           {STBAR_H}u",
        "",
        "/* DOOM Red HUD Digits STTNUM0..9 (10 contiguous 14x16 frames; row-major) */",
        f"#define E1M1_DIGIT_OFF         {off['DIGIT']}u",
        f"#define E1M1_DIGIT_COUNT       {DIGIT_COUNT}u",
        f"#define E1M1_DIGIT_W           {DIGIT_W}u",
        f"#define E1M1_DIGIT_H           {DIGIT_H}u",
        f"#define E1M1_DIGIT_STRIDE      {DIGIT_STRIDE}u",
        "#define E1M1_STTNUM_OFF(d)     (E1M1_DIGIT_OFF + (uint32_t)(d) * E1M1_DIGIT_STRIDE)",
        "",
        "/* Genuine DOOM1.WAD PLAYPAL (0x00RRGGBB for direct 32-bpp HDMI blitting) */",
        _format_u32_array("e1m1_pal", pack.pal_rgb).rstrip(),
        "",
        "/* Pre-shaded ~62% PLAYPAL for N/S directional shading & distance fog (zero runtime RGB math) */",
        _format_u32_array("e1m1_pal_dark", pack.pal_dark_rgb).rstrip(),
        "",
        "/* LZSS-compressed contiguous palette-indexed asset blob (decode via pi/runtime/lz.h) */",
        _format_u8_array("e1m1_asset_lz", pack.lz_blob).rstrip(),
        "",
    ])
    return "\n".join(lines)


def write_e1m1_assets_header(
    wad_path: Optional[str] = None,
    out_path: pathlib.Path = DEFAULT_HEADER_PATH,
) -> E1M1AssetPack:
    """Extract assets from DOOM1.WAD, verify round-trip LZSS, and write C header."""
    wad = DoomWad.from_file(wad_path)
    pack = extract_e1m1_assets(wad)
    header = generate_e1m1_assets_header(pack)
    out_path = pathlib.Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(header, encoding="ascii")
    return pack


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Extract genuine DOOM1.WAD visual assets and emit compact LZSS C header."
    )
    ap.add_argument("--wad", default=None, help="Path to DOOM1.WAD or doom1_wad.c (auto-detected if omitted)")
    ap.add_argument("--out", default=str(DEFAULT_HEADER_PATH), help="Output C header path")
    args = ap.parse_args(argv)

    out_path = pathlib.Path(args.out)
    pack = write_e1m1_assets_header(wad_path=args.wad, out_path=out_path)

    print(f"Wrote {out_path}")
    print(f"  WAD lumps      : {pack.wad_lumps}")
    print(f"  Raw asset blob : {len(pack.raw_blob):6d} bytes")
    print(f"  LZSS asset blob: {len(pack.lz_blob):6d} bytes ({100.0 * len(pack.lz_blob) / len(pack.raw_blob):.1f}% of raw)")
    print(f"  Palettes (x2)  : {pack.pal_bytes:6d} bytes")
    print(f"  Total embedded : {pack.total_embedded_bytes:6d} bytes ({pack.total_embedded_bytes / 1024.0:.2f} KB)")
    print("  LZSS round-trip: VERIFIED OK")
    print("  Asset layout:")
    for e in pack.entries:
        print(f"    {e.name:<14} ({e.lump:<8}) off={e.offset:5d}  {e.width:3d}x{e.height:<2d}  {e.size:5d} B  [{e.layout}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
