#!/usr/bin/env python3
"""Genera los iconos de la PWA sin dependencias: una mini red neuronal abstracta.

Dibujo propio (nodos y conexiones), sin arte oficial de Pokémon.
Escribe PNG con zlib/struct de la biblioteca estándar.
"""
from __future__ import annotations

import math
import struct
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def write_png(path: Path, size: int, pixels: bytearray) -> None:
    raw = bytearray()
    stride = size * 4
    for y in range(size):
        raw.append(0)
        raw.extend(pixels[y * stride:(y + 1) * stride])

    def chunk(kind: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + kind + data
                + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF))

    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(bytes(raw), 9))
           + chunk(b"IEND", b""))
    path.write_bytes(png)
    print(f"{path.name}: {len(png)} bytes")


def lerp(a, b, t):
    return tuple(round(a[i] + (b[i] - a[i]) * t) for i in range(3))


def render(size: int, pad_ratio: float) -> bytearray:
    px = bytearray(size * size * 4)
    top, bottom = (23, 37, 84), (29, 78, 216)
    for y in range(size):
        color = lerp(top, bottom, y / max(size - 1, 1))
        for x in range(size):
            i = (y * size + x) * 4
            px[i:i + 4] = bytes((*color, 255))

    pad = size * pad_ratio
    span = size - 2 * pad
    # Capas de la red: 3 entradas, 4 ocultos, 2 salidas (una destacada).
    layers = [
        [(pad, pad + span * f) for f in (0.18, 0.5, 0.82)],
        [(size / 2, pad + span * f) for f in (0.08, 0.36, 0.64, 0.92)],
        [(size - pad, pad + span * f) for f in (0.3, 0.7)],
    ]

    def blend(x, y, color, alpha):
        if 0 <= x < size and 0 <= y < size:
            i = (y * size + x) * 4
            for c in range(3):
                px[i + c] = round(px[i + c] * (1 - alpha) + color[c] * alpha)

    def line(p, q, color, width, alpha):
        steps = int(max(abs(q[0] - p[0]), abs(q[1] - p[1]))) + 1
        r = max(1, round(width / 2))
        for s in range(steps + 1):
            cx = p[0] + (q[0] - p[0]) * s / steps
            cy = p[1] + (q[1] - p[1]) * s / steps
            for dy in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    if dx * dx + dy * dy <= r * r:
                        blend(round(cx) + dx, round(cy) + dy, color, alpha)

    def disc(center, radius, color):
        cx, cy = center
        for y in range(int(cy - radius - 1), int(cy + radius + 2)):
            for x in range(int(cx - radius - 1), int(cx + radius + 2)):
                d = math.hypot(x - cx, y - cy)
                if d <= radius:
                    blend(x, y, color, 1.0)
                elif d <= radius + 1:
                    blend(x, y, color, radius + 1 - d)

    for a, b in zip(layers, layers[1:]):
        for p in a:
            for q in b:
                line(p, q, (147, 197, 253), size * 0.012, 0.55)
    radius = size * 0.052
    for layer in layers:
        for node in layer:
            disc(node, radius, (255, 255, 255))
    disc(layers[-1][0], radius * 1.25, (245, 158, 11))  # acción elegida
    return px


def main() -> int:
    icons = ROOT / "icons"
    icons.mkdir(exist_ok=True)
    write_png(icons / "icon-192.png", 192, render(192, 0.16))
    write_png(icons / "icon-512.png", 512, render(512, 0.16))
    write_png(icons / "icon-maskable-512.png", 512, render(512, 0.24))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
