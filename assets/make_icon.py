"""Draws assets/evalprog.ico (R(H) loop with a higher-harmonics trace). Needs Pillow: python assets/make_icon.py"""
import math
from pathlib import Path

from PIL import Image, ImageDraw

S = 1024
img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
d = ImageDraw.Draw(img)
d.rounded_rectangle((0, 0, S - 1, S - 1), radius=210, fill=(18, 38, 74, 255))
d.rounded_rectangle((40, 40, S - 41, S - 41), radius=180, outline=(60, 100, 170, 255), width=10)
# axes
d.line((150, 512, 874, 512), fill=(120, 150, 200, 255), width=14)
d.line((512, 150, 512, 874), fill=(120, 150, 200, 255), width=14)


def loop(sign, color, width):
    pts = []
    for i in range(121):
        b = -1 + 2 * i / 120
        b = b if sign > 0 else -b
        y = math.tanh(3.2 * (b - 0.22 * sign)) * 0.62 - 0.12 * math.exp(-8 * b * b) * sign
        pts.append((512 + b * 330, 512 - y * 330))
    d.line(pts, fill=color, width=width, joint="curve")


loop(1, (255, 170, 60, 255), 44)    # up sweep
loop(-1, (90, 200, 255, 255), 44)   # down sweep
# second harmonic: small oscillation
pts = [(512 + (-1 + 2 * i / 120) * 330, 700 + 55 * math.sin(i / 120 * 6 * math.pi) * math.exp(-((i - 60) / 45) ** 2)) for i in range(121)]
d.line(pts, fill=(140, 230, 160, 255), width=22, joint="curve")
out = Path(__file__).with_name("evalprog.ico")
img.save(out, sizes=[(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (16, 16)])
img.resize((256, 256)).save(out.with_suffix(".png"))
print(out)
