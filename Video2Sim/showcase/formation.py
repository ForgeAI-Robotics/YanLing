"""Sample the literal wordmark and project it onto the floor under the cast."""

from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont

WORDMARK = "YanLing"


@lru_cache
def mask():
    font = ImageFont.truetype("DejaVuSans-Bold.ttf", 380)
    x, y, r, b = font.getbbox(WORDMARK)
    image = Image.new("L", (r - x + 20, b - y + 20))
    ImageDraw.Draw(image).text((10 - x, 10 - y), WORDMARK, font=font, fill=255)
    return np.array(image)[::-1].copy()


def formation():
    image = mask()
    h, w = image.shape
    pts = []
    for row, y in enumerate(np.arange(14, h, 20)):
        for x in np.arange(12 + 11 * (row % 2), w, 23):
            if image[y, x] > 128:
                pts.append((x - w / 2, y - h / 2))
    return np.array(pts) * 184 / w
