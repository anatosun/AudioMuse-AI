# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Cover images for the playlists that clustering creates.

A cover is a square JPEG drawn with Pillow: a grainy gradient background, a ring of radial bars, the playlist name in large type and a subtitle with the week of the run. The bars show the cluster's centroid scores: each of the strongest genre and mood labels gets an arc of the ring in its own colour, and the bar lengths grow with the label's score. The background colours follow the cluster's emotional features (aggressive, happy, relaxed, sad, party, danceable), so a calm cluster gets cool colours and an aggressive one warm colours. The bar pattern is seeded from the playlist name, so the same playlist always gets the same cover.

Main Features:
* render_playlist_cover: playlist name and centroid scores to JPEG bytes.
* cover_text: splits a chunk suffix such as " (2)" off the name and builds the subtitle ("Part 2 · Week 47" or "Week 47 · 16 to 22 Nov 2026").
* The Inter fonts ship in static/fonts; Pillow's default font is the fallback when they are missing.
"""

import colorsys
import datetime
import hashlib
import io
import logging
import math
import os
import re

import numpy as np

from config import PLAYLIST_COVER_FONT_DIR, PLAYLIST_COVER_LABEL, OTHER_FEATURE_LABELS

logger = logging.getLogger(__name__)

COVER_SIZE = 1000
JPEG_QUALITY = 90
BAR_COUNT = 140
MAX_SEGMENTS = 5
MAX_TITLE_LINES = 3

TITLE_FONT_FILE = 'InterDisplay-ExtraBold.ttf'
TEXT_FONT_FILE = 'Inter-Medium.ttf'

_CHUNK_SUFFIX = re.compile(r'^(?P<base>.*\S)\s+\((?P<part>\d+)\)$')

_FEATURE_HUES = {
    'aggressive': (0.0, 0.02),
    'happy': (0.11, 0.07),
    'party': (0.85, 0.75),
    'danceable': (0.78, 0.92),
    'relaxed': (0.48, 0.55),
    'sad': (0.63, 0.68),
}
_NEUTRAL_HUES = (0.58, 0.66)

_SEGMENT_PALETTE = (
    (247, 214, 92), (232, 134, 246), (124, 118, 246), (98, 222, 236), (244, 128, 128),
    (154, 214, 150), (250, 176, 112), (170, 196, 250), (240, 150, 190), (196, 226, 120),
)

_font_cache = {}


def cover_text(playlist_name, today=None):
    """Return ``(title, subtitle)`` for ``playlist_name``.

    Clustering splits a long playlist into chunks named ``Name (2)``, ``Name (3)`` and so on. The title drops that suffix and the subtitle names the part; a playlist without a suffix gets the date range of the week instead.
    """
    today = today or datetime.date.today()
    week = today.isocalendar()[1]
    match = _CHUNK_SUFFIX.match(playlist_name or '')
    if match:
        return match.group('base'), f"Part {int(match.group('part'))} · Week {week}"
    monday = today - datetime.timedelta(days=today.weekday())
    sunday = monday + datetime.timedelta(days=6)
    if monday.month == sunday.month:
        span = f"{monday.day} to {sunday.day} {sunday:%b %Y}"
    elif monday.year == sunday.year:
        span = f"{monday.day} {monday:%b} to {sunday.day} {sunday:%b %Y}"
    else:
        span = f"{monday.day} {monday:%b %Y} to {sunday.day} {sunday:%b %Y}"
    return (playlist_name or '').strip(), f"Week {week} · {span}"


def _seed(text):
    return int.from_bytes(hashlib.sha256(text.encode('utf-8')).digest()[:8], 'big')


def _font(file_name, size):
    from PIL import ImageFont

    key = (file_name, size)
    if key not in _font_cache:
        path = os.path.join(PLAYLIST_COVER_FONT_DIR, file_name)
        try:
            _font_cache[key] = ImageFont.truetype(path, size)
        except OSError:
            logger.warning("Cover font %s not found; using Pillow's default font", path)
            _font_cache[key] = ImageFont.load_default(size)
    return _font_cache[key]


def _rgb(hue, saturation, value):
    r, g, b = colorsys.hsv_to_rgb(hue % 1.0, saturation, value)
    return np.array([r, g, b]) * 255.0


def _background_hues(scores):
    weights = sorted(
        ((scores.get(label, 0.0), label) for label in _FEATURE_HUES),
        reverse=True,
    )
    strong = [label for weight, label in weights if weight > 0.05][:2]
    if not strong:
        return _NEUTRAL_HUES
    if len(strong) == 1:
        return _FEATURE_HUES[strong[0]]
    return _FEATURE_HUES[strong[0]][0], _FEATURE_HUES[strong[1]][1]


def _segments(scores):
    """Return the ``(label, weight, colour)`` arcs of the ring, strongest label first."""
    ranked = sorted(
        ((float(value), label) for label, value in (scores or {}).items() if float(value) > 0.01),
        reverse=True,
    )[:MAX_SEGMENTS]
    if not ranked:
        return [('', 1.0, _SEGMENT_PALETTE[0])]
    total = sum(value for value, _ in ranked)
    return [
        (label, value / total, _SEGMENT_PALETTE[_seed(label.casefold()) % len(_SEGMENT_PALETTE)])
        for value, label in ranked
    ]


def _background(size, hues, rng):
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / size
    first, second = _rgb(hues[0], 0.75, 0.62), _rgb(hues[1], 0.8, 0.5)
    dark = _rgb(hues[1], 0.6, 0.12)
    diagonal = np.clip((xx * 0.55 + yy * 0.45), 0.0, 1.0)[..., None]
    image = first * (1.0 - diagonal) + second * diagonal
    for _ in range(3):
        cx, cy = rng.uniform(0.0, 1.0, 2)
        radius = rng.uniform(0.35, 0.6)
        tint = _rgb(hues[int(rng.integers(0, 2))] + rng.uniform(-0.06, 0.06), 0.85, 0.75)
        blob = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (radius ** 2)))[..., None]
        image = image * (1.0 - 0.45 * blob) + tint * 0.45 * blob
    corner = np.clip(1.0 - ((xx - 0.0) ** 2 + (yy - 0.0) ** 2) / 0.5, 0.0, 1.0)[..., None]
    image = image * (1.0 - 0.5 * corner) + dark * 0.5 * corner
    shade = np.clip((yy - 0.45) / 0.55, 0.0, 1.0)[..., None]
    return image * (1.0 - 0.35 * shade)


def _bar_lengths(segments, rng):
    angles = np.linspace(0.0, 2.0 * math.pi, BAR_COUNT, endpoint=False)
    wave = np.zeros(BAR_COUNT)
    for harmonic in range(2, 6):
        wave += rng.uniform(0.2, 1.0) / harmonic * np.sin(harmonic * angles + rng.uniform(0, 2 * math.pi))
    wave = (wave - wave.min()) / (np.ptp(wave) or 1.0)
    lengths = np.empty(BAR_COUNT)
    colours = []
    start = 0
    for index, (_, weight, colour) in enumerate(segments):
        end = BAR_COUNT if index == len(segments) - 1 else start + max(1, round(weight * BAR_COUNT))
        end = min(end, BAR_COUNT)
        strength = 0.55 + 0.45 * (weight / segments[0][1])
        lengths[start:end] = strength * (0.35 + 0.65 * wave[start:end])
        colours.extend([colour] * (end - start))
        start = end
    lengths *= rng.uniform(0.85, 1.0, BAR_COUNT)
    return angles, lengths, colours


def _draw_ring(image, centre, inner, reach, segments, rng):
    from PIL import Image, ImageDraw, ImageFilter

    layer = Image.new('RGBA', image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    width = max(2, image.size[0] // 220)
    angles, lengths, colours = _bar_lengths(segments, rng)
    for angle, length, colour in zip(angles, lengths, colours):
        direction = (math.sin(angle), -math.cos(angle))
        start = inner * 1.08
        end = start + length * reach
        draw.line(
            [
                (centre[0] + direction[0] * start, centre[1] + direction[1] * start),
                (centre[0] + direction[0] * end, centre[1] + direction[1] * end),
            ],
            fill=(*colour, 230),
            width=width,
        )
    glow = layer.filter(ImageFilter.GaussianBlur(image.size[0] / 120))
    image.alpha_composite(glow)
    image.alpha_composite(layer)
    lines = ImageDraw.Draw(image)
    thin = max(1, image.size[0] // 600)
    for radius, alpha in ((inner, 170), (inner * 0.82, 70)):
        lines.ellipse(
            [centre[0] - radius, centre[1] - radius, centre[0] + radius, centre[1] + radius],
            outline=(255, 255, 255, alpha),
            width=thin,
        )
    dot = image.size[0] / 140
    lines.ellipse([centre[0] - dot, centre[1] - dot, centre[0] + dot, centre[1] + dot], fill=(255, 255, 255, 230))


def _wrap(draw, words, font, max_width):
    lines, current = [], ''
    for word in words:
        candidate = f"{current} {word}".strip()
        if current and draw.textlength(candidate, font=font) > max_width:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


def _fit_title(draw, title, max_width, size):
    words = title.split() or [' ']
    font_size = int(size * 0.135)
    while font_size > size * 0.05:
        font = _font(TITLE_FONT_FILE, font_size)
        lines = _wrap(draw, words, font, max_width)
        if len(lines) <= MAX_TITLE_LINES and all(draw.textlength(line, font=font) <= max_width for line in lines):
            return font, lines
        font_size -= max(2, font_size // 20)
    font = _font(TITLE_FONT_FILE, font_size)
    return font, _wrap(draw, words, font, max_width)[:MAX_TITLE_LINES]


def _draw_text(image, title, subtitle, accent):
    from PIL import Image, ImageDraw, ImageFilter

    size = image.size[0]
    margin = size * 0.07
    draw = ImageDraw.Draw(image)

    label_font = _font(TEXT_FONT_FILE, int(size * 0.026))
    label_y = size * 0.07
    x = margin
    for char in (PLAYLIST_COVER_LABEL or '').upper():
        draw.text((x, label_y), char, font=label_font, fill=(255, 255, 255, 215))
        x += draw.textlength(char, font=label_font) + size * 0.0035
    rule_y = label_y + size * 0.05
    draw.rectangle([margin, rule_y, margin + size * 0.055, rule_y + size * 0.004], fill=(*accent, 255))

    subtitle_font = _font(TEXT_FONT_FILE, int(size * 0.032))
    subtitle_y = size * 0.915 - subtitle_font.size
    title_font, lines = _fit_title(draw, title, size - 2 * margin, size)
    line_height = title_font.size * 1.0
    top = subtitle_y - size * 0.025 - line_height * len(lines)

    shadow = Image.new('RGBA', image.size, (0, 0, 0, 0))
    shadow_draw = ImageDraw.Draw(shadow)
    for index, line in enumerate(lines):
        shadow_draw.text((margin, top + index * line_height + size * 0.006), line, font=title_font, fill=(0, 0, 0, 120))
    image.alpha_composite(shadow.filter(ImageFilter.GaussianBlur(size / 90)))

    for index, line in enumerate(lines):
        draw.text((margin, top + index * line_height), line, font=title_font, fill=(255, 255, 255, 255))
    draw.text((margin, subtitle_y), subtitle, font=subtitle_font, fill=(255, 255, 255, 205))


def render_playlist_cover(playlist_name, scores=None, today=None, size=COVER_SIZE):
    """Draw the cover of ``playlist_name`` and return it as JPEG bytes.

    ``scores`` is the cluster's centroid dict, label to score, as clustering stores it in ``playlist_centroids``. Genre labels and the emotional features in ``OTHER_FEATURE_LABELS`` share the ring; only the emotional features choose the background colours.
    """
    from PIL import Image

    scores = {str(k): float(v) for k, v in (scores or {}).items()}
    title, subtitle = cover_text(playlist_name, today)
    rng = np.random.default_rng(_seed(title))

    emotional = {label: scores.get(label, 0.0) for label in OTHER_FEATURE_LABELS}
    small = max(64, size // 4)
    background = np.clip(_background(small, _background_hues(emotional), rng), 0, 255).astype(np.uint8)
    smooth = np.asarray(Image.fromarray(background, 'RGB').resize((size, size), Image.Resampling.BICUBIC), dtype=np.int16)
    grain = rng.integers(-14, 15, (size, size, 1), dtype=np.int16)
    pixels = np.clip(smooth + grain, 0, 255).astype(np.uint8)
    image = Image.fromarray(pixels, 'RGB').convert('RGBA')

    segments = _segments(scores)
    _draw_ring(image, (size * 0.6, size * 0.34), size * 0.15, size * 0.145, segments, rng)
    _draw_text(image, title, subtitle, segments[0][2])

    buffer = io.BytesIO()
    image.convert('RGB').save(buffer, format='JPEG', quality=JPEG_QUALITY, optimize=True)
    return buffer.getvalue()
