# AudioMuse-AI - https://github.com/NeptuneHub/AudioMuse-AI
# Copyright (C) 2025 NeptuneHub
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License v3.0. See the LICENSE file
# in the project root or <https://github.com/NeptuneHub/AudioMuse-AI/blob/main/LICENSE>

"""Cover images of the clustering playlists in tasks/playlist_cover.py.

Main Features:
* The title drops a chunk suffix and the subtitle names the part or the week
* The cover is a square JPEG, the same playlist always gets the same cover, and missing scores still render
* The ring arcs follow the strongest labels and every label keeps its colour
"""

import datetime
import io

import pytest
from PIL import Image

from tasks import playlist_cover

WEDNESDAY = datetime.date(2026, 11, 18)


def test_a_plain_name_gets_the_week_and_its_dates():
    assert playlist_cover.cover_text('Ambient', WEDNESDAY) == ('Ambient', 'Week 47 · 16 to 22 Nov 2026')


def test_a_chunk_suffix_becomes_the_part_number():
    assert playlist_cover.cover_text('Energetic Electronic (2)', WEDNESDAY) == ('Energetic Electronic', 'Part 2 · Week 47')


def test_a_week_across_two_months_names_both():
    title, subtitle = playlist_cover.cover_text('Mix', datetime.date(2026, 12, 2))

    assert subtitle == 'Week 49 · 30 Nov to 6 Dec 2026'


def test_a_week_across_two_years_names_both():
    _, subtitle = playlist_cover.cover_text('Mix', datetime.date(2026, 12, 30))

    assert subtitle == 'Week 53 · 28 Dec 2026 to 3 Jan 2027'


def test_the_cover_is_a_square_jpeg():
    data = playlist_cover.render_playlist_cover('Rock Fast Happy', {'rock': 0.7, 'happy': 0.6}, today=WEDNESDAY, size=300)

    image = Image.open(io.BytesIO(data))
    assert image.format == 'JPEG'
    assert image.size == (300, 300)


def test_the_same_playlist_gets_the_same_cover():
    scores = {'indie': 0.5, 'sad': 0.6}

    first = playlist_cover.render_playlist_cover('Late Nights', scores, today=WEDNESDAY, size=200)
    second = playlist_cover.render_playlist_cover('Late Nights', scores, today=WEDNESDAY, size=200)

    assert first == second


def test_missing_scores_and_a_long_name_still_render():
    name = 'An Unusually Long Playlist Name That Needs Several Lines To Fit Anywhere'

    data = playlist_cover.render_playlist_cover(name, None, today=WEDNESDAY, size=200)

    assert Image.open(io.BytesIO(data)).size == (200, 200)


def test_the_ring_keeps_the_five_strongest_labels_in_order():
    scores = {'rock': 0.1, 'pop': 0.6, 'jazz': 0.3, 'happy': 0.2, 'sad': 0.05, 'metal': 0.4, 'folk': 0.005}

    segments = playlist_cover._segments(scores)

    assert [label for label, _, _ in segments] == ['pop', 'metal', 'jazz', 'happy', 'rock']
    assert sum(weight for _, weight, _ in segments) == pytest.approx(1.0)


def test_a_label_keeps_its_colour_across_playlists():
    first = dict((label, colour) for label, _, colour in playlist_cover._segments({'rock': 0.9, 'pop': 0.1}))
    second = dict((label, colour) for label, _, colour in playlist_cover._segments({'rock': 0.2, 'jazz': 0.8}))

    assert first['rock'] == second['rock']


def test_the_emotional_features_choose_the_background():
    calm = playlist_cover._background_hues({'relaxed': 0.9, 'sad': 0.3})
    angry = playlist_cover._background_hues({'aggressive': 0.9})

    assert calm == (playlist_cover._FEATURE_HUES['relaxed'][0], playlist_cover._FEATURE_HUES['sad'][1])
    assert angry == playlist_cover._FEATURE_HUES['aggressive']
    assert playlist_cover._background_hues({}) == playlist_cover._NEUTRAL_HUES
