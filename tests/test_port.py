"""
בדיקה שההעתקה מהנגן זהה למקור: מריץ את קוד ה-TypeScript של Kauto ואת הגרסה כאן על אותו שמע ומשווה.
דורש: עותק של kauto-music-player (משתנה הסביבה KAUTO), node + npx, ffmpeg, וקובץ שמע כלשהו (TEST_AUDIO).
    KAUTO=../kauto-music-player TEST_AUDIO=song.mp3 python -m pytest tests/test_port.py
"""
import json
import os
import subprocess
import tempfile

import numpy as np
import pytest

from nigunlab.kauto_port import patch_starts, frame_count, harmony_profile, live_features
from nigunlab.measures import decode

KAUTO, AUDIO = os.environ.get('KAUTO'), os.environ.get('TEST_AUDIO')


@pytest.mark.skipif(not (KAUTO and AUDIO), reason='KAUTO / TEST_AUDIO not set')
def test_matches_kauto():
    y = decode(AUDIO, limit_sec=481)
    with tempfile.NamedTemporaryFile(suffix='.f32', delete=False) as f:
        y.astype('<f4').tofile(f.name)
    here = os.path.dirname(__file__)
    out = subprocess.run(['npx', '-y', 'tsx', os.path.join(here, 'kauto_ref.mts'), f.name],
                         capture_output=True, text=True, check=True, env={**os.environ, 'KAUTO': os.path.abspath(KAUTO)})
    ref = json.loads(out.stdout)
    st = patch_starts(frame_count(len(y)), 40)
    assert st == ref['starts']
    assert np.abs(harmony_profile(y, st) - np.array(ref['harm'])).max() < 1e-6
    assert np.abs(live_features(y) - np.array(ref['live'])).max() < 1e-6
