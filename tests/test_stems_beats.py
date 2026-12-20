"""
בדיקות לקריאת vdjstems ולרשת הפעמות, על קובץ סינתטי בפורמט של VirtualDJ (MP4 עם 5 ערוצי אודיו,
בסדר: 0 שירה, 1 היי-האט, 2 בס, 3 כלים, 4 תוף בס). כל ערוץ שונה וניתן לזיהוי, כך שבודקים גם את הסדר.
"""
import os
import subprocess
import tempfile

import numpy as np
import soundfile as sf

from nigunlab.kauto_port import SAMPLE_RATE as SR
from nigunlab.stems import decode_stems, is_stems, STEM_KEYS, mix
from nigunlab.beats import beat_grid

rng = np.random.default_rng(11)
BPM = 120
BEAT = 60 / BPM


def make_song(meter=4, bars=24, offset=0.5):
    """שיר סינתטי: תוף בס בראש התיבה (ובארבע רבעים גם ב-3), היי-האט בשמיניות, בס שמתחלף בכל תיבה,
    אקורדים בכלים, ומלודיה בשירה. offset = זמן הפעמה הראשונה (ראש תיבה)."""
    dur = offset + bars * meter * BEAT + 1
    n = int(dur * SR)
    t = np.arange(n) / SR
    st = {k: np.zeros(n) for k in STEM_KEYS}
    roots = [0, 5, 7, 3]
    for b in range(bars * meter):
        a = offset + b * BEAT
        i = int(a * SR)
        pos = b % meter
        if pos == 0 or (meter == 4 and pos == 2):
            L = int(0.15 * SR)
            tt = np.arange(L) / SR
            st['kick'][i:i + L] += np.sin(2 * np.pi * (60 + 80 * np.exp(-tt * 40)) * tt) * np.exp(-tt * 18)
        for h in (0, 0.5):  # שמיניות
            j = int((a + h * BEAT) * SR); L = int(0.03 * SR)
            st['hihat'][j:j + L] += 0.3 * rng.normal(0, 1, L) * np.exp(-np.arange(L) / (0.005 * SR))
        bar = b // meter
        root = 55 * 2 ** (roots[bar % 4] / 12)
        L = int(BEAT * SR * 0.9); tt = np.arange(L) / SR
        st['bass'][i:i + L] += 0.5 * np.sin(2 * np.pi * root * tt) * np.exp(-tt * 2)
        chord = [4 * root * 2 ** (k / 12) for k in (0, 4, 7)]
        st['instruments'][i:i + L] += 0.15 * sum(np.sin(2 * np.pi * f * tt) for f in chord) * np.exp(-tt * 3)
        mel = 440 * 2 ** (rng.choice([0, 2, 4, 5, 7]) / 12)
        st['vocal'][i:i + L] += 0.2 * sum(0.6 ** h * np.sin(2 * np.pi * mel * (h + 1) * tt) for h in range(6))
    return {k: (v / (np.abs(v).max() + 1e-9) * 0.5).astype(np.float32) for k, v in st.items()}, offset


def write_vdjstems(stems: dict, path: str):
    d = tempfile.mkdtemp()
    ins = []
    for k in STEM_KEYS:
        p = os.path.join(d, k + '.wav'); sf.write(p, stems[k], SR); ins += ['-i', p]
    maps = sum((['-map', f'{i}:a'] for i in range(5)), [])
    subprocess.run(['ffmpeg', '-v', 'error', '-y', *ins, *maps, '-c:a', 'aac', '-b:a', '128k', '-f', 'mp4', path],
                   check=True)


def test_vdjstems_read_in_order():
    stems, _ = make_song(bars=8)
    path = os.path.join(tempfile.mkdtemp(), 'שיר.vdjstems')
    write_vdjstems(stems, path)
    assert is_stems(path)
    got = decode_stems(path)
    # כל ערוץ שנקרא הכי דומה (ספקטרום עוצמה) לערוץ המקורי באותו מקום
    def spec(x):
        s = np.abs(np.fft.rfft(x[:SR * 8]))
        return s / (np.linalg.norm(s) + 1e-9)
    for i, k in enumerate(STEM_KEYS):
        sims = [float(np.dot(spec(got[k]), spec(stems[j]))) for j in STEM_KEYS]
        assert int(np.argmax(sims)) == i, (k, sims)


def test_beat_grid_4_4_with_stems():
    stems, off = make_song(meter=4)
    g = beat_grid(mix(stems), stems, 110)
    assert abs(g['bpm'] - BPM) < 2, g['bpm']
    assert g['meter'] == 4, g
    # ראש התיבה: אחד מראשי התיבות האמיתיים (offset + k * 4 פעמות), בדיוק של 70 מ"ש
    k = round((g['first_downbeat'] - off) / (4 * BEAT))
    assert abs(g['first_downbeat'] - (off + k * 4 * BEAT)) < 0.07, g['first_downbeat']


def test_beat_grid_3_4_with_stems():
    stems, off = make_song(meter=3)
    g = beat_grid(mix(stems), stems, 110)
    assert g['meter'] == 3, g
    k = round((g['first_downbeat'] - off) / (3 * BEAT))
    assert abs(g['first_downbeat'] - (off + k * 3 * BEAT)) < 0.07, g['first_downbeat']


def test_beat_grid_without_stems():
    stems, off = make_song(meter=4)
    g = beat_grid(mix(stems), None, 110)
    assert abs(g['bpm'] - BPM) < 2 and g['meter'] == 4, g
