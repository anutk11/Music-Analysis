"""
בדיקה לזיהוי "אותו לחן" על מלודיות סינתטיות (שירה בצליל הרמוני עם ויברטו וגלישות):
- אותה מלודיה בסולם אחר (2.5 חצאי טון, כולל רבע טון), בטמפו אחר ולא אחיד, עם הדהוד -> נמצאת
- מלודיה אחרת באותו טווח ובאותו סגנון -> לא נמצאת
"""
import numpy as np

from nigunlab.measures import lead_pitch
from nigunlab.melody import contour, melody_match
from nigunlab.kauto_port import SAMPLE_RATE as SR


def melody(notes, durs, shift_cents=0.0, tempo=1.0, seed=0):
    rng = np.random.default_rng(seed)
    f = []
    prev = None
    for k, (n, d) in enumerate(zip(notes, durs)):
        d = d / (tempo if np.isscalar(tempo) else tempo[k % len(tempo)])
        m = int(d * 1000)
        tt = np.arange(m) / 1000
        c = 100.0 * n + shift_cents + 30 * np.sin(2 * np.pi * 5.5 * tt) + np.cumsum(rng.normal(0, 0.5, m))
        if prev is not None:
            g = min(m, 70)
            c[:g] += np.linspace(prev - c[0], 0, g)
        prev = c[-1]
        f.append(c)
    cents = np.concatenate(f)
    f0 = 220 * 2 ** (cents / 1200)
    n = int(len(f0) / 1000 * SR)
    fr = np.interp(np.arange(n) / SR, np.arange(len(f0)) / 1000, f0)
    ph = 2 * np.pi * np.cumsum(fr) / SR
    y = sum((0.75 ** h) * np.sin((h + 1) * ph) for h in range(10))
    return (0.2 * y / np.std(y)).astype(np.float32)


def reverb(y, rt=0.8, seed=3):
    L = int(rt * SR)
    ir = np.random.default_rng(seed).normal(0, 1, L) * 10 ** (-3 * np.arange(L) / SR / rt)
    ir[0] = 1
    out = np.convolve(y, ir)[:len(y)]
    return (out / np.abs(out).max() * 0.5).astype(np.float32)


rng = np.random.default_rng(42)
TUNE = np.cumsum(rng.choice([-4, -3, -2, -1, 1, 2, 3, 5], 70)) % 14 - 5
OTHER = np.cumsum(rng.choice([-4, -3, -2, -1, 1, 2, 3, 5], 70)) % 14 - 5
DURS = rng.choice([0.3, 0.45, 0.6, 0.9], 70)


def test_same_tune_found_other_not():
    a = contour(lead_pitch(melody(TUNE, DURS)))
    b = contour(lead_pitch(reverb(melody(TUNE, DURS, shift_cents=250, tempo=[0.85, 1.15, 1.0, 0.9], seed=1))))
    c = contour(lead_pitch(melody(OTHER, DURS, seed=2)))
    same, diff = melody_match(a, b), melody_match(a, c)
    assert same['verdict'] == 'כנראה אותו לחן' and same['found'] >= 0.7, same
    assert diff['verdict'] == 'לא נמצא דמיון לחני', diff
