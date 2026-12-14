"""
בדיקות למדדי הקול וההפקה על שמע סינתטי שהתשובה בו ידועה מראש:
- אווריריות: צליל הרמוני + רעש ביחסים ידועים -> ה-HNR יורד כשמוסיפים רעש
- הדהוד: אותו צליל עם הדהוד סינתטי באורכים ידועים -> הזמן הנמדד עולה בהתאם וקרוב לאמת
- תיקון גובה: קו גובה "חי" (ויברטו, גלישות) מול קו מקובע לצלילים עם מעברים מיידיים
- חספוס: אפנון עוצמה של 70 הרץ מעלה את המדד
"""
import numpy as np

from nigunlab.kauto_port import SAMPLE_RATE as SR
from nigunlab.measures import lead_pitch
from nigunlab.voice import hnr, reverb_time, pitch_correction, roughness

rng = np.random.default_rng(0)


def melody_f0(quantized: bool, seconds=24.0):
    """קו גובה של מלודיה: צלילים של 0.6-1.2 שניות; טבעי = ויברטו + גלישה + סחיפה, מקובע = שטוח ומעברים מיידיים"""
    notes = [0, 2, 4, 5, 7, 5, 4, 2, 0, -1, 0, 4, 7, 9, 7, 4, 2, 0, 2, 4, 2, 0, -3, 0]
    t, f = 0.0, []
    hop = 1 / 1000
    for k, n in enumerate(notes):
        d = 0.6 + 0.6 * ((k * 7) % 5) / 4
        m = int(d / hop)
        c = np.full(m, 100.0 * n)
        if not quantized:
            tt = np.arange(m) * hop
            c += 35 * np.sin(2 * np.pi * 5.5 * tt) + np.cumsum(rng.normal(0, 0.6, m))  # ויברטו + סחיפה
            if k:  # גלישה מהצליל הקודם (80 מ"ש)
                g = min(m, 80)
                c[:g] = np.linspace(100.0 * notes[k - 1], 100.0 * n, g) + c[:g] - 100.0 * n
        f.append(c)
        t += d
        if t > seconds:
            break
    cents = np.concatenate(f)
    return 220 * 2 ** (cents / 1200), 1000


def synth(f0, fs_ctrl, noise_ratio=0.0, am_hz=None, n_harm=12):
    n = int(len(f0) / fs_ctrl * SR)
    f = np.interp(np.arange(n) / SR, np.arange(len(f0)) / fs_ctrl, f0)
    ph = 2 * np.pi * np.cumsum(f) / SR
    y = sum((0.8 ** h) * np.sin((h + 1) * ph) for h in range(n_harm))
    y = y / np.std(y)
    if noise_ratio:
        y = y + noise_ratio * rng.normal(0, 1, n)
    if am_hz:
        y = y * (1 + 0.6 * np.sin(2 * np.pi * am_hz * np.arange(n) / SR))
    # הפסקות קצרות בין "משפטים" כדי שיהיו דעיכות למדוד
    gate = np.ones(n)
    for a in np.arange(1.5, n / SR, 2.0):
        gate[int(a * SR):int((a + 0.35) * SR)] = 0
    return (0.2 * y * gate).astype(np.float32)


def add_reverb(y, rt60):
    L = int(rt60 * 1.2 * SR)
    t = np.arange(L) / SR
    ir = rng.normal(0, 1, L) * 10 ** (-3 * t / rt60)  # דעיכה של 60 דציבל בזמן rt60
    ir[0] = 1
    out = np.convolve(y, ir)[:len(y) + L]
    return (out / np.max(np.abs(out)) * 0.5).astype(np.float32)


def test_hnr_drops_with_noise():
    f0, fs = melody_f0(False)
    vals = []
    for nr in (0.02, 0.3, 1.0):
        y = synth(f0, fs, noise_ratio=nr)
        vals.append(hnr(y, lead_pitch(y)))
    assert vals[0] > vals[1] > vals[2], vals
    assert vals[0] > 15 and vals[2] < 8, vals


def test_reverb_increases_and_close():
    # התחום שבו השיטה עובדת (עד כשנייה); מעל זה מדווח "0.8 ומעלה"
    f0, fs = melody_f0(False)
    dry = synth(f0, fs)
    rts = (0.3, 0.6, 1.0)
    est = [reverb_time(add_reverb(dry, rt)) for rt in rts]
    assert all(e is not None for e in est), est
    assert est[0] < est[1] < est[2], est
    for e, rt in zip(est, rts):
        assert 0.7 * rt <= e <= 1.3 * rt, (e, rt)


def test_pitch_correction_detects_quantized():
    nat = synth(*melody_f0(False))
    q = synth(*melody_f0(True))
    pn, pq = pitch_correction(lead_pitch(nat)), pitch_correction(lead_pitch(q))
    assert pq['suspect'] and not pn['suspect'], (pn, pq)


def test_roughness_rises_with_am():
    f0, fs = melody_f0(False)
    a = roughness(y := synth(f0, fs), lead_pitch(y))
    b = roughness(y2 := synth(f0, fs, am_hz=70), lead_pitch(y2))
    assert b > a + 0.1, (a, b)
