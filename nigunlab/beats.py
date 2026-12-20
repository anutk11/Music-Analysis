"""
רשת פעמות, ראש תיבה ומשקל.

1. פעמות: מעקב פעמות (librosa) על מעטפת ההתקפות של תוף הבס + ההיי-האט (או, בלי ערוצים, של ההקלטה המלאה),
   עם טמפו התחלתי מניתוח החלקים. בלי ערוצים, התדרים הנמוכים (מתחת ל-150 הרץ) משמשים קירוב לתוף הבס
   לקביעת ראש התיבה.
2. משקל וראש תיבה: לכל משקל אפשרי (3 או 4) ולכל מיקום אפשרי של "1" בתוך התיבה בודקים כמה הפעמות במקום הזה
   חזקות יותר מהשאר בשני סימנים:
   - תוף הבס: בפופ ובמוזיקה חסידית התוף מדגיש את ראש התיבה (ובארבע רבעים גם את 3).
   - שינוי בבס: האקורד / צליל הבס מתחלף בדרך כלל בראש התיבה. הסימן הזה מכריע בין 1 ל-3 בארבע רבעים.
   המשקל והמיקום עם הניגוד החזק ביותר נבחרים. 'confidence' = כמה הבחירה עדיפה על הבאה אחריה.
3. בחלקים חופשיים (בלי פעמה קבועה) אין רשת - הפעמות שם מושמטות.
"""
import numpy as np
import librosa
import scipy.signal as ss

from .kauto_port import SAMPLE_RATE as SR

HOP = 256
FPS = SR / HOP


def _band(y, lo, hi):
    sos = ss.butter(4, [lo, hi] if lo else hi, btype='band' if lo else 'low', fs=SR, output='sos')
    return ss.sosfiltfilt(sos, y).astype(np.float32)


def sources(stems: dict | None, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """(תוף בס, היי-האט, בס, יש_ערוצים). בלי ערוצים: קירוב מפסי תדר של ההקלטה המלאה"""
    if stems:
        return stems['kick'], stems['hihat'], stems['bass'], True
    return _band(y, 0, 150), _band(y, 6000, 7900), _band(y, 40, 300), False


def _onset(x):
    return librosa.onset.onset_strength(y=x, sr=SR, hop_length=HOP)


def beat_grid(y: np.ndarray, stems: dict | None, bpm_hint: float | None, free_spans: list[tuple] = ()) -> dict:
    kick, hat, bass, has_stems = sources(stems, y)
    ek, eh = _onset(kick), _onset(hat)
    n = min(len(ek), len(eh))
    if has_stems:
        env = ek[:n] / (ek.max() + 1e-9) + 0.5 * eh[:n] / (eh.max() + 1e-9)
    else:
        # בלי ערוצים: הפעמות מכל ההקלטה (תדרים נמוכים לבד = רק פעמות 1 ו-3 -> חצי טמפו; נבדק בבדיקה)
        env = _onset(y)
    # הטמפו: עם אותה העדפה רכה לטווח 70-160 כמו בחלקים (בלי זה מעקב הפעמות "נתפס" לחצי טמפו כשהתוף חזק)
    from .structure import tempo_with_prior
    bpm_est = tempo_with_prior(env, FPS)[0] or bpm_hint or 110
    tempo, beats = librosa.beat.beat_track(onset_envelope=env, sr=SR, hop_length=HOP,
                                           bpm=bpm_est, tightness=200, units='frames')
    beats = np.asarray(beats)
    if len(beats) < 12:
        return {'bpm': None, 'meter': None, 'confidence': 0.0, 'beats': [], 'downbeats': [], 'stems': has_stems}
    t = beats / FPS
    keep = np.array([not any(a <= x < b for a, b in free_spans) for x in t])
    # עוצמת תוף הבס בכל פעמה (שיא בחלון של 70 מ"ש סביב הפעמה)
    w = int(0.07 * FPS)
    kick_at = np.array([ek[max(0, f - w):f + w + 1].max() for f in beats])
    # שינוי בבס בין פעמה לפעמה: כרומה של הבס, מרחק קוסינוס מהפעמה הקודמת
    cb = librosa.feature.chroma_cqt(y=bass, sr=SR, hop_length=HOP, fmin=librosa.note_to_hz('C1'), n_octaves=4)
    seg = [cb[:, beats[i]:beats[i + 1]].mean(axis=1) if i + 1 < len(beats) else cb[:, beats[i]:].mean(axis=1)
           for i in range(len(beats))]
    seg = np.array([s / (np.linalg.norm(s) + 1e-9) for s in seg])
    bass_change = np.concatenate([[0.0], 1 - np.sum(seg[1:] * seg[:-1], axis=1)])

    def z(x):
        x = x[keep]
        return (x - x.mean()) / (x.std() + 1e-9)

    zk, zb = z(kick_at), z(bass_change)
    idx = np.arange(len(beats))[keep]
    options = []
    for m in (3, 4):
        for ph in range(m):
            on = (idx % m) == ph
            if on.sum() < 3 or (~on).sum() < 3:
                continue
            contrast = (zk[on].mean() - zk[~on].mean()) + (zb[on].mean() - zb[~on].mean())
            options.append((contrast, m, ph))
    options.sort(reverse=True)
    best = options[0]
    second = next((o for o in options[1:] if o[1] != best[1] or o[2] != best[2]), (0, 0, 0))
    contrast, meter, phase = best
    down = [float(t[i]) for i in range(len(t)) if i % meter == phase and keep[i]]
    bpm = 60.0 / float(np.median(np.diff(t[keep]))) if keep.sum() > 2 else float(np.atleast_1d(tempo)[0])
    return {'bpm': round(bpm, 1), 'meter': int(meter), 'confidence': round(float(contrast - second[0]), 2),
            'first_downbeat': round(down[0], 2) if down else None,
            'beats': [round(float(x), 3) for x, k in zip(t, keep) if k],
            'downbeats': [round(x, 3) for x in down], 'stems': has_stems}
