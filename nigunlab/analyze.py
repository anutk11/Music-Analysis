"""ניתוח הקלטה אחת: כל המדדים יחד"""
import os
import time
import numpy as np

from . import measures as M
from .kauto_port import SAMPLE_RATE, patch_starts, frame_count, harmony_profile, harmony_frames, normalize_profile
from .voice import voice_production
from .melody import contour
from .modes import score_table, top_candidates, hint_from_bin, apply_microtonal_prior

# משקל הפרופיל המלודי (מהקול המוביל) מול הפרופיל הספקטרלי, לפי המרקם
NOTES_WEIGHT = {'חד-קולי': 0.75, 'בינוני': 0.5, 'רב-קולי': 0.3}


def _mode_table(y, lp, tex, refs, mshare, patches=40):
    """טבלת ציונים משולבת (מלודי + ספקטרלי) לקטע שמע; מחזירה (טבלה, ref) עם רשת הכיוון שהתאימה יותר"""
    starts = patch_starts(frame_count(len(y)), patches)
    end_starts = [s for s in patch_starts(frame_count(len(y)), 0) if s * 256 >= len(y) - 12 * SAMPLE_RATE]
    fin = M.final_note(lp)
    w = NOTES_WEIGHT[tex['texture']]
    best = None
    for ref in refs:
        sp = harmony_profile(y, starts, ref_hz=ref)
        end_fr = harmony_frames(y, end_starts, ref_hz=ref)
        sp_hint = None
        if len(end_fr):
            e = np.clip(end_fr.mean(axis=0) - end_fr.mean(), 0, None)
            sp_hint = e / e.max() if e.max() > 0 else None
        npf = normalize_profile(M.notes_profile(lp, ref)) if lp['notes'] else None
        n_hint = hint_from_bin(((fin['midi'] - 69) * 100 - 1200 * np.log2(ref / 440)) / 50 % 24) if fin else None
        tabs, ws = [], []
        if sp is not None:
            tabs.append(score_table(sp, sp_hint)); ws.append(1 - w)
        if npf is not None:
            tabs.append(score_table(npf, n_hint)); ws.append(w)
        if not tabs:
            continue
        tab = apply_microtonal_prior(sum(t * x for t, x in zip(tabs, ws)) / sum(ws), mshare)
        if best is None or tab.max() > best[0].max():
            best = (tab, ref)
    return best


def _sub_pitch(lp, a, b):
    """הצלילים שבין פריים a ל-b"""
    return {'cents': lp['cents'], 'notes': [n for n in lp['notes'] if a <= n[0] < b], 'voiced_ratio': lp['voiced_ratio']}


def _mode_timeline(y, lp, tex, ref, mshare, win_sec=30):
    """מועמד מוביל לכל חלון של 30 שניות (חפיפה של חצי): לראות מעברים בין מקאמים/סולמות לאורך ההקלטה"""
    out = []
    step = win_sec / 2
    t = 0.0
    dur = len(y) / SAMPLE_RATE
    while t + win_sec / 2 < dur:
        a, b = int(t * SAMPLE_RATE), int(min(dur, t + win_sec) * SAMPLE_RATE)
        sub = _sub_pitch(lp, int(t / M.HOP_T), int((t + win_sec) / M.HOP_T))
        res = _mode_table(y[a:b], sub, tex, [ref], mshare, patches=10) if len(sub['notes']) >= 4 else None
        if res:
            c = top_candidates(res[0], 2)
            out.append({'t': round(t), 'mode': c[0]['mode'], 'tonic': c[0]['tonic'], 'score': c[0]['score'],
                        'second': f"{c[1]['mode']} ({c[1]['tonic']})"})
        t += step
    return out


def analyze_file(path: str, label: str | None = None) -> dict:
    t0 = time.time()
    y = M.decode(path)
    tun = M.tuning(y)
    tex = M.texture(y)
    lp = M.lead_pitch(y)
    # שתי רשתות כיוון (חצאי טונים / רבעי טונים); נשמרת זו שנותנת התאמה חזקה יותר
    mshare = M.microtonal_share(lp, tun['a_hz'])
    best = _mode_table(y, lp, tex, (tun['a_hz'], tun['ref24_hz']), mshare)
    prof440 = harmony_profile(y, patch_starts(frame_count(len(y)), 40))  # כמו בנגן - להשוואה בין הקלטות
    res = {
        'label': label or os.path.splitext(os.path.basename(path))[0],
        'file': os.path.basename(path),
        'duration_sec': round(len(y) / SAMPLE_RATE, 1),
        'tuning': tun,
        'opening': M.opening_note(lp),
        'final': M.final_note(lp),
        'microtonal_share': mshare,
        'tempo': M.tempo(y),
        'vibrato': M.vibrato(lp),
        'texture': tex,
        'live': M.live(y),
        'voice': voice_production(y, lp, voice_reliable=tex['texture'] != 'רב-קולי'),
        'modes': top_candidates(best[0]) if best else [],
        'mode_timeline': _mode_timeline(y, lp, tex, best[1], mshare) if best else [],
        'harmony_profile': prof440.tolist() if prof440 is not None else None,
        'melody_contour': [round(float(x), 1) for x in contour(lp)],
    }
    res['seconds'] = round(time.time() - t0, 1)
    return res
