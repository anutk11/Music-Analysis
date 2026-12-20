"""ניתוח הקלטה אחת: כל המדדים יחד"""
import os
import time
import numpy as np

from . import measures as M
from .kauto_port import SAMPLE_RATE, patch_starts, frame_count, harmony_profile, harmony_frames, normalize_profile
from .voice import voice_production
from .melody import contour
from . import structure as ST
import librosa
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


def analyze_sections(y, lp, tun, mshare) -> list[dict]:
    """חלוקה לחלקים, וכל הפרמטרים בכל חלק בנפרד"""
    hop = 256
    fps = SAMPLE_RATE / hop
    env = librosa.onset.onset_strength(y=y, sr=SAMPLE_RATE, hop_length=hop)
    bounds, clar = ST.boundaries(y, env, fps)
    _, chroma, _ = ST._features(y)
    labels = ST.label_sections(bounds, chroma)
    free = [ST.section_free(clar, a, b) for a, b in zip(bounds[:-1], bounds[1:])]
    bounds, labels, free = ST.merge_adjacent(bounds, labels, free)
    song_db = 20 * np.log10(np.sqrt(np.mean(y ** 2)) + 1e-9)
    out = []
    for (a, b), lab, fr in zip(zip(bounds[:-1], bounds[1:]), labels, free):
        seg = y[int(a * SAMPLE_RATE):int(b * SAMPLE_RATE)]
        bpm, _ = ST.tempo_with_prior(env[int(a * fps):int(b * fps)], fps)
        sub = _sub_pitch(lp, int(a / M.HOP_T), int(b / M.HOP_T))
        tex = M.texture(seg)
        mt = _mode_table(seg, sub, tex, [tun['a_hz'], tun['ref24_hz']], mshare, patches=10) if len(sub['notes']) >= 4 else None
        mode = top_candidates(mt[0], 1)[0] if mt else None
        vib = M.vibrato(sub) if sub['notes'] else None
        out.append({
            'start': round(a, 1), 'end': round(b, 1), 'label': lab,
            'free': bool(fr), 'bpm': round(bpm, 1) if bpm and not fr else None,
            'clarity': round(float(np.median(clar[int(a * 2):max(int(a * 2) + 1, int(b * 2))])), 2),
            'mode': f"{mode['mode']} על {mode['tonic']}" if mode else None,
            'texture': tex['texture'], 'perc_share': tex['perc_share'],
            'level_db': round(float(20 * np.log10(np.sqrt(np.mean(seg ** 2)) + 1e-9) - song_db), 1),
            'vibrato_share': vib['share'] if vib else None,
        })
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
        'sections': analyze_sections(y, lp, tun, mshare),
        'mode_timeline': _mode_timeline(y, lp, tex, best[1], mshare) if best else [],
        'harmony_profile': prof440.tolist() if prof440 is not None else None,
        'melody_contour': [round(float(x), 1) for x in contour(lp)],
    }
    res['seconds'] = round(time.time() - t0, 1)
    return res
