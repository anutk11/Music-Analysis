"""ניתוח הקלטה אחת: כל המדדים יחד"""
import os
import time
import numpy as np

from . import measures as M
from .kauto_port import SAMPLE_RATE, patch_starts, frame_count, harmony_profile, harmony_frames, normalize_profile
from .voice import voice_production
from .melody import contour
from .beats import beat_grid
from . import stems as STM
from . import structure as ST
import librosa
from .modes import score_table, top_candidates, hint_from_bin, apply_microtonal_prior, decide, world_modes, suggest_world, WORLD_NAMES

# משקל הפרופיל המלודי (מהקול המוביל) מול הפרופיל הספקטרלי, לפי המרקם
NOTES_WEIGHT = {'חד-קולי': 0.75, 'בינוני': 0.5, 'רב-קולי': 0.3}


def _mode_table(y, lp, tex, refs, mshare, names, patches=40):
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
            tabs.append(score_table(sp, sp_hint, names)); ws.append(1 - w)
        if npf is not None:
            tabs.append(score_table(npf, n_hint, names)); ws.append(w)
        if not tabs:
            continue
        tab = apply_microtonal_prior(sum(t * x for t, x in zip(tabs, ws)) / sum(ws), names, mshare)
        if best is None or tab.max() > best[0].max():
            best = (tab, ref)
    return best


def _sub_pitch(lp, a, b):
    """הצלילים שבין פריים a ל-b"""
    return {'cents': lp['cents'], 'notes': [n for n in lp['notes'] if a <= n[0] < b], 'voiced_ratio': lp['voiced_ratio']}


def _mode_timeline(y, lp, tex, ref, mshare, world, win_sec=30):
    """מועמד מוביל לכל חלון של 30 שניות (חפיפה של חצי): לראות מעברים בין מקאמים/סולמות לאורך ההקלטה"""
    out = []
    step = win_sec / 2
    t = 0.0
    dur = len(y) / SAMPLE_RATE
    while t + win_sec / 2 < dur:
        a, b = int(t * SAMPLE_RATE), int(min(dur, t + win_sec) * SAMPLE_RATE)
        sub = _sub_pitch(lp, int(t / M.HOP_T), int((t + win_sec) / M.HOP_T))
        names = world_modes(world)
        res = _mode_table(y[a:b], sub, tex, [ref], mshare, names, patches=10) if len(sub['notes']) >= 4 else None
        if res:
            d = decide(res[0], names, world)
            c = d['dev'] or d['base']
            second = d['base_label'] or (f"{d['runner_up']['mode']} על {d['runner_up']['tonic']}" if d.get('runner_up') else '')
            out.append({'t': round(t), 'mode': c['mode'], 'tonic': c['tonic'], 'score': c['score'],
                        'label': d['label'], 'second': second})
        t += step
    return out


def analyze_sections(y, lp, tun, mshare, world, stems=None) -> list[dict]:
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
        names = world_modes(world)
        mt = _mode_table(seg, sub, tex, [tun['a_hz'], tun['ref24_hz']], mshare, names, patches=10) if len(sub['notes']) >= 4 else None
        dec = decide(mt[0], names, world) if mt else None
        vib = M.vibrato(sub) if sub['notes'] else None
        # רשת פעמות בכל חלק עם פעמה, בטמפו של החלק (הטמפו יכול להשתנות בין חלקים)
        grid = None
        if not fr and bpm and (b - a) >= 8:
            sst = {k: v[int(a * SAMPLE_RATE):int(b * SAMPLE_RATE)] for k, v in stems.items()} if stems else None
            g = beat_grid(seg, sst, bpm)
            if g['meter']:
                grid = {'meter': g['meter'], 'confidence': g['confidence'],
                        'first_downbeat': round(a + g['first_downbeat'], 2) if g['first_downbeat'] is not None else None,
                        'downbeats': [round(a + x, 3) for x in g['downbeats']], 'beats': [round(a + x, 3) for x in g['beats']]}
        out.append({
            'start': round(a, 1), 'end': round(b, 1), 'label': lab,
            'free': bool(fr), 'bpm': round(bpm, 1) if bpm and not fr else None,
            'clarity': round(float(np.median(clar[int(a * 2):max(int(a * 2) + 1, int(b * 2))])), 2),
            'mode': dec['label'] if dec else None,
            'mode_base': dec['base_label'] if dec else None,  # כשמוצג שטייגר/מקאם: מה היה המז'ור/מינור הקרוב
            'texture': tex['texture'], 'perc_share': tex['perc_share'],
            'level_db': round(float(20 * np.log10(np.sqrt(np.mean(seg ** 2)) + 1e-9) - song_db), 1),
            'vibrato_share': vib['share'] if vib else None,
            'grid': grid,
        })
    return out


def analyze_file(path: str, label: str | None = None, world: str | None = None) -> dict:
    """world: 'מערבי' / 'חסידי' / 'מזרחי'. אם לא נקבע - הכלי מציע לפי רבעי הטונים (ומסמן שזו הצעה)"""
    t0 = time.time()
    stems = None
    if STM.is_stems(path):
        stems = STM.decode_stems(path)
        y = STM.mix(stems)
        voice_src = stems['vocal']  # קו המלודיה, ויברטו, קול ו"אותו לחן" - מערוץ השירה הנקי
    else:
        y = M.decode(path)
        voice_src = y
    tun = M.tuning(y)
    tex = M.texture(y)
    lp = M.lead_pitch(voice_src)
    # שתי רשתות כיוון (חצאי טונים / רבעי טונים); נשמרת זו שנותנת התאמה חזקה יותר
    mshare = M.microtonal_share(lp, tun['a_hz'])
    world_set = world in WORLD_NAMES
    world = world if world_set else suggest_world(mshare)
    names = world_modes(world)
    best = _mode_table(y, lp, tex, (tun['a_hz'], tun['ref24_hz']), mshare, names)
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
        # עם ערוץ שירה נקי מדדי הקול אמינים גם כשהמיקס רב-קולי (אלא אם השירה עצמה רב-קולית - מקהלה)
        'voice': voice_production(voice_src, lp, voice_reliable=(M.texture(voice_src)['texture'] if stems else tex['texture']) != 'רב-קולי'),
        'stems': bool(stems),
        'world': world, 'world_suggested': not world_set,
        'mode': decide(best[0], names, world) if best else None,
        'modes': top_candidates(best[0], names, 3, world) if best else [],
        'sections': analyze_sections(y, lp, tun, mshare, world, stems),
        'mode_timeline': _mode_timeline(y, lp, tex, best[1], mshare, world) if best else [],
        'harmony_profile': prof440.tolist() if prof440 is not None else None,
        'melody_contour': [round(float(x), 1) for x in contour(lp)],
    }
    res['seconds'] = round(time.time() - t0, 1)
    return res
