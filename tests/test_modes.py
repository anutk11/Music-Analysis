"""
בדיקות לזיהוי סולם / שטייגר / מקאם לפי "עולם" (הערה של רחל קציר: לכל שיר המערכת שלו, ומז'ור/מינור קודם).
מלודיות סינתטיות (רשימת צלילים) בסולם ידוע, דרך אותו מסלול כמו בכלי: היסטוגרמת צלילים -> תבניות -> החלטה.
"""
import numpy as np

from nigunlab.kauto_port import normalize_profile
from nigunlab.measures import notes_profile
from nigunlab.modes import MODES, score_table, world_modes, decide, hint_from_bin, apply_microtonal_prior, suggest_world

rng = np.random.default_rng(3)


def melody_lp(steps, tonic_cents=0.0, n=160):
    """מלודיה אקראית בסולם (מרווחים ברבעי טונים), עם הדגשת טוניקה וקווינטה, שמסתיימת בטוניקה"""
    degrees = np.concatenate([[0], np.cumsum(steps)[:-1]]) * 50.0
    w = np.array([3, 1, 1.5, 1, 2.5, 1, 1])
    idx = rng.choice(7, n, p=w / w.sum())
    idx[-1] = 0
    notes = [(k * 30, int(rng.integers(20, 60)), tonic_cents + degrees[i] + rng.normal(0, 8)) for k, i in enumerate(idx)]
    return {'notes': notes, 'cents': np.array([]), 'voiced_ratio': 1.0}


def run(lp, world, mshare=0.1):
    names = world_modes(world)
    prof = normalize_profile(notes_profile(lp, 440.0))
    last = lp['notes'][-1][2]
    tab = score_table(prof, hint_from_bin((last / 50) % 24), names)
    return decide(apply_microtonal_prior(tab, names, mshare), names, world)


def test_major_minor_first_in_every_world():
    for world in ('מערבי', 'חסידי', 'מזרחי'):
        d = run(melody_lp(MODES["מז'ור"], tonic_cents=-900), world)  # דו מז'ור
        assert d['dev'] is None and d['base']['mode'] == "מז'ור" and d['base']['tonic'] == 'דו', (world, d)
        d = run(melody_lp(MODES['מינור']), world)  # לה מינור
        assert d['dev'] is None and d['base']['mode'] == 'מינור' and d['base']['tonic'] == 'לה', (world, d)


def test_steiger_only_in_hasidic_world():
    lp = melody_lp(MODES['אהבה רבה'], tonic_cents=-500)  # אהבה רבה על מי
    d = run(lp, 'חסידי')
    assert d['dev'] and d['dev']['mode'] == 'אהבה רבה' and d['dev']['tonic'] == 'מי', d
    # בעולם המערבי אין "אהבה רבה" בתבניות
    d = run(lp, 'מערבי')
    assert 'אהבה רבה' not in (d['label'] or ''), d


def test_maqam_only_in_eastern_world():
    lp = melody_lp(MODES['צבא'], tonic_cents=-700)  # צבא על רה, עם רבעי טונים
    d = run(lp, 'מזרחי', mshare=0.3)
    assert d['dev'] and d['dev']['mode'] == 'צבא' and d['dev']['tonic'] == 'רה', d
    d = run(lp, 'חסידי', mshare=0.3)
    assert 'צבא' not in (d['label'] or ''), d


def test_world_suggestion():
    assert suggest_world(0.30) == 'מזרחי'
    assert suggest_world(0.15) == 'חסידי'
