"""
זיהוי סולם / שטייגר / מקאם מתוך הפרופיל ההרמוני (24 רבעי טונים).

כל תבנית מוגדרת כרצף מרווחים ברבעי טונים (סכום 24). המשקלים מדגישים טוניקה וקווינטה.
ההשוואה: מתאם בין הפרופיל לתבנית בכל אחת מ-24 ההזזות; ההזזה הטובה נותנת גם את הטוניקה.
מוסיף גם "רמז סיום": הצליל החזק בקטע האחרון של ההקלטה (הרבה פעמים הטוניקה).

לכל שיר מערכת משלו (הערה של רחל קציר): מקאם רלוונטי רק לשיר מזרחי, שטייגר רק לשיר חסידי.
לכן מחפשים רק בתבניות של "העולם" של השיר (מערבי / חסידי / מזרחי - המשתמשת בוחרת, הכלי מציע),
וקודם כול מז'ור או מינור; שטייגר או מקאם מוצגים רק כשהם עדיפים בבירור.

זה מנגנון הצעה בלבד: תבניות סולם לא מבחינות בין סולמות עם אותם צלילים (למשל מז'ור ומינור המקביל)
אלא לפי ההדגשות, ומקאם מוגדר גם בתנועה המלודית ולא רק בצלילים. התוצאה היא רשימת מועמדים לבדיקה באוזן.
"""
import numpy as np
from .kauto_port import normalize_profile

# מרווחים ברבעי טונים (סכום 24). כמה שמות חולקים מרווחים (אהבה רבה / חיג'אז, מינור הרמוני / נהוונד):
# הם נבדלים בעולם שבו מחפשים אותם, ובשם שמוצג.
MODES = {
    "מז'ור": [4, 4, 2, 4, 4, 4, 2],
    'מינור': [4, 2, 4, 4, 2, 4, 4],
    'מינור הרמוני': [4, 2, 4, 4, 2, 6, 2],
    # שטייגרים
    'אהבה רבה': [2, 6, 2, 4, 2, 4, 4],
    'מי שברך': [4, 2, 6, 2, 4, 2, 4],
    "ה' מלך": [4, 4, 2, 4, 4, 2, 4],
    # מערבי - אופנים
    'דורי': [4, 2, 4, 4, 4, 2, 4],
    'מיקסולידי': [4, 4, 2, 4, 4, 2, 4],
    'פריגי': [2, 4, 4, 4, 2, 4, 4],
    # מקאמים
    'ראסט': [4, 3, 3, 4, 4, 3, 3],
    'ביאת': [3, 3, 4, 4, 2, 4, 4],
    'צבא': [3, 3, 2, 6, 2, 4, 4],
    'סיקא': [3, 4, 4, 3, 3, 4, 3],
    "חיג'אז": [2, 6, 2, 4, 2, 4, 4],
    'כורד': [2, 4, 4, 4, 2, 4, 4],
}
BASE = ["מז'ור", 'מינור', 'מינור הרמוני']

# לכל עולם: אילו "סטיות" מחפשים מעבר למז'ור/מינור, ואיך מציגים את הבסיס
WORLDS = {
    'מערבי': {'dev': ['דורי', 'מיקסולידי', 'פריגי'], 'names': {}},
    'חסידי': {'dev': ['אהבה רבה', 'מי שברך', "ה' מלך"],
              'names': {'מינור': 'מינור (מגן אבות)'}},
    'מזרחי': {'dev': ['ראסט', 'ביאת', 'צבא', 'סיקא', "חיג'אז", 'כורד'],
              'names': {"מז'ור": "מז'ור (עג'ם)", 'מינור הרמוני': 'מינור הרמוני (נהוונד)'}},
}
WORLD_NAMES = list(WORLDS)
# שטייגר/מקאם מוצג רק אם הוא עדיף על מז'ור/מינור בפער הזה לפחות (נקבע על שירי הבדיקה, ראו tests/test_modes.py)
DEV_MARGIN = 0.03


def suggest_world(microtonal_share: float | None) -> str:
    """הצעה בלבד: הרבה רבעי טונים -> מזרחי; אחרת חסידי. מערבי מול חסידי אי אפשר להבחין מהשמע - המשתמשת בוחרת"""
    return 'מזרחי' if microtonal_share is not None and microtonal_share >= 0.25 else 'חסידי'


DEGREE_W = [1.0, 0.55, 0.65, 0.55, 0.85, 0.55, 0.5]  # טוניקה, ..., קווינטה (דרגה 5) מודגשת

# בין 0 ל-23: רבעי טונים מעל לה (כמו בפרופיל של הנגן)
NAMES_24 = []
for i in range(24):
    semi = (i // 2 + 9) % 12  # 0 = לה
    base = ['דו', 'דו#', 'רה', 'רה#', 'מי', 'פה', 'פה#', 'סול', 'סול#', 'לה', 'לה#', 'סי'][semi]
    NAMES_24.append(base if i % 2 == 0 else base + '+¼')


def template(steps):
    assert sum(steps) == 24, steps
    v = np.zeros(24)
    pos = 0
    for d, s in enumerate(steps):
        v[pos % 24] = DEGREE_W[d]
        pos += s
    return normalize_profile(v)


TEMPLATES = {name: template(st) for name, st in MODES.items()}


MODE_NAMES = list(TEMPLATES)
QUARTER = {n for n in MODE_NAMES if any(x % 2 for x in MODES[n])}


def world_modes(world: str) -> list[str]:
    return BASE + WORLDS[world]['dev']


def score_table(profile: np.ndarray, end_hint: np.ndarray | None, names: list[str]) -> np.ndarray:
    """
    ציון לכל (סולם, טוניקה): [len(names), 24].
    ציון = 0.75 * מתאם עם התבנית + 0.25 * עוצמת הטוניקה המוצעת בסיום (הצליל המסיים).
    """
    tab = np.zeros((len(names), 24))
    for m, name in enumerate(names):
        t = TEMPLATES[name]
        for r in range(24):
            corr = float(np.dot(profile, np.roll(t, r)))
            tab[m, r] = 0.75 * corr + (0.25 * float(end_hint[r]) if end_hint is not None else 0)
    return tab


def apply_microtonal_prior(tab: np.ndarray, names: list[str], share: float | None) -> np.ndarray:
    """מוריד עד 15% מציון המקאמים עם רבעי טונים כשמעט צלילים בהקלטה נמצאים מחוץ לרשת חצאי הטונים"""
    if share is None:
        return tab
    k = min(1.0, max(0.0, (share - 0.12) / 0.16))
    tab = tab.copy()
    for m, n in enumerate(names):
        if n in QUARTER:
            tab[m] *= 0.85 + 0.15 * k
    return tab


def _best(tab, names, subset):
    best = None
    for m, n in enumerate(names):
        if n not in subset:
            continue
        r = int(np.argmax(tab[m]))
        if best is None or tab[m, r] > best['score']:
            best = {'mode': n, 'tonic': NAMES_24[r], 'tonic_bin': r, 'score': round(float(tab[m, r]), 3)}
    return best


def decide(tab: np.ndarray, names: list[str], world: str) -> dict:
    """
    קודם מז'ור/מינור (הבסיס). שטייגר/מקאם מוצג רק כשהוא עדיף על הבסיס ב-DEV_MARGIN לפחות.
    מחזיר: base, dev (או None), ו-label להצגה (למשל "מינור (מגן אבות) על לה" או "אהבה רבה על מי (במקום מינור על לה)").
    """
    disp = lambda n: WORLDS[world]['names'].get(n, n)
    base = _best(tab, names, BASE)
    dev = _best(tab, names, WORLDS[world]['dev'])
    if dev and base and dev['score'] >= base['score'] + DEV_MARGIN:
        label = f"{disp(dev['mode'])} על {dev['tonic']}"
        return {'base': base, 'dev': dev, 'label': label, 'base_label': f"{disp(base['mode'])} על {base['tonic']}"}
    return {'base': base, 'dev': None, 'label': f"{disp(base['mode'])} על {base['tonic']}" if base else None,
            'base_label': None, 'runner_up': dev}


def top_candidates(tab: np.ndarray, names: list[str], top: int = 3, world: str | None = None) -> list[dict]:
    """המועמד הטוב לכל סולם, ממוינים (שם מוצג לפי העולם)"""
    res = []
    for m, name in enumerate(names):
        r = int(np.argmax(tab[m]))
        shown = WORLDS[world]['names'].get(name, name) if world else name
        res.append({'mode': shown, 'tonic': NAMES_24[r], 'tonic_bin': r, 'score': round(float(tab[m, r]), 3)})
    res.sort(key=lambda c: -c['score'])
    return res[:top]


def hint_from_bin(b: float) -> np.ndarray:
    """רמז סיום מצליל בודד (מיקום ברבעי טונים, יכול להיות שברי)"""
    v = np.zeros(24)
    lo = int(np.floor(b)) % 24; fr = b - np.floor(b)
    v[lo] = 1 - fr; v[(lo + 1) % 24] = fr
    return v / v.max()
