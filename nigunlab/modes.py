"""
זיהוי סולם / שטייגר / מקאם מתוך הפרופיל ההרמוני (24 רבעי טונים).

כל תבנית מוגדרת כרצף מרווחים ברבעי טונים (סכום 24). המשקלים מדגישים טוניקה וקווינטה.
ההשוואה: מתאם בין הפרופיל לתבנית בכל אחת מ-24 ההזזות; ההזזה הטובה נותנת גם את הטוניקה.
מוסיף גם "רמז סיום": הצליל החזק בקטע האחרון של ההקלטה (הרבה פעמים הטוניקה).

זה מנגנון הצעה בלבד: תבניות סולם לא מבחינות בין סולמות עם אותם צלילים (למשל מז'ור ומינור המקביל)
אלא לפי ההדגשות, ומקאם מוגדר גם בתנועה המלודית ולא רק בצלילים. התוצאה היא רשימת מועמדים לבדיקה באוזן.
"""
import numpy as np
from .kauto_port import normalize_profile

# שם: (מרווחים ברבעי טונים, הערה)
MODES = {
    "מז'ור / עג'ם": [4, 4, 2, 4, 4, 4, 2],
    'מינור טבעי / מגן אבות': [4, 2, 4, 4, 2, 4, 4],
    'אהבה רבה / חיג\'אז': [2, 6, 2, 4, 2, 4, 4],
    "ה' מלך (מיקסולידי)": [4, 4, 2, 4, 4, 2, 4],
    'מי שברך (דורי אוקראיני)': [4, 2, 6, 2, 4, 2, 4],
    'מינור הרמוני / נהוונד': [4, 2, 4, 4, 2, 6, 2],
    'דורי': [4, 2, 4, 4, 4, 2, 4],
    'כורד (פריגי)': [2, 4, 4, 4, 2, 4, 4],
    'ראסט': [4, 3, 3, 4, 4, 3, 3],
    'ביאת': [3, 3, 4, 4, 2, 4, 4],
    'צבא': [3, 3, 2, 6, 2, 4, 4],
    'סיקא': [3, 4, 4, 3, 3, 4, 3],
}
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
# סולמות עם רבעי טונים (יש בהם מרווח אי-זוגי ברבעי טונים)
QUARTER_MODES = [i for i, n in enumerate(MODE_NAMES) if any(s % 2 for s in MODES[n])]


def apply_microtonal_prior(tab: np.ndarray, share: float | None) -> np.ndarray:
    """מוריד עד 15% מציון המקאמים עם רבעי טונים כשמעט צלילים בהקלטה נמצאים מחוץ לרשת חצאי הטונים"""
    if share is None:
        return tab
    k = min(1.0, max(0.0, (share - 0.12) / 0.16))
    tab = tab.copy()
    tab[QUARTER_MODES] *= 0.85 + 0.15 * k
    return tab


def score_table(profile: np.ndarray, end_hint: np.ndarray | None) -> np.ndarray:
    """
    ציון לכל (סולם, טוניקה): [מספר סולמות, 24].
    profile: פרופיל מנורמל (24). end_hint: וקטור 24 (0-1) של הצלילים החזקים בסיום, או None.
    ציון = 0.75 * מתאם עם התבנית + 0.25 * עוצמת הטוניקה המוצעת בסיום.
    """
    tab = np.zeros((len(MODE_NAMES), 24))
    for m, name in enumerate(MODE_NAMES):
        t = TEMPLATES[name]
        for r in range(24):
            corr = float(np.dot(profile, np.roll(t, r)))
            tab[m, r] = 0.75 * corr + (0.25 * float(end_hint[r]) if end_hint is not None else 0)
    return tab


def top_candidates(tab: np.ndarray, top: int = 3) -> list[dict]:
    """המועמד הטוב לכל סולם, ממוינים"""
    res = []
    for m, name in enumerate(MODE_NAMES):
        r = int(np.argmax(tab[m]))
        res.append({'mode': name, 'tonic': NAMES_24[r], 'tonic_bin': r, 'score': round(float(tab[m, r]), 3)})
    res.sort(key=lambda c: -c['score'])
    return res[:top]


def hint_from_bin(b: float) -> np.ndarray:
    """רמז סיום מצליל בודד (מיקום ברבעי טונים, יכול להיות שברי)"""
    v = np.zeros(24)
    lo = int(np.floor(b)) % 24; fr = b - np.floor(b)
    v[lo] = 1 - fr; v[(lo + 1) % 24] = fr
    return v / v.max()
