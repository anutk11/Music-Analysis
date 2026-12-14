"""
"האם זה אותו לחן" - השוואה של קו המלודיה של הקול המוביל.

שיטה:
1. קו הגובה של הקול המוביל (pYIN), מוחלק בחציון של 0.3 שניות (מבטל ויברטו), דגימה של 10 פעמים בשנייה.
   קטעים בלי שירה מושמטים, כך שהפסקות לא משנות.
2. מרחק בין גבהים "מעגלי" (מודולו אוקטבה) - לא משנה באיזו אוקטבה שרים; וכל השוואה נבדקת ב-24 הזזות
   של רבע טון - לא משנה באיזה סולם.
3. קו המלודיה של הקלטה א' מחולק למשפטים של 8 שניות (חפיפה של חצי), וכל משפט מחפשים בכל מקום
   בהקלטה ב' ביישור זמן גמיש (DTW) - לא משנה הטמפו, וגם רובטו ושינויי טמפו לאורך השיר.
4. משפט "נמצא" אם ההתאמה הטובה ביותר שלו קרובה בממוצע עד 28 סנט (פחות משליש טון), וגם טובה יותר
   מההתאמה לאותה הקלטה ב' "הפוכה" (כל מרווח עולה הופך ליורד: אותו טווח ואותה חלקות, לחן אחר).
5. התוצאה: איזה חלק מהמשפטים של א' נמצאו ב-ב', ולהפך. הכיוון הטוב קובע (קטע קצר שכולו בתוך הקלטה
   ארוכה: רוב המשפטים שלו נמצאים בה, אבל לא להפך).

נבדק (tests/test_melody.py + הקלטות מהדרייב), חלק המשפטים שנמצאו בכיוון הטוב:
- אותו לחן (עותקים מעובדים בסולם, בטמפו לא אחיד ובהדהוד אחרים; קטע מול ההקלטה המלאה שממנה נלקח;
  מלודיה סינתטית): 71%-100%
- יצירות שונות (כולל מלודיה סינתטית אחרת שבנויה מאותם מרווחים): 0%-6%
- שני קטעים שונים מאותו שיעור על מקאם צבא (אותו מקאם, לחן אחר): 12%
גרסאות קודמות נפסלו: ציון z מול ערבוב/היפוך נתן 38% התאמות מקריות בין מלודיות שונות, וגדל עם אורך ההקלטה.
מגבלה: בהקלטה רב-קולית (מקהלה, ליווי צפוף) הקול המוביל "קופץ" בין קולות, והשיטה לא אמינה.
"""
import numpy as np
from numba import njit

FPS = 10
CHUNK = 80      # 8 שניות
HOP_CHUNK = 40
MAX_COST = 28.0  # סנטים: עלות ממוצעת מרבית למשפט שנחשב "נמצא"


def contour(lp: dict) -> np.ndarray:
    """קו גובה מוחלק (סנטים מעל לה=440), 10 דגימות לשנייה, רק קטעים עם שירה"""
    c = lp['cents']
    step = 10  # 10 פריימים של 10 מ"ש
    out = []
    for k in range(0, len(c) - step, step):
        w = c[k:k + 3 * step]
        w = w[~np.isnan(w)]
        if len(w) >= step:
            out.append(np.median(w))
    return np.array(out, dtype=np.float64)


@njit(cache=True)
def _subdtw(q, s, shift):
    """DTW של q מול כל תת-רצף של s, מרחק מעגלי בסנטים (חסום ב-300). מחזיר עלות ממוצעת לדגימה"""
    n, m = len(q), len(s)
    prev = np.zeros(m + 1)
    cur = np.empty(m + 1)
    for i in range(1, n + 1):
        cur[0] = np.inf
        for j in range(1, m + 1):
            d = (q[i - 1] - s[j - 1] - shift) % 1200.0
            if d > 600.0:
                d = 1200.0 - d
            if d > 300.0:
                d = 300.0
            b = prev[j - 1]
            if prev[j] < b:
                b = prev[j]
            if cur[j - 1] < b:
                b = cur[j - 1]
            cur[j] = d + b
        for j in range(m + 1):
            prev[j] = cur[j]
    mn = np.inf
    for j in range(1, m + 1):
        if prev[j] < mn:
            mn = prev[j]
    return mn / n


def _best(q, s):
    return min(_subdtw(q, s, k * 50.0) for k in range(24))


def _one_way(a: np.ndarray, b: np.ndarray):
    real, inv = [], []
    for s in range(0, len(a) - CHUNK + 1, HOP_CHUNK):
        q = a[s:s + CHUNK]
        if np.ptp(q) < 200:  # משפט כמעט בלי תנועה מלודית - לא אינפורמטיבי
            continue
        real.append(_best(q, b))
        inv.append(_best(q, -b))
    if len(real) < 3:
        return None
    real, inv = np.array(real), np.array(inv)
    found = (real <= MAX_COST) & (real < inv)
    return {'found': round(float(np.mean(found)), 2), 'cost': round(float(np.median(real)), 1), 'phrases': len(real)}


def melody_match(ca: np.ndarray, cb: np.ndarray) -> dict:
    """השוואה בשני הכיוונים; found_ab = חלק המשפטים של א' שנמצאו ב-ב'"""
    ab, ba = _one_way(ca, cb), _one_way(cb, ca)
    if ab is None and ba is None:
        return {'found': None, 'verdict': 'אין מספיק מלודיה'}
    best = max([x for x in (ab, ba) if x], key=lambda x: x['found'])
    return {'found_ab': ab['found'] if ab else None, 'found_ba': ba['found'] if ba else None,
            'found': best['found'], 'cost': best['cost'], 'verdict': verdict(best['found'])}


def verdict(found: float | None) -> str:
    """ספים זמניים לפי הבדיקות; צריך לכייל על גרסאות אמיתיות של אותו לחן"""
    if found is None:
        return 'אין מספיק מלודיה'
    if found >= 0.5:
        return 'כנראה אותו לחן'
    if found >= 0.2:
        return 'קטעים לחניים משותפים'
    return 'לא נמצא דמיון לחני'
