"""
חלוקה מבנית: מחלקים את ההקלטה לחלקים, ואז מנתחים כל חלק בנפרד (פעמה וטמפו, סולם/מקאם, מרקם, עוצמה, קול).

איך מוצאים גבולות:
1. "חדשנות" (Foote): מטריצת דמיון עצמי של כל ההקלטה, מגוון (MFCC) + הרמוניה (כרומה) + עוצמה, בפריימים של חצי שנייה.
   גבול = רגע שבו מה שלפניו דומה לעצמו, מה שאחריו דומה לעצמו, אבל השניים שונים זה מזה.
2. מעבר בין פעמה חופשית לפעמה קבועה: בהירות הפעמה נמדדת בחלונות של 6 שניות לאורך כל ההקלטה; כשהיא חוצה סף
   ונשארת כך לפחות 8 שניות - גבול. (בבדיקה על "עוד אבינו חי": פתיחה חופשית עד ~28 שנ', חלק חופשי באמצע, סיום חופשי.)
3. אורך מינימלי של חלק: 8 שניות.

תיוג: חלקים שדומים זה לזה (גוון והרמוניה) מקבלים אותה אות (א, ב, ג...), כך שרואים חזרות.
חלק בלי פעמה מסומן "חופשי". את השמות (בית, פזמון, מעבר) כדאי שהמנתחת תיתן - הכלי לא מנחש אותם.
"""
import numpy as np
import librosa
import scipy.signal as ss

from .kauto_port import SAMPLE_RATE as SR

FPS = 2              # פריימים של חצי שנייה למטריצת הדמיון
MIN_SEC = 8.0
CLARITY_ON = 0.3     # בהירות פעמה שמעליה החלק נחשב "עם פעמה קבועה"
LETTERS = 'אבגדהוזחטיכלמנסעפצקרשת'

# ------------------------------- טמפו -------------------------------


def _ac(env, fps, max_lag_s=2.0):
    ac = librosa.autocorrelate(env - env.mean(), max_size=int(fps * max_lag_s))
    return ac / (ac[0] + 1e-9)


def tempo_with_prior(env: np.ndarray, fps: float) -> tuple[float | None, float]:
    """
    טמפו (פעמות לדקה) ובהירות פעמה (0-1) מקטע של מעטפת התקפות.
    בין השיאים באוטוקורלציה (40-240 פעמות) נבחר זה שהכי סביר: גובה השיא כפול העדפה רכה לטווח 70-160
    (גאוס בלוג, מרכז 110, רוחב חצי אוקטבה). כך 50 / 100 / 200 של אותו שיר מתכנסים לאחד.
    """
    if len(env) < fps * 4:
        return None, 0.0
    ac = _ac(env, fps)
    lo, hi = int(fps * 60 / 240), min(len(ac) - 2, int(fps * 60 / 40))
    best, best_s, clarity = None, -1.0, 0.0
    for i in range(max(lo, 1), hi):
        if ac[i] >= ac[i - 1] and ac[i] >= ac[i + 1] and ac[i] > 0:
            a, b, c = ac[i - 1], ac[i], ac[i + 1]
            den = a - 2 * b + c
            off = 0.5 * (a - c) / den if den != 0 else 0.0
            bpm = 60 * fps / (i + off)
            clarity = max(clarity, float(b))
            sc = float(b) * np.exp(-0.5 * (np.log2(bpm / 110) / 0.5) ** 2)
            if sc > best_s:
                best, best_s = float(bpm), sc
    return best, clarity


def clarity_curve(env: np.ndarray, fps: float, win_s=6.0, step_s=0.5) -> np.ndarray:
    """בהירות פעמה לאורך הזמן (ערך לכל חצי שנייה), מחלונות של 6 שניות"""
    w, st = int(win_s * fps), int(step_s * fps)
    n = int(len(env) / fps / step_s)
    out = np.zeros(n)
    for k in range(n):
        c = int(k * st + st / 2)
        a, b = max(0, c - w // 2), min(len(env), c + w // 2)
        out[k] = tempo_with_prior(env[a:b], fps)[1] if b - a > fps * 3 else 0.0
    return out

# ------------------------------- גבולות -------------------------------


def _features(y: np.ndarray):
    hop = SR // FPS
    chroma = librosa.feature.chroma_cqt(y=y, sr=SR, hop_length=hop)
    mfcc = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=13, hop_length=hop)[1:]
    rms = librosa.feature.rms(y=y, frame_length=hop * 2, hop_length=hop)
    n = min(chroma.shape[1], mfcc.shape[1], rms.shape[1])
    z = lambda m: (m - m.mean(axis=1, keepdims=True)) / (m.std(axis=1, keepdims=True) + 1e-9)
    F = np.vstack([z(chroma[:, :n]), z(mfcc[:, :n]), 2 * z(np.log(rms[:, :n] + 1e-6))])
    # החלקה קלה בזמן (2 שניות) כדי שהמטריצה תראה חלקים ולא צלילים בודדים
    F = ss.convolve2d(F, np.ones((1, 4)) / 4, mode='same', boundary='symm')
    return F, chroma[:, :n], mfcc[:, :n]


def _novelty(F: np.ndarray, kernel_s=8.0):
    Fn = F / (np.linalg.norm(F, axis=0, keepdims=True) + 1e-9)
    S = Fn.T @ Fn
    L = int(kernel_s * FPS)
    g = np.exp(-0.5 * (np.linspace(-2, 2, 2 * L)) ** 2)
    K = np.outer(g, g) * np.block([[np.ones((L, L)), -np.ones((L, L))], [-np.ones((L, L)), np.ones((L, L))]])
    n = S.shape[0]
    Sp = np.pad(S, L, mode='edge')
    nov = np.array([np.sum(Sp[i:i + 2 * L, i:i + 2 * L] * K) for i in range(n)])
    nov = np.maximum(nov, 0)
    return nov / (nov.max() + 1e-9), S


def boundaries(y: np.ndarray, env: np.ndarray, env_fps: float) -> tuple[list[float], np.ndarray]:
    """זמני גבולות (שניות, כולל 0 וסוף) + עקומת בהירות הפעמה"""
    dur = len(y) / SR
    F, _, _ = _features(y)
    nov, _ = _novelty(F)
    # שיאי חדשנות: גבוהים מסביבתם, מרוחקים MIN_SEC זה מזה
    peaks, props = ss.find_peaks(nov, distance=int(MIN_SEC * FPS), prominence=0.08)
    cand = [(p / FPS, float(nov[p])) for p in peaks]
    # מעברי פעמה חופשית/קבועה
    clar = clarity_curve(env, env_fps)
    state = ss.medfilt((clar >= CLARITY_ON).astype(float), 9)  # החלקה של 4.5 שניות
    for k in range(1, len(state)):
        if state[k] != state[k - 1]:
            run_after = state[k:k + int(MIN_SEC * 2)]
            run_before = state[max(0, k - int(MIN_SEC * 2)):k]
            if np.all(run_after == state[k]) and np.all(run_before == state[k - 1]):
                t = k * 0.5
                # הבהירות נמדדת בחלון של 6 שניות, ולכן המעבר "מרוח"; אם יש גבול צליל קרוב (עד 6 שנ') - הוא המדויק
                near = [c for c in cand if c[1] <= 1.0 and abs(c[0] - t) <= 6]
                if near:
                    t = min(near, key=lambda c: abs(c[0] - t))[0]
                cand.append((t, 2.0))  # עדיפות גבוהה
    # בחירה חמדנית לפי חוזק, בלי חלקים קצרים מ-MIN_SEC
    cand.sort(key=lambda c: -c[1])
    chosen = []
    for t, s in cand:
        if t < MIN_SEC or t > dur - MIN_SEC:
            continue
        if all(abs(t - c) >= MIN_SEC for c in chosen):
            chosen.append(t)
    return [0.0] + sorted(chosen) + [dur], clar

# ------------------------------- תיוג -------------------------------
SAME_SECTION = 0.09
# מרחק שמתחתיו שני חלקים נחשבים "אותו חלק". נקבע על "עברי אנכי", "עוד אבינו חי" ושיר סינתטי:
# חזרות 0.00-0.09, חלקים שונים בדרך כלל 0.13 ומעלה (בית מול פזמון במז'ור המקביל בשיר הסינתטי: 0.10).


def section_distance(chroma: np.ndarray, a: tuple, b: tuple) -> float:
    """
    מרחק בין שני חלקים: מחליקים את הקצר לאורך הארוך בלי מתיחה (חזרה בתוך אותו שיר באה כמעט באותו טמפו),
    ולוקחים את ממוצע מרחק הקוסינוס של הכרומה במיקום הטוב ביותר. מותר לקצר "לחרוג" עד רבע מאורכו מהקצוות.
    (גרסה קודמת עם יישור גמיש - DTW - נפסלה: היא מצאה לכל אקורד אקורד דומה במקום אחר, ובית ופזמון יצאו "אותו חלק".)
    """
    (a0, a1), (b0, b1) = a, b
    A = chroma[:, int(a0 * FPS):int(a1 * FPS)]
    B = chroma[:, int(b0 * FPS):int(b1 * FPS)]
    if A.shape[1] > B.shape[1]:
        A, B = B, A
    n, m = A.shape[1], B.shape[1]
    if n < 2:
        return 1.0
    A = A / (np.linalg.norm(A, axis=0, keepdims=True) + 1e-9)
    B = B / (np.linalg.norm(B, axis=0, keepdims=True) + 1e-9)
    best = 1.0
    for off in range(-(n // 4), m - n + n // 4 + 1):
        i0, i1 = max(0, -off), min(n, m - off)
        if i1 - i0 < 0.75 * n:
            continue
        best = min(best, 1 - float(np.mean(np.sum(A[:, i0:i1] * B[:, off + i0:off + i1], axis=0))))
    return best


def label_sections(bounds: list[float], chroma: np.ndarray) -> list[str]:
    """
    אותיות לפי חזרות: קיבוץ (average linkage) של החלקים לפי section_distance, סף SAME_SECTION.
    האות מסמנת את החומר המוזיקלי - חלק חופשי יכול לקבל אותה אות כמו חלק עם פעמה, אם זה אותו לחן.
    """
    secs = list(zip(bounds[:-1], bounds[1:]))
    n = len(secs)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            D[i, j] = D[j, i] = section_distance(chroma, secs[i], secs[j])
    clusters = [[i] for i in range(n)]
    while len(clusters) > 1:
        best, pair = 1e9, None
        for x in range(len(clusters)):
            for z in range(x + 1, len(clusters)):
                d = float(np.mean([D[i, j] for i in clusters[x] for j in clusters[z]]))
                if d < best:
                    best, pair = d, (x, z)
        if best > SAME_SECTION:
            break
        x, z = pair
        clusters[x] += clusters.pop(z)
    owner = {i: k for k, c in enumerate(clusters) for i in c}
    order, labels = {}, []
    for i in range(n):  # אותיות לפי סדר ההופעה
        k = owner[i]
        if k not in order:
            order[k] = LETTERS[len(order) % len(LETTERS)]
        labels.append(order[k])
    return labels


def merge_adjacent(bounds: list[float], labels: list[str], free: list[bool]):
    """מאחד חלקים צמודים עם אותה אות ואותו מצב פעמה (חופשי/קבוע)"""
    nb, nl, nf = [bounds[0]], [], []
    for k, (l, f) in enumerate(zip(labels, free)):
        if nl and nl[-1] == l and nf[-1] == f:
            nb[-1] = bounds[k + 1]
        else:
            nl.append(l); nf.append(f); nb.append(bounds[k + 1])
    return nb, nl, nf


def section_free(clar: np.ndarray, a: float, b: float) -> bool:
    """
    חלק "חופשי" = חציון בהירות הפעמה (חלונות של 6 שנ', ערך לכל חצי שנייה) בתוכו נמוך מהסף.
    חציון ולא מדידה אחת על כל החלק: שנייה של תוף שנכנסת בקצה החלק לא הופכת פתיחה חופשית ל"קבועה".
    """
    seg = clar[int(a * 2):max(int(a * 2) + 1, int(b * 2))]
    return bool(np.median(seg) < CLARITY_ON) if len(seg) else True
