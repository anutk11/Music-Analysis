"""
מדדי ביצוע של הקלטה, לפי ההיבטים שנבדקים בניתוח ביצוע (למשל בעבודה של וובנובוי על "השירים אשר לשלמה"):
כיוון (גובה הלה), צליל פותח, טמפו וטווח שינוייו, ויברטו של הקול המוביל, מרקם (חד-קולי/רב-קולי),
כלי הקשה, טווח דינמי, והאם זו הקלטה חיה.

לכל מדד מוחזר גם "ביטחון" או הערה: חלק מהמדדים (טמפו בשירה חופשית, ויברטו במקהלה) קשים למדידה,
והכלי צריך לומר את זה ולא להציג מספר בביטחון מדומה.
"""
import subprocess
import numpy as np
import librosa

from .kauto_port import SAMPLE_RATE, live_features, heuristic_live

NOTE_HE = ['דו', 'דו#', 'רה', 'רה#', 'מי', 'פה', 'פה#', 'סול', 'סול#', 'לה', 'לה#', 'סי']


def decode(path: str, limit_sec: int = 900) -> np.ndarray:
    """פענוח ל-16kHz מונו, בדיוק כמו בנגן (ffmpeg)"""
    args = ['ffmpeg', '-v', 'error', '-nostdin', '-i', path, '-vn', '-ac', '1', '-ar', str(SAMPLE_RATE),
            '-t', str(limit_sec), '-f', 'f32le', 'pipe:1']
    out = subprocess.run(args, capture_output=True, check=True).stdout
    return np.frombuffer(out, dtype='<f4').copy()


def note_name(midi: float) -> str:
    """שם תו עם סטייה בסנטים, למשל 'סול4 −12'"""
    m = int(round(midi))
    cents = int(round((midi - m) * 100))
    octave = m // 12 - 1
    sign = '+' if cents > 0 else ('−' if cents < 0 else '±')
    return f'{NOTE_HE[m % 12]}{octave} {sign}{abs(cents)}'

# ------------------------------- כיוון -------------------------------

def tuning(y: np.ndarray) -> dict:
    """
    סטייה של ההקלטה מהרשת של לה=440, בסנטים (בין -50 ל+50).
    הערה: מההקלטה לבדה אי אפשר להבחין בין כיוון 440 לבין כיוון נמוך בחצי טון שלם (415, הנפוץ במוזיקה עתיקה),
    כי שתי הרשתות מתלכדות. לכן מוצגות שתי האפשרויות.
    """
    dev = float(librosa.estimate_tuning(y=y, sr=SAMPLE_RATE, resolution=0.01, bins_per_octave=12))  # בחצאי טונים
    cents = dev * 100
    a = 440 * 2 ** (dev / 12)
    # לפרופיל ההרמוני: כיוון על רשת של רבעי טונים. במוזיקה עם רבעי טונים (מקאם) הרשת של 12 "נמשכת" לאמצע
    # בין חצאי טונים ומזיזה את הפרופיל; ברשת של 24 זה לא קורה (ובמוזיקה מערבית שתיהן מסכימות)
    dev24 = float(librosa.estimate_tuning(y=y, sr=SAMPLE_RATE, resolution=0.01, bins_per_octave=24))
    return {'cents_from_440': round(cents, 1), 'a_hz': round(a, 1), 'a_hz_alt': round(a * 2 ** (-1 / 12), 1),
            'ref24_hz': round(440 * 2 ** (dev24 / 24), 2)}

# ----------------------- גובה צליל (קול מוביל) -----------------------
HOP_T = 160 / SAMPLE_RATE  # 10ms


def lead_pitch(y: np.ndarray, max_sec: float = 600) -> dict:
    """
    מעקב אחרי גובה הקול המוביל (pYIN) לאורך כל ההקלטה, וחלוקה לצלילים:
    צליל = רצף של לפחות 0.15 שניות בלי קפיצה של יותר מ-60 סנט בין פריימים (גלישות וויברטו נשארים בתוך הצליל).
    מחזיר את עקומת הגובה (סנטים מעל לה=440) ורשימת צלילים: (פריים התחלה, אורך בפריימים, גובה חציוני).
    במקהלה/הרכב: זה הקול הבולט, לא בהכרח אותו קול לאורך כל ההקלטה.
    """
    seg = y[:int(max_sec * SAMPLE_RATE)]
    f0, voiced, _ = librosa.pyin(seg, fmin=70, fmax=1000, sr=SAMPLE_RATE, frame_length=1024, hop_length=160)
    cents = 1200 * np.log2(np.where(voiced, f0, np.nan) / 440.0)
    notes, i = [], 0
    while i < len(cents):
        if np.isnan(cents[i]):
            i += 1; continue
        j = i + 1
        while j < len(cents) and not np.isnan(cents[j]) and abs(cents[j] - cents[j - 1]) < 60:
            j += 1
        if (j - i) * HOP_T >= 0.15:
            notes.append((i, j - i, float(np.median(cents[i:j]))))
        i = j
    return {'cents': cents, 'notes': notes, 'voiced_ratio': float(np.mean(voiced))}


def _cents_to_midi(c):
    return 69 + c / 100


def opening_note(lp: dict) -> dict | None:
    """הצליל היציב הראשון של הקול המוביל (לפחות 0.3 שניות)"""
    for i, n, c in lp['notes']:
        if n * HOP_T >= 0.3:
            m = _cents_to_midi(c)
            return {'note': note_name(m), 'midi': round(m, 2), 'time': round(i * HOP_T, 2)}
    return None


def final_note(lp: dict) -> dict | None:
    """הצליל המוחזק האחרון (במוזיקה מודלית הרבה פעמים - הטוניקה)"""
    for i, n, c in reversed(lp['notes']):
        if n * HOP_T >= 0.3:
            m = _cents_to_midi(c)
            return {'note': note_name(m), 'midi': round(m, 2), 'time': round(i * HOP_T, 2)}
    return None


def vibrato(lp: dict) -> dict:
    """
    ויברטו בתוך צלילים מוחזקים (0.5 שניות ומעלה): מסירים את קו הגובה האיטי ומחפשים תנודה של 3.5-8.5 הרץ.
    share = חלק הצלילים המוחזקים שיש בהם ויברטו; rate = מהירות (הרץ); extent = עומק (סנטים, חצי מטווח התנודה).
    """
    rates, extents, n_notes, n_vib = [], [], 0, 0
    cents = lp['cents']
    for i, n, _ in lp['notes']:
        if n * HOP_T < 0.5:
            continue
        n_notes += 1
        seg = cents[i:i + n]
        k = max(3, int(0.25 / HOP_T) | 1)
        trend = np.convolve(np.pad(seg, k // 2, mode='edge'), np.ones(k) / k, mode='valid')
        r = (seg - trend)[k // 2:len(seg) - k // 2]
        if len(r) < int(0.4 / HOP_T):
            continue
        spec = np.abs(np.fft.rfft(r * np.hanning(len(r)), n=512))
        freqs = np.fft.rfftfreq(512, HOP_T)
        band = (freqs >= 3.5) & (freqs <= 8.5)
        other = (freqs > 0.5) & ~band
        pk = int(np.argmax(np.where(band, spec, 0)))
        ext = float(np.sqrt(2) * np.std(r))
        if spec[pk] > 2 * np.median(spec[other]) and ext > 12:
            n_vib += 1; rates.append(freqs[pk]); extents.append(ext)
    return {
        'notes': n_notes,
        'share': round(n_vib / n_notes, 2) if n_notes else None,
        'rate_hz': round(float(np.median(rates)), 1) if rates else None,
        'extent_cents': round(float(np.median(extents))) if extents else None,
        'reliable': n_notes >= 8 and lp['voiced_ratio'] > 0.3,
    }


def microtonal_share(lp: dict, a_hz: float) -> float | None:
    """
    חלק הצלילים המוחזקים (משוקלל באורך) שרחוקים יותר מ-30 סנט מרשת חצאי הטונים של ההקלטה.
    בבדיקה: הקלטות מערביות ~0.15-0.19, הדגמת מקאם צבא ~0.30 (פיזור אקראי לגמרי = 0.40). אינדיקציה, לא הכרעה.
    """
    off = 1200 * np.log2(a_hz / 440.0)
    sel = [(n, ((c - off + 50) % 100) - 50) for _, n, c in lp['notes'] if n * HOP_T >= 0.3]
    if len(sel) < 10:
        return None
    w = np.array([n for n, _ in sel], float); d = np.array([x for _, x in sel])
    return round(float(w[np.abs(d) > 30].sum() / w.sum()), 2)


def notes_profile(lp: dict, ref_hz: float):
    """היסטוגרמה של גובה הצלילים (משוקללת באורך), ב-24 רבעי טונים מעל לה של ref_hz. הוויברטו מתבטל בחציון"""
    off = 1200 * np.log2(ref_hz / 440.0)
    h = np.zeros(24)
    for _, n, c in lp['notes']:
        p = ((c - off) / 50) % 24
        lo = int(np.floor(p)); fr = p - lo
        h[lo % 24] += n * (1 - fr); h[(lo + 1) % 24] += n * fr
    return h


# ------------------------------- טמפו -------------------------------

def tempo(y: np.ndarray) -> dict:
    """
    טמפו (פעמות לדקה) כטווח, כמו בעבודה הידנית: אחוזון 10-90 של הטמפו המקומי לאורך ההקלטה.
    'clarity' = כמה הפעמה ברורה (0-1). בשירה חופשית/רצ'יטטיב הערך נמוך והטמפו לא משמעותי.
    שגיאה של פי 2 (חצי/כפול) אפשרית - כמו בהקשה ידנית, תלוי מה נחשב "פעמה".
    """
    # (librosa.feature.tempo לא שימש: בבדיקה על ההקלטות הוא החזיר ~120-129 גם כשאין שם שיא אמיתי)
    hop = 256
    fps = SAMPLE_RATE / hop
    oenv = librosa.onset.onset_strength(y=y, sr=SAMPLE_RATE, hop_length=hop)

    def peak(env):
        """שיא האוטוקורלציה בטווח 40-200 פעמות לדקה: (bpm, גובה 0-1)"""
        if len(env) < fps * 4:
            return None, 0.0
        ac = librosa.autocorrelate(env - env.mean(), max_size=int(fps * 1.6))
        ac = ac / (ac[0] + 1e-9)
        lo, hi = int(fps * 60 / 200), int(fps * 60 / 40)
        seg = ac[lo:hi]
        pk = [i for i in range(1, len(seg) - 1) if seg[i] >= seg[i - 1] and seg[i] >= seg[i + 1]]
        if not pk:
            return None, 0.0
        i = max(pk, key=lambda j: seg[j])
        # שיפור תת-דגימה (פרבולה) לדיוק בפעמות
        a, b, c = seg[i - 1], seg[i], seg[i + 1]
        off = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0
        return float(60 * fps / (lo + i + off)), float(max(0.0, b))

    glob, clarity = peak(oenv)
    w = int(20 * fps)
    win = [peak(oenv[i:i + w]) for i in range(0, max(1, len(oenv) - w // 2), w // 2)]
    def fold(b):
        # טעות של פי 2 בין חלונות: מקפלים לאוקטבה הקרובה לטמפו הכללי
        while glob and b > glob * 1.41: b /= 2
        while glob and b < glob / 1.41: b *= 2
        return b
    local = [fold(b) for b, c in win if b and c >= 0.1]
    clear = clarity >= 0.15 and len(local) >= 2
    return {'bpm': round(glob, 1) if glob and clear else None,
            'p10': round(float(np.percentile(local, 10)), 1) if clear else None,
            'p90': round(float(np.percentile(local, 90)), 1) if clear else None,
            'clarity': round(clarity, 2),
            'confidence': 'גבוה' if clarity >= 0.3 else ('נמוך' if clear else 'לא נמדד'),
            'curve': [round(fold(b), 1) if b and c >= 0.1 else None for b, c in win]}

# ----------------------- מרקם, כלי הקשה, דינמיקה -----------------------

def texture(y: np.ndarray) -> dict:
    """
    מרקם: כמה גבהים בולטים נשמעים יחד (ממוצע על פני הזמן), מתוך כרומה של CQT על החלק ההרמוני.
    ~1-1.5 = קו מלודי יחיד (סולו/יוניסון), 2.5 ומעלה = רב-קולי (מקהלה בקולות, ליווי אקורדי).
    כלי הקשה: חלק האנרגיה ברכיב ההקשתי. דינמיקה: טווח העוצמה (אחוזון 10-95), מושפע גם ממיקס ומאסטרינג.
    """
    harm, perc = librosa.effects.hpss(y)
    e_h, e_p = float(np.sum(harm ** 2)), float(np.sum(perc ** 2))
    chroma = librosa.feature.chroma_cqt(y=harm, sr=SAMPLE_RATE, hop_length=512)
    rms = librosa.feature.rms(y=harm, hop_length=512)[0][:chroma.shape[1]]
    active = rms > np.percentile(rms, 30)
    c = chroma[:, active] if active.any() else chroma
    norm = c / (c.max(axis=0, keepdims=True) + 1e-9)
    voices = float(np.mean((norm >= 0.5).sum(axis=0)))
    rms_all = librosa.feature.rms(y=y, hop_length=512)[0]
    db = 20 * np.log10(rms_all + 1e-9)
    db = db[db > db.max() - 60]
    return {'pitch_layers': round(voices, 2),
            'texture': 'חד-קולי' if voices < 1.8 else ('בינוני' if voices < 2.6 else 'רב-קולי'),
            'perc_share': round(e_p / (e_h + e_p + 1e-12), 2),
            'dyn_range_db': round(float(np.percentile(db, 95) - np.percentile(db, 10)), 1)}


def live(y: np.ndarray) -> dict:
    f = live_features(y)
    if f is None:
        return {'prob': None}
    return {'prob': round(heuristic_live(f), 2), 'crowd_start': round(float(f[0]), 2), 'crowd_end': round(float(f[1]), 2)}
