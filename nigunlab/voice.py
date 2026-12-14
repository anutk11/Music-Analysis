"""
קול והפקה - מדדים אקוסטיים למה שמתואר במודל של ויקטוריה מלאווי (איכות הקול) ובמושגי ההפקה (רטוב/יבש, דחיסה):

- אווריריות (יחס הרמוניות לרעש, HNR): כמה "אוויר" ורעש יש בין ההרמוניות. נמוך = אוורירי/נשיפתי/שחוק.
- חספוס: אפנון מהיר של העוצמה (20-150 הרץ), כמו צרידות או חיכוך בקול.
- בהירות: מרכז הכובד של הספקטרום ושיפוע התדרים הגבוהים. גבוה = בהיר/מתכתי, נמוך = חם/כהה.
- התקפה: כמה מהר צליל מגיע לשיאו (מילישניות). קצר = כניסה חדה, ארוך = כניסה רכה.
- הדהוד: זמן דעיכה משוער (שניות) מהירידות החדות ביותר בעוצמה; ארוך = "רטוב" (חלל גדול או אפקט).
- תיקון גובה ממוחשב: צלילים מוחזקים "שטוחים" מדי (סטייה של כמה סנטים בלבד) ומעברים מיידיים בין צלילים.
- דחיסה: יחס שיא לממוצע (crest) בחלונות קצרים. נמוך = דחוס מאוד.

כל המדדים על הקלטה מעורבת (קול + ליווי) הם קירוב. האווריריות, החספוס ותיקון הגובה מחושבים על הקול המוביל,
והכי אמינים בסולו או כשהקול בולט במיקס.
"""
import numpy as np
import librosa
import scipy.signal as ss

from .kauto_port import SAMPLE_RATE

SR = SAMPLE_RATE


def hnr(y: np.ndarray, lp: dict, max_frames: int = 3000) -> float | None:
    """
    יחס הרמוניות לרעש (דציבל) על פריימים שבהם הקול המוביל שר, בשיטת האוטוקורלציה (Boersma):
    r = שיא האוטוקורלציה המנורמלת במחזור של התדר היסודי; HNR = 10·log10(r/(1-r)).
    """
    cents, hop = lp['cents'], 160
    idx = np.where(~np.isnan(cents))[0]
    if len(idx) < 50:
        return None
    if len(idx) > max_frames:
        idx = idx[np.linspace(0, len(idx) - 1, max_frames).astype(int)]
    win = 1024
    w = np.hanning(win)
    vals = []
    for i in idx:
        a = i * hop
        seg = y[a:a + win]
        if len(seg) < win:
            continue
        f0 = 440 * 2 ** (cents[i] / 1200)
        lag = SR / f0
        x = (seg - seg.mean()) * w
        ac = np.correlate(x, x, 'full')[win - 1:]
        # נרמול לפי חלון (Boersma): מחלקים באוטוקורלציה של החלון עצמו
        aw = np.correlate(w, w, 'full')[win - 1:]
        if ac[0] <= 1e-12:
            continue
        r_n = (ac / ac[0]) / (aw / aw[0] + 1e-12)
        lo, hi = int(lag * 0.97), int(np.ceil(lag * 1.03)) + 1
        if hi >= win // 2:
            continue
        r = float(np.clip(r_n[lo:hi].max(), 1e-4, 0.9999))
        vals.append(10 * np.log10(r / (1 - r)))
    return round(float(np.median(vals)), 1) if vals else None


def roughness(y: np.ndarray, lp: dict) -> float | None:
    """
    חלק האנרגיה של אפנון מהיר (20-150 הרץ) מתוך כל האפנון (2-150 הרץ) במעטפת של פס הקול (300-4000 הרץ),
    רק בקטעים שבהם הקול המוביל שר. ערך גבוה = חספוס/צרידות (או ריבוי קולות לא מתואמים).
    """
    sos = ss.butter(4, [300, 4000], btype='band', fs=SR, output='sos')
    env = np.abs(ss.hilbert(ss.sosfiltfilt(sos, y)))
    fs_env = 1000
    env = ss.resample_poly(env, 1, SR // fs_env)
    cents = lp['cents']
    voiced_t = np.where(~np.isnan(cents))[0] * 160 / SR
    if len(voiced_t) < 100:
        return None
    # קטעים רציפים של שירה, לפחות 0.4 שניות
    segs, start, prev = [], voiced_t[0], voiced_t[0]
    for t in voiced_t[1:]:
        if t - prev > 0.03:
            if prev - start >= 0.4:
                segs.append((start, prev))
            start = t
        prev = t
    if prev - start >= 0.4:
        segs.append((start, prev))
    fast = slow = 0.0
    for a, b in segs[:400]:
        e = env[int(a * fs_env):int(b * fs_env)]
        if len(e) < 256:
            continue
        e = e / (e.mean() + 1e-9) - 1
        f, p = ss.welch(e, fs=fs_env, nperseg=256)
        fast += p[(f >= 20) & (f <= 150)].sum()
        slow += p[(f >= 2) & (f < 20)].sum()
    if fast + slow <= 0:
        return None
    return round(float(fast / (fast + slow)), 3)


def brightness(y: np.ndarray) -> dict:
    """מרכז הכובד של הספקטרום (הרץ) ושיפוע (דציבל לאוקטבה, 500-6000 הרץ), על פריימים פעילים"""
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512)) ** 2
    f = librosa.fft_frequencies(sr=SR, n_fft=2048)
    e = S.sum(axis=0)
    act = e > np.percentile(e, 40)
    spec = S[:, act].mean(axis=1)
    cen = float((f * spec).sum() / (spec.sum() + 1e-12))
    band = (f >= 500) & (f <= 6000)
    slope = np.polyfit(np.log2(f[band]), 10 * np.log10(spec[band] + 1e-20), 1)[0]
    return {'centroid_hz': round(cen), 'slope_db_oct': round(float(slope), 1)}


def attack(y: np.ndarray) -> float | None:
    """זמן התקפה חציוני (מילישניות): מ-10% ל-90% של העלייה בעוצמה סביב כל התקפה מזוהה"""
    hop = 64
    env = librosa.feature.rms(y=y, frame_length=256, hop_length=hop)[0]
    on = librosa.onset.onset_detect(y=y, sr=SR, hop_length=hop, backtrack=True, units='frames')
    times = []
    for o in on:
        seg = env[o:o + int(0.4 * SR / hop)]
        if len(seg) < 4:
            continue
        pk = int(np.argmax(seg)); base = env[o]; top = seg[pk]
        if top < 2 * base + 1e-6 or pk == 0:
            continue
        rise = seg[:pk + 1]
        t10 = np.argmax(rise >= base + 0.1 * (top - base))
        t90 = np.argmax(rise >= base + 0.9 * (top - base))
        times.append((t90 - t10) * hop / SR * 1000)
    return round(float(np.median(times))) if len(times) >= 5 else None


def reverb_time(y: np.ndarray) -> float | None:
    """
    זמן הדהוד משוער (שניות, דעיכה של 60 דציבל), בשיטה "עיוורת":
    מאתרים קטעי "דעיכה חופשית": מנקודת שיא העוצמה יורדת ברציפות (סטייה של עד 1 דציבל) עד שהיא נעצרת.
    מודדים שיפוע מ-3 דציבל מתחת לשיא (אחרי הצליל הישיר) ועד 25 דציבל מתחתיו או עד 5 דציבל מעל רצפת הרעש.
    שירה שנחלשת בהדרגה דועכת לאט יותר מההדהוד, וההדהוד הוא שמגביל את הדעיכה המהירה ביותר,
    לכן לוקחים את האחוזון ה-20 של השיפועים (המהירים).
    מגבלה (נבדקה על הדהוד סינתטי): מדויק בערך עד שנייה; מעל 0.8 שניות הערך "נתקע" ולכן מדווח כ"0.8 ומעלה".
    """
    hop = 80  # 5 מ"ש
    db = 20 * np.log10(librosa.feature.rms(y=y, frame_length=320, hop_length=hop)[0] + 1e-9)
    db = ss.medfilt(db, 5)
    fps = SR / hop
    peak = np.percentile(db, 99)
    floor = np.percentile(db, 3)
    slopes = []
    i = 1
    while i < len(db) - 2:
        if db[i] > peak - 30 and db[i] >= db[i - 1] and db[i] > db[i + 1]:
            run_min, j = db[i], i
            while j + 1 < len(db) and db[j + 1] <= run_min + 1.0:
                j += 1
                run_min = min(run_min, db[j])
            seg = db[i:j + 1]
            lo_lim = max(seg[0] - 25, floor + 5)
            k0 = np.argmax(seg <= seg[0] - 3) if (seg <= seg[0] - 3).any() else None
            k1 = np.argmax(seg <= lo_lim) if (seg <= lo_lim).any() else len(seg) - 1
            if k0 is not None and k1 - k0 >= int(0.04 * fps) and seg[k0] - seg[k1] >= 6:
                slopes.append(np.polyfit(np.arange(k0, k1 + 1) / fps, seg[k0:k1 + 1], 1)[0])
            i = max(j, i + 1)
        else:
            i += 1
    slopes = [s for s in slopes if s < -1]
    if len(slopes) < 5:
        return None
    return round(float(-60 / np.percentile(slopes, 20)), 2)


def pitch_correction(lp: dict) -> dict:
    """
    סימנים לתיקון גובה ממוחשב בקול המוביל:
    flat_share = חלק הצלילים המוחזקים (0.3 שנ' ומעלה) שבליבה שלהם הגובה זז פחות מ-6 סנטים (ס"ת), בלי ויברטו.
    snap_share = חלק המעברים בין צלילים (קפיצה של 80 סנט ומעלה) שקורים תוך פחות מ-30 מ"ש.
    בשירה טבעית הצלילים "חיים" (סטייה של 10-25 סנט) והמעברים גולשים. שניהם גבוהים יחד = חשד לתיקון.
    """
    cents, notes = lp['cents'], lp['notes']
    flat = total = 0
    for i, n, _ in notes:
        if n * 0.01 < 0.3:
            continue
        core = cents[i + n // 5:i + n - n // 5]
        core = core[~np.isnan(core)]
        if len(core) < 10:
            continue
        total += 1
        detr = core - np.polyval(np.polyfit(np.arange(len(core)), core, 1), np.arange(len(core)))
        if np.std(detr) < 6:
            flat += 1
    snaps = jumps = 0
    c = cents
    for k in range(len(c) - 4):
        if np.isnan(c[k]) or np.isnan(c[k + 3]):
            continue
        d3 = abs(c[k + 3] - c[k])
        if d3 >= 80:
            jumps += 1
            # האם כל הקפיצה קרתה בפריים אחד/שניים (פחות מ-30 מ"ש)
            if max(abs(c[k + 1] - c[k]), abs(c[k + 2] - c[k + 1]), abs(c[k + 3] - c[k + 2])) >= 0.8 * d3:
                snaps += 1
    fs = round(flat / total, 2) if total >= 8 else None
    sn = round(snaps / jumps, 2) if jumps >= 10 else None
    suspect = fs is not None and sn is not None and fs >= 0.5 and sn >= 0.5
    return {'flat_share': fs, 'snap_share': sn, 'suspect': suspect}


def compression(y: np.ndarray) -> float:
    """יחס שיא לממוצע (דציבל), חציון על חלונות של 400 מ"ש. מוזיקה אקוסטית לא דחוסה ~15-20, דחוסה מאוד ~8-10"""
    w = int(0.4 * SR)
    vals = []
    for a in range(0, len(y) - w, w):
        x = y[a:a + w]
        r = np.sqrt(np.mean(x ** 2))
        if r > 1e-4:
            vals.append(20 * np.log10(np.max(np.abs(x)) / r))
    return round(float(np.median(vals)), 1) if vals else None


def describe(v: dict, voice_reliable: bool = True) -> list[str]:
    """
    הצעת מילים ממאגר המילים (לבדיקה באוזן, לא הכרעה), לפי שילובי מדדים. הספים ראשוניים ויש לכייל אותם.
    voice_reliable=False (מרקם רב-קולי): לא מציעים מילים על איכות הקול - פעימות בין קולות נמדדות שם
    כ"רעש" וכ"חספוס" (בבדיקה: מקהלת רוסי סומנה בטעות כ"שחוקה/צרודה"). מילות ההפקה נשארות.
    """
    words = []
    if not voice_reliable:
        v = {k: x for k, x in v.items() if k not in ('hnr_db', 'roughness', 'pitch_correction')}
    h, r, b = v.get('hnr_db'), v.get('roughness'), v.get('brightness', {})
    cen = b.get('centroid_hz')
    if h is not None and h < 6:
        words.append('אוורירי / נשיפתי' if (r or 0) < 0.35 else 'שחוק / מחוספס-רך (פטינה)')
    if r is not None and r >= 0.45 and (h is None or h < 12):
        words.append('מחוספס / צרוד')
    if h is not None and h >= 12 and cen and cen >= 1800:
        words.append('צלול / מבריק')
    if cen and cen < 1100:
        words.append('חם / כהה')
    rt = v.get('reverb_s')
    if rt is not None:
        words.append('רטוב (הדהוד בולט)' if rt >= 0.8 else ('יבש' if rt < 0.45 else 'הדהוד בינוני'))
    if v.get('pitch_correction', {}).get('suspect'):
        words.append('חשד לתיקון גובה ממוחשב')
    cr = v.get('crest_db')
    if cr is not None and cr < 10:
        words.append('דחוס מאוד')
    return words


def voice_production(y: np.ndarray, lp: dict, voice_reliable: bool = True) -> dict:
    v = {
        'hnr_db': hnr(y, lp),
        'roughness': roughness(y, lp),
        'brightness': brightness(y),
        'attack_ms': attack(y),
        'reverb_s': reverb_time(y),
        'pitch_correction': pitch_correction(lp),
        'crest_db': compression(y),
    }
    v['voice_reliable'] = voice_reliable
    v['words'] = describe(v, voice_reliable)
    return v
