"""
העתקה נאמנה מהנגן Kauto (electron/rec/core.ts, electron/rec/live.ts).
אותם קבועים ואותם חישובים, כדי שתוצאות הכלי הזה יהיו זהות לתוצאות הנגן (נבדק ב-tests/test_port.py מול הקוד המקורי).
ההבדל היחיד: FFT של numpy במקום ה-FFT הידני (תוצאה זהה עד דיוק נקודה צפה).

תוספת אחת שאין בנגן: harmony_profile מקבל ref_hz (ברירת מחדל 440 = זהה לנגן),
כדי שאפשר יהיה לחשב פרופיל ביחס לכיוון שנמדד בהקלטה.
"""
import numpy as np

SAMPLE_RATE = 16000
FRAME = 512
HOP = 256
PATCH = 128
PATCH_HOP = 62

# ------------------------------ קטעים ------------------------------

def frame_count(n_samples: int) -> int:
    return 0 if n_samples < HOP else (n_samples - HOP) // HOP + 1


def patch_starts(n_frames: int, count: int) -> list[int]:
    last = n_frames - PATCH
    if last < 0:
        return []
    if count == 0:
        return list(range(0, last + 1, PATCH_HOP))
    if count == 1:
        return [int(_js_round(last / 2))]
    raw = [int(_js_round(i * last / (count - 1))) for i in range(count)]
    return [v for i, v in enumerate(raw) if i == 0 or v != raw[i - 1]]


def _js_round(x: float) -> float:
    # Math.round של JS: חצאים מעוגלים כלפי מעלה
    return np.floor(x + 0.5)

# ------------------------- פרופיל הרמוני (24 רבעי טונים) -------------------------
HARM_DIMS = 24
HN, HHOP, HFMIN, HFMAX = 4096, 2048, 200, 4000
_HWIN = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(HN) / (HN - 1))
_K0 = int(np.ceil(HFMIN * HN / SAMPLE_RATE))
_K1 = int(np.floor(HFMAX * HN / SAMPLE_RATE))


def _bin_tables(ref_hz: float):
    k = np.arange(_K0, _K1 + 1)
    f = k * SAMPLE_RATE / HN
    p = np.mod(24 * np.log2(f / ref_hz), 24)
    lo = np.floor(p).astype(int)
    return lo % 24, (lo + 1) % 24, p - lo


def harmony_frames(samples: np.ndarray, starts: list[int], ref_hz: float = 440.0) -> np.ndarray:
    """פרופיל לכל חלון (לא מנורמל לממוצע). מחזיר מערך [חלונות, 24], כל שורה בסכום 1"""
    b0, b1, fr = _bin_tables(ref_hz)
    n = len(samples)
    rows = []
    for s in starts:
        a = max(0, s * HOP - FRAME // 2)
        b = min(n, (s + PATCH) * HOP)
        t = a
        while t + HN <= b:
            spec = np.abs(np.fft.rfft(samples[t:t + HN].astype(np.float64) * _HWIN))[_K0:_K1 + 1]
            v = np.zeros(24)
            np.add.at(v, b0, spec * (1 - fr))
            np.add.at(v, b1, spec * fr)
            sm = v.sum()
            if sm > 1e-6:
                rows.append(v / sm)
            t += HHOP
    return np.array(rows) if rows else np.zeros((0, 24))


def normalize_profile(acc_mean: np.ndarray):
    x = acc_mean - acc_mean.mean()
    nrm = np.linalg.norm(x)
    return None if nrm < 1e-9 else (x / nrm).astype(np.float32)


def harmony_profile(samples: np.ndarray, starts: list[int], ref_hz: float = 440.0):
    """זהה ל-harmonyProfile בנגן (עם ref_hz=440). None אם אין מספיק צליל"""
    fr = harmony_frames(samples, starts, ref_hz)
    if not len(fr):
        return None
    return normalize_profile(fr.mean(axis=0))


def harmony_sim(a: np.ndarray, b: np.ndarray) -> float:
    """ההתאמה הטובה ביותר מבין 24 ההזזות (בין -1 ל-1), כמו harmonySim בנגן"""
    return float(max(np.dot(a, np.roll(b, -r)) for r in range(24)))

# ------------------------- מאפייני הופעה חיה (16) -------------------------
LIVE_DIMS = 16
FN, FH = 1024, 512
_LWIN = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(FN) / (FN - 1))
LK0 = int(np.ceil(1000 * FN / SAMPLE_RATE))
LK1 = int(np.floor(7000 * FN / SAMPLE_RATE))


def _pct(a, q):
    if not len(a):
        return 0.0
    s = np.sort(np.asarray(a))
    return float(s[int(np.floor(q * (len(s) - 1)))])


def live_features(samples: np.ndarray):
    n = len(samples)
    T = (n - FN) // FH + 1 if n >= FN else 0
    if T < 125:
        return None
    intro_end = min(T // 3, int(_js_round(20 * SAMPLE_RATE / FH)))
    outro_start = T - min(T // 3, int(_js_round(25 * SAMPLE_RATE / FH)))
    t_idx = np.arange(T)
    has = (t_idx < intro_end) | (t_idx >= outro_start) | ((t_idx - intro_end) % 8 < 2)
    used = t_idx[has]
    frames = np.stack([samples[t * FH:t * FH + FN] for t in used]).astype(np.float64) * _LWIN
    spec = np.fft.rfft(frames, axis=1)
    p = (spec.real ** 2 + spec.imag ** 2)[:, :FN // 2]
    e = p[:, 2:].sum(axis=1)
    band = p[:, LK0:LK1 + 1]
    eb = band.sum(axis=1)
    lg = np.log(band + 1e-12).sum(axis=1)
    m = np.sqrt(band)
    nb = LK1 - LK0 + 1
    db = np.full(T, 0.0); flat = np.zeros(T); high = np.zeros(T); flux = np.full(T, -1.0)
    db[used] = 10 * np.log10(e / (FN * FN) + 1e-12)
    flat[used] = np.exp(lg / nb) / (eb / nb + 1e-12)
    high[used] = eb / (e + 1e-12)
    for j in range(1, len(used)):
        if used[j - 1] == used[j] - 1:
            d = m[j] - m[j - 1]
            flux[used[j]] = d[d > 0].sum() / (m[j].sum() + 1e-9)
    peak = _pct(db[used], 0.95)
    rel = db - peak

    def region(a, b):
        noise = cnt = act = xc = 0
        f = h = x = 0.0
        for t in range(a, b):
            if not has[t]:
                continue
            cnt += 1
            if rel[t] <= -60:
                continue
            act += 1; f += flat[t]; h += high[t]
            if flux[t] >= 0:
                x += flux[t]; xc += 1
            if flat[t] > 0.3 and rel[t] > -40:
                noise += 1
        return dict(noise=noise / cnt if cnt else 0, flat=f / act if act else 0,
                    high=h / act if act else 0, flux=x / xc if xc else 0)

    I = region(0, intro_end); O = region(outro_start, T)
    B = region(intro_end, outro_start) if outro_start > intro_end else region(0, T)
    edge = int(_js_round(3 * SAMPLE_RATE / FH))

    def rel_arr(a, b):
        return [rel[t] for t in range(a, b) if has[t]]

    clip = lambda v: max(-1.5, min(0.0, v / 60))
    edge_floor = min(_pct(rel_arr(0, min(edge, T)), 0.05), _pct(rel_arr(max(0, T - edge), T), 0.05))
    body_floor = _pct(rel_arr(intro_end, max(intro_end + 1, outro_start)), 0.05)
    out = np.array([I['noise'], O['noise'], I['flat'], O['flat'], B['flat'],
                    I['flat'] - B['flat'], O['flat'] - B['flat'], clip(edge_floor), clip(body_floor),
                    I['high'], O['high'], B['high'], I['flux'], O['flux'], B['flux'],
                    min(n / SAMPLE_RATE, 600) / 600], dtype=np.float32)
    return out


def heuristic_live(f) -> float:
    crowd = max(f[0], f[1])
    floor_up = 1 if f[7] > -0.6 else 0
    return float(min(1, crowd * 1.6 * (0.5 + 0.5 * floor_up) + (0.15 if (f[5] > 0.08 or f[6] > 0.08) else 0)))
