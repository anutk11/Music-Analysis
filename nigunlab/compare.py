"""
השוואה בין הקלטות:
- harmony: דמיון הפרופיל ההרמוני (כמו בנגן): האם אותו סוג סולם/מקאם, בלי תלות בטוניקה.

(גרסה קודמת - דמיון כרומה+DTW - נפסלה: בתי אותו ניגון קיבלו 0.85 ויצירות שונות 0.84.
 הוחלפה בהשוואת קו המלודיה של הקול המוביל, melody.py.)
- melody: "האם זה אותו לחן" מקו המלודיה של הקול המוביל (ראו melody.py). לא אמין כשאחת ההקלטות רב-קולית.
- same_recording: כמעט זהות מלאה בלי מתיחת זמן - כנראה אותה הקלטה (קובץ כפול, או וידאו של אותו שמע).
"""
import numpy as np
import librosa

from .kauto_port import SAMPLE_RATE, harmony_sim
from .melody import melody_match

HOP = 4000  # 0.25 שניות


def chroma_seq(y: np.ndarray) -> np.ndarray:
    c = librosa.feature.chroma_cqt(y=y, sr=SAMPLE_RATE, hop_length=HOP)
    c = librosa.util.normalize(c, norm=2, axis=0)
    return c.astype(np.float32)


def same_recording(a: np.ndarray, b: np.ndarray, max_shift_sec=10.0) -> float:
    """מתאם כרומה ממוצע בהזזת הזמן הטובה (בלי מתיחה, בלי הזזת סולם). ~1 = אותה הקלטה"""
    n = min(a.shape[1], b.shape[1])
    ms = int(max_shift_sec * SAMPLE_RATE / HOP)
    best = 0.0
    for s in range(-ms, ms + 1):
        x = a[:, max(0, s):]; z = b[:, max(0, -s):]
        m = min(x.shape[1], z.shape[1], n)
        if m < 20:
            continue
        best = max(best, float(np.mean(np.sum(x[:, :m] * z[:, :m], axis=0))))
    return best


def compare_all(results: list[dict], audio: list[np.ndarray]) -> list[dict]:
    chromas = [chroma_seq(y) for y in audio]
    out = []
    for i in range(len(results)):
        for j in range(i + 1, len(results)):
            hp_i, hp_j = results[i].get('harmony_profile'), results[j].get('harmony_profile')
            h = harmony_sim(np.array(hp_i), np.array(hp_j)) if hp_i and hp_j else None
            same = same_recording(chromas[i], chromas[j])
            mel = melody_match(np.array(results[i]['melody_contour']), np.array(results[j]['melody_contour']))
            # אמין אם לכל אחת מההקלטות יש ערוץ שירה נקי (vdjstems), או שהיא לא רב-קולית
            ok = lambda r: r.get('stems') or r['texture']['texture'] != 'רב-קולי'
            mel['reliable'] = bool(ok(results[i]) and ok(results[j]))
            out.append({'a': results[i]['label'], 'b': results[j]['label'], 'melody': mel,
                        'harmony': round(h, 2) if h is not None else None,
                        'same_recording': same >= 0.97, 'same_score': round(same, 3)})
    return out
