"""
קריאת קבצי vdjstems של VirtualDJ: קובץ MP4 עם חמישה ערוצי אודיו מופרדים.
סדר הערוצים (נבדק על קבצים אמיתיים, לפי רחל קציר): 0 שירה, 1 היי-האט, 2 בס, 3 כלים, 4 תוף בס.

מה עושים עם הערוצים:
- השירה: קו המלודיה, הוויברטו, מדדי הקול וזיהוי "אותו לחן" - בלי שהליווי "יבלבל" את מעקב הגובה.
  זה פותר את המגבלה העיקרית של הכלי בהקלטות רב-קוליות.
- תוף הבס + ההיי-האט + הבס: רשת פעמות, ראש תיבה ומשקל (beats.py).
- הסכום של כל הערוצים: כל השאר (כיוון, מבנה, סולם, מרקם...), כמו בהקלטה רגילה.
"""
import json
import os
import subprocess

import numpy as np

from .kauto_port import SAMPLE_RATE

STEM_KEYS = ['vocal', 'hihat', 'bass', 'instruments', 'kick']
STEM_NAMES = {'vocal': 'שירה', 'hihat': 'היי-האט', 'bass': 'בס', 'instruments': 'כלים', 'kick': 'תוף בס'}


def audio_stream_count(path: str) -> int:
    out = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'a', '-show_entries', 'stream=index',
                          '-of', 'json', path], capture_output=True, text=True)
    try:
        return len(json.loads(out.stdout).get('streams', []))
    except json.JSONDecodeError:
        return 0


def is_stems(path: str) -> bool:
    return path.lower().endswith('.vdjstems') or audio_stream_count(path) == 5


def decode_stems(path: str, limit_sec: int = 900) -> dict:
    """מחזיר {'vocal': ..., 'hihat': ..., 'bass': ..., 'instruments': ..., 'kick': ...} ב-16kHz מונו, באותו אורך"""
    n = audio_stream_count(path)
    if n != 5:
        raise ValueError(f'בקובץ {os.path.basename(path)} יש {n} ערוצי אודיו, ולא 5 כמו בקובץ vdjstems')
    out = {}
    for i, key in enumerate(STEM_KEYS):
        raw = subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-i', path, '-map', f'0:a:{i}', '-ac', '1',
                              '-ar', str(SAMPLE_RATE), '-t', str(limit_sec), '-f', 'f32le', 'pipe:1'],
                             capture_output=True, check=True).stdout
        out[key] = np.frombuffer(raw, dtype='<f4').copy()
    L = min(len(v) for v in out.values())
    return {k: v[:L] for k, v in out.items()}


def mix(stems: dict) -> np.ndarray:
    return np.sum([stems[k] for k in STEM_KEYS], axis=0).astype(np.float32)


def stems_sibling(path: str) -> str | None:
    """VirtualDJ שומר את הקובץ ליד השיר באותו שם: song.mp3 -> song.vdjstems (או song.mp3.vdjstems)"""
    base = os.path.splitext(path)[0]
    for cand in (base + '.vdjstems', path + '.vdjstems'):
        if os.path.exists(cand):
            return cand
    return None
