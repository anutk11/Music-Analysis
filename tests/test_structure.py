"""
בדיקה לחלוקה המבנית על "שיר" סינתטי שהמבנה שלו ידוע:
פתיחה חופשית (צלילים בלי פעמה) 0-16 שנ', ואז בית (א) / פזמון (ב) / בית / פזמון, 16 שניות כל אחד, עם תוף קבוע.
מצופה: גבולות בטווח של 3 שניות מהאמת, הפתיחה מסומנת חופשית, הבתים מקבלים אותה אות והפזמונים אותה אות (אחרת),
והטמפו בחלקים עם פעמה = 120.
"""
import numpy as np
import librosa

from nigunlab.kauto_port import SAMPLE_RATE as SR
from nigunlab import structure as ST

rng = np.random.default_rng(7)


def tone(freqs, dur, amp=0.15):
    t = np.arange(int(dur * SR)) / SR
    env = np.minimum(1, t / 0.02) * np.exp(-t * 1.5)
    return amp * env * sum(np.sin(2 * np.pi * f * t) * 0.7 ** h for f in freqs for h in range(1) )


def chord_seq(chords, beat, n_beats, drums=True):
    """אקורד לכל 4 פעמות, תוף בכל פעמה"""
    out = np.zeros(int(n_beats * beat * SR) + SR)
    for k in range(n_beats):
        a = int(k * beat * SR)
        c = chords[(k // 4) % len(chords)]
        out[a:a + int(beat * SR)] += tone([440 * 2 ** (n / 12) for n in c] + [220 * 2 ** (c[0] / 12)], beat)
        if drums:
            n = int(0.05 * SR)
            out[a:a + n] += 0.5 * rng.normal(0, 1, n) * np.exp(-np.arange(n) / (0.01 * SR))
    return out[:int(n_beats * beat * SR)]


def free_intro(dur):
    out = np.zeros(int(dur * SR))
    t = 0.0
    while t < dur - 1.5:
        d = rng.uniform(0.7, 2.2)  # צלילים באורכים לא סדירים, בלי תוף
        seg = tone([440 * 2 ** (rng.choice([0, 2, 3, 5, 7]) / 12)], d, 0.2)
        a = int(t * SR); out[a:a + len(seg)] += seg[:len(out) - a]
        t += d
    return out


def song():
    beat = 0.5  # 120 פעמות לדקה
    verse = chord_seq([[0, 3, 7], [5, 8, 12], [7, 10, 14], [0, 3, 7]], beat, 32)
    chorus = chord_seq([[3, 7, 10], [8, 12, 15], [10, 14, 17], [3, 7, 10]], beat, 32)
    y = np.concatenate([free_intro(16), verse, chorus, verse, chorus])
    return (y / np.abs(y).max() * 0.5).astype(np.float32)


def test_structure_of_synthetic_song():
    y = song()
    hop = 256; fps = SR / hop
    env = librosa.onset.onset_strength(y=y, sr=SR, hop_length=hop)
    bounds, clar = ST.boundaries(y, env, fps)
    _, chroma, _ = ST._features(y)
    labels = ST.label_sections(bounds, chroma)
    free = [ST.section_free(clar, a, b) for a, b in zip(bounds[:-1], bounds[1:])]
    bounds, labels, free = ST.merge_adjacent(bounds, labels, free)
    truth = [0, 16, 32, 48, 64, 80]
    assert len(bounds) == len(truth), (bounds, labels)
    assert all(abs(b - t) <= 3 for b, t in zip(bounds, truth)), bounds
    assert free == [True, False, False, False, False], free
    assert labels[1] == labels[3] and labels[2] == labels[4] and labels[1] != labels[2], labels
    for a, b, fr in zip(bounds[:-1], bounds[1:], free):
        if not fr:
            bpm, _ = ST.tempo_with_prior(env[int(a * fps):int(b * fps)], fps)
            assert abs(bpm - 120) < 3, bpm
