"""
השוואת הקלטות - שורת פקודה.

שימוש:
    python compare_recordings.py קובץ1 קובץ2 ... [-o תיקיית_פלט] [--title "כותרת"]
    python compare_recordings.py תיקייה/ -o דוח/

פלט: report.html (לפתוח בדפדפן), results.csv ו-sections.csv (לאקסל), results.json (הכול, לעיבוד נוסף).
"""
import argparse
import os
import sys
import warnings

warnings.filterwarnings('ignore')

from nigunlab.analyze import analyze_file
from nigunlab.compare import compare_all
from nigunlab.measures import decode
from nigunlab.report import write_html, write_csv, write_json, write_sections_csv

AUDIO_EXT = {'.mp3', '.wav', '.m4a', '.mp4', '.flac', '.ogg', '.opus', '.aac', '.wma', '.webm', '.mkv'}


def collect(paths):
    files = []
    for p in paths:
        if os.path.isdir(p):
            for name in sorted(os.listdir(p)):
                if os.path.splitext(name)[1].lower() in AUDIO_EXT:
                    files.append(os.path.join(p, name))
        else:
            files.append(p)
    return files


def main():
    ap = argparse.ArgumentParser(description='השוואת מדדי ביצוע בין הקלטות')
    ap.add_argument('inputs', nargs='+', help='קבצי שמע/וידאו או תיקיות')
    ap.add_argument('-o', '--out', default='report', help='תיקיית פלט (ברירת מחדל: report)')
    ap.add_argument('--title', default='השוואת הקלטות')
    a = ap.parse_args()
    files = collect(a.inputs)
    if not files:
        sys.exit('לא נמצאו קבצי שמע')
    os.makedirs(a.out, exist_ok=True)
    results, audio = [], []
    for i, f in enumerate(files, 1):
        print(f'[{i}/{len(files)}] {os.path.basename(f)}', flush=True)
        try:
            results.append(analyze_file(f))
            audio.append(decode(f))
        except Exception as e:  # קובץ פגום לא עוצר את כל הדוח
            print(f'   שגיאה: {e}', flush=True)
    comps = compare_all(results, audio) if len(results) > 1 else []
    write_html(results, comps, os.path.join(a.out, 'report.html'), a.title)
    write_csv(results, os.path.join(a.out, 'results.csv'))
    write_sections_csv(results, os.path.join(a.out, 'sections.csv'))
    write_json(results, comps, os.path.join(a.out, 'results.json'))
    print(f'הדוח נשמר ב-{os.path.abspath(a.out)}')


if __name__ == '__main__':
    main()
