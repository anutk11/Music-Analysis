"""
השוואת הקלטות - שורת פקודה.

שימוש:
    python compare_recordings.py קובץ1 קובץ2 ... [-o תיקיית_פלט] [--title "כותרת"]
    python compare_recordings.py תיקייה/ -o דוח/ --world חסידי
    (קבצי vdjstems של VirtualDJ נקראים אוטומטית; שיר שקובץ הערוצים שלו לידו - מנותח מהערוצים)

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
from nigunlab.stems import is_stems, decode_stems, mix, stems_sibling
from nigunlab.modes import WORLD_NAMES
from nigunlab.report import write_html, write_csv, write_json, write_sections_csv

AUDIO_EXT = {'.mp3', '.wav', '.m4a', '.mp4', '.flac', '.ogg', '.opus', '.aac', '.wma', '.webm', '.mkv', '.vdjstems'}


def collect(paths):
    files = []
    for p in paths:
        if os.path.isdir(p):
            for name in sorted(os.listdir(p)):
                if os.path.splitext(name)[1].lower() in AUDIO_EXT:
                    files.append(os.path.join(p, name))
        else:
            files.append(p)
    # שיר שיש לידו קובץ vdjstems: מנתחים רק את קובץ הערוצים (אותו שיר, עם ערוץ שירה נקי ותוף בס)
    out = []
    for f in files:
        sib = stems_sibling(f) if not f.lower().endswith('.vdjstems') else None
        if sib and sib in files:
            print(f'   {os.path.basename(f)}: יש לידו {os.path.basename(sib)} - מנתחים את קובץ הערוצים')
            continue
        out.append(f)
    return out


def main():
    ap = argparse.ArgumentParser(description='השוואת מדדי ביצוע בין הקלטות')
    ap.add_argument('inputs', nargs='+', help='קבצי שמע/וידאו או תיקיות')
    ap.add_argument('-o', '--out', default='report', help='תיקיית פלט (ברירת מחדל: report)')
    ap.add_argument('--title', default='השוואת הקלטות')
    ap.add_argument('--world', choices=WORLD_NAMES,
                    help='העולם של השירים: מערבי / חסידי / מזרחי. קובע אם מחפשים שטייגר או מקאם. '
                         'אם לא נקבע - הכלי מציע לכל שיר לפי רבעי הטונים')
    ap.add_argument('--worlds', help='קובץ CSV עם עולם לכל קובץ: שם קובץ,עולם (גובר על --world)')
    a = ap.parse_args()
    files = collect(a.inputs)
    if not files:
        sys.exit('לא נמצאו קבצי שמע')
    os.makedirs(a.out, exist_ok=True)
    per_file = {}
    if a.worlds:
        import csv
        with open(a.worlds, encoding='utf-8-sig') as fh:
            for row in csv.reader(fh):
                if len(row) >= 2 and row[1].strip() in WORLD_NAMES:
                    per_file[row[0].strip()] = row[1].strip()
    results, audio = [], []
    for i, f in enumerate(files, 1):
        print(f'[{i}/{len(files)}] {os.path.basename(f)}', flush=True)
        try:
            w = per_file.get(os.path.basename(f), per_file.get(os.path.splitext(os.path.basename(f))[0], a.world))
            results.append(analyze_file(f, world=w))
            audio.append(mix(decode_stems(f)) if is_stems(f) else decode(f))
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
