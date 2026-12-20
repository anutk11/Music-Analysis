"""דוח השוואה: HTML בעברית (קובץ יחיד) + CSV לאקסל + JSON מלא"""
import csv
import html
import json

E = html.escape


def L(x):
    """מספר/ביטוי בכיוון שמאל-לימין בתוך טקסט עברי (שלא יתהפך)"""
    return f'<bdi dir="ltr">{E(str(x))}</bdi>'


def _note(n):
    """'סול4 −12' -> שם התו + סטייה בסנטים, בכיוון נכון"""
    if not n:
        return '—'
    name, cents = n.rsplit(' ', 1)
    return f'{E(name)} {L(cents)}'


def _v(x, suffix='', none='—'):
    return none if x is None else f'{x}{suffix}'


def _tempo_cell(t):
    if t['bpm'] is None:
        return f'<span class="muted">לא נמדד (פעמה לא ברורה, {t["clarity"]})</span>'
    lo, hi = sorted([t['p10'], t['p90']])
    low = ' <span class="warn">ביטחון נמוך</span>' if t['confidence'] == 'נמוך' else ''
    return f'{t["bpm"]}<div class="sub">טווח {L(f"{lo:g}–{hi:g}")}</div>{low}'


def _tempo_from_sections(r):
    """הטמפו בעמודה הכללית: לפי החלקים עם פעמה, ולא ציון אחד לכל השיר (חלק חופשי לא "מבטל" את הפעמה בשאר)"""
    secs = r.get('sections') or []
    if not secs:
        return _tempo_cell(r['tempo'])
    dur = secs[-1]['end'] - secs[0]['start']
    metered = [x for x in secs if not x['free'] and x['bpm']]
    free_t = sum(x['end'] - x['start'] for x in secs if x['free'])
    if not metered:
        return '<span class="muted">חופשי לכל אורכו</span>'
    bpms = sorted(x['bpm'] for x in metered)
    rng = f'{bpms[0]:.0f}' if bpms[-1] - bpms[0] < 4 else f'{bpms[0]:.0f}–{bpms[-1]:.0f}'
    note = f'<div class="sub">{int(round(100 * free_t / dur))}% מהזמן חופשי</div>' if free_t > 0 else ''
    meters = {}
    for x in metered:
        if x.get('grid'):
            meters[x['grid']['meter']] = meters.get(x['grid']['meter'], 0) + x['end'] - x['start']
    m = f'<div class="sub">משקל {L(str(max(meters, key=meters.get)) + "/4")} (ברוב החלקים)</div>' if meters else ''
    return f'{L(rng)}{note}{m}'


def _spark(curve, w=140, h=34):
    pts = [(i, v) for i, v in enumerate(curve) if v]
    if len(pts) < 2:
        return ''
    vs = [v for _, v in pts]; lo, hi = min(vs), max(vs)
    span = (hi - lo) or 1
    n = max(1, len(curve) - 1)
    path = ' '.join(f'{(i / n) * (w - 4) + 2:.1f},{h - 3 - (v - lo) / span * (h - 6):.1f}' for i, v in pts)
    return f'<svg width="{w}" height="{h}" class="spark"><polyline points="{path}"/></svg>'


LABEL_PALETTE = ['#2a6f97', '#c9733a', '#5a8f3d', '#8e5aa8', '#b8434f', '#3d8f8a', '#8a7a2e', '#4a5b9c', '#a05a7a', '#6b6b6b']


def _label_color(lab):
    from .structure import LETTERS
    return LABEL_PALETTE[LETTERS.index(lab) % len(LABEL_PALETTE)] if lab in LETTERS else '#888'


def _section_row(x):
    if x['free']:
        beat = '<b>חופשי</b>'
    else:
        beat = f"{x['bpm']:.0f}" if x['bpm'] else '—'
    vib = '—' if x['vibrato_share'] is None else f"{int(x['vibrato_share'] * 100)}%"
    return (f'<tr><td><b style="color:{_label_color(x["label"])}">{E(x["label"])}</b></td>'
            f'<td>{L(_mmss(x["start"]) + "–" + _mmss(x["end"]))}</td>'
            f'<td>{beat}<div class="sub">בהירות פעמה {x["clarity"]}</div></td>'
            f'<td>{E(x["mode"] or "—")}' + (f'<div class="sub">הקרוב: {E(x["mode_base"])}</div>' if x.get('mode_base') else '') + '</td>'
            f'<td>{_meter_cell(x)}</td>'
            f'<td>{E(x["texture"])}<div class="sub">הקשה {int(x["perc_share"] * 100)}%</div></td>'
            f'<td>{L(format(x["level_db"], "+.1f"))}</td><td>{vib}</td></tr>')


def _meter_cell(x):
    g = x.get('grid')
    if x['free'] or not g:
        return '—'
    weak = ' <span class="warn">לא ודאי</span>' if g['confidence'] < 0.3 else ''
    fd = f'<div class="sub">ראש תיבה ראשון {L(_mmss_ms(g["first_downbeat"]))}</div>' if g.get('first_downbeat') is not None else ''
    return f'{L(str(g["meter"]) + "/4")}{weak}{fd}'


def _mmss_ms(t):
    return f'{int(t // 60)}:{t % 60:04.1f}'


def _mmss(t):
    return f'{int(t // 60)}:{int(t % 60):02d}'


MODE_COLORS = {}
PALETTE = ['#2a6f97', '#c9733a', '#5a8f3d', '#8e5aa8', '#b8434f', '#3d8f8a', '#8a7a2e', '#4a5b9c', '#a05a7a',
           '#6b6b6b', '#2e7d5b', '#9c6b30']


def _mode_color(m):
    if m not in MODE_COLORS:
        MODE_COLORS[m] = PALETTE[len(MODE_COLORS) % len(PALETTE)]
    return MODE_COLORS[m]


def _timeline(tl, dur):
    if not tl:
        return '<span class="muted">—</span>'
    cells = []
    for k, x in enumerate(tl):
        end = tl[k + 1]['t'] if k + 1 < len(tl) else dur
        width = max(1.0, (end - x['t']) / dur * 100)
        tip = f'{x["t"]}ש׳: {x.get("label") or x["mode"]}' + (f' (הקרוב: {x["second"]})' if x.get('second') else '')
        cells.append(f'<span class="seg" style="width:{width:.1f}%;background:{_mode_color(x["mode"])}" title="{E(tip)}"></span>')
    return '<div class="tl">' + ''.join(cells) + '</div>'


CSS = """
body{font-family:'Segoe UI',Arial,sans-serif;direction:rtl;margin:24px auto;max-width:1200px;color:#222;line-height:1.5;padding:0 16px}
h1{font-size:22px;margin:0 0 4px} h2{font-size:17px;margin:28px 0 8px;border-bottom:2px solid #e3e3e3;padding-bottom:4px}
.lead{color:#555;margin:0 0 16px}
table{border-collapse:collapse;width:100%;font-size:14px} th,td{border:1px solid #e0e0e0;padding:6px 8px;text-align:right;vertical-align:top}
th{background:#f5f5f2;font-weight:600} tr:nth-child(even) td{background:#fbfbfa}
.sub{color:#666;font-size:12px} .muted{color:#999} .warn{color:#a15c00;font-size:12px}
.spark polyline{fill:none;stroke:#2a6f97;stroke-width:1.6}
.tl{display:flex;height:16px;width:100%;min-width:220px;border-radius:3px;overflow:hidden;direction:ltr}
.seg{display:block;height:100%;border-left:1px solid #fff}
.legend span{display:inline-block;margin:0 0 4px 12px;font-size:13px} .legend i{display:inline-block;width:12px;height:12px;border-radius:2px;margin-left:4px;vertical-align:-1px}
.note{background:#f7f7f4;border-right:3px solid #c9b98a;padding:10px 14px;font-size:14px;margin:10px 0}
.dup{color:#b8434f;font-weight:600}
.stems{background:#e6f0e6;color:#2e6b2e;border-radius:3px;padding:0 5px;font-size:11px;font-weight:600}
h3{font-size:15px;margin:18px 0 6px}
.struct{display:flex;height:26px;width:100%;border-radius:4px;overflow:hidden;margin-bottom:6px}
.sec{display:flex;align-items:center;justify-content:center;color:#fff;font-weight:600;font-size:13px;border-left:2px solid #fff;overflow:hidden}
.sec.free{background-image:repeating-linear-gradient(45deg,rgba(255,255,255,.45) 0 5px,transparent 5px 10px)}
table.secs td,table.secs th{padding:4px 8px;font-size:13px}
dl dt{font-weight:600;margin-top:10px} dl dd{margin:2px 0 0;color:#444;font-size:14px}
"""


def write_html(results, comps, path, title='השוואת הקלטות'):
    rows = []
    for r in results:
        tun, vib, tex, lv = r['tuning'], r['vibrato'], r['texture'], r['live']
        op = _note(r['opening']['note'] if r['opening'] else None)
        fn = _note(r['final']['note'] if r['final'] else None)
        vib_cell = '—' if vib['share'] is None else (
            f'{int(vib["share"] * 100)}% מהצלילים' + (f'<div class="sub">{vib["rate_hz"]} הרץ, עומק {vib["extent_cents"]} סנט</div>' if vib['rate_hz'] else ''))
        if not vib['reliable']:
            vib_cell += ' <span class="warn">מעט נתונים</span>'
        live_cell = _v(lv['prob'])
        if lv['prob'] is not None:
            live_cell = ('כנראה חי' if lv['prob'] >= 0.5 else 'כנראה אולפן') + f'<div class="sub">{lv["prob"]}</div>'
        badge = ' <span class="stems">ערוצים מופרדים</span>' if r.get('stems') else ''
        rows.append(f"""<tr><td><b>{E(r['label'])}</b>{badge}<div class="sub">{E(r['file'])} · {int(r['duration_sec'] // 60)}:{int(r['duration_sec'] % 60):02d}</div></td>
<td>{tun['a_hz']} הרץ<div class="sub">או {tun['a_hz_alt']} · {L(f"{tun['cents_from_440']:+g}")} סנט</div></td>
<td>{op}<div class="sub">סיום: {fn}</div></td>
<td>{_tempo_from_sections(r)}</td>
<td>{vib_cell}</td>
<td>{E(tex['texture'])}<div class="sub">{tex['pitch_layers']} שכבות · הקשה {int(tex['perc_share'] * 100)}%</div></td>
<td>{tex['dyn_range_db']} דציבל</td>
<td>{_v(r['microtonal_share'])}</td>
<td>{live_cell}</td></tr>""")

    voice_rows = []
    for r in results:
        v = r['voice']; b = v['brightness']; pc = v['pitch_correction']
        rel = '' if v['voice_reliable'] else '<div class="warn">רב-קולי: מדדי הקול לא אמינים</div>'
        rt = v['reverb_s']
        rt_cell = '—' if rt is None else ('0.8 שנ׳ ומעלה' if rt >= 0.8 else f'{rt} שנ׳')
        pc_cell = '—' if pc['flat_share'] is None else (
            ('<b>חשד</b>' if pc['suspect'] else 'לא') + f'<div class="sub">שטוחים {int(pc["flat_share"] * 100)}%' +
            (f' · מעברים מיידיים {int(pc["snap_share"] * 100)}%' if pc['snap_share'] is not None else '') + '</div>')
        words = ' · '.join(E(w) for w in v['words']) or '<span class="muted">—</span>'
        voice_rows.append(f'''<tr><td><b>{E(r['label'])}</b>{rel}</td>
<td>{_v(v['hnr_db'], ' דציבל')}</td><td>{_v(v['roughness'])}</td>
<td>{b['centroid_hz']} הרץ<div class="sub">שיפוע {L(b['slope_db_oct'])} לאוקטבה</div></td>
<td>{_v(v['attack_ms'], ' מ״ש')}</td><td>{rt_cell}</td><td>{pc_cell}</td><td>{_v(v['crest_db'], ' דציבל')}</td>
<td>{words}</td></tr>''')

    struct_blocks = []
    for r in results:
        secs = r.get('sections') or []
        if not secs:
            continue
        dur = secs[-1]['end']
        bar = ''.join(
            f'<span class="sec{" free" if x["free"] else ""}" style="width:{(x["end"] - x["start"]) / dur * 100:.2f}%;background-color:{_label_color(x["label"])}" '
            f'title="{_mmss(x["start"])}–{_mmss(x["end"])}">{E(x["label"])}</span>' for x in secs)
        sec_rows = ''.join(_section_row(x) for x in secs)
        struct_blocks.append(f'''<h3>{E(r['label'])}</h3><div class="struct">{bar}</div>
<table class="secs"><tr><th>חלק</th><th>זמן</th><th>פעמה (לדקה)</th><th>סולם (מועמד)</th><th>משקל</th><th>מרקם</th><th>עוצמה יחסית (דציבל)</th><th>ויברטו</th></tr>{sec_rows}</table>''')

    mode_rows = []
    for r in results:
        d = r.get('mode') or {}
        world = E(r.get('world', '')) + (' <span class="sub">(הצעה של הכלי)</span>' if r.get('world_suggested') else '')
        main = f'<b>{E(d.get("label") or "—")}</b>'
        if d.get('base_label'):
            main += f'<div class="sub">סטייה ממז׳ור/מינור; הקרוב: {E(d["base_label"])}</div>'
        mode_rows.append(f'<tr><td><b>{E(r["label"])}</b></td><td>{world}</td><td>{main}</td><td>{_timeline(r["mode_timeline"], r["duration_sec"])}</td></tr>')
    legend = ''.join(f'<span><i style="background:{c}"></i>{E(m)}</span>' for m, c in MODE_COLORS.items())

    comp_rows = []
    for c in comps:
        dup = '<span class="dup">כנראה אותה הקלטה</span>' if c['same_recording'] else ''
        m = c['melody']
        mel = E(m['verdict'])
        if m.get('found') is not None:
            mel += f'<div class="sub">{int(m["found"] * 100)}% מהמשפטים נמצאו · מרחק {m["cost"]} סנט</div>'
        if not m.get('reliable', True):
            mel += '<div class="warn">רב-קולי: לא אמין</div>'
        comp_rows.append(f'<tr><td>{E(c["a"])}</td><td>{E(c["b"])}</td><td>{mel}</td><td>{_v(c["harmony"])}</td><td>{c["same_score"]} {dup}</td></tr>')

    doc = f"""<!DOCTYPE html><html lang="he" dir="rtl"><head><meta charset="utf-8"><title>{E(title)}</title><style>{CSS}</style></head><body>
<h1>{E(title)}</h1><p class="lead">{len(results)} הקלטות. כל המספרים מחושבים אוטומטית מהשמע; העמודות הבעייתיות מסומנות. זה כלי עזר להאזנה, לא תחליף לה.</p>

<h2>מדדי ביצוע</h2>
<table><tr><th>הקלטה</th><th>כיוון (לה)</th><th>צליל פותח</th><th>טמפו (פעמות לדקה)</th><th>ויברטו (קול מוביל)</th><th>מרקם</th><th>טווח דינמי</th><th>רבעי טונים</th><th>חי / אולפן</th></tr>
{''.join(rows)}</table>

<h2>מבנה וחלקים</h2>
<div class="note">הכלי מחלק כל הקלטה לחלקים לפי שינויים בצליל ובהרמוניה, ולפי מעבר בין פעמה חופשית לפעמה קבועה. <b>אותה אות = אותו חומר מוזיקלי</b> (חלק שחוזר); חלק <b>מקווקו</b> = בלי פעמה קבועה (גם אם זה אותו לחן, למשל פתיחה חופשית של הבית). את השמות - בית, פזמון, מעבר - כדאי לתת לפי האוזן; הכלי מסמן רק מה חוזר. כל הפרמטרים מחושבים בכל חלק בנפרד. "בהירות פעמה" = חציון של מדידות בחלונות של 6 שניות לאורך החלק; מתחת ל-0.3 החלק נחשב חופשי.</div>
{''.join(struct_blocks)}

<h2>קול והפקה</h2>
<div class="note">לפי המודל של ויקטוריה מלאווי (איכות הקול) ומושגי ההפקה. ה"מילים" הן הצעות ממאגר המילים, לבדיקה באוזן. במרקם רב-קולי (מקהלה, ליווי צפוף) הפעימות בין הקולות נמדדות כרעש וכחספוס, ולכן שם לא מוצעות מילים על איכות הקול.</div>
<table><tr><th>הקלטה</th><th>הרמוניות מול רעש</th><th>חספוס</th><th>בהירות</th><th>התקפה</th><th>הדהוד</th><th>תיקון גובה ממוחשב</th><th>שיא מול ממוצע</th><th>מילים מוצעות</th></tr>{''.join(voice_rows)}</table>

<h2>סולם / שטייגר / מקאם</h2>
<div class="note">לכל שיר המערכת שלו: בעולם <b>החסידי</b> מחפשים שטייגר (אהבה רבה, מי שברך, ה׳ מלך; מגן אבות = מינור), בעולם <b>המזרחי</b> מקאם, ובעולם <b>המערבי</b> אופנים. את העולם קובעים בהפעלה (<bdi dir="ltr"><code>--world</code></bdi>); אם לא נקבע, הכלי מציע לפי רבעי הטונים ומסמן "הצעה". <b>קודם כול מז׳ור או מינור</b>; שטייגר או מקאם מוצג רק כשהוא מתאים בבירור יותר. אלה הצעות לבדיקה באוזן: התבניות לא מבחינות בין סולמות עם אותם צלילים אלא לפי ההדגשות והצליל המסיים. הפס מראה את התוצאה בכל חלון של 30 שניות (מעבר עם העכבר לפרטים).</div>
<table><tr><th>הקלטה</th><th>עולם</th><th>סולם (מז׳ור/מינור קודם)</th><th style="width:34%">לאורך ההקלטה</th></tr>{''.join(mode_rows)}</table>
<div class="legend" style="margin-top:6px">{legend}</div>

<h2>השוואה בין ההקלטות</h2>
<table><tr><th>הקלטה א</th><th>הקלטה ב</th><th>אותו לחן?</th><th>דמיון הרמוני (-1 עד 1)</th><th>זהות הקלטה (1 = זהה)</th></tr>{''.join(comp_rows) or '<tr><td colspan=5 class="muted">צריך לפחות שתי הקלטות</td></tr>'}</table>

<h2>מה כל מדד אומר, ועד כמה לסמוך עליו</h2>
<dl>
<dt>כיוון (לה)</dt><dd>הגובה שאליו מכוונת ההקלטה, ביחס ללה=440. מההקלטה לבד אי אפשר להבחין בין כיוון מסוים לכיוון נמוך ממנו בחצי טון שלם (למשל 440 מול 415, הנפוץ במוזיקה עתיקה), לכן מוצגות שתי האפשרויות. ההכרעה לפי התווים: אם ידוע באיזה צליל היצירה כתובה, הצליל הפותח מכריע.</dd>
<dt>צליל פותח / סיום</dt><dd>הצליל היציב הראשון והאחרון של הקול המוביל (0.3 שניות לפחות), עם סטייה בסנטים. בהשוואה בין ביצועים של אותה יצירה - מראה טרנספוזיציה וכיוון.</dd>
<dt>טמפו</dt><dd>מחושב מהמחזוריות של ההתקפות בשמע, בחלונות של 20 שניות. בשירה חופשית או במקהלה בלי כלי הקשה הפעמה לא ברורה ואז לא מוצג מספר. טעות של פי 2 (חצי/כפול) אפשרית, כמו בהקשה ידנית. הקו הקטן מראה שינויי טמפו לאורך ההקלטה.</dd>
<dt>ויברטו</dt><dd>בכמה מהצלילים המוחזקים יש ויברטו, מהירותו והעומק. נמדד על הקול הבולט בלבד; במקהלה זה פחות מדויק.</dd>
<dt>מרקם</dt><dd>כמה גבהים נשמעים יחד בממוצע: חד-קולי (סולו או יוניסון), בינוני, רב-קולי (קולות במקהלה, ליווי אקורדי). "הקשה" = חלק האנרגיה של צלילים הקשתיים (תופים, מחיאות).</dd>
<dt>טווח דינמי</dt><dd>ההפרש בין קטעים שקטים לחזקים. מושפע מאוד מהמיקס והמאסטרינג, לא רק מהמבצעים.</dd>
<dt>רבעי טונים</dt><dd>חלק הצלילים המוחזקים שרחוקים מרשת חצאי הטונים. בבדיקה: הקלטות מערביות כ-0.15-0.19, הדגמת מקאם צבא 0.30. גבוה = סביר שיש רבעי טונים (או אינטונציה חופשית).</dd>
<dt>חי / אולפן</dt><dd>לפי רעש קהל ומחיאות כפיים בהתחלה ובסוף ורצפת רעש (אותו מנגנון כמו בנגן Kauto). מזהה הופעה רק כשהקהל נשמע.</dd>
<dt>הרמוניות מול רעש</dt><dd>כמה "אוויר" ורעש יש בקול בין ההרמוניות. נמוך (מתחת ל-6 דציבל בערך) = אוורירי, נשיפתי או שחוק; גבוה (12 ומעלה) = צלול.</dd>
<dt>חספוס</dt><dd>תנודות מהירות בעוצמת הקול (20-150 פעמים בשנייה), כמו בצרידות או בחיכוך. גבוה (0.45 ומעלה) = מחוספס/צרוד.</dd>
<dt>בהירות</dt><dd>מרכז הכובד של התדרים, ושיפוע התדרים הגבוהים. נמוך = חם/כהה, גבוה = בהיר/מתכתי.</dd>
<dt>התקפה</dt><dd>כמה זמן לוקח לצליל להגיע לשיא. קצר = כניסה חדה, ארוך = כניסה רכה.</dd>
<dt>הדהוד</dt><dd>זמן דעיכה משוער, מהעצירות של הצלילים. מתחת ל-0.45 שנייה = יבש, 0.8 ומעלה = רטוב (חלל גדול או אפקט). מעל 0.8 המדידה לא מדויקת ולכן מוצג "0.8 ומעלה".</dd>
<dt>תיקון גובה ממוחשב</dt><dd>חשד כשרוב הצלילים המוחזקים "שטוחים" מדי (סטייה של כמה סנטים בלבד) וגם המעברים ביניהם מיידיים. בשירה טבעית הצלילים "חיים" והמעברים גולשים.</dd>
<dt>שיא מול ממוצע</dt><dd>ההפרש בין רגעי השיא לעוצמה הממוצעת. נמוך (מתחת ל-10 דציבל) = הקלטה דחוסה מאוד.</dd>
<dt>אותו לחן?</dt><dd>משווה את קו המלודיה של הקול המוביל: כל משפט של 8 שניות בהקלטה אחת מחפשים בכל מקום בשנייה, בלי תלות בסולם, באוקטבה ובטמפו, ומשפט "נמצא" כשההתאמה הטובה שלו קרובה בממוצע עד 28 סנט וטובה יותר מאשר מול אותה הקלטה עם המלודיה הפוכה. "מרחק" = הסטייה הממוצעת של ההתאמה (באותו לחן בערך 20, בלחנים שונים 40 ומעלה). בבדיקה על שירת סולו: עותקים מעובדים (סולם, טמפו והדהוד אחרים) ואותו קטע מול ההקלטה המלאה - 71%-100%; יצירות שונות - 0%-6%; שני קטעים שונים מאותו שיעור על מקאם צבא - 12%. 50% ומעלה = "כנראה אותו לחן", 20%-50% = "קטעים משותפים". לא אמין בהקלטות רב-קוליות.</dd>
<dt>עולם, ומז׳ור/מינור קודם</dt><dd>מערבי / חסידי / מזרחי. קובע אילו תבניות מחפשים מעבר למז׳ור ומינור: אופנים, שטייגרים או מקאמים. בכל חלק מוצג קודם מז׳ור או מינור, ושטייגר/מקאם רק כשהוא מתאים בבירור יותר (ואז מוצג גם המז׳ור/מינור הקרוב). בבדיקה על מוזיקה מערבית (רוסי) כל החלונות נשארו מז׳ור/מינור.</dd>
<dt>משקל וראש תיבה</dt><dd>בכל חלק עם פעמה: רשת פעמות בטמפו של החלק, ואז בודקים לאיזה משקל (3 או 4) ואיפה בתיבה התוף החזק והחלפת צליל הבס נופלים. עם קובץ ערוצים מ-VirtualDJ - מתוף הבס ומערוץ הבס; בלי - מהתדרים הנמוכים של ההקלטה, ופחות מדויק. "לא ודאי" = ההבדל בין האפשרות הטובה לבאה אחריה קטן.</dd>
<dt>ערוצים מופרדים</dt><dd>כשמכניסים קובץ <bdi dir="ltr"><code>.vdjstems</code></bdi> של VirtualDJ (שירה, היי-האט, בס, כלים, תוף בס): קו המלודיה, הוויברטו, מדדי הקול ו"אותו לחן" מחושבים מערוץ השירה הנקי, ולכן אמינים גם במיקס רב-קולי; הפעמות וראש התיבה - מתוף הבס ומהבס.</dd>
<dt>דמיון הרמוני</dt><dd>עד כמה פרופילי הצלילים דומים, בלי תלות בטוניקה: מראה סוג סולם דומה, לא אותו לחן.</dd>
<dt>זהות הקלטה</dt><dd>מעל 0.97 = כמעט בוודאות אותו שמע (קובץ כפול, או וידאו של אותה הקלטה). לא מזהה ביצועים שונים של אותו לחן.</dd>
</dl></body></html>"""
    with open(path, 'w', encoding='utf-8') as f:
        f.write(doc)


CSV_COLS = [
    ('הקלטה', lambda r: r['label']), ('קובץ', lambda r: r['file']), ('אורך (שניות)', lambda r: r['duration_sec']),
    ('לה (הרץ)', lambda r: r['tuning']['a_hz']), ('לה חלופי (הרץ)', lambda r: r['tuning']['a_hz_alt']),
    ('סטייה מ-440 (סנט)', lambda r: r['tuning']['cents_from_440']),
    ('צליל פותח', lambda r: r['opening']['note'] if r['opening'] else ''),
    ('צליל סיום', lambda r: r['final']['note'] if r['final'] else ''),
    ('טמפו', lambda r: r['tempo']['bpm']), ('טמפו מ', lambda r: r['tempo']['p10']), ('טמפו עד', lambda r: r['tempo']['p90']),
    ('בהירות פעמה', lambda r: r['tempo']['clarity']),
    ('ויברטו - חלק', lambda r: r['vibrato']['share']), ('ויברטו - הרץ', lambda r: r['vibrato']['rate_hz']),
    ('ויברטו - סנט', lambda r: r['vibrato']['extent_cents']),
    ('מרקם', lambda r: r['texture']['texture']), ('שכבות גובה', lambda r: r['texture']['pitch_layers']),
    ('הקשה', lambda r: r['texture']['perc_share']), ('טווח דינמי (dB)', lambda r: r['texture']['dyn_range_db']),
    ('רבעי טונים', lambda r: r['microtonal_share']), ('הסתברות חי', lambda r: r['live']['prob']),
    ('הרמוניות מול רעש (דציבל)', lambda r: r['voice']['hnr_db']), ('חספוס', lambda r: r['voice']['roughness']),
    ('בהירות (הרץ)', lambda r: r['voice']['brightness']['centroid_hz']), ('התקפה (מ"ש)', lambda r: r['voice']['attack_ms']),
    ('הדהוד (שניות)', lambda r: r['voice']['reverb_s']), ('חשד לתיקון גובה', lambda r: r['voice']['pitch_correction']['suspect']),
    ('שיא מול ממוצע (דציבל)', lambda r: r['voice']['crest_db']), ('מילים מוצעות', lambda r: ' / '.join(r['voice']['words'])),
    ('עולם', lambda r: r.get('world', '') + (' (הצעה)' if r.get('world_suggested') else '')),
    ('סולם', lambda r: (r.get('mode') or {}).get('label') or ''),
    ('מז\'ור/מינור הקרוב (כשיש סטייה)', lambda r: (r.get('mode') or {}).get('base_label') or ''),
    ('ערוצים מופרדים', lambda r: 'כן' if r.get('stems') else ''),
]


def write_csv(results, path):
    with open(path, 'w', encoding='utf-8-sig', newline='') as f:  # utf-8-sig: אקסל פותח עברית נכון
        w = csv.writer(f)
        w.writerow([c for c, _ in CSV_COLS])
        for r in results:
            w.writerow([fn(r) for _, fn in CSV_COLS])


def write_json(results, comps, path):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump({'recordings': results, 'comparisons': comps}, f, ensure_ascii=False, indent=1)


def write_sections_csv(results, path):
    """טבלת חלקים לאקסל: שורה לכל חלק בכל הקלטה"""
    with open(path, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(['הקלטה', 'חלק', 'מ', 'עד', 'חופשי', 'פעמות לדקה', 'בהירות פעמה', 'סולם (מועמד)',
                    'מז\'ור/מינור הקרוב', 'משקל', 'ראש תיבה ראשון', 'ודאות משקל', 'מרקם', 'הקשה',
                    'עוצמה יחסית (דציבל)', 'ויברטו'])
        for r in results:
            for x in r.get('sections') or []:
                w.writerow([r['label'], x['label'], _mmss(x['start']), _mmss(x['end']), 'כן' if x['free'] else '',
                            x['bpm'] or '', x['clarity'], x['mode'] or '', x.get('mode_base') or '',
                            (x.get('grid') or {}).get('meter', ''), (x.get('grid') or {}).get('first_downbeat', ''),
                            (x.get('grid') or {}).get('confidence', ''), x['texture'], x['perc_share'],
                            x['level_db'], '' if x['vibrato_share'] is None else x['vibrato_share']])
