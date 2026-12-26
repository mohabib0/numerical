"""العضو A: تقرير الخطأ وتنظيف البيانات."""
import csv
import numpy as np
from b_interp import interpolate


def report_error(measured, true, tolerance_pct=5.0):
    """الخطأ المطلق والنسبي والنسبة المئوية ونتيجة القبول."""
    if not (np.isfinite(measured) and np.isfinite(true) and np.isfinite(tolerance_pct)):
        raise ValueError("المدخلات لازم تكون أعدادًا محدودة")
    if true == 0:
        raise ValueError("الخطأ النسبي غير معرف عندما القيمة المرجعية صفر")
    if tolerance_pct < 0:
        raise ValueError("التفاوت لا يكون سالبًا")
    absolute = abs(measured - true)
    relative = absolute / abs(true)
    percent = 100 * relative
    return {"absolute": absolute, "relative": relative, "percent": percent,
            "accepted": bool(percent <= tolerance_pct + 1e-9)}


def load_csv(path):
    """يقرأ العمودين، والخانة الفارغة تصبح NaN."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    t = np.array([float(r["t_min"]) for r in rows])
    p = np.array([float(r["power_W"]) if r["power_W"] else np.nan for r in rows])
    return t, p


def clean(t, p, tolerance_pct=5.0):
    """القراءة التي تبعد أكثر من التفاوت عن وسيط جيرانها الأربعة تُرفض،
    ثم تُستوفى القيم المرفوضة والمفقودة خطيًا."""
    bad = np.isnan(p)
    log = [(float(ti), "missing") for ti in t[bad]]
    for i in range(p.size):
        if bad[i]:
            continue
        nb = [p[j] for j in range(i - 2, i + 3)
              if j != i and 0 <= j < p.size and np.isfinite(p[j])]
        # عند الأطراف الجيران من جهة واحدة، فلا نحكم
        if i < 2 or i > p.size - 3:
            continue
        if not report_error(p[i], np.median(nb), tolerance_pct)["accepted"]:
            log.append((float(t[i]), "rejected"))
    flagged = {ti for ti, _ in log}
    good = np.array([ti not in flagged for ti in t])
    out = p.copy()
    for i in np.where(~good)[0]:
        out[i] = interpolate(t[good], p[good], t[i])["value"]
    return out, log


def save_csv(path, t, p):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_min", "power_W"])
        w.writerows([[int(a), f"{b:.2f}"] for a, b in zip(t, p)])
