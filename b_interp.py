"""العضو B: الاستيفاء الخطي (interpolation / extrapolation)."""
import numpy as np
from common import xy


def interpolate(x, y, xq):
    x, y = xy(x, y)
    if not np.isfinite(xq):
        raise ValueError("xq لازم تكون عددًا محدودًا")
    order = np.argsort(x)
    x, y = x[order], y[order]
    if np.any(np.diff(x) == 0):
        raise ValueError("قيمة x مكررة")
    kind = "interpolation" if x[0] <= xq <= x[-1] else "extrapolation"
    # رقم القطعة، ومع الخروج عن المدى نستخدم قطعة الطرف
    i = int(np.clip(np.searchsorted(x, xq) - 1, 0, x.size - 2))
    slope = (y[i + 1] - y[i]) / (x[i + 1] - x[i])
    return {"value": float(y[i] + slope * (xq - x[i])), "kind": kind}
