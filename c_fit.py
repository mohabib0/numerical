"""العضو C: المربعات الصغرى."""
import numpy as np
from common import xy


def line_fit(x, y):
    """y = a + b x بالمعادلات الطبيعية."""
    x, y = xy(x, y)
    dx = x - x.mean()
    sxx = np.sum(dx ** 2)
    if np.ptp(x) == 0:
        raise ValueError("قيم x ثابتة: الميل غير معرف")
    b = np.sum(dx * (y - y.mean())) / sxx
    a = y.mean() - b * x.mean()
    pred = a + b * x
    res = y - pred
    sse = float(np.sum(res ** 2))
    sst = float(np.sum((y - y.mean()) ** 2))
    return {"a": float(a), "b": float(b), "predicted": pred, "residuals": res,
            "sse": sse, "r2": 1 - sse / sst if sst > 0 else 1.0}


def exp_fit(t, y, k_min=0.005, k_max=0.5, n=4951):
    """y = P_inf - A exp(-k t): نجرب قيم k، ولكل k مربعات صغرى خطية (NumPy lstsq)."""
    t, y = xy(t, y, 3)
    if np.ptp(t) == 0:
        raise ValueError("قيم t ثابتة")
    best = None
    for k in np.linspace(k_min, k_max, n):
        M = np.column_stack([np.ones_like(t), -np.exp(-k * t)])
        c = np.linalg.lstsq(M, y, rcond=None)[0]
        sse = float(np.sum((y - M @ c) ** 2))
        if best is None or sse < best["sse"]:
            best = {"P_inf": float(c[0]), "A": float(c[1]), "k": float(k), "sse": sse}
    return best
