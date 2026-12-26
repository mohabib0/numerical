"""العضو G: حل المعادلة التفاضلية بـ Euler و RK4."""
import numpy as np
from common import positive


def _grid(t0, t_end, h):
    positive(h, "h")
    if not t_end > t0:
        raise ValueError("لازم t_end > t0")
    n = int(np.ceil((t_end - t0) / h - 1e-9))
    t = t0 + h * np.arange(n + 1)
    t[-1] = t_end  # الخطوة الأخيرة تقصر لو h لا تقسم المدى
    return t


def euler_solve(f, t0, y0, t_end, h):
    t = _grid(t0, t_end, h)
    y = np.empty_like(t)
    y[0] = y0
    for i in range(t.size - 1):
        y[i + 1] = y[i] + (t[i + 1] - t[i]) * f(t[i], y[i])
    return t, y


def rk4_solve(f, t0, y0, t_end, h):
    t = _grid(t0, t_end, h)
    y = np.empty_like(t)
    y[0] = y0
    for i in range(t.size - 1):
        s = t[i + 1] - t[i]
        k1 = f(t[i], y[i])
        k2 = f(t[i] + s / 2, y[i] + s * k1 / 2)
        k3 = f(t[i] + s / 2, y[i] + s * k2 / 2)
        k4 = f(t[i] + s, y[i] + s * k3)
        y[i + 1] = y[i] + s * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return t, y
