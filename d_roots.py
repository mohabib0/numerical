"""العضو D: إيجاد الجذور."""
import numpy as np
from common import positive


def bisection(f, a, b, tol=1e-8, max_iter=200):
    positive(tol, "tol")
    if not a < b:
        raise ValueError("لازم a < b")
    fa, fb = f(a), f(b)
    if fa == 0:
        return {"root": float(a), "iterations": 0}
    if fb == 0:
        return {"root": float(b), "iterations": 0}
    if np.sign(fa) == np.sign(fb):
        raise ValueError("لا يوجد تغير إشارة في الفاصل")
    for n in range(1, max_iter + 1):
        m = (a + b) / 2
        fm = f(m)
        if fm == 0 or (b - a) / 2 < tol:
            return {"root": float(m), "iterations": n}
        if np.sign(fm) == np.sign(fa):
            a, fa = m, fm
        else:
            b = m
    raise RuntimeError("لم يتحقق التقارب")


def newton(f, df, x0, tol=1e-8, max_iter=50):
    positive(tol, "tol")
    x = float(x0)
    for n in range(1, max_iter + 1):
        d = df(x)
        if d == 0 or not np.isfinite(d):
            raise ValueError("المشتقة صفر أو غير معرفة: Newton يفشل")
        step = f(x) / d
        x -= step
        if not np.isfinite(x):
            raise RuntimeError("Newton تباعد")
        if abs(step) < tol:
            return {"root": float(x), "iterations": n}
    raise RuntimeError("Newton لم يتقارب")
