"""العضو F: التكامل العددي (بدون scipy.integrate)."""
import numpy as np
from common import xy


def _check(x, y):
    x, y = xy(x, y)
    if np.any(np.diff(x) <= 0):
        raise ValueError("x لازم تكون متزايدة تمامًا")
    return x, y


def trapz(x, y):
    x, y = _check(x, y)
    return float(np.sum(np.diff(x) * (y[:-1] + y[1:]) / 2))


def simpson(x, y):
    x, y = _check(x, y)
    n = x.size - 1
    d = np.diff(x)
    if n % 2:
        raise ValueError("Simpson يحتاج عدد فترات زوجي")
    if not np.allclose(d, d[0], rtol=1e-8, atol=0):
        raise ValueError("Simpson يحتاج تباعدًا موحدًا")
    return float(d[0] / 3 * (y[0] + y[-1] + 4 * y[1:-1:2].sum() + 2 * y[2:-1:2].sum()))


def energy_wh(t_min, p_w, method=simpson):
    """تكامل W بالنسبة للدقائق يعطي W·min، وبالقسمة على 60 يصبح Wh."""
    return method(t_min, p_w) / 60
