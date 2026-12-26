"""دوال تحقق مشتركة (العضو H)."""
import numpy as np


def as_array(values, name, min_len=1):
    a = np.asarray(values, dtype=float)
    if a.ndim != 1 or a.size < min_len:
        raise ValueError(f"{name}: مطلوب متتالية أحادية بها {min_len} قيم على الأقل")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name}: توجد قيمة NaN أو لانهائية")
    return a


def xy(x, y, min_len=2):
    x, y = as_array(x, "x", min_len), as_array(y, "y", min_len)
    if x.size != y.size:
        raise ValueError("x و y لازم يكونوا بنفس الطول")
    return x, y


def positive(v, name):
    if not np.isfinite(v) or v <= 0:
        raise ValueError(f"{name} لازم تكون قيمة موجبة")
    return float(v)
