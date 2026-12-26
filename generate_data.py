"""العضو A: توليد البيانات الخام (محاكاة قدرة سيرفر بعد بدء حمل ثابت).
P(t) = 220 - 100*exp(-0.06 t)  [W] ، t بالدقائق ، ضوضاء منتظمة ±2%."""
import csv
import numpy as np

P_INF, P0, K, SEED = 220.0, 120.0, 0.06, 4104
T_MISSING, T_BAD, BAD_FACTOR = 30, 15, 1.12


def true_power(t):
    return P_INF - (P_INF - P0) * np.exp(-K * np.asarray(t, dtype=float))


def generate(path="data_raw.csv"):
    rng = np.random.default_rng(SEED)
    t = np.arange(0, 49)  # 49 قراءة = 48 فترة (زوجي لأجل Simpson)
    p = true_power(t) * (1 + rng.uniform(-0.02, 0.02, t.size))
    p[T_BAD] = true_power(T_BAD) * BAD_FACTOR
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_min", "power_W"])
        for ti, pi in zip(t, p):
            w.writerow([ti, "" if ti == T_MISSING else f"{pi:.2f}"])


if __name__ == "__main__":
    generate()
