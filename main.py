"""العضو H: ربط الحلقات السبع على نفس البيانات."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from generate_data import generate, true_power, P_INF, K, T_BAD
from a_data import report_error, load_csv, clean, save_csv
from b_interp import interpolate
from c_fit import line_fit, exp_fit
from d_roots import bisection, newton
from e_diff import h_table
from f_integrate import trapz, simpson, energy_wh
from g_ode import euler_solve, rk4_solve

LIMIT = 200.0  # حد القدرة بالوات


def save(name, ylabel):
    plt.xlabel("t (min)"); plt.ylabel(ylabel); plt.legend(); plt.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(f"figures/{name}.png", dpi=130); plt.close()


def main():
    os.makedirs("figures", exist_ok=True)
    if not os.path.exists("data_raw.csv"):
        generate()
    # 1 قياس الثقة والتنظيف
    t, raw = load_csv("data_raw.csv")
    p, log = clean(t, raw)
    save_csv("data.csv", t, p)
    print("A  cleaning log:", log)
    print("A  bad reading:", report_error(raw[T_BAD], true_power(T_BAD)))
    print("A  4% with 5% tolerance:", report_error(104, 100, 5))
    good = np.isfinite(raw)
    plt.figure(figsize=(7, 3.6)); plt.plot(t[good], raw[good], "o", ms=4, label="raw")
    plt.plot(t, p, label="clean"); save("a_data", "Power (W)")
    # 2 الفجوة
    ok = np.array([ti not in {x for x, _ in log} for ti in t])
    inside = interpolate(t[ok], p[ok], 30)
    outside = interpolate(t, p, 54)
    for q, r in ((30, inside), (54, outside)):
        print(f"B  t={q}: {r}  true={true_power(q):.2f}  err={abs(r['value']-true_power(q)):.2f}")
    # 3 الاتجاه
    lf = line_fit(t, p)
    ef = exp_fit(t, p)
    print(f"C  line a={lf['a']:.3f} b={lf['b']:.4f} SSE={lf['sse']:.1f} R2={lf['r2']:.4f}")
    print(f"C  exp  P_inf={ef['P_inf']:.3f} A={ef['A']:.3f} k={ef['k']:.4f} SSE={ef['sse']:.1f}")
    model = lambda x: ef["P_inf"] - ef["A"] * np.exp(-ef["k"] * x)
    d_model = lambda x: ef["A"] * ef["k"] * np.exp(-ef["k"] * x)
    plt.figure(figsize=(7, 3.6)); plt.plot(t, p, "o", ms=4, label="data")
    plt.plot(t, lf["predicted"], label="line"); plt.plot(t, model(t), label="exponential")
    save("c_fit", "Power (W)")
    plt.figure(figsize=(7, 3)); plt.plot(t, lf["residuals"], "o-", ms=3, label="line residuals")
    plt.axhline(0, color="k", lw=.8); save("c_residuals", "Residual (W)")
    # 4 القرار
    g = lambda x: model(x) - LIMIT
    bi = bisection(g, 0, 48); nw = newton(g, d_model, 10)
    print("D  bisection:", bi, " newton:", nw)
    print(f"D  line crossing={(LIMIT-lf['a'])/lf['b']:.2f}  true={np.log(5)/K:.2f}")
    try:
        bisection(g, 0, 10)
    except ValueError as e:
        print("D  invalid bracket rejected:", e)
    # 5 التغير
    x0 = 20
    true1 = 100 * K * np.exp(-K * x0); true2 = -100 * K**2 * np.exp(-K * x0)
    data_f = lambda x: interpolate(t, p, x)["value"]
    for r in h_table(data_f, x0, [1, 2, 4], true1, true2):
        print("E  data ", {k: round(float(v), 5) for k, v in r.items()})
    for r in h_table(true_power, x0, [1e-1, 1e-5, 1e-11], true1, true2):
        print("E  exact", {k: float(f"{v:.6g}") for k, v in r.items()})
    print(f"E  true d1={true1:.5f} d2={true2:.5f} model d1={d_model(x0):.5f}")
    hs = np.logspace(-12, 0, 60)
    rows = h_table(true_power, x0, hs, true1, true2)
    plt.figure(figsize=(7, 3.6))
    for key in ("err_forward", "err_central"):
        plt.loglog(hs, [r[key] + 1e-17 for r in rows], label=key)
    plt.xlabel("h (min)"); plt.ylabel("error (W/min)"); plt.legend(); plt.grid(alpha=.3)
    plt.tight_layout(); plt.savefig("figures/e_h.png", dpi=130); plt.close()
    # 6 الإجمالي
    exact_E = (P_INF * 48 - 100 / K * (1 - np.exp(-K * 48))) / 60
    print(f"F  exact={exact_E:.4f} Wh")
    for step in (1, 2, 4):
        print(f"F  h={step}: trapz={energy_wh(t[::step], p[::step], trapz):.4f} "
              f"simpson={energy_wh(t[::step], p[::step], simpson):.4f}")
    for step in (4, 2, 1):
        tt = t[::step]; yy = true_power(tt)
        print(f"F  noise-free h={step}: err_trapz={abs(trapz(tt,yy)/60-exact_E):.2e} "
              f"err_simpson={abs(simpson(tt,yy)/60-exact_E):.2e}")
    try:
        simpson(t[:-1], p[:-1])
    except ValueError as e:
        print("F  odd intervals rejected:", e)
    # 7 التوقع
    f = lambda x, y: ef["k"] * (ef["P_inf"] - y)
    y0 = float(model(0))
    for h in (0.5, 0.1):
        for name, solver in (("euler", euler_solve), ("rk4", rk4_solve)):
            ts, ys = solver(f, 0, y0, 60, h)
            print(f"G  {name} h={h}: max_err={np.max(np.abs(ys-model(ts))):.3e} P(60)={ys[-1]:.4f}")
    print(f"G  exact model P(60)={model(60):.4f}  true={true_power(60):.4f}")
    ts, ye = euler_solve(f, 0, y0, 60, 0.5); _, yr = rk4_solve(f, 0, y0, 60, 0.5)
    plt.figure(figsize=(7, 3.6)); plt.plot(t, p, "o", ms=3, label="data")
    plt.plot(ts, yr, label="RK4 h=0.5"); plt.plot(ts, ye, "--", label="Euler h=0.5")
    plt.axhline(LIMIT, color="r", lw=1, label="limit"); save("g_forecast", "Power (W)")
    print(f"DECISION: وصول القدرة إلى {LIMIT:.0f} W عند t ≈ {bi['root']:.1f} دقيقة")


if __name__ == "__main__":
    main()
