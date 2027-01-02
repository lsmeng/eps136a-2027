"""Helper file for Lab 7 (magnetics), EPSS 136A Winter 2027.

It loads the data, runs the small checks, does the fits and draws the figures. Nothing here needs to be edited.
Units: meters, degrees, A m2 for a magnetic moment, nT for the field. x points to magnetic north, z is depth.
"""
from pathlib import Path
import hashlib
import os

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares

BLUE = "#245580"
plt.rcParams.update({"font.size": 10, "figure.dpi": 110, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "0.9",
                     "axes.axisbelow": True})
LINES = {"ball": (":", "0.35"), "dike": ("--", "k"), "pipe": ("-", BLUE)}


# ---------------------------------------------------------------- data

def load_line(student_id, path="data/lines.npz"):
    """Your own survey line: x (m, north positive), anomaly dT (nT), magnetic latitude (degrees)."""
    uid = "".join(str(student_id).split())
    d = np.load(path)
    row = int.from_bytes(hashlib.sha256(f"L7:{uid}".encode()).digest()[:8], "little") % len(d["dT_nT"])
    return {"line": row, "x_m": d["x_m"], "dT_nT": d["dT_nT"][row], "maglat_deg": float(d["maglat_deg"][row])}


def load_survey(path="data/saf.csv"):
    """The San Andreas walks. Returns east and north (m, from the south-west corner), the field (nT) and the walk (1 or 2)."""
    s = np.genfromtxt(path, delimiter=",", names=True)
    lat, lon = np.deg2rad(s["latitude_deg"]), np.deg2rad(s["longitude_deg"])
    east = 6371000.0 * (lon - lon.min()) * np.cos(lat.min())
    north = 6371000.0 * (lat - lat.min())
    return east, north, s["field_nt"], s["route"].astype(int) + 1


def load_drum_test(path="data/drum_test.csv"):
    d = np.genfromtxt(path, delimiter=",", names=True)
    return d["x_m"], d["dT_nt"], d["dT_pole_nt"]


# ---------------------------------------------------------------- checks

def check(name, test, hint):
    """Run one small test of your function. Prints PASS, or FAIL with a hint."""
    try:
        test()
    except NotImplementedError:
        print(f"NOT DONE YET  {name}: write the function above, run it, then run this cell again.")
        return False
    except AssertionError as e:
        print(f"FAIL  {name}: {e}\n      Hint: {hint}")
        return False
    except Exception as e:
        print(f"FAIL  {name}: the function stopped with {type(e).__name__}: {e}\n      Hint: {hint}")
        return False
    print(f"PASS  {name}")
    return True


def need(ready, *names):
    """True when all the named functions have passed their checks."""
    missing = [n for n in names if not ready.get(n)]
    if missing:
        print("Waiting for:", ", ".join(missing), "- finish the function above first, then run this cell again.")
    return not missing


# ---------------------------------------------------------------- shapes and fitting

def pipe_dT(x, x0, z, P, I):
    """Long pipe across the line (a line of dipoles along the field). P in nT m2."""
    i = np.deg2rad(I)
    u = np.asarray(x, float) - x0
    return P * ((z**2 - u**2) * (np.sin(i) ** 2 - np.cos(i) ** 2) - 4 * u * z * np.sin(i) * np.cos(i)) / (u**2 + z**2) ** 2


def rms(residual):
    """Typical size of what is left: square, average, take the root."""
    return float(np.sqrt(np.mean(np.asarray(residual, float) ** 2)))


def fit_shape(shape, x, y, I, x0_range, z_range, level=True, slope=False):
    """Least-squares fit of shape(x, x0, z, strength, I), plus a background, to the readings y.

    The background is a constant level; with slope=True it may also rise or fall in a straight line.

    Several starting points are tried. Returns a dictionary: x0, z (m), strength, level (nT), rms (nT).
    """
    x, y = np.asarray(x, float), np.asarray(y, float)

    def linear(p):
        g = np.asarray(shape(x, p[0], p[1], 1.0, I), float)
        size = np.abs(g).max()
        A = np.column_stack([g / size] + [np.ones_like(x)] * bool(level) + [(x - x.mean()) / 100] * bool(slope))
        m = np.linalg.lstsq(A, y, rcond=None)[0]
        return A @ m - y, m[0] / size, (m[1] if level else 0.0)

    best = None
    for a in np.linspace(x0_range[0], x0_range[1], 5)[1:-1]:
        for b in np.geomspace(z_range[0] * 1.3, z_range[1] / 1.3, 3):
            s = least_squares(lambda p: linear(p)[0], [a, b], x_scale=[10.0, 10.0],
                              bounds=([x0_range[0], z_range[0]], [x0_range[1], z_range[1]]))
            if best is None or s.cost < best.cost:
                best = s
    _, strength, base = linear(best.x)
    return {"x0": float(best.x[0]), "z": float(best.x[1]), "strength": float(strength), "level": float(base), "rms": rms(best.fun)}


def fit_walks(shapes, x, field, walk, I, window, x0_range, z_range, leave_out=None, slope=False):
    """Fit every shape to both walks. Returns fits[walk][name] and prints a table."""
    fits = {}
    print(f"{'walk':>4}  {'shape':<6}{'center x0 (m)':>15}{'depth z (m)':>13}{'rms (nT)':>10}{'readings':>10}")
    for k in (1, 2):
        w = (walk == k) & (x >= window[0]) & (x <= window[1])
        if leave_out:
            w &= (x < leave_out[0]) | (x > leave_out[1])
        fits[k] = {}
        for name, shape in shapes.items():
            f = fits[k][name] = fit_shape(shape, x[w], field[w], I, x0_range, z_range, slope=slope)
            print(f"{k:>4}  {name:<6}{f['x0']:>15.1f}{f['z']:>13.1f}{f['rms']:>10.1f}{w.sum():>10}")
    return fits


def best_shape(fits):
    return min(fits, key=lambda n: fits[n]["rms"])


# ---------------------------------------------------------------- figures

def _done(fig, name):
    fig.tight_layout()
    folder = os.environ.get("L7_FIG_DIR")
    if folder:
        Path(folder).mkdir(parents=True, exist_ok=True)
        fig.savefig(Path(folder) / f"{name}.png", dpi=130)
    plt.show()
    plt.close(fig)


def plot_inclinations(dipole_dT, z=25.0, M=2.0e4):
    u = np.linspace(-100, 100, 801)
    fig, ax = plt.subplots(1, 4, figsize=(13, 3.1), sharey=True)
    for a, inc, text in zip(ax, (90, 45, 0, -45), ("north magnetic pole", "northern hemisphere", "magnetic equator", "southern hemisphere")):
        a.axhline(0, color="k", lw=0.8)
        a.plot(u, dipole_dT(u, 0.0, z, M, inc), "-", color=BLUE)
        a.plot(0, -150, "ko", ms=8)
        i = np.deg2rad(inc)
        a.annotate("", xy=(68 + 22 * np.cos(i), 225 - 55 * np.sin(i)), xytext=(68, 225), arrowprops=dict(arrowstyle="->", lw=1.4))
        a.text(60, 232, "F", ha="right", va="center")
        a.set(title=f"I = {inc}°, {text}", xlabel="x (m), north to the right", xlim=(-100, 100), ylim=(-175, 295))
        a.title.set_fontsize(9.5)
    ax[0].set_ylabel("Anomaly ΔT (nT)")
    ax[0].text(8, -152, "body", va="center", fontsize=9)
    fig.suptitle("F1  The same ball, 25 m deep, in four places", fontsize=11, x=0.01, ha="left")
    _done(fig, "F1_inclinations")


def plot_line(line):
    fig, ax = plt.subplots(figsize=(10.5, 4.0))
    ax.axhline(0, color="k", lw=0.8)
    ax.plot(line["x_m"], line["dT_nT"], "k.-", ms=4, lw=0.6)
    ax.set_xticks(np.arange(-150, 151, 25))
    ax.set_xticks(np.arange(-150, 151, 5), minor=True)
    ax.yaxis.set_minor_locator(plt.MultipleLocator(10))
    ax.grid(which="minor", color="0.95")
    ax.set(xlabel="x (m), magnetic north to the right", ylabel="Anomaly ΔT (nT)", title=f"F2  Your line, magnetic latitude {line['maglat_deg']:.0f}°", xlim=(-150, 150))
    _done(fig, "F2_line")


def plot_ball_fit(line, dipole_dT, fit, I, trial=None):
    x, y = line["x_m"], line["dT_nT"]
    u = np.linspace(-150, 150, 1201)
    model = dipole_dT(x, fit["x0"], fit["z"], fit["strength"], I)
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.0), gridspec_kw={"width_ratios": [1.7, 1]})
    ax[0].axhline(0, color="k", lw=0.8)
    ax[0].plot(x, y, "k.", ms=4, label="your readings")
    ax[0].plot(u, dipole_dT(u, fit["x0"], fit["z"], fit["strength"], I), "-", color=BLUE, label=f"best ball, I = {I:.0f}°")
    ax[0].plot(u, dipole_dT(u, fit["x0"], fit["z"], fit["strength"], 90.0), "--", color="0.45", label="same ball, same M, at the magnetic pole")
    if trial is not None:
        ax[0].plot(x, trial, "-", color="0.6", lw=1, label="trial, your numbers by hand")
    ax[0].axvline(fit["x0"], color="0.3", ls=":", lw=1.2)
    ax[0].set(xlabel="x (m), magnetic north to the right", ylabel="Anomaly ΔT (nT)", title="F3a  Data and best ball (dotted line: the body)", xlim=(-150, 150))
    ax[0].legend(fontsize=8.5)
    ax[1].axhspan(-1, 1, color="0.88", zorder=0)
    ax[1].axhline(0, color=BLUE)
    ax[1].plot(x, y - model, "k.", ms=4)
    ax[1].set(xlabel="x (m)", ylabel="Data minus ball (nT)", title=f"F3b  What is left (rms {fit['rms']:.2f} nT; band: noise ±1 nT)", ylim=(-8, 8))
    _done(fig, "F3_ball_fit")


def plot_survey(east, north, x, field, walk, azimuth):
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.3), gridspec_kw={"width_ratios": [0.9, 1.5, 1]})
    for k, m, c in ((1, ".", "k"), (2, "x", BLUE)):
        w = walk == k
        for a, h in ((ax[0], east), (ax[1], x), (ax[2], x)):
            a.plot(h[w], north[w] if a is ax[0] else field[w], m, ms=4 if m == "x" else 3.5, color=c, label=f"walk {k}", mew=0.8)
    a = np.deg2rad(azimuth)
    ax[0].annotate("", xy=(60 + 130 * np.sin(a), 420 + 130 * np.cos(a)), xytext=(60, 420), arrowprops=dict(arrowstyle="->", lw=1.5))
    ax[0].text(75, 560, f"x axis, {azimuth:.0f}° from north", fontsize=8.5)
    ax[0].set(xlabel="East (m)", ylabel="North (m)", title="F4a  The two walks", aspect="equal", xlim=(-30, 580), ylim=(-30, 600))
    ax[0].legend(fontsize=8.5, loc="lower right")
    ax[1].set(xlabel="x (m)", ylabel="Total field (nT)", title="F4b  The broad hump (the spike is cut off)", ylim=(47100, 47650), xlim=(140, 500))
    ax[1].axvspan(255, 320, color="0.9", zorder=0)
    ax[1].text(287, 47625, "the hump", ha="center", va="center", fontsize=9)
    ax[1].xaxis.set_minor_locator(plt.MultipleLocator(10))
    ax[2].set(xlabel="x (m)", ylabel="Total field (nT)", title="F4c  The spike", xlim=(325, 370))
    ax[2].xaxis.set_minor_locator(plt.MultipleLocator(1))
    for b in ax[1:]:
        b.grid(which="minor", color="0.95")
        b.legend(fontsize=8.5)
    _done(fig, "F4_survey")


def plot_fits(name, title, shapes, x, field, walk, I, fits, window, leave_out=None):
    """Readings and the three curves for both walks. With leave_out also the residuals of the best shape, below."""
    rows = 2 if leave_out else 1
    fig, axes = plt.subplots(rows, 2, figsize=(12.5, 4.2 if rows == 1 else 6.0), sharey="row", squeeze=False, gridspec_kw={"height_ratios": [2, 1][:rows]})
    ax = axes[0]
    for a, k in zip(ax, (1, 2)):
        w = (walk == k) & (x >= window[0]) & (x <= window[1])
        used = w & ((x < leave_out[0]) | (x > leave_out[1])) if leave_out else w
        a.plot(x[used], field[used], "k.", ms=3.5, label="readings")
        if leave_out:
            a.axvspan(*leave_out, color="0.9", zorder=0, label="left out of the fit")
        u = np.linspace(*window, 800)
        for n, f in fits[k].items():
            ls, c = LINES[n]
            a.plot(u, shapes[n](u, f["x0"], f["z"], f["strength"], I) + f["level"], ls=ls, color=c, lw=1.5, label=f"{n}, rms {f['rms']:.0f} nT")
        a.set(xlabel="x (m)", title=f"{title}, walk {k}", xlim=window)
        a.legend(fontsize=8.5)
    ax[0].set_ylabel("Total field (nT)")
    if leave_out:
        for a, k in zip(axes[1], (1, 2)):
            n = best_shape(fits[k])
            f = fits[k][n]
            w = (walk == k) & (x >= window[0]) & (x <= window[1]) & ((x < leave_out[0]) | (x > leave_out[1]))
            a.axvspan(*leave_out, color="0.9", zorder=0)
            a.axhline(0, color="k", lw=0.8)
            a.plot(x[w], field[w] - shapes[n](x[w], f["x0"], f["z"], f["strength"], I) - f["level"], "k.", ms=3.5)
            a.set(xlabel="x (m)", title=f"Residuals: readings minus {n}, walk {k}", xlim=window, ylim=(-90, 90))
        axes[1][0].set_ylabel("Residual (nT)")
    _done(fig, name)


def plot_drum(x, readings, expected, pole, depth_found):
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.7))
    ax[0].plot(x, readings, "k.", ms=4, label="simulated readings over the drum")
    ax[0].plot(x, expected, "-", color=BLUE, label="calculated for this drum")
    ax[0].set(xlabel="x (m), magnetic north to the right", ylabel="Anomaly ΔT (nT)", title="F7a  Readings and calculated curve", xlim=(-10, 10))
    ax[0].legend(fontsize=8.5)
    ax[1].plot(x, pole, "k.", ms=4)
    ax[1].axhline(pole.max() / 2, color="0.5", ls="--", lw=1)
    ax[1].set(xlabel="x (m)", ylabel="ΔT (nT)", title=f"F7b  Vertical field (simulated). Script: {depth_found:.1f} m deep. True: 3.1 m", xlim=(-10, 10))
    ax[1].xaxis.set_minor_locator(plt.MultipleLocator(0.5))
    ax[1].set_xticks(np.arange(-10, 11, 2))
    _done(fig, "F7_drum")
