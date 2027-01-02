"""Helper file for Lab 6 (gravity), EPSS 136A Winter 2027.

It loads the data, runs the small checks and draws the figures. Nothing here needs to be edited.
Units: meters, seconds, kilograms, densities in g/cm3, gravity in mGal (1 mGal = 1e-5 m/s2).
"""
from datetime import datetime
from pathlib import Path
import csv
import hashlib
import os

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares

G = 6.67430e-11       # m3 kg-1 s-2
R_EARTH = 6371000.0   # m
MGAL = 1e-5           # m/s2 in one mGal
BLUE = "#245580"

plt.rcParams.update({"font.size": 10, "figure.dpi": 110, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "0.9",
                     "axes.axisbelow": True})


# ---------------------------------------------------------------- data

def load_building(path="data/gravity_data_2024_Tuesday.csv", keep_all=False):
    """Counter readings on the six floors of the Geology building, 23 January 2024.

    Each visit to a floor has two or three readings; they are averaged here.
    keep_all=True also uses reading 2 of the first visit, which the 2024 lab left out.
    """
    out = []
    with open(path, newline="") as f:
        for v, row in enumerate(csv.DictReader(f)):
            counts, times = [], []
            for j, col in enumerate(("TIME 1", "TIME2", "TIME3"), 1):
                if v == 0 and j == 2 and not keep_all:
                    continue
                counts.append(float(row[f"GRAV{j}"]))
                times.append(datetime.strptime(row[col], "%m/%d/%Y %H:%M:%S").timestamp())
            out.append((int(row["FLOOR"]), float(row["HEIGHT(m)"]), np.mean(counts), np.mean(times) / 60))
    a = np.array(out)
    a[:, 3] -= a[0, 3]
    return {"floor": a[:, 0].astype(int), "height_m": a[:, 1], "counter": a[:, 2], "time_min": a[:, 3]}


def counter_to_mgal(counter):
    """Calibration table of gravimeter G-530, the row for counter readings 3100 to 3200."""
    return 3184.60 + 1.02782 * (np.asarray(counter, float) - 3100.0)


def load_line(student_id, path="data/lines.npz"):
    """Your own survey line: x (m), height above the base h (m), gravity relative to the base (mGal), rock density."""
    uid = "".join(str(student_id).split())
    d = np.load(path)
    row = int.from_bytes(hashlib.sha256(f"L6:{uid}".encode()).digest()[:8], "little") % len(d["g_mgal"])
    return {"line": row, "x_m": d["x_m"], "h_m": d["h_m"][row], "g_mgal": d["g_mgal"][row],
            "rho_g_cm3": float(d["rho_g_cm3"][row])}


def load_test_line(path="data/test_line.csv"):
    return np.genfromtxt(path, delimiter=",", names=True)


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


# ---------------------------------------------------------------- fitting

def rms_of(residual):
    """Typical size of what is left: square, average, take the root."""
    return float(np.sqrt(np.mean(np.asarray(residual, float) ** 2)))


def fit_sphere(model, x_m, h_m, anomaly_mgal):
    """Least-squares fit of YOUR function model(x, h, x0, depth, mass). Returns x0 (m), depth (m), mass (kg), rms (mGal)."""
    x, h, y = (np.asarray(v, float) for v in (x_m, h_m, anomaly_mgal))
    dmin = 5.0 - min(0.0, h.min())
    f = lambda p: np.asarray(model(x, h, p[0], p[1], p[2] * 1e8), float) - y
    s = least_squares(f, [x[np.argmax(np.abs(y))], 80.0, 3.0], x_scale=[10.0, 10.0, 1.0],
                      bounds=([-300.0, dmin, -100.0], [300.0, 500.0, 100.0]))
    return float(s.x[0]), float(s.x[1]), float(s.x[2] * 1e8), float(np.sqrt(np.mean(s.fun**2)))


# ---------------------------------------------------------------- figures

def _done(fig, name):
    fig.tight_layout()
    folder = os.environ.get("L6_FIG_DIR")
    if folder:
        Path(folder).mkdir(parents=True, exist_ok=True)
        fig.savefig(Path(folder) / f"{name}.png", dpi=130)
    plt.show()
    plt.close(fig)


def plot_drift(b, g, g_corr):
    base = b["floor"] == 1
    t = b["time_min"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].plot(t[~base], g[~base], "o", mfc="white", mec="k", label="floors 2 to 6")
    ax[0].plot(t[base], g[base], "ks", label="floor 1 (the base)")
    for i in np.flatnonzero(~base):
        ax[0].annotate(f"floor {b['floor'][i]}", (t[i], g[i]), xytext=(7, 2), textcoords="offset points", fontsize=8.5)
    ax[0].set(xlabel="Time since the first visit (min)", ylabel="Gravimeter reading (mGal)", title="F1a  All nine visits",
              xlim=(-6, 158))
    ax[0].legend(fontsize=8.5, loc="lower left")
    ax[1].plot(t[base], g[base] - g[0], "ks-", label="as read")
    ax[1].plot(t[base], g_corr[base] - g_corr[0], "s--", color=BLUE, mfc="white", label="after your drift correction")
    ax[1].set(xlabel="Time since the first visit (min)", ylabel="Change at the base (mGal)",
              title="F1b  The base station only")
    ax[1].legend(fontsize=8.5)
    _done(fig, "F1_drift")


def plot_building(h, dg, dg_air, slope, slope_air):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.0), gridspec_kw={"width_ratios": [1.15, 1]})
    hh = np.array([h.min() - 0.5, h.max() + 0.5])
    for y, s, m, c, lab in ((dg, slope, "o", "0.45", "drift removed"),
                            (dg_air, slope_air, "^", BLUE, "drift and floors removed")):
        k = np.mean(y) - s * np.mean(h)
        ax[0].plot(h, y, m, color=c, label=f"{lab}: slope {s:.4f} mGal/m")
        ax[0].plot(hh, k + s * hh, "-", color=c, lw=1)
    ax[0].set(xlabel="Height above floor 1 (m)", ylabel="Gravity minus gravity on floor 1 (mGal)",
              title="F2a  Gravity falls as you climb")
    ax[0].legend(fontsize=8.5)
    k = np.mean(dg_air) - slope_air * np.mean(h)
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].plot(h, dg_air - (k + slope_air * h), "^", color=BLUE)
    ax[1].set(xlabel="Height above floor 1 (m)", ylabel="Point minus straight line (mGal)",
              title="F2b  How far the points lie off the line", ylim=(-0.25, 0.25))
    _done(fig, "F2_building")


def plot_line(line, free_air=None, bouguer=None):
    x, h = line["x_m"], line["h_m"]
    n = 1 if free_air is None else 2
    fig, ax = plt.subplots(1, n + 1, figsize=(5.2 * (n + 1), 3.9))
    ax[0].fill_between(x, h, h.min() - 4, color="0.88")
    ax[0].plot(x, h, "k-")
    ax[0].axhline(0, color="k", ls=":", lw=1)
    ax[0].set(xlabel="Position x (m)", ylabel="Height above the base (m)", title="F3a  The ground", ylim=(h.min() - 4, h.max() + 4))
    ax[1].plot(x, line["g_mgal"], "k.-", ms=4, lw=0.8, label="reading (drift removed)")
    if free_air is not None:
        ax[1].plot(x, free_air, "--", color="0.45", label="free-air anomaly")
        ax[1].plot(x, bouguer, "-", color=BLUE, label="Bouguer anomaly")
        ax[2].plot(x, bouguer, ".-", color=BLUE, lw=0.8)
        ax[2].axhline(0, color="k", lw=0.8)
        ax[2].set(xlabel="Position x (m)", ylabel="Bouguer anomaly (mGal)", title="F3c  The Bouguer anomaly, enlarged")
        ax[2].set_xticks(np.arange(-300, 301, 100))
        ax[2].set_xticks(np.arange(-300, 301, 20), minor=True)
        ax[2].set_yticks(np.arange(0, 0.51, 0.1))
        ax[2].set_yticks(np.arange(-0.04, 0.51, 0.02), minor=True)
        ax[2].grid(which="minor", color="0.95")
    ax[1].set(xlabel="Position x (m)", ylabel="Gravity minus base (mGal)", title="F3b  Gravity along the line")
    ax[1].legend(fontsize=8.5)
    _done(fig, "F3_line" if free_air is not None else "F3_before")


def plot_fit(line, bouguer, fitted, rms, trial=None):
    x = line["x_m"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
    ax[0].plot(x, bouguer, "k.", label="Bouguer anomaly")
    ax[0].plot(x, fitted, "-", color=BLUE, label="best sphere")
    if trial is not None:
        ax[0].plot(x, trial, "--", color="0.5", label="trial, your numbers by hand")
        ax[1].plot(x, bouguer - trial, "--", color="0.6", label="data minus trial")
    ax[0].set(xlabel="Position x (m)", ylabel="Gravity (mGal)", title="F4a  Data and best sphere")
    ax[0].legend(fontsize=8.5)
    ax[1].plot(x, bouguer - fitted, "k.", label="data minus best sphere")
    ax[1].axhline(0, color=BLUE)
    ax[1].axhspan(-0.01, 0.01, color="0.9", zorder=0)
    ax[1].set(xlabel="Position x (m)", ylabel="Residual: data minus sphere (mGal)", ylim=(-0.05, 0.05),
              title=f"F4b  What is left (rms {rms:.3f} mGal; band = one dial step)")
    ax[1].legend(fontsize=8.5, loc="lower right")
    _done(fig, "F4_fit")


def plot_test_line(d, result):
    x, h, y = d["x_m"][:-1], d["h_m"][:-1], np.asarray(result)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    ax[0].fill_between(x, h, -25, color="0.88")
    ax[0].plot(x, h, "k.-")
    ax[0].axhline(0, color="k", ls=":", lw=1)
    ax[0].set(xlabel="Position x (m)", ylabel="Height above the base (m)", title="F5a  The ground", ylim=(-25, 25))
    ax[1].axhspan(-0.03, 0.03, color="0.8", zorder=0)
    ax[1].plot(x, y[:-1], "k.-", label="stations")
    ax[1].plot(0, y[-1], "s", mfc="white", mec=BLUE, mew=1.5, label="base again, at the end")
    ax[1].set(xlabel="Position x (m)", ylabel="Bouguer anomaly (mGal)", title="F5b  Should stay inside the gray band")
    ax[1].legend(fontsize=8.5)
    _done(fig, "F5_test_line")


def building_table(remove_drift, floors_passed_mgal, earth_mass):
    """Repeat the building calculation four ways with YOUR functions."""
    print(f"{'what was done':<44}{'slope (mGal/m)':>18}{'Earth mass (1e24 kg)':>22}")
    for keep, floors, label in ((False, False, "drift removed"), (False, True, "drift and floors removed"),
                                (True, True, "same, with the left-out reading put back")):
        b = load_building(keep_all=keep)
        g = counter_to_mgal(b["counter"])
        base = b["floor"] == 1
        gc = np.asarray(remove_drift(g, b["time_min"], b["time_min"][base], g[base]))
        keep_rows = ~base
        keep_rows[0] = True
        h, y = b["height_m"][keep_rows], gc[keep_rows] - gc[0]
        if floors:
            y = y - floors_passed_mgal(b["floor"][keep_rows] - 1, 2.70, 0.30)
        p, cov = np.polyfit(h, y, 1, cov=True)
        e = np.sqrt(cov[0, 0])
        m, de = earth_mass(p[0]) / 1e24, abs(earth_mass(p[0] + e) - earth_mass(p[0])) / 1e24
        print(f"{label:<44}{p[0]:>10.4f} ± {e:.4f}{m:>14.2f} ± {de:.2f}")
    print(f"{'accepted value':<44}{'':>18}{5.97:>14.2f}")
