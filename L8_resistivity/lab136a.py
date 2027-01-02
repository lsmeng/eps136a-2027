"""Support code for Lab 8 (resistivity): array positions, your data, checks.

You do not need to edit this file. Units: metres, amperes, volts, ohm m.
"""
import hashlib
import numpy as np
from scipy.special import j0

LAB = 8      # the first cell of the notebook looks for this line


def schlumberger(L, l):
    """Positions [A, M, N, B] in m; L = AB/2, l = MN/2, centred on zero."""
    L, l = np.broadcast_arrays(np.asarray(L, float), np.asarray(l, float))
    return np.stack([-L, -l, l, L], axis=-1)


def wenner(a):
    """Positions [A, M, N, B] in m for equal spacing a."""
    return np.asarray(a, float)[..., None] * np.arange(4)


def _volts_per_amp(x, p, q, d):
    # Numerical integral over wavenumber for a layered ground (a different
    # method from the one in the lab, so it is also an independent test of it).
    u = np.linspace(0.0, 18.0 / d, 60001)
    w = np.full(u.size, u[1]); w[0] = w[-1] = u[1] / 2
    c = (q - p) / (q + p) * np.exp(-2 * u * d)
    g = w * 2 * c / (1 - c)
    f = lambda r: p / (2 * np.pi) * (1 / r + np.array([np.sum(g * j0(u * s)) for s in r]))
    A, M, N, B = np.moveaxis(x, -1, 0)
    return f(M - A) - f(B - M) - f(N - A) + f(B - N)


def make_sounding(student_id):
    """Your own Schlumberger sounding: two flat layers, 2% random noise."""
    uid = "".join(ch for ch in str(student_id) if ch.isalnum())
    if not uid:
        raise ValueError("Type your student ID in the first cell")
    seed = int.from_bytes(hashlib.sha256(("L8-2027-" + uid).encode()).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    p = rng.uniform(65.0, 140.0)
    q = p * (rng.uniform(2.5, 4.0) if rng.random() > 0.5 else rng.uniform(0.25, 0.40))
    d = rng.uniform(8.0, 18.0)
    L = np.geomspace(1.5, 300.0, 24)
    l = L / 12
    x = schlumberger(L, l)
    current = 0.05
    volts = current * _volts_per_amp(x, p, q, d) * np.exp(rng.normal(0.0, 0.02, L.size))
    return dict(electrodes=x, L=L, l=l, current=current, volts=volts, noise=0.02)


def need(ready, *names):
    """True if the listed functions passed their checks; otherwise say what is missing."""
    missing = [n for n in names if not ready.get(n)]
    if missing:
        print("Paused. This cell needs: " + ", ".join(missing) + ".")
    return not missing


def tidy(*axes):
    """Plain numbers (1, 2, 5, 10, ...) instead of powers of ten on log axes."""
    for ax in axes:
        for axis, limits, scale in ((ax.xaxis, ax.get_xlim(), ax.get_xscale()), (ax.yaxis, ax.get_ylim(), ax.get_yscale())):
            if scale != "log":
                continue
            for digits in ((1, 2, 5), (1, 1.5, 2, 3, 5, 7)):
                ticks = [d * 10.0**e for e in range(-2, 5) for d in digits if limits[0] <= d * 10.0**e <= limits[1]]
                if len(ticks) >= 4:
                    break
            axis.set_ticks(ticks, labels=[f"{t:g}" for t in ticks])
            axis.set_ticks([], minor=True)


def draw_one_boundary():
    """One source near one flat boundary: the image behind it, and a point P on the boundary."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.2, 4.3))
    ax.axhspan(0, 2.7, color="0.78"); ax.axhspan(-2.7, 0, color="0.90")
    ax.axhline(0, color="k", lw=2, ls="--")
    for depth in (-2, 2):
        ax.plot([0, 2.6], [depth, 0], color="#23618b", lw=1.5)
        ax.text(1.5, 0.66 * depth, "R", color="#23618b", ha="center", va="center", fontsize=12)
        ax.annotate("", (0, depth * 0.93), (0, 0), arrowprops=dict(arrowstyle="<->", color="k"))
        ax.text(-0.15, depth / 2, "b", ha="right", va="center", fontsize=12)
    ax.plot(0, -2, "ko", ms=10); ax.text(-0.25, -2, "source, I", ha="right", va="center")
    ax.plot(0, 2, "o", ms=10, mfc="w", mec="k"); ax.text(-0.25, 2, "image, k I", ha="right", va="center")
    ax.plot(2.6, 0, "^", color="#23618b", ms=10); ax.text(2.8, -0.28, "P", va="center", fontsize=12)
    ax.text(4.9, -1.9, "material 1", ha="right", va="center"); ax.text(4.9, 1.9, "material 2", ha="right", va="center")
    ax.set(xlim=(-2.2, 5), ylim=(2.7, -2.7), xticks=[], yticks=[], title="One source and one boundary, seen from material 1")
    plt.tight_layout(); plt.show()


def draw_mirrors():
    """Section through the ground with the real electrode and the first two pairs of images."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    ax.axhspan(0, 1, color="0.90"); ax.axhspan(1, 5, color="0.78")
    ax.axhline(0, color="k", lw=2); ax.axhline(1, color="k", lw=2, ls="--")
    for depth, label in ((2, "k I"), (-2, "k I"), (4, "k\u00b2 I"), (-4, "k\u00b2 I")):
        ax.plot(0, depth, "o", ms=10, mfc="w", mec="k"); ax.text(-0.25, depth, label, ha="right", va="center")
    ax.plot(0, 0, "ko", ms=10); ax.text(-0.25, -0.35, "electrode, I", ha="right", va="center")
    ax.plot(3, 0, "^", color="#23618b", ms=10); ax.text(3.15, -0.35, "M", va="center")
    for depth in (2, -2):
        ax.plot([0, 3], [depth, 0], color="#23618b", lw=1.5)
    ax.annotate("", (3, 0), (0, 0), arrowprops=dict(arrowstyle="<->", color="k"))
    ax.text(1.0, -0.3, "r", ha="center")
    ax.text(4.9, 0.5, "layer 1", ha="right", va="center"); ax.text(4.9, 3, "layer 2", ha="right", va="center")
    ax.text(4.9, -3, "air", ha="right", va="center")
    ax.set(xlim=(-2.2, 5), ylim=(5, -5), xticks=[], yticks=range(-4, 5, 2), yticklabels=["-4h", "-2h", "0", "2h", "4h"],
           ylabel="depth", title="One electrode and its images (open circles)")
    plt.tight_layout(); plt.show()


# ---------------------------------------------------------------- checks
def _run(name, tests, hint):
    try:
        for test, message in tests:
            if not test():
                print(f"FAIL  {name}: {message}\n      Hint: {hint}")
                return False
    except NotImplementedError:
        print(f"TO DO {name}: not written yet.\n      Hint: {hint}")
        return False
    except Exception as error:
        print(f"FAIL  {name}: {type(error).__name__}: {error}\n      Hint: {hint}")
        return False
    print(f"PASS  {name}")
    return True


def _near(value, target, tol=1e-4):
    value, target = np.asarray(value, float), np.asarray(target, float)
    return value.shape == target.shape and bool(np.all(np.abs(value - target) <= tol * np.abs(target)))


def check_geometric_factor(f):
    x = schlumberger(np.array([10.0, 30.0]), np.array([1.0, 5.0]))
    return _run("geometric_factor", [
        (lambda: np.shape(f(x)) == (2,), "return one K for each row of positions"),
        (lambda: np.all(np.asarray(f(x)) > 0), "K came out negative; look at the four signs"),
        (lambda: _near(f(x), [155.50884, 274.88936]), "the numbers are wrong for a Schlumberger array"),
        (lambda: _near(f(x + 37.0), [155.50884, 274.88936]), "moving all four electrodes together must not change K"),
        (lambda: _near(f(np.array([[0.0, 8.0, 20.0, 50.0], [3.0, 10.0, 14.0, 40.0]])), [74.33628, 110.084]),
         "wrong when the array is not symmetric; use all four distances, not only AB and MN"),
    ], "K = 2*pi divided by the sum of the four terms. All distances are positive (B - M, not M - B). Compare with your answer to Problem 3.")


def check_apparent_resistivity(f):
    return _run("apparent_resistivity", [
        (lambda: _near(f(np.array([0.01, 0.02]), 0.002, np.array([20.0, 25.0])), [100.0, 250.0]),
         "volts/amps gives ohms; you need ohm m"),
        (lambda: _near(f(0.02, 0.004, 20.0), 100.0), "double the current and the voltage: the answer must stay the same"),
        (lambda: _near(f(0.03, 0.05, 70.0), 42.0), "wrong for 0.03 V, 0.05 A and K = 70 m"),
    ], "Use K, the voltage and the current. Check the units: m x V / A.")


def check_image_sum(f):
    r = np.array([1.0, 10.0])
    return _run("image_sum", [
        (lambda: _near(f(r, 100.0, 300.0, 5.0, 0), [1.0, 0.1]), "with no images only the real electrode is left"),
        (lambda: _near(f(r, 100.0, 100.0, 5.0, 20), [1.0, 0.1]), "equal layers have no boundary, so k must be 0"),
        (lambda: np.all(np.asarray(f(r, 100.0, 300.0, 5.0, 30)) > 1 / r), "a resistive lower layer must raise the voltage; check the sign of k"),
        (lambda: _near(f(r, 100.0, 300.0, 5.0, 1), [1.0995037, 0.1707107]), "the first pair of images is wrong; check its strength, its distance and the factor for the pair"),
        (lambda: _near(f(r, 100.0, 300.0, 5.0, 3), [1.1328012, 0.2009771]), "the first pair is right but the later ones are not"),
        (lambda: np.all(np.asarray(f(r, 300.0, 100.0, 5.0, 1)) < 1 / r), "a conductive lower layer must lower the voltage, so k must come out negative"),
        (lambda: _near(f(r, 300.0, 100.0, 5.0, 1), [0.9004963, 0.0292893]), "right for a resistive lower layer but wrong for a conductive one"),
        (lambda: _near(f(r, 80.0, 20.0, 3.0, 2), [0.862514, 0.04319413]), "wrong for 80 over 20 ohm m, h = 3 m, two pairs"),
    ], "Start from 1/r. Loop over n = 1, 2, ..., n_images and add the pair at depth 2nh and height 2nh.")


def check_log_residual(f):
    y = np.array([50.0, 100.0, 400.0])
    return _run("log_residual", [
        (lambda: _near(np.asarray(f(y, y, 0.02)) + 1, [1.0, 1.0, 1.0]), "a perfect prediction must give zeros"),
        (lambda: _near(np.abs(f(y, 1.02 * y, 0.02)), [0.9901314] * 3), "a 2% difference must count the same at 50 and at 400 ohm m"),
        (lambda: np.all(np.asarray(f(y, 1.02 * y, 0.02)) > 0), "use ln(predicted) minus ln(observed)"),
        (lambda: np.all(np.asarray(f(y, 0.98 * y, 0.02)) < 0), "a prediction that is too low must give a negative residual"),
        (lambda: _near(f(y, 0.98 * y, 0.04), [-0.5050677] * 3), "wrong for another noise level; divide by the noise you are given"),
    ], "np.log is the natural logarithm. Divide by the noise level.")
