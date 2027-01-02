"""EPSS 136A Lab 1: support file. You do not need to read or change it.

It makes your personal data from your student ID, runs the check cells, and
draws the figures. Everything runs in your own notebook; your ID is not sent
anywhere. All times are in seconds and all frequencies in hertz.
"""
from pathlib import Path
import hashlib
import inspect
import json
import re
import numpy as np
import matplotlib.pyplot as plt

INK, TEAL, RED, GREY = "#1F2622", "#2F6F6B", "#B8322A", "#8A8F86"
plt.rcParams.update({"font.size": 11, "figure.dpi": 100, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": INK,
                     "axes.titlelocation": "left", "axes.titlesize": 12})
WATER_SPEED = 1500.0  # m/s


# ---------------------------------------------------------------- your data
def _rng(student_id, part):
    sid = str(student_id).strip()
    if not sid:
        raise ValueError("Type your student ID in the first cell")
    digest = hashlib.sha256(f"L1-2027|{part}|{sid}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def _ricker(t, fp):
    q = (np.pi*fp*np.asarray(t))**2
    return (1 - 2*q)*np.exp(-q)


def my_tone(student_id):
    """A pure tone recorded every 1 ms, and the slower setting to try."""
    rng = _rng(student_id, "tone")
    # (true frequency in Hz, keep every n-th sample): all are recorded wrongly.
    options = [(70, 10), (80, 10), (90, 10), (85, 10), (75, 8), (80, 8), (95, 8), (105, 8)]
    f, every = options[int(rng.integers(len(options)))]
    dt = 0.001
    t = np.arange(2000)*dt
    return dict(f_hz=float(f), every=int(every), dt_s=dt, t=t, x=np.cos(2*np.pi*f*t))


def my_pulse(student_id):
    """The clean model pulse of a source, every 1 ms."""
    fp = int(_rng(student_id, "pulse").integers(18, 36))
    dt = 0.001
    t = np.arange(-200, 201)*dt
    return dict(t=t, x=_ricker(t, fp), dt_s=dt)


def my_layers(student_id):
    """Reflection coefficients on a 1 ms time grid; two of them are close."""
    rng = _rng(student_id, "layers")
    dt = 0.001
    r = np.zeros(1201)
    first = int(rng.integers(180, 260))
    second = int(rng.integers(420, 520))
    pair = int(rng.integers(780, 880))
    gap = int(rng.integers(9, 17))          # samples, so 9 to 16 ms
    r[first] = round(float(rng.uniform(.25, .40)), 2)
    r[second] = -round(float(rng.uniform(.20, .35)), 2)
    r[pair] = r[pair + gap] = .20
    return dict(t=np.arange(len(r))*dt, r=r, dt_s=dt, gap_s=gap*dt, pair_s=pair*dt)


def my_marine_trace(student_id):
    """Many random echoes; each is followed by one weaker copy of itself."""
    rng = _rng(student_id, "marine")
    dt, n = 0.002, 1500
    while True:
        delay = int(rng.integers(26, 48))    # samples, so 52 to 94 ms
        strength = -float(rng.uniform(.45, .65))
        r = rng.normal(0, 1, n)*(rng.random(n) < .25)
        r[:100] = 0
        pulse = _ricker(np.arange(-40, 41)*dt, 35.)
        x = np.convolve(r, pulse, mode="same")
        x[delay:] += strength*x[:-delay].copy()
        x /= np.abs(x).max()
        c = np.correlate(x, x, "full")[n-1:]
        c /= c[0]
        late = c[15:101].copy()              # 30 to 200 ms, all that Figure 5 shows
        k = int(np.argmin(late)) + 15
        others = np.delete(late, np.arange(max(0, k-15-9), min(len(late), k-15+10)))
        if k == delay and c[k] < 1.6*others.min() and c[k] < -.28:
            return dict(t=np.arange(n)*dt, x=x, dt_s=dt, pulse=np.r_[pulse, np.zeros(40)])


def real_trace(name):
    """One trace from a real seismic reflection line or a real sonar line."""
    path = next((p for p in (Path("data")/f"{name}.npz", Path(f"{name}.npz")) if p.exists()), None)
    if path is None:
        raise FileNotFoundError(f"{name}.npz is missing: run the first cell again")
    z = np.load(path)
    x = z["trace"].astype(float)
    return dict(t=z["time_s"], x=x - x.mean(), dt_s=float(z["dt_s"]))


# ----------------------------------------------------------- small helpers
def amplitudes(x):
    """Size of every (shifted) cosine that the trace is made of, from 0 Hz to Nyquist."""
    x = np.asarray(x, float)
    a = 2*np.abs(np.fft.rfft(x))/len(x)
    a[0] /= 2
    if len(x) % 2 == 0:
        a[-1] /= 2
    return a


def low_pass(x, dt_s, cutoff_hz):
    """Keep what is well below cutoff_hz, remove what is above it."""
    f = np.fft.rfftfreq(len(x), dt_s)
    edge = .15*cutoff_hz
    gain = np.clip((cutoff_hz - f)/edge, 0, 1)
    gain = .5 - .5*np.cos(np.pi*gain)
    return np.fft.irfft(np.fft.rfft(x)*gain, len(x))


def dip_percent(trace, r):
    """How deep the trace dips between the last two echoes, in percent of their height."""
    i, j = np.flatnonzero(r)[-2:]
    a = i - 5 + int(np.argmax(trace[i-5:(i+j)//2 + 1]))          # highest point of each echo
    b = (i+j+1)//2 + int(np.argmax(trace[(i+j+1)//2:j + 6]))
    return float(np.clip(100*(1 - trace[a:b+1].min()/min(trace[a], trace[b])), 0, 100))


# ------------------------------------------------------------------ checks
_passed = {}
_results = {}


def _unfinished(function):
    try:
        source = inspect.getsource(function)
    except (OSError, TypeError):
        return False
    code = "\n".join(line.split("#")[0] for line in source.splitlines())
    return bool(re.search(r"=\s*\.\.\.", code))


def check(function, *cases, hint=""):
    """Run small tests. Prints PASS, NOT DONE YET, or FAIL with a hint."""
    name = function.__name__
    _passed[name] = False
    if _unfinished(function):
        print(f"NOT DONE YET: {name}. Replace each ... in the cell above, run that cell, then run this one.")
        return
    for arguments, expected, meaning in cases:
        try:
            got = function(*arguments)
            got_list = got if isinstance(got, tuple) else (got,)
            want_list = expected if isinstance(expected, tuple) else (expected,)
            ok = len(got_list) == len(want_list)
            for g, w in zip(got_list, want_list):
                g, w = np.asarray(g, float), np.asarray(w, float)
                ok = ok and g.shape == w.shape and np.allclose(g, w, rtol=2e-3, atol=1e-6)
        except Exception as error:
            print(f"FAIL: {name} stopped with an error: {type(error).__name__}: {error}\nHint: {hint}")
            return
        if not ok:
            print(f"FAIL: {name}. This test did not match: {meaning}\nHint: {hint}")
            return
    _passed[name] = True
    print(f"PASS: {name}")


def ready(*names):
    missing = [n for n in names if not _passed.get(n)]
    if missing:
        print("Waiting for:", ", ".join(missing), "(write it, then run its check cell).")
    return not missing


def filled(**values):
    """True when every value is a number; otherwise say what is missing."""
    empty = [name for name, value in values.items() if value is ... or value is None]
    if empty:
        print("Type a number first for:", ", ".join(empty))
    return not empty


def record(student_id, **values):
    """Print the results table that is read when your lab is graded."""
    print("LAB 1 RESULTS   ID:", student_id)
    clean = {}
    for name, value in values.items():
        if value is ... or value is None:
            clean[name] = None
            print(f"  {name:22s} (empty)")
        else:
            clean[name] = float(value)
            print(f"  {name:22s} {float(value):g}")
    done = sorted(n for n, good in _passed.items() if good)
    print(f"  checks passed          {len(done)} of 9")
    print("L1JSON " + json.dumps(dict(id=str(student_id), values=clean, passed=done)))


# ----------------------------------------------------------------- figures
def show(fig, name):
    import os
    fig.tight_layout()
    folder = os.environ.get("L1_FIG_DIR")
    if folder:
        Path(folder).mkdir(parents=True, exist_ok=True)
        fig.savefig(Path(folder)/(name + ".png"), dpi=120)
    plt.show()
    plt.close(fig)


def figure_1(f_true, f_recorded, t_kept, x_kept):
    fig, ax = plt.subplots(figsize=(11, 3.6))
    t = np.linspace(0, .2, 4000)
    ax.plot(t, np.cos(2*np.pi*f_true*t), color=GREY, lw=1, label=f"true wave, {f_true:g} Hz")
    ax.plot(t, np.cos(2*np.pi*f_recorded*t), color=RED, lw=2, ls="--",
            label=f"wave at your predicted frequency, {f_recorded:g} Hz")
    ax.plot(t_kept, x_kept, "o", color=INK, ms=6, label="samples that were kept")
    ax.set(xlim=(0, .2), ylim=(-1.15, 1.15), xlabel="Time (s)", ylabel="Amplitude")
    ax.set_title("Figure 1. The recorder keeps only the dots", pad=30)
    ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, fontsize=10)
    show(fig, "F1_samples")


def figure_2(f_all, a_all, f_kept, a_kept, f_nyquist):
    fig, ax = plt.subplots(2, 1, figsize=(11, 5), sharex=True)
    ax[0].plot(f_all, a_all, color=INK)
    ax[0].set(ylabel="Amplitude", title="Figure 2. Spectrum of the tone, one sample every 1 ms", ylim=(0, 1.1))
    ax[1].plot(f_kept, a_kept, color=RED)
    ax[1].axvline(f_nyquist, color=INK, ls=":")
    ax[1].text(f_nyquist + 1, .8, "the axis ends here:\nNyquist frequency", va="center")
    ax[1].set(xlabel="Frequency (Hz)", ylabel="Amplitude", xlim=(0, 130), ylim=(0, 1.1),
              title="Spectrum of the samples that were kept")
    show(fig, "F2_spectrum")


def figure_3(t, x, f, a, model=None):
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].plot(t*1000, x, color=INK, lw=2, label="pulse of your source")
    if model is not None:
        ax[0].plot(t*1000, model, color=RED, ls="--", lw=2, label="your Ricker pulse")
    ax[0].set(xlim=(-60, 60), xlabel="Time from the middle (ms)", ylabel="Amplitude",
              title="Figure 3. Source pulse")
    ax[0].set_xticks(range(-60, 61, 10)); ax[0].set_xticks(range(-60, 61, 2), minor=True)
    ax[0].grid(color="#C9C9C0", lw=.7); ax[0].grid(which="minor", axis="x", color="#E8E8E2", lw=.5)
    ax[0].legend(frameon=False, loc="upper right", fontsize=9.5)
    ax[1].plot(f, a/a.max(), color=INK, lw=2)
    ax[1].set(xlim=(0, 120), xlabel="Frequency (Hz)", ylabel="Amplitude / largest", title="Its spectrum")
    ax[1].set_xticks(range(0, 121, 10)); ax[1].grid(color="#DDDDD5", lw=.6)
    show(fig, "F3_pulse")


def figure_4(t, r, trace, fp, pair_s):
    fig = plt.figure(figsize=(11, 6.4))
    grid = fig.add_gridspec(2, 2, width_ratios=[2.3, 1])
    top, low = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[1, 0])
    zoom_top, zoom = fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, 1])
    i = np.flatnonzero(r)
    for ax in (top, zoom_top):
        ax.vlines(t[i], 0, r[i], color=INK, lw=2.2); ax.axhline(0, color=INK, lw=.8)
        ax.set(ylim=(-.45, .5))
    top.set(xlim=(0, 1.2), ylabel="Reflection coefficient", title="Figure 4. Your layers")
    low.plot(t, trace, color=RED, lw=1.6); low.axhline(0, color=INK, lw=.6)
    low.set(xlim=(0, 1.2), ylim=(-.45, .5), xlabel="Two-way time (s)", ylabel="Amplitude",
            title=f"Trace with a {fp:g} Hz pulse")
    low.sharex(top)
    zoom.plot(t*1000, trace, color=RED, lw=2); zoom.axhline(0, color=INK, lw=.6)
    left = 10*round((pair_s*1000 - 50)/10)
    ticks = np.arange(left, left + 121, 20)
    zoom_top.set(xlim=(left/1000, left/1000 + .12), title="The close pair")
    zoom_top.set_xticks(ticks/1000, [str(v) for v in ticks])
    zoom.set(xlim=(left, left + 120), ylim=(-.3, .4), xlabel="Two-way time (ms)", title="Same trace, close-up")
    zoom.set_xticks(ticks)
    for ax in (zoom_top, zoom):
        ax.grid(color="#DDDDD5", lw=.6)
    show(fig, "F4_convolution")


def figure_5(t, x, lag, c, lag_pulse, c_pulse):
    fig, ax = plt.subplots(2, 1, figsize=(11, 6))
    ax[0].plot(t, x, color=INK, lw=.9)
    ax[0].set(xlim=(0, 1.5), xlabel="Time (s)", ylabel="Amplitude",
              title="Figure 5. Simulated marine trace, first half (1.5 of 3 s): the repeat is hard to see")
    ax[1].axvspan(0, 25, color="#DDDDD5", lw=0)
    ax[1].plot(lag*1000, c, color=RED, lw=2, label="whole trace (all 3 s)"); ax[1].axhline(0, color=INK, lw=.7)
    ax[1].plot(lag_pulse*1000, c_pulse, color=INK, lw=1.5, ls="--", label="source pulse alone, no echoes")
    ax[1].legend(frameon=False, loc="upper right", fontsize=9.5)
    ax[1].set(xlim=(0, 200), ylim=(-.8, 1.05), xlabel="Lag (ms)", ylabel="C[k] / C[0]",
              title="Autocorrelation")
    ax[1].set_xticks(range(0, 201, 10)); ax[1].set_xticks(range(0, 201, 2), minor=True)
    ax[1].grid(color="#C9C9C0", lw=.7); ax[1].grid(which="minor", axis="x", color="#E8E8E2", lw=.5)
    show(fig, "F5_autocorrelation")


def figure_6(seismic, sonar, axis_function):
    fig, ax = plt.subplots(2, 2, figsize=(11, 6))
    for row, (name, d, f_end) in enumerate([("Seismic", seismic, 125), ("Sonar", sonar, 5000)]):
        f, a = axis_function(len(d["x"]), d["dt_s"]), amplitudes(d["x"])
        ax[row, 0].plot(d["t"], d["x"], color=INK, lw=.7)
        ax[row, 0].set(xlabel="Time (s)", ylabel="Amplitude",
                       title=("Figure 6. " if row == 0 else "") + f"{name} trace, Δt = {d['dt_s']*1000:g} ms")
        ax[row, 1].plot(f, a/a.max(), color=TEAL, lw=1.1)
        ax[row, 1].set(xlim=(0, f_end), xlabel="Frequency (Hz)", ylabel="Amplitude / largest",
                       title=f"{name} spectrum, not smoothed")
        ax[row, 1].set_xticks(np.arange(0, f_end + 1, f_end/25), minor=True)
        ax[row, 1].set_xticks(np.arange(0, f_end + 1, f_end/5))
        ax[row, 1].grid(axis="x", color="#C9C9C0", lw=.7); ax[row, 1].grid(which="minor", axis="x", color="#E8E8E2", lw=.5)
    show(fig, "F6_real_traces")


def figure_7(f, a, f_kept, a_thinned, a_filtered, f_nyquist):
    fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True, sharey=True)
    top = a.max()
    for axis, values, label, title in [
            (ax[0], a_thinned, "kept samples, no filter", "Figure 7. Seismic trace, every 4th sample kept, no filter"),
            (ax[1], a_filtered, "kept samples, filtered first", "Low-pass filter first, then every 4th sample")]:
        axis.plot(f, a/top, color=GREY, lw=1.1, label="all samples")
        axis.plot(f_kept, values/top, color=RED, lw=1.8, label=label)
        axis.axvline(f_nyquist, color=INK, ls=":")
        axis.set(ylabel="Amplitude / largest\nof the gray curve", title=title, xlim=(0, 80), ylim=(0, 1.55))
    ax[1].axvspan(.85*f_nyquist, f_nyquist, color="#DDDDD5", lw=0, label="filter fades out")
    for axis in ax:
        axis.legend(frameon=False, loc="upper right", ncol=3, fontsize=9.5, columnspacing=1.2)
    ax[1].set(xlabel="Frequency (Hz)")
    show(fig, "F7_thinning")
