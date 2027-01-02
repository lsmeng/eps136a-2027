"""EPSS 136A, Lab 2 helper module (Winter 2027).

It makes your shot records, draws the figures and runs the PASS/FAIL checks.
Units are metres, seconds and m/s. A record is an array [time sample, geophone].
The records are ray arrival times plus a short pulse and noise. They are a
teaching model, not a full wave simulation. Your ID is used only on your own
machine, as the seed for your numbers.
"""
from pathlib import Path
import hashlib
import json
import os
import numpy as np
import matplotlib.pyplot as plt

INK, BLUE, PURPLE, GREY = '#202020', '#236a91', '#704080', '#777777'
plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False,
                     'legend.frameon': False, 'figure.dpi': 110})
_passed = set()


# ------------------------------------------------------------------ your data
def make_shots(student_id):
    """Shot records for one student ID: one flat-layer line and one sloping line."""
    uid = str(student_id).strip()
    if not uid:
        raise ValueError('Type your UID in STUDENT_ID first')
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(uid.encode()).digest()[:8], 'little'))
    v = np.array([rng.uniform(580, 640), rng.uniform(1450, 1580), rng.uniform(2700, 2900)])
    h = np.array([rng.uniform(11, 14), rng.uniform(26, 32)])
    slope = np.deg2rad(rng.uniform(2.5, 3.5))
    shallow = rng.uniform(15, 18)
    deeper_at_b = rng.random() < .5
    dt = .00025
    t = np.arange(2001)*dt

    def record(arrival):
        tau = t[:, None]-arrival[None, :]
        lobe = lambda a: np.where((a >= 0) & (a <= .008), np.sin(np.pi*np.clip(a, 0, .008)/.008)**2, 0.)
        return lobe(tau)-.6*lobe(tau-.008)+rng.normal(0, .012, tau.shape)

    x = np.arange(5., 420., 5.)
    flat = np.min([x/v[0]]+[_branch(x, v, h, k) for k in (1, 2)], axis=0)
    length = 180.
    xs = np.arange(5., length, 5.)
    ic = np.arcsin(v[0]/v[1])
    z_shallow, z_deep = shallow, shallow+length*np.tan(slope)
    down = np.minimum(xs/v[0], (2*z_shallow*np.cos(slope)*np.cos(ic)+xs*np.sin(ic+slope))/v[0])
    up = np.minimum(xs/v[0], (2*z_deep*np.cos(slope)*np.cos(ic)+xs*np.sin(ic-slope))/v[0])
    from_a, from_b = (down, up) if deeper_at_b else (up, down)
    return dict(t=t, x=x, flat=record(flat), slope_x=xs, slope_length=length,
                slope_A=record(from_a), slope_B=record(from_b[::-1]))


def _branch(x, v, h, k):
    """Head-wave time along the top of layer k (0 is the top layer); inf where no such ray exists."""
    s = np.asarray(v[:k])/v[k]
    c = np.sqrt(1-s**2)
    start = 2*np.sum(np.asarray(h[:k])*s/c)
    return np.where(x >= start, x/v[k]+2*np.sum(np.asarray(h[:k])*c/np.asarray(v[:k])), np.inf)


# ------------------------------------------------------------------ checks
def _say(name, ok, message=''):
    if ok:
        _passed.add(name)
        print(f'PASS  {name}')
    else:
        _passed.discard(name)
        print(f'FAIL  {name}: {message}')


def _call(function, *args):
    """Return (value, None) or (None, message). Unfinished blanks give a friendly message."""
    try:
        value = function(*args)
    except Exception as exc:
        if 'ellipsis' in str(exc).lower():
            return None, 'not finished yet. Replace every ... with your own expression.'
        return None, f'the function stopped with {type(exc).__name__}: {exc}'
    parts = value if isinstance(value, tuple) else (value,)
    if any(p is Ellipsis or p is None for p in parts):
        return None, 'not finished yet. Replace every ... with your own expression.'
    return value, None


def ready(*names):
    """True if these checks passed; otherwise say what is missing."""
    missing = [n for n in names if n not in _passed]
    if missing:
        print('Waiting for: '+', '.join(missing)+'. Finish it above, run its check, then run this cell again.')
    return not missing


def check_pick_first(f):
    t, trace = np.arange(8)*.001, np.array([0, .1, 0, -1, -2, 1, 0, 0])
    value, problem = _call(f, trace, t)
    if problem is None and not np.isscalar(value) and np.size(value) != 1:
        problem = 'return one time, not a list of times.'
    if problem is None and np.isclose(float(value), 3):
        problem = 'you returned the sample number. Return the time of that sample, in seconds.'
    if problem is None and not np.isclose(float(value), .003):
        problem = f'on the test trace the first large motion is at 0.003 s; you returned {float(value):.4f}.'
    if problem is None:                              # the same trace with a lower level
        value, problem = _call(f, trace, t, .03)
        if problem is None and not np.isclose(float(value), .001):
            problem = (f'right at level 0.2, but at level 0.03 the first motion above the threshold is at 0.001 s; you returned {float(value):.4f}. '
                       'Write the name level in the threshold, not the number 0.2.')
    _say('pick_first', problem is None, problem)


def check_depth_two(f):
    value, problem = _call(f, 600., 1000., .04)
    if problem is None:
        r = float(value)/15
        if np.isclose(r, 2):
            problem = 'your depth is twice the right one. How many times does the ray cross layer 1?'
        elif np.isclose(r, .8) or np.isclose(r, 1.6):
            problem = 'the critical angle is missing. The ray crosses layer 1 on a slant, not straight down.'
        elif not np.isclose(r, 1):
            problem = f'V1=600, V2=1000 m/s and t_i=0.040 s should give 15.0 m; you returned {float(value):.3g}. Is theta_c in radians?'
    _say('depth_two', problem is None, problem)


def check_head_time(f):
    value, problem = _call(f, np.array([100., 200.]), 600., 1000., 15.)
    if problem is None:
        want = np.array([.14, .24])
        got = np.asarray(value, float)
        if got.shape != want.shape:
            problem = 'return one time for each offset in x.'
        elif not np.isclose(got[1]-got[0], .1):
            problem = 'the slope is wrong. Far from the shot, 100 m more offset should cost 100/V2 seconds.'
        elif not np.allclose(got, want):
            problem = f'the slope is right but the intercept is {1000*(got[0]-.1):.1f} ms; it should be 40.0 ms for h=15 m.'
    _say('head_time', problem is None, problem)


def check_depth_three(f):
    value, problem = _call(f, 500., 1000., 2000., 10., .0733708)
    if problem is None:
        r = float(value)
        if np.isclose(r, 42.361, atol=.05):
            problem = 'h2 is too thick. Take off the time lost in layer 1 before you solve for h2.'
        elif np.isclose(r, 40, atol=.05):
            problem = 'h2 is twice the right value. The ray crosses layer 2 two times.'
        elif not np.isclose(r, 20, atol=.01):
            problem = f'the test ground has h2=20.0 m; you returned {r:.3g}.'
    _say('depth_three', problem is None, problem)


def check_solve_dip(f):
    value, problem = _call(f, 600., 1341.03, 1707.04)
    if problem is None:
        if not isinstance(value, tuple) or len(value) != 2:
            problem = 'return two numbers: V2 and the slope angle in degrees.'
        else:
            v2, dip = map(float, value)
            if np.isclose(abs(dip), np.deg2rad(3), atol=.0005):
                problem = 'the slope angle is in radians. Return degrees.'
            elif np.isclose(dip, -3, atol=.02):
                problem = 'the sign of the slope angle is reversed. angle_slow is the larger of the two angles.'
            elif not np.isclose(v2, 1500, atol=2):
                problem = f'the test ground has V2=1500 m/s; you returned {v2:.0f}. theta_c is the average of the two angles.'
            elif not np.isclose(dip, 3, atol=.02):
                problem = f'the test ground slopes by 3.00 degrees; you returned {dip:.2f}.'
    _say('solve_dip', problem is None, problem)


# ------------------------------------------------------------------ figures
def finish_figure(fig, name):
    fig.tight_layout()
    folder = os.environ.get('LAB_FIG_DIR')
    if folder:
        Path(folder).mkdir(parents=True, exist_ok=True)
        fig.savefig(Path(folder)/(name+'.png'), dpi=130, bbox_inches='tight')
    plt.show()


def _image(ax, rec, t, x, title, tmax):
    half = (x[1]-x[0])/2
    ax.imshow(rec, cmap='gray_r', aspect='auto', vmin=-1, vmax=1, interpolation='nearest',
              extent=[x[0]-half, x[-1]+half, 1000*t[-1], 1000*t[0]])
    ax.set(title=title, xlabel='Geophone position (m)', ylabel='Time after the shot (ms)', ylim=(tmax, 0))
    ax.grid(color='white', lw=.6, alpha=.45)


def show_record(rec, t, x):
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw=dict(width_ratios=[1.7, 1]))
    _image(ax[0], rec, t, x, 'Figure 1a. Your shot record (shot at 0 m)', 250)
    _image(ax[1], rec, t, x, 'Figure 1b. The same record near the shot', 100)
    ax[1].set_xlim(2.5, 82.5)
    for a, step in ((ax[0], 25), (ax[1], 10)):
        a.set_xticks(np.arange(0, a.get_xlim()[1]+1, 2*step))
        a.set_yticks(np.arange(0, a.get_ylim()[0]+1, step))
    ax[1].set_xticks(np.arange(10, 81, 10))
    ax[0].set_xlim(0, 417.5)
    finish_figure(fig, 'F1_record')


def show_picks(rec, t, x, picks, pick_first, level):
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw=dict(width_ratios=[1.2, 1]))
    _image(ax[0], rec, t, x, 'Figure 2a. Your picks on the record', 250)
    ax[0].plot(x, 1000*picks, '.', color=BLUE, ms=5)
    i = int(np.argmin(abs(x-200)))
    when = float(pick_first(rec[:, i], t, level))
    around = abs(t-picks_reference(rec[:, i], t)) < .03
    ax[1].plot(1000*t[around], rec[around, i], color=INK, lw=1)
    top = np.abs(rec[:, i]).max()
    for s in (1, -1):
        ax[1].axhline(s*level*top, color=GREY, lw=.8, ls='--')
    if t[around][0] <= when <= t[around][-1]:
        ax[1].axvline(1000*when, color=BLUE, lw=1.5)
        ax[1].text(1000*when-.8, .8*top, 'pick', color=BLUE, ha='right')
    else:
        ax[1].text(.03, .9, f'the pick is off this plot, at {1000*when:.1f} ms', transform=ax[1].transAxes, color=BLUE)
    ax[1].set(title=f'Figure 2b. One trace, x = {x[i]:.0f} m; dashed: the level', xlabel='Time after the shot (ms)', ylabel='Amplitude')
    finish_figure(fig, 'F2_picks')


def picks_reference(trace, t):
    """Time of the largest positive peak; only used to centre a plot."""
    return t[int(np.argmax(trace))]


def measure_lag(pick_first, level=0.2):
    """How late is the picker? Test it on a clean pulse that starts at a known time."""
    cal = np.load('data/calibration.npz')
    pulse = cal['pulse'][:, 0] if cal['pulse'].ndim == 2 else cal['pulse']
    return float(pick_first(pulse, cal['time_s'], level))-float(cal['onset_s'])


def fit_lines(x, picks, windows):
    """Least-squares line through the picks in each window. Returns slopes (s/m), intercepts (s)."""
    slopes, intercepts, notes = [], [], []
    for name, limits in windows.items():
        if any(v is Ellipsis for v in limits):
            print('Waiting for: windows. Replace every ... with a distance in metres, read from Figure 2a.')
            _passed.discard('windows')
            return None
        lo, hi = limits
        use = (x >= lo) & (x <= hi)
        if use.sum() < 5:
            print(f'{name}: only {use.sum()} geophones between {lo} and {hi} m. Use at least 5.')
            _passed.discard('windows')
            return None
        m, b = np.polyfit(x[use], picks[use], 1)
        rms = np.sqrt(np.mean((picks[use]-m*x[use]-b)**2))
        slopes.append(m); intercepts.append(b); notes.append(rms)
        verdict = 'straight' if rms < 5e-4 else 'NOT straight: does this window run past a corner?'
        print(f'{name:8s} {use.sum():3d} geophones   speed {1/m:6.0f} m/s   intercept {1000*b:6.2f} ms   misfit {1000*rms:.2f} ms   {verdict}')
    good = max(notes) < 5e-4 and slopes[0] > slopes[1] > slopes[2] > 0
    if good:
        _passed.add('windows')
        print('PASS  windows')
    else:
        _passed.discard('windows')
        print('FAIL  windows: change the limits so that each window holds one straight piece, in order.')
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ax.plot(x, 1000*picks, '.', color=INK, ms=5, label='your picks')
    for (name, _), m, b, c, ls in zip(windows.items(), slopes, intercepts, (GREY, BLUE, PURPLE), ('-', '--', '-.')):
        ax.plot([0, 420], [1000*b, 1000*(b+420*m)], color=c, ls=ls, label=f'{name}: {1/m:.0f} m/s')
    ax.set(title='Figure 3. Three straight pieces', xlabel='Offset from the shot (m)', ylabel='First-break time (ms)', xlim=(0, 420), ylim=(0, 240))
    ax.legend(loc='lower right')
    finish_figure(fig, 'F3_lines')
    return np.array(slopes), np.array(intercepts)


def show_model(x, picks, model_time, title, name):
    """Picks with a predicted first-break curve, and the difference below."""
    fig, ax = plt.subplots(2, 1, figsize=(8.5, 5.6), sharex=True, gridspec_kw=dict(height_ratios=[2.4, 1]))
    ax[0].plot(x, 1000*picks, '.', color=INK, ms=5, label='your picks')
    ax[0].plot(x, 1000*model_time, color=BLUE, lw=1.6, label='predicted first break')
    ax[0].set(title=title, ylabel='Time (ms)', ylim=(0, 320)); ax[0].legend(loc='upper left')
    ax[1].axhline(0, color=GREY, lw=.8)
    ax[1].plot(x, 1000*(picks-model_time), '.', color=INK, ms=4)
    ax[1].set(xlabel='Offset from the shot (m)', ylabel='picks minus\nprediction (ms)', xlim=(0, 420))
    finish_figure(fig, name)


def three_layer_time(x, V, h):
    """First-break time for three flat layers with speeds V (3 values) and thicknesses h (2 values)."""
    return np.min([x/V[0], _branch(x, V, h, 1), _branch(x, V, h, 2)], axis=0)


def layer2_first(V, h1, h2):
    """Offsets (m) where the layer 2 line crosses the direct wave and the layer 3 line.

    Layer 2 is first between them. If the first number is not the smaller one, it is never first.
    """
    c = lambda a, b: np.sqrt(1-(a/b)**2)
    b2 = 2*h1*c(V[0], V[1])/V[0]
    b3 = 2*(h1*c(V[0], V[2])/V[0]+h2*c(V[1], V[2])/V[1])
    return b2/(1/V[0]-1/V[1]), (b3-b2)/(1/V[1]-1/V[2])


def show_hidden(V, h1, h2_try, t_i3_to_depth):
    """Draw the three lines for a thinner middle layer and say whether its line is ever first."""
    if h2_try is Ellipsis:
        print('Waiting for: h2_try. Type a thickness in metres.')
        return
    x = np.linspace(0, 200, 2001)
    d, m, f = x/V[0], _branch(x, V, [h1, h2_try], 1), _branch(x, V, [h1, h2_try], 2)
    start, end = layer2_first(V, h1, h2_try)
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for y, c, ls, lab in ((d, GREY, '-', 'direct wave'), (m, BLUE, '--', 'head wave, layer 2'), (f, PURPLE, '-.', 'head wave, layer 3')):
        ax.plot(x, 1000*np.where(np.isfinite(y), y, np.nan), color=c, ls=ls, label=lab)
    ax.plot(x, 1000*np.min([d, m, f], axis=0), color=INK, lw=4, alpha=.25, label='first break')
    ax.set(title=f'Figure 6. Middle layer {h2_try:.1f} m thick', xlabel='Offset from the shot (m)', ylabel='Time (ms)', xlim=(0, 200), ylim=(0, 180))
    ax.legend(loc='lower right')
    finish_figure(fig, 'F6_hidden')
    if start < end:
        seen = int(np.sum((np.arange(5, 420, 5) > start) & (np.arange(5, 420, 5) < end)))
        print(f'Layer 2 gives the first break from {start:.1f} m to {end:.1f} m. Geophones of yours in that stretch: {seen}.')
    else:
        print('Layer 2 is never the first break. The record shows only two straight pieces.')
    c = np.sqrt(1-(np.array(V[:2])/V[2])**2)
    t_i = 2*(h1*c[0]/V[0]+h2_try*c[1]/V[1])
    print(f'True depth to layer 3: {h1+h2_try:.1f} m.  Depth you would report from two pieces: {t_i3_to_depth(V[0], V[2], t_i):.1f} m.')


def show_slope_records(shots, tmax=230):
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for a, key, word in ((ax[0], 'slope_A', 'A, at 0 m'), (ax[1], 'slope_B', f'B, at {shots["slope_length"]:.0f} m')):
        _image(a, shots[key], shots['t'], shots['slope_x'], f'Figure 7. Shot {word}', tmax)
        a.set_xticks(np.arange(0, 181, 20)); a.set_yticks(np.arange(0, tmax, 20)); a.set_xlim(0, 180)
    finish_figure(fig, 'F7_slope_records')


def slope_speeds(shots, picks_a, picks_b, fit_from):
    """Apparent speed of the far straight piece from each shot, against distance from that shot."""
    if fit_from is Ellipsis:
        print('Waiting for: fit_from. In Figure 7, see which corner is farther from its own shot.')
        return None
    x, length = shots['slope_x'], shots['slope_length']
    out = []
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for label, d, p, c, mark in (('A', x, picks_a, INK, 'o'), ('B', length-x, picks_b, BLUE, 's')):
        use = d >= fit_from
        if use.sum() < 5:
            print('Too few geophones. Choose a smaller fit_from.')
            plt.close(fig)
            return None
        m, b = np.polyfit(d[use], p[use], 1)
        rms = np.sqrt(np.mean((p[use]-m*d[use]-b)**2))
        if rms > 5e-4:
            print(f'Shot {label}: misfit {1000*rms:.2f} ms is large. Is the corner still inside your window?')
        out.append((1/m, b))
        ax.plot(d, 1000*p, mark, color=c, ms=3.5, mfc='none', label=f'shot {label}: {1/m:.0f} m/s')
        ax.plot([0, length], [1000*b, 1000*(b+length*m)], color=c, lw=1, ls='-' if label == 'A' else '--')
    ax.set(title='Figure 8. Both shots against distance from their own shot', xlabel='Distance from the shot (m)', ylabel='First-break time (ms)', xlim=(0, length), ylim=(0, 210))
    ax.legend(loc='lower right')
    finish_figure(fig, 'F8_two_shots')
    (va, ba), (vb, bb) = out
    print(f'Shot A: apparent speed {va:.0f} m/s, intercept {1000*ba:.1f} ms, line drawn on to the far end {1000*(ba+length/va):.1f} ms')
    print(f'Shot B: apparent speed {vb:.0f} m/s, intercept {1000*bb:.1f} ms, line drawn on to the far end {1000*(bb+length/vb):.1f} ms')
    return va, vb, ba, bb


def show_slope_section(V1, V2, dip_deg, intercept_a, intercept_b, length=180.):
    """Vertical depth under each shot, from its intercept time, the speeds and the slope angle."""
    c = np.cos(np.arcsin(V1/V2))*np.cos(np.radians(dip_deg))
    za, zb = intercept_a*V1/(2*c), intercept_b*V1/(2*c)
    fig, ax = plt.subplots(figsize=(8.5, 2.8))
    ax.fill_between([0, length], [za, zb], [0, 0], color='.9')
    ax.fill_between([0, length], [za, zb], [40, 40], color='.7')
    ax.plot([0, length], [za, zb], color=INK)
    ax.text(length/2, 7, f'layer 1, {V1:.0f} m/s', ha='center'); ax.text(length/2, 35, f'layer 2, {V2:.0f} m/s', ha='center')
    ax.set(title='Figure 9. The ground below the line (vertical scale stretched)', xlabel='Position (m); shot A at 0, shot B at 180', ylabel='Depth (m)', xlim=(0, length), ylim=(40, 0))
    finish_figure(fig, 'F9_section')
    print(f'Depth to layer 2: {za:.1f} m under shot A, {zb:.1f} m under shot B.')
    return za, zb


# ------------------------------------------------------------------ hand-in
def report(student_id, **values):
    """Print the numbers for grading. Run it last, and leave its output in the notebook."""
    names = dict(V1='V1 (m/s)', V2='V2 (m/s)', V3='V3 (m/s)', h1='h1 (m)', h2='h2 (m)',
                 h2_hidden='thickest hidden layer 2 (m)', V2_slope='V2, sloping line (m/s)',
                 dip='slope angle (degrees)', deeper_end='deeper end (A or B)')
    print('Student ID:', student_id, '   (this is the example ID: type your own UID at the top)' if str(student_id) == 'demo-001' else '')
    clean = {}
    for key, label in names.items():
        value = values.get(key)
        if key == 'deeper_end' and isinstance(value, str):
            value = value.strip().upper()
        if value is None or value is Ellipsis:
            clean[key] = None
            print(f'{label:30s} missing')
        else:
            clean[key] = value if isinstance(value, str) else round(float(value), 3)
            print(f'{label:30s} {clean[key]}')
    print('Checks passed:', ', '.join(sorted(_passed)) or 'none')
    print('RESULTS '+json.dumps(dict(lab=2, id=str(student_id), passed=sorted(_passed), **clean)))
