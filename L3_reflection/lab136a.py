"""EPSS 136A, Lab 3 helper module (Winter 2027).

It makes your survey, your land shot and your CMP gather, draws the figures and runs the
PASS/FAIL checks. Units are metres, seconds, m/s, Hz and cycles per metre. A record is an
array [time sample, trace]. The land shot and the CMP gather are computed from travel-time
formulas plus noise; they are teaching models. The gathers of Step 2 and the shot of
Step 4 are real data. Your ID is used only on your own machine, as the seed for your numbers.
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
def make_survey(student_id):
    """Acquisition geometry, land shot and CMP gather for one student ID."""
    uid = str(student_id).strip()
    if not uid:
        raise ValueError('Type your UID in STUDENT_ID first')
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(uid.encode()).digest()[:8], 'little'))
    ds, n = [(40., 20), (40., 24), (40., 28), (60., 24), (60., 30), (80., 24), (80., 32)][int(rng.integers(7))]
    shots = np.arange(int(rng.integers(14, 19)))*ds
    spread = (np.arange(n)-n//2)*20.
    line = dict(source=np.repeat(shots, n), receiver=(shots[:, None]+spread[None, :]).ravel(),
                channels=n, receiver_spacing=20., shot_spacing=ds, shots=len(shots))

    ricker = lambda tau, f: (1-2*(np.pi*f*tau)**2)*np.exp(-(np.pi*f*tau)**2)
    f = float(rng.integers(9, 13))
    v = 5*round(f/rng.uniform(.0205, .0250)/5)
    x, t = np.arange(0., 601., 10.), np.arange(0, 1.8, .002)
    tau = t[:, None]-.08-x/v
    land = (.9*ricker(t[:, None]-.012-x/rng.uniform(1700, 2000), 30)
            + 2.2*np.cos(2*np.pi*f*tau)*np.exp(-(tau/.16)**2)
            + .9*ricker(t[:, None]-np.sqrt(rng.uniform(.30, .38)**2+(x/1900)**2), 30)
            + rng.normal(0, .05, (len(t), len(x))))
    names = [['direct', 'ground roll', 'reflection'][i] for i in rng.permutation(3)]

    speed, depth = rng.uniform(1900, 2600), rng.uniform(450, 680)
    offset, time = np.linspace(-1000., 1000., 41), np.arange(501)*.002
    arrival = np.sqrt((2*depth/speed)**2+(offset/speed)**2)
    cmp = ricker(time[:, None]-arrival, 28)+rng.normal(0, .12, (len(time), len(offset)))
    pair = int(rng.integers(2)), int(rng.integers(3))
    return dict(line=line, land=dict(data=land, x=x, t=t), _labels=names, cmp=dict(data=cmp, x=offset, t=time),
                shot_id=(200, 220)[pair[0]], cdp=(245, 265, 285)[pair[1]])


# ------------------------------------------------------------------ checks
def _say(name, ok, message=''):
    if ok:
        _passed.add(name)
        print(f'PASS  {name}')
    else:
        _passed.discard(name)
        print(f'FAIL  {name}: {message}')
    return ok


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


def filled(**values):
    """True if no ... is left among these values; otherwise say which one is."""
    blank = [k for k, v in values.items() if v is Ellipsis or (isinstance(v, (tuple, list, dict)) and
             any(w is Ellipsis for w in np.ravel(np.array(list(v.values()) if isinstance(v, dict) else list(v), dtype=object))))]
    if blank:
        print('Waiting for: '+', '.join(blank)+'. Replace ... and run this cell again.')
    return not blank


def ready(*names):
    """True if these checks passed; otherwise say what is missing."""
    missing = [n for n in names if n not in _passed]
    if missing:
        print('Waiting for: '+', '.join(missing)+'. Finish it above, run its check, then run this cell again.')
    return not missing


def check_midpoint_offset(f):
    value, problem = _call(f, np.array([0., 100., 250.]), np.array([100., 0., 250.]))
    if problem is None:
        if not isinstance(value, tuple) or len(value) != 2:
            problem = 'return two things: midpoint, offset.'
        else:
            m, x = (np.asarray(v, float) for v in value)
            if not np.allclose(m, [50, 50, 250]):
                problem = f'source 0 m and receiver 100 m have their midpoint at 50 m; you returned {np.ravel(m)[0]:.4g} m.'
            elif np.allclose(x, [-100, 100, 0]):
                problem = 'the sign of the offset is reversed. Here offset is receiver minus source.'
            elif np.allclose(x, [100, 100, 0]):
                problem = 'keep the sign of the offset: it says on which side of the source the receiver is.'
            elif not np.allclose(x, [100, -100, 0]):
                problem = 'offset is the full distance from source to receiver, with a sign.'
    _say('midpoint_offset', problem is None, problem)


def check_full_fold(f):
    value, problem = _call(f, 96, 25., 50.)
    if problem is None:
        r = float(value)
        if np.isclose(r, 48):
            problem = 'twice too many. When the shot moves by ds, the midpoints move too. Look at Part 1, problem 3.'
        elif np.isclose(r, 96):
            problem = 'the two spacings are the wrong way round: closer shots must give a higher fold.'
        elif not np.isclose(r, 24):
            problem = f'96 channels every 25 m and a shot every 50 m give fold 24; you returned {r:.4g}.'
    _say('full_fold', problem is None, problem)


def check_wavenumbers(f):
    value, problem = _call(f, 25., 1000., 10.)
    if problem is None:
        if not isinstance(value, tuple) or len(value) != 2:
            problem = 'return two numbers: k, k_N.'
        else:
            k, kn = map(float, value)
            if np.isclose(k, 40):
                problem = 'that is the wavelength, V/f. The wavenumber is one over the wavelength.'
            elif np.isclose(k, 2*np.pi*.025):
                problem = 'no 2 pi here. In this course k is in cycles per metre.'
            elif not np.isclose(k, .025):
                problem = f'25 Hz at 1000 m/s gives k=0.025 cycles/m; you returned {k:.4g}.'
            elif np.isclose(kn, .1):
                problem = 'k_N: two traces per wavelength are needed, so there is a 2 in it.'
            elif not np.isclose(kn, .05):
                problem = f'traces every 10 m give k_N=0.05 cycles/m; you returned {kn:.4g}.'
            else:
                v2, p2 = _call(f, 25., -1000., 10.)
                if p2 or not np.isclose(float(v2[0]), -.025):
                    problem = 'a negative apparent speed must give a negative k.'
    _say('wavenumbers', problem is None, problem)


def check_reflection_time(f):
    value, problem = _call(f, np.array([-600., 0., 600.]), 2000., 400.)
    if problem is None:
        got = np.asarray(value, float)
        if got.shape != (3,):
            problem = 'return one time for each offset in x.'
        elif np.isclose(got[1], .2):
            problem = 'at zero offset the wave goes down AND back up. Your time is one way.'
        elif np.allclose(got, [.25, .16, .25]):
            problem = 'you returned t squared. Take the square root.'
        elif np.isclose(got[2], np.sqrt(.16+.36)):
            problem = 'twice the offset went in. The two legs together cover the offset x once.'
        elif not np.allclose(got, [.5, .4, .5]):
            problem = f'V=2000 m/s, z=400 m, x=600 m should give 0.500 s; you returned {got[2]:.4g}.'
    _say('reflection_time', problem is None, problem)


def check_speed_depth(f):
    value, problem = _call(f, 2.5e-7, .16)
    if problem is None:
        if not isinstance(value, tuple) or len(value) != 2:
            problem = 'return two numbers: V, z.'
        else:
            v, z = map(float, value)
            if np.isclose(v, 4e6):
                problem = 'that is V squared. Take the square root.'
            elif not np.isclose(v, 2000):
                problem = f'a slope of 2.5e-7 s2/m2 means V=2000 m/s; you returned {v:.4g}. The slope is 1/V**2.'
            elif np.isclose(z, 160) or np.isclose(z, 320):
                problem = 'the intercept is t0 squared, not t0.'
            elif np.isclose(z, 800):
                problem = 'z is twice too deep: t0 is the time down and back.'
            elif not np.isclose(z, 400):
                problem = f'the test reflector is 400 m deep; you returned {z:.4g}.'
    _say('speed_depth', problem is None, problem)


def check_gathers(fixed):
    """Is the right quantity held fixed in each gather?"""
    if not filled(fixed=fixed):
        _passed.discard('gathers')
        return False
    want = {'shot gather': 'source', 'receiver gather': 'receiver', 'CMP gather': 'midpoint', 'common-offset gather': 'offset'}
    wrong = [k for k, v in want.items() if str(fixed.get(k, '')).strip().lower() != v]
    return _say('gathers', not wrong, 'look again at: '+', '.join(wrong)+'. Use "source", "receiver", "midpoint" or "offset".')


def check_events(survey, events):
    if not filled(events=events):
        _passed.discard('events')
        return False
    wrong = [k for k, v in zip('ABC', survey['_labels']) if str(events.get(k, '')).strip().lower() != v]
    return _say('events', not wrong, f'{len(wrong)} of 3 do not fit. Which one is slowest? Which one is curved? Use "direct", "ground roll", "reflection".')


# ------------------------------------------------------------------ figures
def finish_figure(fig, name):
    fig.tight_layout()
    folder = os.environ.get('LAB_FIG_DIR')
    if folder:
        Path(folder).mkdir(parents=True, exist_ok=True)
        fig.savefig(Path(folder)/(name+'.png'), dpi=130, bbox_inches='tight')
    plt.show()


def count_fold(midpoint):
    """Count the traces at each midpoint. Returns midpoints (m) and counts."""
    centre, count = np.unique(10*np.round(np.asarray(midpoint)/10), return_counts=True)
    return centre, count


def show_chart(midpoint, offset, skipped):
    """Stacking chart and fold, with and without two shots. skipped marks the traces of those shots."""
    fig, ax = plt.subplots(2, 1, figsize=(9, 7), sharex=True, gridspec_kw=dict(height_ratios=[1.4, 1]))
    ax[0].plot(midpoint[~skipped], offset[~skipped], '.', color='.6', ms=3.5, label='one dot = one trace')
    ax[0].plot(midpoint[skipped], offset[skipped], '.', color=BLUE, ms=6, label='the two skipped shots')
    ax[0].set(title='Figure 1. Stacking chart and fold of your line', ylabel='Offset (m)')
    ax[0].legend(loc='lower center', bbox_to_anchor=(.5, -.16), ncol=2)
    c, n = count_fold(midpoint)
    c2, n2 = count_fold(midpoint[~skipped])
    less = np.array([n2[c2 == a][0] if (c2 == a).any() else 0 for a in c])
    ax[1].step(c, n, where='mid', color=INK, label='all shots')
    ax[1].step(c, less, where='mid', color=BLUE, ls='--', label='two shots skipped')
    ax[1].set(xlabel='Midpoint (m)', ylabel='Fold (traces)', ylim=(0, n.max()+1.6)); ax[1].legend(ncol=2, loc='upper center')
    finish_figure(fig, 'F1_chart')
    return int(n.max()), int(np.count_nonzero(n-less))


def load_real():
    """Real survey: selected traces. Midpoints are (source + receiver)/2.

    The archive numbers its midpoints (CDP numbers). In this archive, number n lies at 1606 + 12.5*n metres.
    """
    z = np.load('data/reflection_subset.npz')
    return dict(data=z['data'], t=z['time_s'], shot=z['shot_id'], source=z['source_m'], receiver=z['receiver_m'],
                midpoint=1606+12.5*z['cdp'], offset=z['offset_header_m'].astype(float))


def show_gathers(real, shot_id, cdp, fixed, x_shared):
    """Four sorts of the same archive, and the trace that two of them share."""
    if fixed is Ellipsis or not ready('gathers'):
        return
    if x_shared is Ellipsis:
        print('Waiting for: x_shared. Work it out by hand, then run this cell again.')
        return
    source = real['source'][real['shot'] == shot_id][0]
    want = dict(source=source, receiver=3800., midpoint=1606+12.5*cdp, offset=-1012.)
    along = dict(source='offset', receiver='source', midpoint='offset', offset='midpoint')
    unit = dict(source='Source', receiver='Receiver', midpoint='Midpoint', offset='Offset')
    clip = np.percentile(abs(real['data']), 97)
    fig, ax = plt.subplots(1, 4, figsize=(15, 5), sharey=True)
    hit = []
    for a, (name, key) in zip(ax, fixed.items()):
        key = key.strip().lower()
        i = np.flatnonzero(real[key] == want[key])
        h = real[along[key]][i]
        i, h = i[np.argsort(h)], np.sort(h)
        a.pcolormesh(h, real['t'], real['data'][:, i], cmap='gray_r', vmin=-clip, vmax=clip, shading='nearest', rasterized=True)
        a.set(title=f'{name}\n{key} = {want[key]:g} m', xlabel=unit[along[key]]+' (m)', ylim=(3, 0))
        a.xaxis.set_major_locator(plt.MaxNLocator(4))
        if name in ('shot gather', 'CMP gather'):
            j = np.flatnonzero(np.isclose(h, x_shared))
            hit.append(i[j[0]] if len(j) else None)
            if len(j):
                a.plot([h[j[0]]]*2, [0, 3], color=BLUE, lw=1.3)
    ax[0].set_ylabel('Time (s)')
    fig.suptitle('Figure 2. The same real traces, sorted four ways', y=1.0)
    finish_figure(fig, 'F2_gathers')
    _say('shared trace', None not in hit and hit[0] == hit[1],
         'no trace with that offset is in both gathers. Find the receiver from the midpoint first, then receiver minus source.')


def _wiggles(ax, data, x, t, scale):
    for i, xi in enumerate(x):
        w = xi+scale*data[:, i]
        ax.plot(w, t, color=INK, lw=.5)
        ax.fill_betweenx(t, xi, np.maximum(w, xi), color=INK, lw=0)
    ax.set(xlabel='Offset (m)', ylabel='Time (s)', ylim=(t[-1], 0), xlim=(x[0]-20, x[-1]+30))


def show_land(survey):
    """The land shot with its three events marked A, B, C, and one trace blown up."""
    d, x, t = (survey['land'][k] for k in ('data', 'x', 't'))
    fig, ax = plt.subplots(1, 2, figsize=(13.5, 6.6), gridspec_kw=dict(width_ratios=[1.7, 1]))
    _wiggles(ax[0], d, x, t, 4.5)
    ax[0].grid(color=GREY, lw=.4, alpha=.5); ax[0].set_yticks(np.arange(0, 1.8, .1))
    ax[0].set_title('Figure 3a. Your land shot, one geophone every 10 m')
    i = 56
    where = dict(direct=(x[i], t[:200][np.argmax(d[:200, i])]-.05), reflection=(x[i], t[195:290][np.argmax(d[195:290, i])]+.07))
    j = 42                                            # the slow event: letter below it, with a line to its strongest crest
    where['ground roll'] = (x[j], t[np.argmax(d[:, j])]+.33)
    ax[0].annotate('', (x[j], t[np.argmax(d[:, j])]), where['ground roll'], arrowprops=dict(arrowstyle='-', color=BLUE, lw=2), zorder=5)
    for letter, name in zip('ABC', survey['_labels']):
        ax[0].text(*where[name], letter, fontsize=17, weight='bold', color=BLUE, ha='center', va='center', zorder=6,
                   bbox=dict(boxstyle='round,pad=.18', fc='white', ec=BLUE, lw=.8))
    j = 40
    c = t[np.argmax(d[:, j])]
    ax[1].plot(t, d[:, j], color=INK, lw=1)
    ax[1].set(title=f'Figure 3b. The slow event at x = {x[j]:.0f} m', xlabel='Time (s)', ylabel='Amplitude', xlim=(c-.3, c+.3))
    ax[1].set_xticks(np.round(np.arange(np.ceil((c-.3)*20)/20, c+.3, .05), 2)); ax[1].tick_params(axis='x', rotation=60)
    ax[1].grid(color=GREY, lw=.4, alpha=.5)
    finish_figure(fig, 'F3_land')


def show_sparse(survey, dx_max, k_seen, V, f):
    """Check the two answers against the student's own V and f, then keep one geophone out of three.

    The dashed lines in the figure follow the student's wavenumber.
    """
    _say('dx_max', abs(dx_max*2*f/V-1) < .03, 'set k_N = 1/(2 dx) equal to your own k = f/V and solve for dx.')
    _say('k_seen', abs(k_seen-(f/V-1/30)) < 6e-4, 'take your own k = f/V minus 1/dx, with dx = 30 m. Keep four decimals and the sign.')
    d, x, t = (survey['land'][k] for k in ('data', 'x', 't'))
    d, x = d[:, ::3], x[::3]
    fig, ax = plt.subplots(figsize=(9, 6.4))
    _wiggles(ax, d, x, t, 13)
    j = len(x)//2
    c = t[np.argmax(d[:, j])]
    near = np.abs(x-x[j]) <= 125
    for shift in (-1, 0, 1):
        ax.plot(x[near], c+shift/f+(x[near]-x[j])*k_seen/f, color=BLUE, lw=1.8, ls='--')
    ax.set_title('Figure 4. One geophone every 30 m; dashed: slope for your k_seen')
    finish_figure(fig, 'F4_sparse')
    # A separate look at the measurements: do the dashed lines really join crests? Compare phase advance per trace with the data.
    a, b = d[:, j], d[:, j+1]
    w = np.abs(t-c) < .25
    spectrum = [np.sum(u[w]*np.exp(-2j*np.pi*f*t[w])) for u in (a, b)]
    step = np.angle(spectrum[0]/spectrum[1])/(2*np.pi)           # cycles of delay from one trace to the next
    if k_seen:
        print(f'Apparent speed that you see: {f/k_seen:.0f} m/s')
    print(f'Look at the record: from one trace to the next, its crests shift by {step:+.2f} of a period. Your k_seen says {30*k_seen:+.2f}.')
    print('They agree: the dashed lines run along the black crests.' if abs(step-k_seen*30) < .05 else
          'They do not agree well. If k_seen passed above, the arithmetic is right: read the crest and the period in Figure 3 again.')


def show_real_shot(real, shot_id, points=((...,),)):
    """Real shot, and the two points that the student read on the first arrivals."""
    i = np.flatnonzero(real['shot'] == shot_id)
    i = i[np.argsort(real['offset'][i])]
    clip = np.percentile(abs(real['data'][:, i]), 97)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.pcolormesh(real['offset'][i], real['t'], real['data'][:, i], cmap='gray_r', vmin=-clip, vmax=clip, shading='nearest', rasterized=True)
    ax.set(title=f'Figure 5. Real shot {shot_id}, one receiver every 25 m', xlabel='Offset (m)', ylabel='Time (s)', ylim=(3, 0))
    ax.set_xticks(np.arange(-3000, -200, 500)); ax.set_yticks(np.arange(0, 3.01, .25)); ax.grid(color='white', lw=.6, alpha=.5)
    if not any(v is Ellipsis for p in points for v in p):
        (xa, ta), (xb, tb) = points
        ax.plot([xa, xb], [ta, tb], color=BLUE, lw=1.6, marker='o')
    finish_figure(fig, 'F5_real_shot')


def show_cmp(survey):
    c = survey['cmp']
    fig, ax = plt.subplots(figsize=(9, 5))
    half = (c['x'][1]-c['x'][0])/2
    ax.imshow(c['data'], cmap='gray_r', aspect='auto', vmin=-1, vmax=1, extent=[c['x'][0]-half, c['x'][-1]+half, c['t'][-1], 0])
    ax.set(title='Figure 6. Your CMP gather: one reflection', xlabel='Offset (m)', ylabel='Time (s)', ylim=(.9, .3))
    ax.set_xticks(np.arange(-1000, 1001, 250)); ax.set_yticks(np.arange(.3, .91, .05)); ax.grid(color='white', lw=.6, alpha=.5)
    finish_figure(fig, 'F6_cmp')


def pick_peaks(survey):
    """Time of the largest positive sample on each trace (s), between 0.3 and 0.95 s."""
    c = survey['cmp']
    w = (c['t'] > .3) & (c['t'] < .95)
    return c['t'][w][np.argmax(c['data'][w], axis=0)]


def show_fit(x, t, slope, intercept, curve, name='F7_fit', title='Figure 7. Straight in squares, curved in time'):
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    u = np.linspace(0, 1e6, 50)
    ax[0].plot((x/1000)**2, t**2, '.', color=INK, label='picks')
    ax[0].plot(u/1e6, intercept+slope*u, color=BLUE, label='fitted line')
    ax[0].set(title=title, xlabel='Offset squared (km²)', ylabel='Time squared (s²)', xlim=(0, 1.02)); ax[0].legend()
    xx = np.linspace(-1000, 1000, 201)
    ax[1].plot(x, t, '.', color=INK, label='picks')
    if curve is not None:
        ax[1].plot(xx, curve(xx), color=BLUE, label='your reflection_time')
    ax[1].set(xlabel='Offset (m)', ylabel='Time (s)'); ax[1].invert_yaxis(); ax[1].legend()
    finish_figure(fig, name)


# ------------------------------------------------------------------ hand-in
def report(student_id, **values):
    """Print the numbers for grading. Run it last, and leave its output in the notebook."""
    names = dict(fold='full fold', lost='midpoints that lose traces', x_shared='offset of the shared trace (m)',
                 V_roll='ground-roll speed (m/s)', f_roll='ground-roll frequency (Hz)', dx_max='largest spacing for it (m)',
                 k_seen='k seen at 30 m (cycles/m)', V_first='real first arrivals (m/s)', f_start='aliasing starts at (Hz)',
                 V='V of your CMP (m/s)', z='depth of your reflector (m)', events='events A, B, C')
    print('Student ID:', student_id, '   (this is the example ID: type your own UID at the top)' if str(student_id) == 'demo-001' else '')
    clean = {}
    for key, label in names.items():
        value = values.get(key)
        if isinstance(value, dict):
            value = None if any(v is Ellipsis for v in value.values()) else ', '.join(str(value[k]).strip().lower() for k in 'ABC')
        if value is None or value is Ellipsis:
            clean[key] = None
            print(f'{label:32s} missing')
        else:
            clean[key] = value if isinstance(value, str) else round(float(value), 5)
            print(f'{label:32s} {clean[key]}')
    print('Checks passed:', ', '.join(sorted(_passed)) or 'none')
    print('RESULTS '+json.dumps(dict(lab=3, id=str(student_id), passed=sorted(_passed), **clean)))
