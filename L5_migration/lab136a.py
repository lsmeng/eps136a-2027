"""EPSS 136A Lab 5 support file: data and plots.

Sections are arrays [time sample, station]. Units: seconds, meters, m/s.
Source and receiver are at the same place (zero offset). The physics functions are yours to write in the notebook.
"""
from pathlib import Path
import hashlib
import os
import numpy as np
import matplotlib.pyplot as plt


# ---------------------------------------------------------------- data
def _ricker(tau, frequency):
    q = (np.pi*frequency*tau)**2
    return (1-2*q)*np.exp(-q)


def make_section(student_id):
    """Your own section, made from your UID: two buried points and one dipping layer in uniform rock."""
    uid = str(student_id).strip()
    if not uid:
        raise ValueError('Enter your UID in the first code cell.')
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(('L5-'+uid).encode()).digest()[:8], 'little'))
    v = float(rng.integers(90, 111)*20)
    px = np.array([-300., 300.]) + rng.integers(-3, 4, 2)*20
    pt = np.array([.50, .92]) + rng.integers(-5, 6, 2)*.004
    dip = np.deg2rad(float(rng.integers(20, 29)))
    z0 = float(rng.integers(130, 141)*10)
    x, t = np.arange(-900., 901., 20.), np.arange(501)*.004
    data = rng.normal(0, .03, (len(t), len(x)))
    for a, b, size in zip(px, pt, [1., -.85]):
        data += size*_ricker(t[:, None]-np.sqrt(b**2+(2*(x-a)/v)**2), 22.)
    data += .65*_ricker(t[:, None]-2*(z0*np.cos(dip)+x*np.sin(dip))/v, 22.)
    return data, t, x


def colleague_section():
    """Test section for Step 8: one buried point, straight below x = 0."""
    x, t = np.arange(-900., 901., 20.), np.arange(401)*.004
    return _ricker(t[:, None]-np.sqrt(.6**2+4*x**2/2000.**2), 22.), t, x


def pick_arrivals(data, t, x, x_range, t_range):
    """Time of the strongest positive sample on each trace inside a window."""
    c, r = np.flatnonzero((x >= x_range[0]) & (x <= x_range[1])), np.flatnonzero((t >= t_range[0]) & (t <= t_range[1]))
    return x[c], t[r][np.argmax(data[np.ix_(r, c)], axis=0)]


# ---------------------------------------------------------------- tools
def check(name, test, hint):
    """Run one small test. Unfinished work prints a hint and never stops the notebook."""
    try:
        test()
    except Exception as exc:
        reason = 'not done yet, a ... is still there' if 'ellipsis' in str(exc).lower() else exc
        print(f'FAIL: {name}: {reason}\nHint: {hint}')
        return False
    print(f'PASS: {name}')
    return True


def taper(distance, aperture):
    """Weight 1 at the image point, falling smoothly to 0 at the edge of the aperture."""
    return .5*(1+np.cos(np.pi*min(abs(distance)/aperture, 1.)))+1e-9


def low_pass(data, dt, f_max):
    """Keep frequencies below 0.7 f_max, fade to zero at f_max (Hz)."""
    f = np.fft.rfftfreq(len(data), dt)
    return np.fft.irfft(np.fft.rfft(data, axis=0)*np.interp(f, [.7*f_max, f_max], [1, 0])[:, None], n=len(data), axis=0)


# ---------------------------------------------------------------- plots
def section(ax, data, x, y, title, clip=None, ylabel='Two-way time (s)', ylim=None, grid=False):
    """Gray-scale section, y downward."""
    clip = clip or max(float(np.percentile(abs(data), 99)), 1e-9)
    dx = x[1]-x[0]
    ax.imshow(data, cmap='gray', aspect='auto', interpolation='nearest', vmin=-clip, vmax=clip,
              extent=[x[0]-dx/2, x[-1]+dx/2, y[-1], y[0]])
    ax.set(xlabel='Position along the line (m)', ylabel=ylabel, title=title, ylim=ylim or (y[-1], y[0]))
    if grid:
        ax.grid(color='.35', lw=.4)


shown = []            # names of the figures drawn so far; the last cell prints them


def finish(fig, name):
    """Show the figure (and save it if the folder name LAB_FIG_DIR is set)."""
    fig.tight_layout()
    shown.append(name)
    folder = os.environ.get('LAB_FIG_DIR')
    if folder:
        Path(folder).mkdir(parents=True, exist_ok=True)
        fig.savefig(Path(folder)/(name+'.png'), dpi=130, bbox_inches='tight')
    plt.show()
    plt.close(fig)
