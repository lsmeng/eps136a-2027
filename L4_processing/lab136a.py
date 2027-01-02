"""EPSS 136A Lab 4 support file: data, plots and the long loops.

Gathers are arrays [time sample, trace]. Units: seconds, meters, m/s, Hz, cycles/m.
The short physics functions are yours to write in the notebook.
"""
from pathlib import Path
import hashlib
import os
import numpy as np
import matplotlib.pyplot as plt


# ---------------------------------------------------------------- data
def _packet(tau, frequency):
    q = (np.pi*frequency*tau)**2
    return (1-2*q)*np.exp(-q)


def make_cmp(student_id):
    """Your own common-midpoint gather, made from your UID.

    Flat layers, one hyperbola per reflection, 25 Hz wavelet, slow ground roll,
    random noise, one dead trace and one very noisy trace.
    """
    uid = str(student_id).strip()
    if not uid:
        raise ValueError('Enter your UID in the first cell.')
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(('L4-'+uid).encode()).digest()[:8], 'little'))
    n = int(rng.integers(3, 5))
    step = rng.uniform(.34, .50, n)
    step[0] = rng.uniform(.50, .62)
    t0 = np.round(np.cumsum(step)/.004)*.004
    layer = [rng.uniform(1750, 1950)]
    for _ in range(n-1):
        layer.append(layer[-1]+rng.uniform(300, 600))
    layer = np.round(np.array(layer)/10)*10
    rms = np.sqrt(np.cumsum(layer**2*np.diff(np.r_[0, t0]))/t0)
    size = rng.uniform(.85, 1.15, n)*(-1.)**np.arange(n)
    dt, nt, nx = .004, 801, 48
    x = 50.*np.arange(1, nx+1)
    t = np.arange(nt)*dt
    data = rng.normal(0., .15, (nt, nx))
    for a, t_up, v in zip(size, t0, rms):
        data += a*_packet(t[:, None]-np.sqrt(t_up**2+(x[None, :]/v)**2), 25.)
    data += .8*_packet(t[:, None]-(.10+x[None, :]/620.), 7.)
    dead, noisy = [int(i) for i in rng.choice(np.arange(4, nx-4), 2, replace=False)]
    data[:, dead] = 0
    data[:, noisy] += rng.normal(0., 2., nt)
    return data, t, x


def colleague_gather():
    """Test gather for Step 8: three reflections, all with the same strength 1.0."""
    t, x = np.arange(701)*.004, 50.*np.arange(1, 49)
    t0, v = np.array([.5, 1., 1.6]), np.array([1800., 2100., 2500.])
    data = sum(_packet(t[:, None]-np.sqrt(a*a+(x[None, :]/b)**2), 25.) for a, b in zip(t0, v))
    return data, t, x, t0, v


# ---------------------------------------------------------------- tools
def check(name, test, hint):
    """Run one small test. Unfinished work prints a hint and never stops the notebook."""
    try:
        test()
    except Exception as exc:
        unfinished = 'ellipsis' in str(exc).lower()
        reason = 'not done yet, a ... is still there' if unfinished else exc
        print(f'FAIL: {name}: {reason}\nHint: {hint}')
        return False
    print(f'PASS: {name}')
    return True


def bandpass(data, dt, corners):
    """Multiply each trace's spectrum by a trapezoid: 0 at f1, 1 from f2 to f3, 0 at f4 (Hz)."""
    f1, f2, f3, f4 = [float(c) for c in corners]
    if not 0 <= f1 < f2 < f3 < f4 <= .5/dt:
        raise ValueError(f'Use 0 <= f1 < f2 < f3 < f4 <= {.5/dt:g} Hz')
    f = np.fft.rfftfreq(len(data), dt)
    response = np.interp(f, [f1, f2, f3, f4], [0, 1, 1, 0], left=0, right=0)
    return np.fft.irfft(np.fft.rfft(data, axis=0)*response[:, None], n=len(data), axis=0)


def fk_transform(data, dt, dx):
    """Fourier transform over time and distance. f in Hz, k in cycles/m."""
    f = np.fft.fftshift(np.fft.fftfreq(data.shape[0], dt))
    k = np.fft.fftshift(np.fft.fftfreq(data.shape[1], dx))
    return np.fft.fftshift(np.fft.fft2(data)), f, k


def fk_filter(data, dt, dx, mask_function, cutoff):
    """Transform, multiply by mask_function(f, k, cutoff), transform back."""
    spectrum, f, k = fk_transform(data, dt, dx)
    keep = mask_function(f[:, None], k[None, :], cutoff)
    return np.fft.ifft2(np.fft.ifftshift(spectrum*keep)).real


def moving_rms(data, samples=51):
    """Average size of a gather (all traces) in a moving 0.2 s window."""
    power = np.mean(np.asarray(data, float)**2, axis=1)
    return np.sqrt(np.convolve(np.pad(power, samples//2, mode='edge'), np.ones(samples)/samples, mode='valid'))


def velocity_spectrum(data, t, x, velocities, nmo, semblance, half_window=3):
    """Semblance for every second time sample and every trial velocity.

    Calls YOUR nmo and semblance. Muted traces are left out of each window.
    """
    rows = np.arange(half_window, len(t)-half_window, 2)
    S = np.zeros((len(rows), len(velocities)))
    for j, v in enumerate(velocities):
        corrected = nmo(data, t, x, v)
        for i, r in enumerate(rows):
            window = corrected[r-half_window:r+half_window+1]
            window = window[:, np.isfinite(window).all(axis=0)]
            if window.shape[1] >= 8:
                S[i, j] = semblance(window)
    return S, t[rows]


# ---------------------------------------------------------------- plots
def gather(ax, data, t, x, title, clip=None, ylim=None):
    """Gray-scale gather, time downward."""
    data = np.nan_to_num(data)
    clip = clip or max(float(np.percentile(np.abs(data), 98)), 1e-9)
    if np.allclose(np.diff(x), x[1]-x[0]):
        ax.imshow(data, cmap='gray', aspect='auto', vmin=-clip, vmax=clip, extent=[x[0], x[-1], t[-1], t[0]])
    else:  # traces were removed: keep the others at their true offsets
        ax.pcolormesh(x, t, data, shading='nearest', cmap='gray', vmin=-clip, vmax=clip, rasterized=True)
    ax.set(xlabel='Offset x (m)', ylabel='Two-way time (s)', title=title, ylim=ylim or (t[-1], t[0]))


def fk_panel(ax, data, dt, dx, lines=(), title='f-k amplitude (dB)'):
    """Amplitude in the f-k plane with lines of constant speed |f/k|."""
    spectrum, f, k = fk_transform(data, dt, dx)
    a = abs(spectrum[f >= 0])
    ax.pcolormesh(k, f[f >= 0], 20*np.log10(a/a.max()+1e-5), shading='nearest', cmap='gray_r', vmin=-35, vmax=0)
    for speed, style in lines:
        ax.plot(k, speed*abs(k), style, color='#1f5f8b', lw=1.6, label=f'{speed:g} m/s')
    ax.set(xlabel='Wavenumber k (cycles/m)', ylabel='Frequency f (Hz)', ylim=(0, 50), xlim=(-.02, .02), title=title)
    ax.set_xticks([-.02, -.01, 0, .01, .02])
    ax.grid(color='.75', lw=.5)
    if lines:
        ax.legend(loc='upper right', fontsize=8)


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
