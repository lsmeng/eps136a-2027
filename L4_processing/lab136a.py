"""EPSS 136A L4 support. Arrays are (time, trace); SI units unless stated.
No processing solutions or instructor answer API are distributed here.
"""
from pathlib import Path
import hashlib
import struct
import numpy as np
import matplotlib.pyplot as plt


def read_su(path, endian=None):
    """Read fixed-length SU traces (240-byte header, IEEE float32 samples).

    Return (data[nt,nx], meta). dt is seconds; offset is the raw integer
    header value: SU does not encode the distance unit in this field.
    Set endian to '<' or '>' to resolve genuinely ambiguous files. Reject
    truncated files, varying ns/dt/delrt, and implausible sample intervals.
    Supports trace delay delrt (milliseconds), not SEG-Y reel headers.
    """
    raw = Path(path).read_bytes()
    candidates = []
    for order in ([endian] if endian else ['<', '>']):
        if order not in ('<', '>'):
            raise ValueError("endian must be '<' or '>'")
        traces, offsets, delays, pos, reference = [], [], [], 0, None
        while pos + 240 <= len(raw):
            ns, us = struct.unpack_from(order + 'HH', raw, pos + 114)
            delay = struct.unpack_from(order + 'h', raw, pos + 108)[0]
            if not (1 <= ns <= 32768 and 1 <= us <= 32000):
                break
            if reference is None:
                reference = (ns, us, delay)
            if reference != (ns, us, delay) or pos + 240 + 4*ns > len(raw):
                break
            offsets.append(struct.unpack_from(order + 'i', raw, pos + 36)[0])
            delays.append(delay)
            traces.append(np.frombuffer(raw, dtype=order+'f4', count=ns, offset=pos+240).astype('float32'))
            pos += 240 + 4*ns
        if traces and pos == len(raw):
            ns, us, delay = reference
            data = np.column_stack(traces)
            candidates.append((data, dict(ns=ns, dt=us*1e-6,
                offset=np.array(offsets, dtype=float), t_start=delay*1e-3,
                endian=order, offset_unit='header units (verify provenance)')))
    if len(candidates) != 1:
        raise ValueError('Invalid, truncated, variable-header, or ambiguous SU file; specify endian if needed.')
    return candidates[0]


def make_cmp(student_id):
    """Deterministic teaching CMP, not a full layered-earth wave simulation.

    Hyperbolic moveout uses RMS/stacking velocities (small-offset horizontal
    layer approximation). Metadata supplies acquisition/QC information only.
    UID is hashed locally, never sent to a server. Use a consistent UID string.
    """
    uid = str(student_id).strip()
    if not uid:
        raise ValueError('Enter a nonempty UID string.')
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(uid.encode()).digest()[:8], 'little'))
    n = int(rng.integers(3, 6))
    t0 = np.linspace(.48, 1.85, n) + rng.uniform(-.035, .035, n)
    vrms = np.linspace(1750., 3000., n) + rng.uniform(-90., 90., n)
    amplitudes = rng.uniform(.8, 1.15, n) * (-1.)**np.arange(n)
    dt, nt, nx = .004, 701, 48
    offsets = np.arange(nx)*25.
    time = np.arange(nt)*dt
    data = np.zeros((nt, nx))
    for a, t, v in zip(amplitudes, t0, vrms):
        tau = time[:, None] - np.sqrt(t*t + (offsets[None, :]/v)**2)
        q = (np.pi*25.*tau)**2
        data += a*(1-2*q)*np.exp(-q)
    tau = time[:, None] - (.10 + offsets[None, :]/520.)
    q = (np.pi*9.*tau)**2
    data += .65*(1-2*q)*np.exp(-q)
    data += rng.normal(0., .07, data.shape)
    dead, noisy = [int(i) for i in rng.choice(np.arange(4, nx-4), 2, replace=False)]
    data[:, dead] = 0
    data[:, noisy] += rng.normal(0., 1.2, nt)
    return data.astype('float32'), dict(dt=dt, offsets_m=offsets, time_s=time,
        dx_m=25., dead_trace=dead, noisy_trace=noisy,
        model='horizontal-reflector hyperbolas; RMS velocity; 25 Hz Ricker wavelet')


def check(name, test, hint):
    """Catch unfinished work so unrelated exercises can still run."""
    try:
        test()
    except Exception as exc:
        print(f'FAIL — {name}: {type(exc).__name__}: {exc}\nHint: {hint}')
        return False
    print(f'PASS — {name}')
    return True


def gather(ax, data, time, offsets, title, clip=None):
    clip = clip or max(float(np.percentile(np.abs(data), 98)), 1e-9)
    if len(offsets) > 2 and not np.allclose(np.diff(offsets), np.diff(offsets)[0]):
        # QC can remove columns; preserve the true nonuniform trace positions.
        ax.pcolormesh(offsets, time, data, shading='nearest', cmap='gray',
                      vmin=-clip, vmax=clip, rasterized=True)
        ax.set_ylim(time[-1], time[0])
    else:
        ax.imshow(data, cmap='gray', aspect='auto', vmin=-clip, vmax=clip,
                  extent=[offsets[0], offsets[-1], time[-1], time[0]])
    ax.set(xlabel='Full offset (m)', ylabel='Two-way time (s)', title=title)


def finish_figure(fig, name):
    """Show figure; optionally save PNGs when instructor sets FIG_DIR."""
    import os
    folder = os.environ.get('L4_FIG_DIR')
    fig.tight_layout()
    if folder:
        Path(folder).mkdir(parents=True, exist_ok=True)
        fig.savefig(Path(folder)/(name+'.png'), dpi=150, bbox_inches='tight')
    plt.show()


def make_fan_demo():
    """Fixed shot with band-limited, spatially unaliased 500 m/s surface waves.

    Components are supplied for instructor validation; no processing is applied.
    dx=5 m gives spatial Nyquist 0.1 cycles/m; surface-wave band ends at 18 Hz.
    """
    dt, dx = .004, 5.
    time, offsets = np.arange(601)*dt, np.arange(161)*dx
    def packet(delay, frequency):
        tau = time[:, None]-delay[None, :]
        q = (np.pi*frequency*tau)**2
        return (1-2*q)*np.exp(-q)
    ground = 1.6*packet(.18+offsets/500., 8.)
    ground += 1.2*packet(.18+(offsets[-1]-offsets)/500., 8.)
    # Explicit temporal band limit guarantees the slow waves are unaliased.
    f = np.fft.rfftfreq(len(time), dt)
    G = np.fft.rfft(ground, axis=0)
    G[f > 18.] = 0
    ground = np.fft.irfft(G, n=len(time), axis=0)
    reflections = packet(np.sqrt(.65**2+(offsets/2200.)**2), 25.)
    reflections -= .8*packet(np.sqrt(1.65**2+(offsets/2700.)**2), 25.)
    return ground+reflections, dict(time_s=time, offsets_m=offsets, dt=dt,
        dx_m=dx, ground_roll=ground, reflections=reflections,
        ground_speed_m_s=500., ground_max_hz=18.)


def fan_figure(before, after, time, offsets, spectrum, f, k, cutoff, title):
    """Common-clip gathers and positive-frequency f-k view with cone edges."""
    fig, ax = plt.subplots(1, 4, figsize=(16, 4.8))
    clip = np.percentile(abs(before), 98)
    for a, data, label in zip(ax[:3], [before, after, before-after],
                              ['Before fan (raw)', 'Output', 'Removed = before − output']):
        gather(a, data, time, offsets, label, clip)
    positive = f >= 0
    amplitude = abs(spectrum[positive])
    db = 20*np.log10(np.maximum(amplitude/max(amplitude.max(), 1e-30), 1e-4))
    ax[3].pcolormesh(k, f[positive], db, shading='nearest', cmap='gray', vmin=-60, vmax=0)
    ax[3].plot(k, cutoff*abs(k), 'k--', lw=1.4, label=f'|f| = {cutoff:g}|k|')
    limit = min(.04, max(abs(k)))
    ax[3].set(xlabel='k (cycles/m)', ylabel='Frequency (Hz)', ylim=(0, 60),
              xlim=(-limit, limit), title='Input f-k amplitude (dB)')
    ax[3].set_xticks([-limit, 0, limit])
    ax[3].ticklabel_format(axis='x', style='plain', useOffset=False)
    ax[3].legend(loc='upper right', fontsize=8)
    fig.suptitle(title)
    return fig
