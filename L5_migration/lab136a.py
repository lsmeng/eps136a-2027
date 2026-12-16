"""L5 support: SI units, arrays [time, surface position]. No migration solutions."""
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


def check(name, test, hint):
    """Catch unfinished work so unrelated exercises can still run."""
    try:
        test()
    except Exception as exc:
        print(f'FAIL — {name}: {type(exc).__name__}: {exc}\nHint: {hint}')
        return False
    print(f'PASS — {name}')
    return True


def make_section(student_id):
    """UID-specific constant-speed teaching section, not a wave-equation solver.

    Two point-scatterer Ricker hyperbolas and a plane's normal-incidence return.
    Metadata gives acquisition and broad picking windows, not model parameters.
    Hash is local; inspectable source is not a secret or an anti-cheating system.
    """
    uid = str(student_id).strip()
    if not uid:
        raise ValueError('Enter a nonempty UID')
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(uid.encode()).digest()[:8], 'little'))
    v = float(rng.integers(90, 111)*20)
    points_x = np.array([-300., 300.]) + rng.integers(-3, 4, 2)*20
    points_t = np.array([.50, .92]) + rng.integers(-5, 6, 2)*.004
    angle = np.deg2rad(float(rng.integers(20, 29)))
    intercept = float(rng.integers(130, 141)*10)
    x, t = np.arange(-900., 901., 20.), np.arange(501)*.004
    data = np.zeros((len(t), len(x)))
    for xp, tp, amp in zip(points_x, points_t, [1., -.85]):
        delay = np.sqrt(tp**2 + (2*(x-xp)/v)**2)
        q = (np.pi*22*(t[:, None]-delay))**2
        data += amp*(1-2*q)*np.exp(-q)
    # Infinite plane z=intercept+x*tan(angle); reflection travels normal to plane.
    delay = 2*(intercept*np.cos(angle)+x*np.sin(angle))/v
    q = (np.pi*22*(t[:, None]-delay))**2
    data += .65*(1-2*q)*np.exp(-q)
    data += rng.normal(0, .006, data.shape)
    return data.astype('float32'), dict(time_s=t, x_m=x, dt_s=.004, dx_m=20.,
        upper_pick_window_s=(.36, .85), model='homogeneous zero-offset teaching model')


def section(ax, a, t, x, title, clip=None):
    clip = clip if clip is not None else max(np.percentile(abs(a), 99), 1e-8)
    ax.imshow(a, cmap='gray', aspect='auto', interpolation='nearest',
              vmin=-clip, vmax=clip, extent=[x[0], x[-1], t[-1], t[0]])
    ax.set(xlabel='Surface / image position (m)', ylabel='Two-way / migrated time (s)', title=title)


def finish_figure(fig, name):
    import os
    fig.tight_layout()
    folder = os.environ.get('L5_FIG_DIR')
    if folder:
        Path(folder).mkdir(parents=True, exist_ok=True)
        fig.savefig(Path(folder)/(name+'.png'), dpi=140, bbox_inches='tight')
    plt.show()
    plt.close(fig)
