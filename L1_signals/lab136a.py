"""L1 support: SI units; UID stays local. No instructor answer API."""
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


def make_signals(student_id):
    """Return reflectivity, measured calibration wavelet, and acquisition settings.

    Reflectivity samples are dimensionless interface coefficients (discrete
    impulses, not a continuous density). Wavelet zero time is at its middle.
    Source is inspectable; UID hashing deters casual copying, not reverse engineering.
    """
    uid = str(student_id).strip()
    if not uid:
        raise ValueError('Enter a nonempty UID')
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(uid.encode()).digest()[:8], 'little'))
    dt = float(rng.choice([.001, .002]))
    stride = int(rng.choice([8, 10, 12])) if dt == .001 else int(rng.choice([4, 5, 6]))
    f0 = int(rng.integers(18, 33))
    indices = np.round((np.array([.35, .68, 1.06, 1.48])+rng.uniform(-.025,.025,4))/dt).astype(int)
    amplitudes = rng.uniform(.3,.8,4)*np.array([1,-1,1,-1])
    t = np.arange(round(2/dt)+1)*dt
    reflectivity = np.zeros(len(t))
    reflectivity[indices] = amplitudes
    tw = np.arange(-round(.16/dt), round(.16/dt)+1)*dt
    q = (np.pi*f0*tw)**2
    measured = (1-2*q)*np.exp(-q)
    return reflectivity, measured, dict(dt_s=dt, time_s=t, wavelet_time_s=tw,
        stride=stride, tone_hz=75., model='normal-incidence, isolated interfaces, stationary wavelet')


def check(name, test, hint):
    try:
        test()
    except Exception as exc:
        print(f'FAIL — {name}: {type(exc).__name__}: {exc}\nHint: {hint}')
        return False
    print(f'PASS — {name}')
    return True


def finish_figure(fig, name):
    import os
    fig.tight_layout()
    folder = os.environ.get('L1_FIG_DIR')
    if folder:
        Path(folder).mkdir(parents=True, exist_ok=True)
        fig.savefig(Path(folder)/(name+'.png'), dpi=130, bbox_inches='tight')
    plt.show()
    plt.close(fig)
