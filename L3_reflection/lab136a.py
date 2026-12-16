"""L3 support: SI units; amplitude arrays [time, trace]. No SEG-Y dependency."""
from pathlib import Path
import hashlib
import os
import numpy as np
import matplotlib.pyplot as plt


def make_survey(student_id):
    """Local UID-hash acquisition and one constant-speed horizontal reflection.

    Source code is inspectable; personalization is not encryption. True model
    values are not returned as metadata. Pick the central positive pulse.
    """
    uid = str(student_id).strip()
    if not uid:
        raise ValueError('Use a nonempty UID')
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(uid.encode()).digest()[:8], 'little'))
    spacing = float(rng.choice([40, 60, 80]))
    nshot = int(rng.integers(14, 19))
    nrec = int(rng.choice([20, 24, 28]))
    speed = float(rng.uniform(1900, 2600))
    depth = float(rng.uniform(450, 680))
    shots = np.arange(nshot)*spacing
    spread = (np.arange(nrec)-nrec//2)*20.
    sx = np.repeat(shots, nrec)
    gx = (shots[:, None]+spread[None, :]).ravel()
    # Separate symmetric offsets span enough moveout for x²–t² fitting.
    offsets = np.linspace(-1000., 1000., 41)
    time = np.arange(501)*.002
    arrival = np.sqrt((2*depth/speed)**2+(offsets/speed)**2)
    q = (np.pi*28*(time[:, None]-arrival[None, :]))**2
    data = (1-2*q)*np.exp(-q)+rng.normal(0, .025, q.shape)
    return dict(source_m=sx, receiver_m=gx, shot_spacing_m=spacing,
                receiver_spacing_m=20., bin_width_m=10.,
                offsets_m=offsets, time_s=time, data=data.astype('float32'))


def check(name, test, hint):
    try:
        test()
    except Exception as exc:
        print(f'FAIL — {name}: {type(exc).__name__}: {exc}\nHint: {hint}')
        return False
    print(f'PASS — {name}')
    return True


def finish_figure(fig, name):
    fig.tight_layout()
    folder = os.environ.get('L3_FIG_DIR')
    if folder:
        Path(folder).mkdir(parents=True, exist_ok=True)
        fig.savefig(Path(folder)/(name+'.png'), dpi=140, bbox_inches='tight')
    plt.show()


def gather(ax, data, time, x, title, xlabel='Signed full offset (m)', clip=None):
    order = np.argsort(x, kind='stable')
    x = np.asarray(x)[order]
    clip = float(clip) if clip is not None else max(float(np.percentile(abs(data),98)),1e-9)
    # Duplicate positions use trace rank rather than misleading physical spacing.
    if len(np.unique(x)) != len(x):
        x = np.arange(len(x))
        xlabel = 'Trace rank (duplicate positions)'
    ax.pcolormesh(x, time, np.asarray(data)[:,order], shading='nearest', cmap='gray',vmin=-clip,vmax=clip,rasterized=True)
    ax.set(xlabel=xlabel,ylabel='Recording time (s)',title=title,ylim=(time[-1],time[0]))
