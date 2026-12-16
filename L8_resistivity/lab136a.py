"""L8 support: acquisition, UID data, checks and plotting. NumPy/Matplotlib only.
UIDs stay local. The generator is inspectable, not an encrypted answer vault.
"""
from pathlib import Path
import hashlib
import os
import numpy as np
import matplotlib.pyplot as plt


def schlumberger(half_AB_m, half_MN_m):
    """Coordinates [A,M,N,B] in m, symmetric about zero; 0 < MN/2 < AB/2."""
    L, l = np.broadcast_arrays(np.asarray(half_AB_m, float), np.asarray(half_MN_m, float))
    if np.any(l <= 0) or np.any(L <= l):
        raise ValueError('Require 0 < MN/2 < AB/2')
    return np.stack([-L, -l, l, L], axis=-1)


def wenner(a_m):
    """Coordinates [A,M,N,B] for equal positive spacing a, in metres."""
    a = np.asarray(a_m, float)
    if np.any(a <= 0):
        raise ValueError('Spacing a must be positive')
    return a[..., None]*np.arange(4)


def make_sounding(student_id):
    """Return synthetic measured voltages + acquisition only; no true model API.

    Two isotropic horizontal layers; flat insulating surface; point electrodes.
    Independent normal errors in log apparent resistivity (sigma_log=0.02).
    Electrode spreads scale with AB/2; MN/2=(AB/2)/12 throughout this exercise.
    """
    uid = str(student_id).strip()
    if not uid:
        raise ValueError('Enter a nonempty UID string')
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(uid.encode()).digest()[:8], 'little'))
    rho1 = rng.uniform(65., 140.)
    ratio = rng.uniform(2.5, 4.) if rng.random() > .5 else rng.uniform(.28, .45)
    rho2, h = rho1*ratio, rng.uniform(8., 18.)
    L = np.geomspace(1., 350., 30)
    l, current = L/12., .02
    # Independent vectorized voltage generator, with 640 images.
    n = np.arange(1, 641)
    k = (rho2-rho1)/(rho2+rho1)
    def surface(r):
        return 1/r + 2*np.sum(k**n/np.sqrt(r[:, None]**2+(2*n*h)**2), axis=1)
    voltage = current*rho1/np.pi*(surface(L-l)-surface(L+l))
    voltage *= np.exp(rng.normal(0., .02, len(L)))
    return dict(electrodes_m=schlumberger(L, l), half_AB_m=L, half_MN_m=l,
                current_A=current, delta_V=voltage, sigma_log=.02,
                description='Synthetic finite-MN Schlumberger sounding; log-normal 2% noise')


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
    folder = os.environ.get('L8_FIG_DIR')
    if folder:
        Path(folder).mkdir(parents=True, exist_ok=True)
        fig.savefig(Path(folder)/(name+'.png'), dpi=150, bbox_inches='tight')
    plt.show()
    plt.close(fig)
