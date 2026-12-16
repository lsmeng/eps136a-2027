"""L6 student support: local UID synthesis, data loading, checks, figures."""
from pathlib import Path
import hashlib
import numpy as np
import csv
from datetime import datetime
import matplotlib.pyplot as plt
G = 6.67430e-11
R = 6371000.

def make_profile(student_id):
    uid = str(student_id).strip()
    if not uid:
        raise ValueError('Enter a nonempty UID')
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(uid.encode()).digest()[:8], 'little'))
    depth = rng.uniform(130., 200.)
    density = rng.uniform(450., 850.)
    radius = 45.
    x = np.linspace(-600., 600., 61)
    h = 22*np.sin(x/260.) + 8*np.cos(x/140.)
    z = depth+h
    signal = 1e5*G*(4*np.pi/3)*radius**3*density*z/(x*x+z*z)**1.5
    observed = signal - .3086*h + 1e5*2*np.pi*G*2670*h + rng.normal(0., .0005, len(x))
    return dict(x_m=x, h_m=h, observed_mgal=observed, radius_m=radius,
                terrain_density_kg_m3=2670., noise_mgal=.0005)

def load_building(path='data/gravity_data_2024_Tuesday.csv'):
    """Long-form observations; preserve original CSV unchanged."""
    rows = []
    with open(path, newline='') as stream:
        for visit, row in enumerate(csv.DictReader(stream)):
            for j, col in enumerate(['TIME 1','TIME2','TIME3'], 1):
                # Legacy Lab6 excludes this reading; cause was not recorded.
                if visit == 0 and j == 2:
                    continue
                stamp = datetime.strptime(row[col], '%m/%d/%Y %H:%M:%S').timestamp()
                rows.append((visit, int(row['FLOOR']), float(row['HEIGHT(m)']), float(row[f'GRAV{j}']), stamp))
    out = np.array(rows, dtype=[('visit',int),('floor',int),('h_m',float),('counts',float),('t_s',float)])
    out['t_s'] -= out['t_s'].min()
    return out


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
    folder = os.environ.get('L6_FIG_DIR')
    if folder:
        Path(folder).mkdir(parents=True, exist_ok=True)
        fig.savefig(Path(folder)/(name+'.png'), dpi=140, bbox_inches='tight')
    plt.show()
