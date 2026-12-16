"""L7 support: data generation, fitting scaffolding, and plotting. SI except explicit nT.
No instructor answer API. UID is hashed locally; the generator is inspectable.
"""
from pathlib import Path
import hashlib
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit


def make_profile(student_id):
    """Induced point dipole on a magnetic N–S line, down-positive z.
    Weak anomaly: total-field change approximated by ambient unit vector dot B.
    Returns observations and known acquisition parameters, never true fit parameters.
    """
    uid = str(student_id).strip()
    if not uid:
        raise ValueError('Enter a nonempty UID')
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(uid.encode()).digest()[:8], 'little'))
    latitude = rng.uniform(15., 65.)
    depth = rng.uniform(15., 35.)
    center = rng.uniform(-12., 12.)
    moment = rng.uniform(1.5e4, 3.e4)
    inclination = np.rad2deg(np.arctan(2*np.tan(np.deg2rad(latitude))))
    x = np.linspace(-180., 180., 721)
    i = np.deg2rad(inclination)
    u = x-center
    r2 = u*u+depth*depth
    q = u*np.cos(i)-depth*np.sin(i)
    y = 100*moment*(3*q*q-r2)/r2**2.5
    y += rng.normal(0., .25, len(x))
    # Independent vertical-sheet half-width calibration at the same unknown depth.
    calibration = depth*depth/(x*x+depth*depth)
    return dict(x_m=x, anomaly_nt=y, inclination_deg=inclination,
                latitude_deg=latitude, calibration=calibration,
                noise_sd_nt=.25)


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
    folder = os.environ.get('L7_FIG_DIR')
    if folder:
        Path(folder).mkdir(parents=True, exist_ok=True)
        fig.savefig(Path(folder)/(name+'.png'), dpi=140, bbox_inches='tight')
    plt.show()
    plt.close(fig)


def fit_synthetic(x, y, inclination_deg, model):
    """Fit data only. Multistart avoids a single unlucky initial center/depth."""
    fn = lambda x, c, d, m, b: model(x, c, d, m, b, inclination_deg)
    candidates = []
    for center in (-15., 0., 15.):
        p, cov = curve_fit(fn, x, y, p0=[center, 25., 20000., 0.],
            bounds=([-50., 5., 100., -5.], [50., 70., 1e6, 5.]),
            x_scale=[20., 25., 20000., 1.], max_nfev=3000)
        candidates.append((np.mean((y-fn(x,*p))**2), p, cov))
    return min(candidates, key=lambda v:v[0])[1:]


def fit_models(x, y, models, center_bounds, depth_bounds, inclination=59., beta=90.):
    """Common four fitted parameters c,d,A,b for each supplied model.
    Each model has fixed I/beta and a different amplitude unit. Fit A in nT at
    a reference distance L=10 m to give curve_fit comparable parameter scales.
    Returns physical amplitudes in model units; all models fit identical samples.
    """
    x, y = np.asarray(x), np.asarray(y)
    output = {}
    for name, model in models.items():
        power = {'dipole':3, 'sheet':1, 'ribbon':2}[name]
        scale = 10.**power / (100. if name=='dipole' else 1.)
        def fn(x, c, d, a, b):
            if name=='dipole':
                return model(x,c,d,a*scale,b,inclination)
            return model(x,c,d,a*scale,b,inclination,beta)
        best = None
        for c0 in np.linspace(*center_bounds, 3):
            for d0 in (depth_bounds[0]*1.5, np.sqrt(np.prod(depth_bounds))):
                p0=[c0, d0, 150., float(np.median(y))]
                p, cov = curve_fit(fn,x,y,p0=p0,
                    bounds=([center_bounds[0],depth_bounds[0],-2e5, y.min()-2000.],
                            [center_bounds[1],depth_bounds[1],2e5, y.max()+2000.]),
                    x_scale=[100.,30.,300.,100.],max_nfev=2000)
                pred = fn(x,*p)
                score = float(np.mean((y-pred)**2))
                if best is None or score < best['mse']:
                    physical = p.copy(); physical[2] *= scale
                    best = dict(p=physical, prediction=pred, mse=score, covariance=cov)
        output[name]=best
    return output


def evaluate(model, x, p, name, inclination=59., beta=90.):
    if name=='dipole':
        return model(x,*p,inclination)
    return model(x,*p,inclination,beta)


def clean_pipe(x, y, model, p, name):
    """Subtract only localized source. Keep fitted regional baseline in data."""
    source = np.array(p, float); source[3] = 0.
    return y-evaluate(model,x,source,name)


def print_table(rows):
    """Plain text table with units in headers, using only standard Python."""
    headers=list(rows[0])
    cells=[[f'{row[k]:.3f}' if isinstance(row[k],(float,np.floating)) else str(row[k]) for k in headers] for row in rows]
    widths=[max(len(h),max(len(row[j]) for row in cells)) for j,h in enumerate(headers)]
    print(' | '.join(h.ljust(w) for h,w in zip(headers,widths)))
    for row in cells:
        print(' | '.join(c.ljust(w) for c,w in zip(row,widths)))
