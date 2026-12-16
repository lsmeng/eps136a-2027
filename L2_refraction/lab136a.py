"""L2 acquisition and display helpers. SI units; arrays are time × receiver.
Synthetic causal pulses illustrate ray arrival times, not full elastic wavefields.
UID hashing is local. Model internals are inspectable, not an anti-cheating secret.
"""
from pathlib import Path
import hashlib
import os
import numpy as np
import matplotlib.pyplot as plt


def make_shots(student_id):
    uid = str(student_id).strip()
    if not uid:
        raise ValueError('Enter a nonempty UID')
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(uid.encode()).digest()[:8], 'little'))
    v = np.array([rng.uniform(580, 640), rng.uniform(1450, 1580), rng.uniform(2700, 2900)])
    h = np.array([rng.uniform(11, 14), rng.uniform(26, 32)])
    alpha = np.deg2rad(rng.uniform(2.5, 3.5))
    zleft = rng.uniform(15, 18)
    dt = .00025
    time = np.arange(2001)*dt
    x = np.arange(5., 420., 5.)
    def horizontal(d):
        lines = [d/v[0]]
        for k in (1, 2):
            ti = 2*np.sum(h[:k]*np.sqrt(1-(v[:k]/v[k])**2)/v[:k])
            # Head-wave ray must have nonnegative interface leg.
            xmin = 2*np.sum(h[:k]*(v[:k]/v[k])/np.sqrt(1-(v[:k]/v[k])**2))
            lines.append(np.where(d >= xmin, ti+d/v[k], np.inf))
        return np.min(lines, axis=0)
    def synth(arrival):
        tau = time[:, None]-arrival[None, :]
        pulse = np.where((tau>=0)&(tau<=.008), np.sin(np.pi*np.clip(tau,0,.008)/.008)**2, 0.)
        # Later negative lobe; causal onset stays unambiguous.
        tau2 = tau-.008
        pulse -= .6*np.where((tau2>=0)&(tau2<=.008), np.sin(np.pi*np.clip(tau2,0,.008)/.008)**2, 0.)
        return (pulse+rng.normal(0, .012, pulse.shape)).astype('float32')
    result = dict(time_s=time, x_m=x, horizontal_forward=synth(horizontal(x)),
                  horizontal_reverse=synth(horizontal(420-x)))
    length = 180.
    xd = np.arange(5., length, 5.)
    ic = np.arcsin(v[0]/v[1])
    zr = zleft+length*np.tan(alpha)
    for side, d, z, sign in [('forward',xd,zleft,1), ('reverse',length-xd,zr,-1)]:
        head = 2*z*np.cos(alpha)*np.cos(ic)/v[0]+d*np.sin(ic+sign*alpha)/v[0]
        result['dip_'+side] = synth(np.minimum(d/v[0], head))
    result.update(dip_x_m=xd, horizontal_length_m=420., dip_length_m=length,
                  dt_s=dt, pulse_duration_s=.008, noise_sd=.012)
    return result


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
    folder = os.environ.get('L2_FIG_DIR')
    if folder:
        Path(folder).mkdir(parents=True, exist_ok=True)
        fig.savefig(Path(folder)/(name+'.png'), dpi=140, bbox_inches='tight')
    plt.show()


def gather(ax, data, time, x, title, clip=1.):
    ax.imshow(data, cmap='gray', aspect='auto', vmin=-clip, vmax=clip,
              extent=[x[0], x[-1], time[-1], time[0]])
    ax.set(xlabel='Receiver position (m)', ylabel='Travel time (s)', title=title, ylim=(.26, 0))
