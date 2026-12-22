"""Compare offline model_*.joints.npz / .side.npz traces by command and PD profile."""
import csv
import sys
from pathlib import Path

import numpy as np

from analyze_wys_oscillation import groups, spectrum


def measure(path):
    z = np.load(path)
    side = path.name.endswith('.side.npz')
    start = 100 if side else 50
    x = z['data'][start*4:]
    assert z['decimation'] == 4 and np.isclose(z['dt'], .005)
    cols = z['cols']
    roll = [list(z['names']).index(s+'_ankle_roll_joint') for s in ('left','right')]
    q = np.rad2deg(x[:,0])
    rms = np.sqrt(spectrum(q, 200)[:,10:].sum(1).mean(0))
    amp = np.median(np.ptp(q[:,:,roll].reshape(-1,200,len(cols),2),axis=1),axis=0).max(1)
    both = (z['contact'][start:] > .5).all(axis=(0,2))
    m = z['motion'][start:]
    ok = ~z['done'].any(0)
    for i in range(6):
        mask = (cols == i)
        good = mask & ok
        axis = 1 if side or i==2 else 5 if i==3 else 0
        label = str(round(float(m[0,mask,10][0]),2)) if side else groups[i]
        values = []
        if good.any():
            values = [round(float(v),4) for v in (m[:,good,axis].mean(),amp[good].max(),
                     np.sqrt(np.mean(rms[good]**2,axis=0)).max())]
        yield [path.name,label,mask.sum(),(mask & ~ok).sum(),(good & both).sum(),
               (good & both & (amp>5)).sum(),*values]


if __name__ == '__main__':
    writer = csv.writer(sys.stdout)
    writer.writerow(['file','scenario','n','reset_envs','both_always','both_roll_over_5deg',
                     'mean_speed','max_median_roll_ptp_deg','max_joint_rms_ge10Hz_deg'])
    for arg in sys.argv[1:]:
        writer.writerows(measure(Path(arg)))
