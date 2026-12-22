"""Band RMS from 1-second Hann windows, excluding startup and resets."""
import csv
import sys
from pathlib import Path

import numpy as np

groups = ['stand', 'forward', 'side', 'turn', 'down', 'up']


def spectrum(x, fs):
    x = x.reshape(-1, fs, *x.shape[1:])
    w = np.hanning(fs)
    p = abs(np.fft.rfft((x-x.mean(1, keepdims=True))*w[None,:,None,None], axis=1))**2
    p *= 2 / (fs * (w*w).sum())
    p[:, [0, -1]] *= .5
    return p


def analyze(path):
    z = np.load(path)
    assert np.isclose(z['dt'], .005) and z['decimation'] == 4
    x = z['data'][200:]
    assert np.isfinite(x).all()
    names = z['names']
    traces = (np.rad2deg(x[:,0]), np.rad2deg(x[::4,1]), x[:,2], x[:,3])
    rows = []
    for col, label in enumerate(groups):
        keep = (z['cols']==col) & ~z['done'].any(0)
        print(label, keep.sum(), end=' ')
        if not keep.any():
            print('no valid traces')
            continue
        if 'motion' in z:
            m = z['motion'][50:,keep]
            print('vx,vy,yaw,dz', np.round([*m.mean((0,1))[[0,1,5]], (m[-1,:,8]-m[0,:,8]).mean()],3))
        for data, fs, key in zip(traces, [200,50,200,200], ['position_deg','target_deg','speed_rad_s','estimated_torque_Nm']):
            power = spectrum(data[:,keep], fs)
            hf = np.sqrt(power[:,10:].sum(1))
            rms = np.sqrt((hf**2).mean((0,1)))
            peak = 10 + power[:,10:].mean((0,2)).argmax(0)
            j = rms.argmax()
            print(key, names[j], round(rms[j],4),peak[j], 'p95',round(np.percentile(hf[:,:,j],95),4))
            for i, name in enumerate(names):
                rows.append([label, name, key, rms[i], peak[i], np.percentile(hf[:,:,i],95)])
    with path.with_suffix('.csv').open('w') as f:
        writer = csv.writer(f)
        writer.writerow(['scenario','joint','signal','rms_ge10Hz','peak_ge10Hz','p95_window_rms'])
        writer.writerows(rows)


def lateral(path):
    z = np.load(path)
    dt = float(z['dt'])
    assert np.isclose(dt, .005) and z['decimation'] == 4
    names = list(z['names'])
    idx = [names.index(k+'_ankle_roll_joint') for k in ('left','right')]
    x = np.rad2deg(z['data'][400:,0][:,:,idx])
    m = z['motion'][100:]
    c = z['contact'][100:]
    span = np.ptp(x.reshape(-1,200,*x.shape[1:]),axis=1)
    amp = np.median(span,axis=0).max(1)
    both = (c > .5).all(axis=(0,2))
    stable = ~z['done'].any(0)
    vy = m[:,:,1].mean(0)
    print('total reset', (~stable).sum())
    with path.with_suffix('.csv').open('w') as f:
        writer = csv.writer(f)
        writer.writerow(['env','command_y','velocity_y','both_feet_always','max_median_roll_ptp_deg','reset'])
        writer.writerows(zip(range(len(vy)),m[0,:,10],vy,both,amp,~stable))
    for col in range(6):
        keep = stable & (z['cols']==col)
        if keep.any():
            print('vy, n, mean, median, both, both+roll>5deg, max', m[0,keep,10][0],keep.sum(),
                  round(vy[keep].mean(),3),round(np.median(vy[keep]),3),sum(keep & both),
                  sum(keep & both & (amp>5)),round(amp[keep].max(),2))


if __name__ == '__main__':
    for arg in sys.argv[1:]:
        (lateral if arg.endswith('.side.npz') else analyze)(Path(arg))
