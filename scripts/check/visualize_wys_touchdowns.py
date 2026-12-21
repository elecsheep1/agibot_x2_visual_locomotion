"""Compare one prediction per observed swing against the next confirmed ankle contact."""
import sys
from pathlib import Path
import csv
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source/x2_visual_locomotion"))
from x2_visual_locomotion.tasks.manager_based.locomotion.wys_foot_pred.labels import world_to_root


def collect(data):
    contact = data["contact"] > .5
    pose, done = data["pose"], data["done"].bool()
    samples = []
    for i, t, foot in (~contact[:, :-1] & contact[:, 1:]).nonzero().tolist():
        end = t+1
        start = t
        while start > 0 and not contact[i, start-1, foot] and not done[i, start]:
            start -= 1
        if start == 0 or done[i, start:end+1].any() or end-start < 2:
            continue
        # Freeze the base frame at prediction time. No simulated reset or end padding.
        root = pose[i, start, :7]
        off = 7+7*foot
        path = world_to_root(pose[i, start:end+1, off:off+3], root).numpy()*100
        pred = data["xy"][i, start].reshape(2, 2)[foot].numpy()*100
        target = path[-1, :2]
        samples.append((i, start, end, foot, np.linalg.norm(pred-target),
                        np.linalg.norm(np.array([0, 10-20*foot])-target), pred, path))
    return samples


def render(source):
    samples = collect(torch.load(source, weights_only=True, map_location="cpu"))
    assert samples
    folder = source.parent
    with (folder/"touchdowns.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow("env start end foot error_cm fixed_error_cm pred_x_cm pred_y_cm actual_x_cm actual_y_cm".split())
        for *meta, pred, path in samples:
            w.writerow([*meta, *pred, *path[-1, :2]])
    fig = plt.figure(figsize=(12, 6.4), facecolor="#f7f9fc")
    fig.text(.05,.92,"X2   /   First airborne frame to next contact",fontsize=19,weight="bold",color="#102e49")
    fig.text(.05,.86,"Base frame at prediction time   •   centimetres   •   swings ≥ 2 frames   •   resets excluded",color="#49637b")
    colors = ['#077e78','#c35b23']
    for foot in (0,1):
        subset = sorted([s for s in samples if s[3]==foot],key=lambda s:s[4])
        assert subset
        i,t,u,_,err,_,pred,path = subset[len(subset)//2]
        print(('left','right')[foot],len(subset),'mean / median / fixed mean (cm)',
              np.mean([s[4] for s in subset]),np.median([s[4] for s in subset]),np.mean([s[5] for s in subset]))
        ax=fig.add_axes([.012+.49*foot,.145,.263,.57],projection="3d",facecolor="#f7f9fc")
        ax.plot(*path.T,marker=".",color=colors[foot],linewidth=2)
        ax.scatter(*path[-1],color="#182f48",s=65)
        ax.set_xlabel("X",labelpad=-3)
        ax.set_ylabel("Y",labelpad=-3)
        ax.set_zlabel("Z",labelpad=-4)
        ax.view_init(24,-54)
        from matplotlib.ticker import MaxNLocator
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_major_locator(MaxNLocator(4))
        ax.tick_params(labelsize=8,pad=0)
        ax.set_title(f"{['Left','Right'][foot]} ankle   /   env {i}, frames {t}–{u}",fontsize=11,weight="bold")
        top=fig.add_axes([.350+.49*foot,.31,.123,.32],facecolor="white")
        actual=path[-1,:2]
        top.plot([pred[0],actual[0]],[pred[1],actual[1]],'--',color="#8596a6")
        top.scatter(*actual,s=60,color="#182f48",label="Contact")
        top.scatter(*pred,s=95,marker="x",linewidth=2.5,color="#dd592b",label="FPM")
        span=max(np.abs(pred-actual).max()*.8,2.)
        mid=(pred+actual)/2
        top.set(xlim=(mid[0]-span,mid[0]+span),ylim=(mid[1]-span,mid[1]+span),xlabel="X",ylabel="Y",aspect="equal")
        top.grid(alpha=.18)
        top.set_title(f"XY error   {err:.1f} cm",fontsize=10)
        top.legend(loc="upper center",bbox_to_anchor=(.5,-.33),fontsize=8,frameon=False)
    fig.text(.05,.042,"Examples ranked at the middle of each foot’s error distribution. FPM predicts XY only. The 3D paths show measured ankle positions.",fontsize=9,color="#49637b")
    fig.savefig(folder/"touchdowns.png",dpi=155)
    print("all",len(samples),"mean / median / fixed mean (cm)",np.mean([s[4] for s in samples]),
          np.median([s[4] for s in samples]),np.mean([s[5] for s in samples]))


if __name__ == "__main__":
    render(Path(sys.argv[1]))
