"""CPU ray render of WYS training meshes, origins and local cross sections."""
import csv
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

import numpy as np
import torch
import warp as wp

from check_wys_training_terrains import InspectGenerator, WYS_TRAINING_TERRAINS_CFG, NAMES, COUNTS

OUT = Path(__file__).resolve().parents[2] / "logs/wys_terrains"
OUT.mkdir(exist_ok=True, parents=True)
wp.config.kernel_cache_dir = str(OUT / ".warp")
plt.rcParams.update({"font.family": "Noto Sans CJK JP", "axes.unicode_minus": False,
                     "text.color": "#152e42", "axes.labelcolor": "#294860", "axes.edgecolor": "#c6d3da",
                     "xtick.color": "#405568", "ytick.color": "#405568", "font.size": 11})
labels = ["正向楼梯", "倒置楼梯", "随机方块", "粗糙地面", "正坡", "倒坡", "平地", "踏脚石", "坑洞"]
cmap = LinearSegmentedColormap.from_list("relief", ["#122449","#2d6593","#55b4b8","#e1f0dc","#f2c568","#d95e37","#852644"], 1024)
norm = TwoSlopeNorm(0, -3, 3)
accent = "#c42162"


@wp.kernel
def trace(mid: wp.uint64, start: wp.vec3, u: wp.vec3, v: wp.vec3, direction: wp.vec3,
          out: wp.array2d(dtype=wp.vec2)):
    i, j = wp.tid()
    p = start + float(j)*u + float(i)*v
    q = wp.mesh_query_ray(mid, p, direction, 40.0)
    if q.result:
        n = q.normal
        light = wp.abs(wp.dot(n, wp.vec3(-0.36, -0.48, 0.8)))
        out[i, j] = wp.vec2(p[2]+direction[2]*q.t, light)
    else:
        out[i, j] = wp.vec2(-99., 0.)


def cast(mesh, shape, start, u, v, direction=(0, 0, -1)):
    data = wp.empty(shape, dtype=wp.vec2, device="cpu")
    wp.launch(trace, dim=shape, inputs=[mesh.id, *[wp.vec3(*p) for p in (start, u, v, direction)], data], device="cpu")
    a = data.numpy().copy()
    a[a[:, :, 0] < -90, 0] = np.nan
    return a


def vertical(mesh, n):
    step = 8/n
    return cast(mesh, (n, n), [-4+step/2, -4+step/2, 8], [0, step, 0], [step, 0, 0])


def perspective(mesh):
    # Orthographic projection, 45 degree elevation, identical scale on all axes.
    right = np.array([.6, -.8, 0])
    up = np.array([.8, .6, 1])/np.sqrt(2)
    view = np.cross(right, up)
    assert view[2] > 0
    a = cast(mesh, (560, 600), 16*view - 6*right - 6.4*up, .02*right, .02*up, -view)
    assert np.isnan(a[[0, -1], :, 0]).all()
    rgb = cmap(norm(a[..., 0]))[..., :3] * (.48 + .6*a[..., 1:2])
    rgb[np.isnan(a[..., 0])] = 1
    return np.clip(rgb, 0, 1)


def title(fig, head, sub):
    fig.text(.045, .958, head, size=20, weight="bold", va="top")
    fig.text(.045, .906, sub, size=11, color="#466578", va="top")


def save(fig, name):
    fig.savefig(OUT / name, dpi=160, facecolor="white")
    plt.close(fig)


def overview(z, origins):
    fig = plt.figure(figsize=(17, 10))
    title(fig, "01    X2  /  WYS     训练地形分布", "实际网格高度（m）    ·    白点为 200 个地形原点    ·    每格 8 × 8 m    ·    横轴为地形列（+Y）    ·    未显示外围 20 m 边界")
    ax = fig.add_axes([.05, .104, .90, .72])
    im = ax.imshow(z, origin="lower", extent=(0, 20, 0, 10), cmap=cmap, norm=norm, interpolation="nearest")
    ax.scatter(origins[..., 1]/8+10, origins[..., 0]/8+5, s=9, c="white", edgecolors="#102c48", linewidths=.6)
    ax.set_xticks(np.arange(20)+.5, range(20))
    ax.set_yticks(np.arange(10)+.5, range(10))
    ax.set(ylabel="课程等级  /  +X")
    for row in range(1, 10):
        ax.axhline(row, color="#ffffff", alpha=.55, lw=.55)
    left = 0
    for label, count in zip(labels, COUNTS):
        if count:
            ax.axvline(left, color="white", lw=1.6)
            ax.text(left+count/2, 10.12, label, ha="center", size=10)
        left += count
    fig.colorbar(im, cax=fig.add_axes([.31, .035, .42, .013]), orientation="horizontal")
    fig.text(.035,.032,"独立平地列：0    |    踏脚石：60 格    |    坑洞：10 格", size=10)
    save(fig, "01_layout.png")


def gallery(images, difficulty, origins, cols, page):
    fig, axes = plt.subplots(3, 4, figsize=(16, 11))
    fig.subplots_adjust(left=.065, right=.985, top=.817, bottom=.06, wspace=.035, hspace=.18)
    title(fig, f"0{page}    X2  /  WYS     地形难度对比", "同一视角与比例    ·    黑白圆点为地形原点    ·    d 为实际难度，Z 为原点高度（m）    ·    颜色表示高度，明暗表示表面朝向")
    for j, col in enumerate(cols):
        label = np.repeat(labels, COUNTS)[col]
        for i, row in enumerate((0, 5, 9)):
            ax = axes[i, j]
            ax.imshow(images[row, col], origin="lower", extent=(-6,6,-6.4,4.8))
            z = origins[row,col,2]
            ax.scatter(0,z/np.sqrt(2), s=34, fc="white", ec="#132c44", lw=1.5)
            ax.set_axis_off()
            if not i:
                ax.set_title(f"{label}   /   列 {col:02}", weight="bold", pad=2)
            if not j:
                ax.text(-.08,.5,f"等级 {row}", transform=ax.transAxes, rotation=90, va="center")
            ax.text(.5,-.028,f"d = {difficulty[row,col]:.3f}      Z = {z:+.3f}", transform=ax.transAxes, ha="center", size=10)
    save(fig, f"0{page}_relief.png")


def details(samples, difficulty):
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), gridspec_kw={"width_ratios":[1, 2.2]})
    fig.subplots_adjust(left=.065,right=.96,top=.816,bottom=.08,hspace=.32,wspace=.15)
    title(fig,"04    X2  /  WYS     踏脚石与坑洞剖面","左图为网格俯视图，虚线标出右图剖面位置    ·    局部坐标以单元中心为零    ·    剖面沿 +Y 每 5 mm 取样")
    for i, ((row,col), (z, line, x)) in enumerate(samples.items()):
        a,b = axes[i]
        a.imshow(z, origin="lower", extent=(-4,4,-4,4), cmap=cmap,norm=norm)
        a.axhline(x, c=accent, ls="--",lw=1.4)
        a.scatter(0,0, c="white", edgecolors="black",s=32)
        a.set(ylabel="X (m)", xlabel="Y (m)" if i else "")
        a.set_title(f"{'踏脚石' if not i else '坑洞'}    L{row} / C{col}    d = {difficulty[row,col]:.3f}")
        y = np.arange(len(line))*.005-3.9975
        b.fill_between(y,line,np.nanmin(line)-.15, color="#deeeed")
        b.plot(y,line,color="#12626b",lw=1.5)
        b.set(xlim=(-4,4), xlabel="Y (m)",ylabel="Z (m)")
        b.grid(alpha=.2)
        b.set_title(f"X = {x:.3f} m     |     最低 {np.nanmin(line):.3f} m     最高 {np.nanmax(line):.3f} m")
        np.savetxt(OUT/f"profile_{col}.csv",np.c_[y,line],delimiter=",",header="y_m,z_m",comments="",fmt="%.5f")
    save(fig,"04_profiles.png")


class Map(InspectGenerator):
    def _add_sub_terrain(self, mesh, origin, row, col, sub_terrain_cfg):
        self.records[row,col] = (len(self.terrain_meshes), self.last_difficulty)
        super()._add_sub_terrain(mesh, origin, row, col, sub_terrain_cfg)

    def __init__(self):
        self.records = {}
        super().__init__(WYS_TRAINING_TERRAINS_CFG.copy())


def main():
    wp.init()
    random.seed(42)
    torch.manual_seed(42)
    np.random.seed(42)
    terrain = Map()
    origins = terrain.terrain_origins
    z = np.empty((1600,3200), dtype=np.float32)
    images, samples, difficulty = {}, {}, {}
    cols = [0,3,6,9,10,12,13,19]
    with (OUT/"origins.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["level","column","type","difficulty","x","y","z","surface_z","abs_error_m"])
        errors = []
        for (r,c), (idx,d) in sorted(terrain.records.items()):
            m = terrain.terrain_meshes[idx]
            pts = m.vertices - [(r+.5)*8,(c+.5)*8,0]
            mesh = wp.Mesh(points=wp.array(pts, dtype=wp.vec3, device="cpu"),
                           indices=wp.array(m.faces.flatten(), dtype=wp.int32, device="cpu"))
            difficulty[r,c] = d
            z[r*160:r*160+160,c*160:c*160+160] = vertical(mesh,160)[...,0]
            surface = float(vertical(mesh,1)[0,0,0])
            error = abs(surface-origins[r,c,2])
            errors.append(error)
            writer.writerow([r,c,terrain.tiles[r,c],d,*origins[r,c],surface,error])
            if r in (0,5,9) and c in cols:
                images[r,c] = perspective(mesh)
            if r == 9 and c in (13,19):
                x = 2.523 if c == 13 else 0.003
                line = cast(mesh,(1,1600),[x,-3.9975,8],[0,.005,0],[0,0,0])[0,:,0]
                samples[r,c] = vertical(mesh,640)[...,0], line, x
    print("Origin max error m",np.max(errors),"misses",np.isnan(z).sum(),flush=True)
    assert np.isfinite(z).all() and np.isfinite(errors).all()
    delta = np.array(errors).reshape(10,20)
    assert np.delete(delta, 9, axis=1).max() < 1e-5 and delta[:,9].max() < .081
    print("Rough terrain center offsets (cm)",np.round(100*delta[:,9],2))
    for col in (13,19):
        line = samples[9,col][1]
        assert np.isfinite(line).all()
        mask = line < (line.min()+line.max())/2
        edges = np.flatnonzero(np.diff(mask.astype(int)))+1
        print("C", col, "interior spans at mid-height (m)", np.diff(edges)*.005)
    overview(z, origins)
    gallery(images,difficulty,origins,cols[:4],2)
    gallery(images,difficulty,origins,cols[4:],3)
    details(samples,difficulty)
    print(OUT)


if __name__ == "__main__":
    main()
