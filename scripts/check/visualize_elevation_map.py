"""Visualization tools for elevation maps."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch


def plot_elevation_map(
    height_map: torch.Tensor,
    env_id: int = 0,
    resolution: float = 0.05,
    save_dir: str = "logs/elevation_maps",
    vmin: float = -1.0,
    vmax: float = -0.3,
):
    """Visualize a single environment elevation map."""

    # -- Select environment
    heights = height_map[env_id].detach().cpu().numpy()

    # -- Map shape
    ny, nx = heights.shape

    # -- Generate coordinates
    x = (np.arange(nx) - nx // 2) * resolution
    y = (np.arange(ny) - ny // 2) * resolution

    X, Y = np.meshgrid(x, y)

    # -- Create figure
    fig = plt.figure(figsize=(15, 6))

    # -- 2D elevation map
    ax1 = fig.add_subplot(1, 2, 1)

    image = ax1.pcolormesh(
        X,
        Y,
        heights,
        cmap="terrain",
        shading="nearest",
        vmin=vmin,
        vmax=vmax,
    )

    # -- Robot base position
    ax1.scatter(
        0.0,
        0.0,
        color="red",
        marker="x",
        s=120,
        linewidths=3,
        label="Pelvis",
    )

    # -- Robot heading
    ax1.arrow(
        0.0,
        0.0,
        0.2,
        0.0,
        width=0.008,
        head_width=0.05,
        head_length=0.05,
        color="red",
        length_includes_head=True,
    )

    ax1.set_title(f"Elevation Map - Env {env_id}")
    ax1.set_xlabel("X - Forward (m)")
    ax1.set_ylabel("Y - Left (m)")
    ax1.set_aspect("equal")

    ax1.legend()

    fig.colorbar(
        image,
        ax=ax1,
        label="Relative Height (m)",
    )

    # -- 3D elevation map
    ax2 = fig.add_subplot(1, 2, 2, projection="3d")

    surface = ax2.plot_surface(
        X,
        Y,
        heights,
        cmap="terrain",
        edgecolor="black",
        linewidth=0.25,
        antialiased=True,
        alpha=0.9,
        vmin=vmin,
        vmax=vmax,
    )

    # -- Pelvis position
    ax2.scatter(
        0.0,
        0.0,
        0.0,
        color="red",
        s=80,
        label="Pelvis",
    )

    # -- Vertical distance to terrain
    ax2.plot(
        [0.0, 0.0],
        [0.0, 0.0],
        [0.0, heights[ny // 2, nx // 2]],
        color="red",
        linestyle="--",
    )

    ax2.set_title("3D Terrain")
    ax2.set_xlabel("X (m)")
    ax2.set_ylabel("Y (m)")
    ax2.set_zlabel("Relative Height (m)")

    ax2.view_init(elev=30, azim=-60)
    ax2.legend()

    fig.colorbar(
        surface,
        ax=ax2,
        shrink=0.6,
        label="Relative Height (m)",
    )

    # -- Save figure
    output_dir = Path(save_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = output_dir / f"elevation_map_env_{env_id}.png"

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Elevation map saved to: {output_path}")