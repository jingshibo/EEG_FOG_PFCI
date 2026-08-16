"""Draw three noisy 3D signal trajectories meeting at the origin.

The red and blue signals extend along the positive X and Y directions,
respectively, while the green signal is primarily aligned with the Z axis.
"""

import matplotlib.pyplot as plt
import numpy as np


# Reproducible, measurement-like noise.
RANDOM_SEED = 8

# Plot settings.
AXIS_LIMIT = 20
N_SAMPLES = 160
# This asymmetric viewing angle prevents the Y-directed blue trajectory from
# pointing into the camera and becoming visually foreshortened.
ELEVATION_DEG = 26
AZIMUTH_DEG = -145

# Increase these values if you want still stronger signal fluctuations.
HORIZONTAL_NOISE = 0.9
VERTICAL_NOISE = 2.0
GREEN_LATERAL_NOISE = 0.6
AXIS_LABEL_FONT_SIZE = 25
TICK_LABEL_FONT_SIZE = 25


def smooth_noise(rng: np.random.Generator, scale: float, n: int) -> np.ndarray:
    """Return slightly correlated noise resembling a measured signal."""
    white_noise = rng.normal(0.0, scale, n)
    kernel = np.array([0.20, 0.60, 0.20])
    return np.convolve(white_noise, kernel, mode="same")


def make_trajectories() -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Create red, blue, and green trajectories intersecting at (0, 0, 0)."""
    rng = np.random.default_rng(RANDOM_SEED)
    t = np.linspace(0.0, 1.0, N_SAMPLES)
    z_line = np.linspace(-AXIS_LIMIT, AXIS_LIMIT, N_SAMPLES)

    # Red: predominantly +X, with a small downward trend and fluctuations.
    red = (
        AXIS_LIMIT * t,
        smooth_noise(rng, HORIZONTAL_NOISE, N_SAMPLES) * np.sqrt(t),
        -5.0 * t + smooth_noise(rng, VERTICAL_NOISE, N_SAMPLES) * np.sqrt(t),
    )

    # Blue: predominantly +Y, again with a small downward trend.
    blue = (
        smooth_noise(rng, HORIZONTAL_NOISE, N_SAMPLES) * np.sqrt(t),
        AXIS_LIMIT * t,
        -6.0 * t + smooth_noise(rng, VERTICAL_NOISE, N_SAMPLES) * np.sqrt(t),
    )

    # Green: predominantly vertical, with subtle lateral measurement noise.
    centre_weight = np.abs(z_line) / AXIS_LIMIT
    green = (
        smooth_noise(rng, GREEN_LATERAL_NOISE, N_SAMPLES) * centre_weight,
        smooth_noise(rng, GREEN_LATERAL_NOISE, N_SAMPLES) * centre_weight,
        z_line,
    )

    return {"red": red, "blue": blue, "green": green}


def draw_plot() -> None:
    """Create the 3D plot and display it in an interactive window."""
    trajectories = make_trajectories()

    # A larger canvas and generous margins prevent 20-point labels from
    # overlapping or being clipped at the edges of the window.
    fig = plt.figure(figsize=(10.5, 8.0), facecolor="white")
    ax = fig.add_subplot(111, projection="3d")

    # Draw the vertical trace last so the common intersection remains clear.
    for name in ("blue", "red", "green"):
        x, y, z = trajectories[name]
        ax.plot(x, y, z, color=name, linewidth=2.6, solid_capstyle="round")

    ticks = np.arange(-AXIS_LIMIT, AXIS_LIMIT + 1, 10)
    ax.set_xlim(-AXIS_LIMIT, AXIS_LIMIT)
    ax.set_ylim(-AXIS_LIMIT, AXIS_LIMIT)
    ax.set_zlim(-AXIS_LIMIT, AXIS_LIMIT)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_zticks(ticks)

    # X=-20 and Y=-20 project onto the same front corner. At 20-point text,
    # showing both values creates an unreadable "-20-20" overlap. Keep the
    # Y grid line, but omit only its duplicated corner label.
    y_tick_labels = ["" if tick == -AXIS_LIMIT else f"{int(tick)}" for tick in ticks]
    ax.set_yticklabels(y_tick_labels)

    ax.set_xlabel("X (mm)", labelpad=18, fontsize=AXIS_LABEL_FONT_SIZE)
    ax.set_ylabel("Y (mm)", labelpad=18, fontsize=AXIS_LABEL_FONT_SIZE)
    ax.set_zlabel("Z (mm)", labelpad=16, fontsize=AXIS_LABEL_FONT_SIZE)
    ax.tick_params(labelsize=TICK_LABEL_FONT_SIZE, pad=6)

    ax.view_init(elev=ELEVATION_DEG, azim=AZIMUTH_DEG)
    ax.set_box_aspect((1.0, 1.0, 0.9))

    # Light grid and transparent panes reproduce the clean reference style.
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor((1.0, 1.0, 1.0, 0.0))
        axis.pane.set_edgecolor((0.82, 0.82, 0.82, 1.0))
        axis._axinfo["grid"]["color"] = (0.86, 0.86, 0.86, 0.85)
        axis._axinfo["grid"]["linewidth"] = 0.7

    fig.subplots_adjust(left=0.10, right=0.90, bottom=0.12, top=0.96)
    plt.show()


if __name__ == "__main__":
    draw_plot()