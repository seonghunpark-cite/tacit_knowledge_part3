from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DATA_PATH = Path(__file__).with_name("replay_path_predictions.csv")
OUTPUT_3D_PATH = Path(__file__).with_name("actual_vs_predicted_3d.png")
OUTPUT_ERROR_PATH = Path(__file__).with_name("position_error_vs_time.png")
OUTPUT_HISTOGRAM_PATH = Path(__file__).with_name("position_error_histogram.png")
OUTPUT_SUMMARY_PATH = Path(__file__).with_name("position_error_summary.csv")
ERROR_LINE_COUNT = 40


def set_equal_3d_axes(ax, x_values, y_values, z_values):
    x_min, x_max = np.nanmin(x_values), np.nanmax(x_values)
    y_min, y_max = np.nanmin(y_values), np.nanmax(y_values)
    z_min, z_max = np.nanmin(z_values), np.nanmax(z_values)

    x_center = 0.5 * (x_min + x_max)
    y_center = 0.5 * (y_min + y_max)
    z_center = 0.5 * (z_min + z_max)
    half_range = 0.55 * max(x_max - x_min, y_max - y_min, z_max - z_min, 1.0)

    ax.set_xlim(x_center - half_range, x_center + half_range)
    ax.set_ylim(y_center - half_range, y_center + half_range)
    ax.set_zlim(z_center - half_range, z_center + half_range)
    ax.set_box_aspect((1.0, 1.0, 1.0))


def draw_error_lines(ax, data):
    sample_count = min(ERROR_LINE_COUNT, len(data))
    indices = np.linspace(0, len(data) - 1, sample_count, dtype=int)

    for index in indices:
        row = data.iloc[index]
        ax.plot(
            [row["actual_x_mm"], row["predicted_x_mm"]],
            [row["actual_y_mm"], row["predicted_y_mm"]],
            [row["actual_z_mm"], row["predicted_z_mm"]],
            linewidth=0.7,
            alpha=0.25
        )


def calculate_summary(data):
    error = data["position_error_mm"].dropna()

    return pd.DataFrame([{
        "sample_count": len(error),
        "mean_error_mm": error.mean(),
        "median_error_mm": error.median(),
        "rmse_mm": np.sqrt(np.mean(np.square(error))),
        "std_error_mm": error.std(ddof=0),
        "p95_error_mm": error.quantile(0.95),
        "maximum_error_mm": error.max()
    }])


def main():
    data = pd.read_csv(DATA_PATH)
    required_columns = [
        "time_s",
        "actual_x_mm",
        "actual_y_mm",
        "actual_z_mm",
        "predicted_x_mm",
        "predicted_y_mm",
        "predicted_z_mm",
        "position_error_mm"
    ]
    missing_columns = [column for column in required_columns if column not in data.columns]

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    valid = data.dropna(subset=required_columns).reset_index(drop=True)
    if valid.empty:
        raise ValueError("No valid prediction rows were found.")

    summary = calculate_summary(valid)
    summary.to_csv(OUTPUT_SUMMARY_PATH, index=False)

    figure = plt.figure(figsize=(9, 8))
    ax = figure.add_subplot(111, projection="3d")

    ax.plot(
        valid["actual_x_mm"],
        valid["actual_y_mm"],
        valid["actual_z_mm"],
        label="Actual contact path",
        linewidth=2.2
    )
    ax.plot(
        valid["predicted_x_mm"],
        valid["predicted_y_mm"],
        valid["predicted_z_mm"],
        label="Predicted contact path",
        linewidth=2.0,
    )
    draw_error_lines(ax, valid)

    ax.scatter(
        valid["actual_x_mm"].iloc[0],
        valid["actual_y_mm"].iloc[0],
        valid["actual_z_mm"].iloc[0],
        s=60,
        marker="o",
        label="Start"
    )
    ax.scatter(
        valid["actual_x_mm"].iloc[-1],
        valid["actual_y_mm"].iloc[-1],
        valid["actual_z_mm"].iloc[-1],
        s=75,
        marker="x",
        label="End"
    )

    all_x = np.concatenate([valid["actual_x_mm"], valid["predicted_x_mm"]])
    all_y = np.concatenate([valid["actual_y_mm"], valid["predicted_y_mm"]])
    all_z = np.concatenate([valid["actual_z_mm"], valid["predicted_z_mm"]])

    ax.set_xlabel("x [mm]")
    ax.set_ylabel("y [mm]")
    ax.set_zlabel("z [mm]")
    ax.set_title(
        "Actual vs predicted contact path\n"
        f"Mean error: {summary.at[0, 'mean_error_mm']:.2f} mm, "
        f"95th percentile: {summary.at[0, 'p95_error_mm']:.2f} mm"
    )
    set_equal_3d_axes(ax, all_x, all_y, all_z)
    ax.view_init(elev=28, azim=135)
    ax.legend()
    figure.tight_layout()
    figure.savefig(OUTPUT_3D_PATH, dpi=250)

    error_figure = plt.figure(figsize=(8, 4.5))
    error_ax = error_figure.add_subplot(111)
    error_ax.plot(valid["time_s"], valid["position_error_mm"])
    error_ax.axhline(
        summary.at[0, "mean_error_mm"],
        linestyle="--",
        label=f"Mean: {summary.at[0, 'mean_error_mm']:.2f} mm"
    )
    error_ax.set_xlabel("Time [s]")
    error_ax.set_ylabel("3D position error [mm]")
    error_ax.set_title("Contact-point estimation error over time")
    error_ax.grid(True)
    error_ax.legend()
    error_figure.tight_layout()
    error_figure.savefig(OUTPUT_ERROR_PATH, dpi=250)

    histogram_figure = plt.figure(figsize=(7, 4.5))
    histogram_ax = histogram_figure.add_subplot(111)
    histogram_ax.hist(valid["position_error_mm"], bins=25, edgecolor="black", alpha=0.8)
    histogram_ax.axvline(
        summary.at[0, "mean_error_mm"],
        linestyle="--",
        label=f"Mean: {summary.at[0, 'mean_error_mm']:.2f} mm"
    )
    histogram_ax.axvline(
        summary.at[0, "p95_error_mm"],
        linestyle=":",
        label=f"95th percentile: {summary.at[0, 'p95_error_mm']:.2f} mm"
    )
    histogram_ax.set_xlabel("3D position error [mm]")
    histogram_ax.set_ylabel("Count")
    histogram_ax.set_title("Distribution of contact-point estimation error")
    histogram_ax.grid(True, axis="y")
    histogram_ax.legend()
    histogram_figure.tight_layout()
    histogram_figure.savefig(OUTPUT_HISTOGRAM_PATH, dpi=250)

    print(f"Saved: {OUTPUT_3D_PATH}")
    print(f"Saved: {OUTPUT_ERROR_PATH}")
    print(f"Saved: {OUTPUT_HISTOGRAM_PATH}")
    print(f"Saved: {OUTPUT_SUMMARY_PATH}")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    plt.show()


if __name__ == "__main__":
    main()
