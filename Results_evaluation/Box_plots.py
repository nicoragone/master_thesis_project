from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# Plot configuration
LABELS = ["Low", "Medium", "High"]
NUM_CONFIGS = 30

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "Results"

FILE_NAMES = {
    "Pre": "Pre.txt",
    "FPFH+RANSAC+ICP": "RANSAC+ICP.txt",
    "CPD": "CPD.txt",
    "GMMReg": "GMMReg.txt",
    "SVR": "SVR.txt",
    "Lepard + N-ICP": "Lepard.txt",
}



def load_results(results_dir: Path, file_names: dict[str, str]) -> (
        tuple)[dict[str, np.ndarray], dict[str, list[str]]]:
    """Load registration results and their corresponding metric names."""
    data = {}
    method_metrics = {}

    for name, filename in file_names.items():
        file_path = results_dir / filename
        data_table = pd.read_csv(file_path, sep="\t")

        method_metrics[name] = list(data_table.columns)
        data[name] = data_table.to_numpy()

    return data, method_metrics



def configure_metrics(metrics: list[str]) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    """Configure axis labels, plot scales, and metric display names."""
    plot_labels = {}
    plot_scales = {}
    metric_labels = {}

    for metric_name in metrics:
        if metric_name == "Deformation index":
            plot_labels[metric_name] = "Value"
        elif metric_name == "Time":
            plot_labels[metric_name] = "Value [s]"
        else:
            plot_labels[metric_name] = "Value [mm]"

        if metric_name not in ["Deformation index", "Dist min", "Time"]:
            plot_scales[metric_name] = "symlog"
        else:
            plot_scales[metric_name] = "linear"

        if metric_name in ["RMSE", "Range", "std"]:
            metric_labels[metric_name] = metric_name + " Point to Point"
        else:
            metric_labels[metric_name] = metric_name

    return plot_labels, plot_scales, metric_labels



def plot_metrics(
    data: dict[str, np.ndarray],
    method_metrics: dict[str, list[str]],
    metrics: list[str],
    plot_labels: dict[str, str],
    plot_scales: dict[str, str],
    metric_labels: dict[str, str],
    output_dir: Path,
    comparison_title: str = (
        "Pre vs FPFH + RANSAC + ICP vs CPD vs GMMReg vs SVR vs Lepard + N-ICP"
    ),
    show_plots: bool = False
) -> None:
    """Generate box plots comparing registration methods across deformation levels."""
    methods = list(data.keys())
    colors = [
        "lightgray",
        "plum",
        "skyblue",
        "lightgreen",
        "sandybrown",
        "plum",
    ]

    for metric in metrics:
        plt.figure(figsize=(16, 8))

        data_to_plot = []
        plt_labels = []
        box_colors = []

        for i, label in enumerate(LABELS):
            start = NUM_CONFIGS * i
            end = NUM_CONFIGS * (i + 1)

            for method in methods:
                idx = method_metrics[method].index(metric)
                data_to_plot.append(data[method][start:end, idx])

            if i > 0:
                sep_position = i * len(methods) + 0.5
                plt.axvline(sep_position, linewidth=2.0)

            plt_labels.extend(methods)
            box_colors.extend(colors[:len(methods)])

        ax = plt.gca()
        bp = plt.boxplot(
            data_to_plot,
            patch_artist=True,
            tick_labels=plt_labels,
        )

        ax.tick_params(axis="y", labelsize=12)

        ymax = ax.get_ylim()[1]
        if plot_scales[metric] == "linear":
            ytop = ymax * 1.005
        else:
            ytop = ymax * 1.02
            plt.ylim(bottom=-0.1)

        for i, label in enumerate(LABELS):
            group_center = i * len(methods) + len(methods) / 2 + 0.5
            plt.text(
                group_center,
                ytop,
                label + " Deformations",
                ha="center",
                va="bottom",
                fontsize=11,
                fontweight="bold",
            )

        for patch, median, color in zip(
            bp["boxes"], bp["medians"], box_colors
        ):
            patch.set_facecolor(color)
            median.set_color("firebrick")

        plt.yscale(plot_scales[metric])
        plt.xticks(rotation=25, fontsize=8.5)
        plt.ylabel(plot_labels[metric], labelpad=12, fontsize=12)

        plt.suptitle(
            metric_labels[metric].upper() + " comparison: " + comparison_title,
            fontweight="bold",
            fontsize=14,
        )

        plt.subplots_adjust(
            left=0.08,
            right=0.95,
            top=0.92,
            bottom=0.11,
        )

        output_path = output_dir / f"BP_{metric}.jpg"

        plt.savefig(output_path)
        if show_plots:
            plt.show()

        plt.close()



def plot_execution_times(
    data: dict[str, np.ndarray],
    method_metrics: dict[str, list[str]],
    times_path: Path,
    output_dir: Path,
    show_plots: bool = False
) -> None:
    """
    Generate a box plot comparing the execution times of registration methods.

    Args:
        data: Registration results for each method.
        method_metrics: Metric names associated with each method.
        times_path: Path to the file containing Lepard execution times.
        output_dir: Directory where the plot is saved.
        show_plots: Whether to display the generated plot.
    """
    data_to_plot = {
        method: values.copy()
        for method, values in data.items()
        if method != "Pre"
    }

    metrics_to_plot = {
        method: metrics.copy()
        for method, metrics in method_metrics.items()
        if method != "Pre"
    }

    with np.load(times_path) as times:
        lepard_times = times["times"].squeeze().reshape(-1, 1)

    data_to_plot["Lepard + N-ICP"] = lepard_times
    metrics_to_plot["Lepard + N-ICP"] = ["Time"]

    metrics = ["Time"]

    plot_labels, plot_scales, metric_labels = configure_metrics(metrics)

    plot_metrics(
        data=data_to_plot,
        method_metrics=metrics_to_plot,
        metrics=metrics,
        plot_labels=plot_labels,
        plot_scales=plot_scales,
        metric_labels=metric_labels,
        output_dir=output_dir,
        comparison_title=(
            "FPFH + RANSAC + ICP vs CPD vs GMMReg vs SVR vs Lepard + N-ICP"
        ),
        show_plots=show_plots
    )



def main(
    results_dir: Path = RESULTS_DIR,
    show_plots: bool = False
) -> None:
    """
    Load registration results and generate comparison box plots.

    Args:
        results_dir: Directory containing registration result files.
        show_plots: Whether to display the generated plots.
    """
    results_dir.mkdir(parents=True, exist_ok=True)

    # Load registration results
    data, method_metrics = load_results(
        results_dir,
        FILE_NAMES
    )

    # Configure registration metrics
    metrics = method_metrics["Pre"]

    plot_labels, plot_scales, metric_labels = configure_metrics(
        method_metrics["FPFH+RANSAC+ICP"]
    )

    # Generate registration comparison plots
    plot_metrics(
        data=data,
        method_metrics=method_metrics,
        metrics=metrics,
        plot_labels=plot_labels,
        plot_scales=plot_scales,
        metric_labels=metric_labels,
        output_dir=results_dir,
        show_plots=show_plots
    )

    # Generate execution time comparison plot
    times_path = results_dir / "post_nicp_times.npz"

    plot_execution_times(
        data=data,
        method_metrics=method_metrics,
        times_path=times_path,
        output_dir=results_dir,
        show_plots=show_plots
    )



if __name__ == "__main__":
    main(
        results_dir=RESULTS_DIR,
        show_plots=False
    )