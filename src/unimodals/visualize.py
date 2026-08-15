import os
from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    auc,
)
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from .evaluate import _roc_curve_auc, _pr_curve_auc


def plot_train_val_metrics(
    train_accuracies, val_accuracies, train_losses, val_losses, dpi=300, output_dir=None
):
    plt.figure(figsize=(12, 6), dpi=dpi)

    plt.subplot(1, 2, 1)
    plt.plot(train_accuracies, label="Train Accuracy", color="mediumblue")
    plt.plot(val_accuracies, label="Validation Accuracy", color="darkorange")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.ylim([0, 1])
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(train_losses, label="Train Loss", color="mediumblue")
    plt.plot(val_losses, label="Validation Loss", color="darkorange")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.ylim([0, 2])
    plt.legend()

    plt.tight_layout()
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        save_path = os.path.join(
            output_dir,
            f"train_val_metrics.png",
        )
        plt.savefig(save_path)
        print(
            f"Training and validation metrics saved at {os.path.relpath(save_path, start=os.getcwd())}"
        )
    plt.show()


def plot_bootstrap_f1_distributions(
    results,
    experiment_names: dict = None,
    title=None,
    figsize=(14, 6),
    dpi=300,
    output_dir=None,
    orientation="horizontal",
):

    if experiment_names is None:
        experiment_names = [exp for exp in results.keys()]
    else:
        if not isinstance(experiment_names, dict):
            raise ValueError(
                "experiment_names must be a dictionary mapping experiment identifiers to names."
            )
        experiment_names = [experiment_names[exp] for exp in results.keys()]

    data = pd.DataFrame(
        {
            "exp": experiment_names,
            "mean_f1": [result["mean_f1"] for result in results.values()],
            "std_f1": [result["std_f1"] for result in results.values()],
        }
    )

    fig, ax1 = plt.subplots(figsize=figsize, dpi=dpi)

    if orientation == "horizontal":
        bars = ax1.barh(
            data["exp"],
            data["mean_f1"],
            xerr=data["std_f1"],
            capsize=5,
            color="#425751",
            edgecolor="black",
            height=0.6,
        )

        if title:
            ax1.set_title(title, fontsize=16)
        ax1.set_xlabel("F1 Score", fontsize=14)

        for i, bar in enumerate(bars):
            ax1.text(
                bar.get_width() + 0.01,
                bar.get_y() + bar.get_height(),
                f'{bar.get_width():.3f} ± {data["std_f1"].iloc[i]:.3f}',
                va="center",
                ha="left",
                fontsize=12,
                color="black",
            )

        for i, bar in enumerate(bars):
            ax1.errorbar(
                bar.get_width(),
                bar.get_y() + bar.get_height() / 2,
                xerr=data["std_f1"].iloc[i],
                fmt="o",
                color="black",
                capsize=10,
                ecolor="black",
                elinewidth=2,
                capthick=2,
            )

        ax1.grid(axis="x", linestyle="--", alpha=0.5)

    elif orientation == "vertical":
        bars = ax1.bar(
            data["exp"],
            data["mean_f1"],
            yerr=data["std_f1"],
            capsize=5,
            color="#425751",
            edgecolor="black",
            width=0.6,
        )

        if title:
            ax1.set_title(title, fontsize=16)
        ax1.set_ylabel("F1 Score", fontsize=14)

        for i, bar in enumerate(bars):
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + data["std_f1"].iloc[i] + 0.01,
                f'{bar.get_height():.3f} ± {data["std_f1"].iloc[i]:.3f}',
                va="bottom",
                ha="center",
                fontsize=12,
                color="black",
            )

        for i, bar in enumerate(bars):
            ax1.errorbar(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                yerr=data["std_f1"].iloc[i],
                fmt="o",
                color="black",
                capsize=10,
                ecolor="black",
                elinewidth=2,
                capthick=2,
            )

        ax1.grid(axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        save_path = os.path.join(output_dir, "bootstrap_f1_distributions.png")
        plt.savefig(save_path)
        print(
            f"Bootstrap F1 Distributions plot saved to {os.path.relpath(save_path, start=os.getcwd())}"
        )
    else:
        plt.show()


def plot_total_roc_curves(
    roc_results, 
    dpi=300, 
    output_dir=None, 
    figsize=(18, 12), 
    lw=2, 
    line_style='-', 
    diagonal_color="navy", 
    diagonal_lw=2, 
    diagonal_style="--", 
    title=None, 
    xlabel="False Positive Rate", 
    ylabel="True Positive Rate", 
    legend_loc="lower right"
):
    plt.figure(figsize=figsize, dpi=dpi)

    for fpr, tpr, auc_score, label, color, line_style in roc_results:
        plt.plot(
            fpr,
            tpr,
            color=color,
            lw=lw,
            label=f"{label} (AUC = {auc_score:.2f})",
            linestyle=line_style,
        )

    plt.plot([0, 1], [0, 1], color=diagonal_color, lw=diagonal_lw, linestyle=diagonal_style)

    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])

    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    if title is not None:
        plt.title(title)

    plt.legend(loc=legend_loc)

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        save_path = os.path.join(output_dir, "total_roc_curves.png")
        plt.savefig(save_path)
        print(
            f"Total Roc Curves plot saved to {os.path.relpath(save_path, start=os.getcwd())}"
        )
    else:
        plt.show()


def plot_total_probability_distribution(
    prob_scores, 
    exp_names, 
    dpi=300, 
    output_dir=None, 
    figsize=(23, 8), 
    bins=30, 
    colors=None, 
    hatches=None, 
    kde_color="black", 
    kde_lw=2, 
    kde_label="Density Line", 
    title=None, 
    xlabel="Probability Score", 
    ylabel="Density", 
    legend_loc="upper right"
):
    if colors is None:
        colors = [
            "#2a52be", "#d4af37", "#008080", "#708238", "#d2b48c", "#ff6347", 
            "#4682b4", "#32cd32", "#800080"
        ]
    if hatches is None:
        hatches = ["//", "O", "||", "--", "++", "xx", "oo", "OO", "**"]

    plt.figure(figsize=figsize, dpi=dpi)

    for i, (prob_score, exp_name) in enumerate(zip(prob_scores, exp_names)):
        counts, bin_edges = np.histogram(prob_score, bins=bins, density=True)
        plt.bar(
            bin_edges[:-1],
            counts,
            width=np.diff(bin_edges),
            align="edge",
            alpha=0.5,
            label=exp_name,
            color=colors[i % len(colors)],
            hatch=hatches[i % len(hatches)],
        )

    all_prob_scores = np.concatenate(prob_scores)
    sns.kdeplot(all_prob_scores, color=kde_color, lw=kde_lw, label=kde_label)
    if title is not None:
        plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend(loc=legend_loc)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        save_path = os.path.join(output_dir, "total_probs.png")
        plt.savefig(save_path)
        print(
            f"Total Probability plot saved to {os.path.relpath(save_path, start=os.getcwd())}"
        )
    else:
        plt.show()


class CrossValidationPlotter:
    FONT_SIZE = 24
    BAR_WIDTH = 0.18
    LEGEND_FONT_SIZE = 20
    YLIM_TOP = 1.15

    def __init__(
        self,
        results,
        metric_keys=None,
        figsize=(14, 10),
        dpi=300,
        title=None,
        legend=True,
        output_dir=None,
    ):
        self.results = results
        self.available_metrics = list(results.keys())[:5]
        
        if metric_keys:
            self.keys = [m for m in metric_keys if m in self.available_metrics]
            if not self.keys:
                raise ValueError(
                    f"{metric_keys} contains invalid metrics. "
                    f"Choose from {list(self.available_metrics)}. "
                    "Example: metric_keys=['f1_score', 'auroc']"
                )
        else:
            self.keys = list(self.available_metrics)
            
        self.metrics = [m.replace("_", "-").title() if m != "auroc" else "AUROC" for m in self.keys]
        self.title = title
        self.figsize = figsize
        self.dpi = dpi
        self.legend = legend
        self.output_dir = output_dir
        sns.set_context("notebook", font_scale=1.5, rc={"lines.linewidth": 2.5})

    def _set_axis_labels(self, ax):
        ax.set_ylabel("Score", fontsize=self.FONT_SIZE,)
        if self.title:
            ax.set_title(
                self.title,
                fontsize=self.FONT_SIZE,
                pad=20,
            )

    def _add_legend(self, ax):
        ax.legend(
            bbox_to_anchor=(1.0, 1.0),
            loc="upper right",
            borderaxespad=0.6,
            frameon=True,
            edgecolor="black",
            facecolor="white",
            framealpha=1.0,
            fontsize=self.LEGEND_FONT_SIZE,
            title_fontsize=self.LEGEND_FONT_SIZE,
            markerscale=1.2,
            ncol=2,
            columnspacing=1.2,
            handlelength=1.5,
        )

    def plot_cv_results(self):
        # metrics = ["Accuracy", "Precision", "Recall", "F1-Score"]
        # keys = ["accuracy", "precision", "recall", "f1_score"]
        metrics = self.metrics
        keys = self.keys
        
        colors = ["#d03535", "#eca31c", "#be9d63", "#516e5c", "#253a40"]
        hatches = ["|", "-", "x", "+", "*"]

        fig, ax = plt.subplots(figsize=self.figsize, dpi=self.dpi)
        x = np.arange(len(metrics))

        for i in range(len(self.results["accuracy"])):
            fold_values = [self.results[m][i] for m in keys]
            ax.bar(
                x + i * self.BAR_WIDTH,
                fold_values,
                self.BAR_WIDTH,
                label=f"Fold {i + 1}",
                color=colors[i],
                alpha=0.7,
                hatch=hatches[i],
            )

        for i, metric in enumerate(keys):
            mean_value = np.mean(self.results[metric])
            std_value = np.std(self.results[metric])

            for fold in range(len(self.results["accuracy"])):
                fold_xmin = x[i] + fold * self.BAR_WIDTH - (self.BAR_WIDTH / 2)
                fold_xmax = fold_xmin + self.BAR_WIDTH

                ax.hlines(
                    y=mean_value,
                    xmin=fold_xmin,
                    xmax=fold_xmax,
                    colors="black",
                    linestyles="dashed",
                    linewidth=2,
                )

                ax.fill_between(
                    [fold_xmin, fold_xmax],
                    [mean_value - std_value] * 2,
                    [mean_value + std_value] * 2,
                    color="none",
                    alpha=0.2,
                )

            ax.text(
                i + 0.3,
                mean_value + 0.02,
                f"μ = {mean_value:.3f}\nσ = {std_value:.3f}",
                ha="center",
                va="bottom",
                fontsize=24,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.8),
            )

        self._set_axis_labels(ax)
        ax.set_xticks(x + self.BAR_WIDTH * (len(self.results["accuracy"]) - 1) / 2)
        ax.set_xticklabels(metrics, fontsize=self.FONT_SIZE + 2)
        ax.tick_params(axis='y', labelsize=self.FONT_SIZE + 2)

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        ax.set_ylim(0.0, self.YLIM_TOP)
        ax.set_yticks(np.arange(0.0, 1.01, 0.2))
        ax.grid(True, linestyle="--", alpha=0.1, axis="y")

        if self.legend:
            self._add_legend(ax)
        
        plt.tight_layout()
        if self.output_dir:
            os.makedirs(self.output_dir, exist_ok=True)
            save_path = os.path.join(
                self.output_dir,
                f"cv_results.png",
            )
            plt.savefig(save_path)
            print(
                f"Cross Validation Results saved at {os.path.relpath(save_path, start=os.getcwd())}"
            )
        return fig


def plot_conf_matrix(
    y_true,
    y_pred,
    figsize=(8, 8),
    annot_fontsize=14,
    label_fontsize=8,
    axis_label_fontsize=12,
    cmap="Blues",
    dpi=300,
    output_dir=None,
):
    cm = confusion_matrix(y_true, y_pred)

    fig_cm = plt.figure(figsize=figsize, dpi=dpi)
    sns.heatmap(
        cm,
        annot=True,
        cmap=cmap,
        fmt="d",
        linecolor="black",
        linewidths=0.7,
        cbar=False,
        annot_kws={"size": annot_fontsize},
        xticklabels=[f"{i}" for i in range(cm.shape[1])],
        yticklabels=[f"{i}" for i in range(cm.shape[0])],
    )
    plt.xlabel("Predicted", fontsize=axis_label_fontsize)
    plt.ylabel("Actual", fontsize=axis_label_fontsize)


    plt.xticks(fontsize=label_fontsize, rotation=0)
    plt.yticks(fontsize=label_fontsize, rotation=0)

    if output_dir:
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        save_path_cm = os.path.join(output_dir, "confusion_matrix.png")
        plt.tight_layout()
        fig_cm.savefig(save_path_cm)
        print(
            f"Confusion Matrix saved to {os.path.relpath(save_path_cm, start=os.getcwd())}"
        )

    plt.show()


def plot_roc_curve(
    y_true,
    y_score,
    figsize=(12, 8),
    axis_label_fontsize=8,
    linewidth=2,
    legend_fontsize=10,
    color="blue",
    dpi=300,
    output_dir=None,
):
    roc_auc, fpr, tpr = _roc_curve_auc(y_true, y_score)

    fig_roc = plt.figure(figsize=figsize, dpi=dpi)
    plt.plot(
        fpr,
        tpr,
        lw=linewidth,
        color=color,
        label=f"LSTM ROC (AUC = {roc_auc:.2f})",
    )
    plt.plot([0, 1], [0, 1], color="gray", lw=linewidth, linestyle="--")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate", fontsize=axis_label_fontsize)
    plt.ylabel("True Positive Rate", fontsize=axis_label_fontsize)

    plt.legend(loc="best", fontsize=legend_fontsize)

    if output_dir:
        save_path_roc = os.path.join(output_dir, "roc_curve.png")
        fig_roc.savefig(save_path_roc)
        print(f"ROC Curve saved to {os.path.relpath(save_path_roc, start=os.getcwd())}")

    plt.show()


def plot_pr_curve(
    y_true,
    y_score,
    figsize=(12, 8),
    axis_label_fontsize=8,
    linewidth=2,
    legend_fontsize=10,
    color="blue",
    dpi=300,
    output_dir=None,
):
    pr_auc, precision, recall = _pr_curve_auc(y_true, y_score)

    fig_pr = plt.figure(figsize=figsize, dpi=dpi)
    plt.plot(
        recall,
        precision,
        lw=linewidth,
        color=color,
        label=f"Autism PR (PR Curve = {pr_auc:.2f})",
    )
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("Recall", fontsize=axis_label_fontsize)
    plt.ylabel("Precision", fontsize=axis_label_fontsize)

    plt.legend(loc="best", fontsize=legend_fontsize)

    if output_dir:
        save_path_pr = os.path.join(output_dir, "pr_curve.png")
        fig_pr.savefig(save_path_pr)
        print(f"PR Curve saved to {os.path.relpath(save_path_pr, start=os.getcwd())}")

    plt.show()


def plot_prob_distribution(
    y_true,
    y_score,
    threshold=0.5,
    figsize=(14, 6),
    axis_label_fontsize=12,
    tick_params_fontsize=12,
    legend_fontsize=12,
    linewidth=2,
    alpha=0.5,
    color_1="blue",
    color_2="green",
    density_color="skyblue",
    dpi=300,
    legend=True,  
    output_dir=None,
):
    fig_prob = plt.figure(figsize=figsize, dpi=dpi)
    plt.hist(
        y_score[y_true == 1],
        bins=30,
        color=color_1,
        alpha=alpha,
        density=True,
        label="Autism Probabilities",
    )
    plt.hist(
        y_score[y_true == 0],
        bins=30,
        color=color_2,
        alpha=alpha,
        density=True,
        label="Neurotypical Probabilities",
    )

    sns.kdeplot(
        y_score,
        fill=True,
        color=density_color,
        lw=linewidth,
        label="Density",
        alpha=alpha,
    )

    plt.axvline(
        x=threshold, color="red", linestyle="--", label=f"Threshold = {threshold:.3f}"
    )

    plt.xlim(
        max(y_score.min() - 0.005, 0), min(y_score.max() + 0.005, 1)
    )
    plt.xlabel("Probability", fontsize=axis_label_fontsize)
    plt.ylabel("Density", fontsize=axis_label_fontsize)
    plt.tick_params(axis="both", labelsize=tick_params_fontsize)
    
    if legend:
        plt.legend(loc="best", fontsize=legend_fontsize)

    if output_dir:
        save_path_prob = os.path.join(output_dir, "probability_distribution.png")
        fig_prob.savefig(save_path_prob)
        print(
            f"Probability Distribution saved to {os.path.relpath(save_path_prob, start=os.getcwd())}"
        )

    plt.show()


def class_counts(y_true):
    _class_counts = np.unique(y_true, return_counts=True)
    count_dict = dict(zip(_class_counts[0], _class_counts[1]))
    print(f"Class 0 count: {count_dict.get(0, 0)}")
    print(f"Class 1 count: {count_dict.get(1, 0)}")
    return count_dict


def plot_roc_with_thresholds(
    y_true,
    y_scores,
    figsize=(8, 6),
    axis_label_fontsize=8,
    linewidth=2,
    legend_fontsize=10,
    dpi=300,
    output_dir=None,
    save_name=None,
    marker_size=100,
    gmean_marker_color="blue",
    youden_marker_color="green",
    gmean_marker_style="s",
    youden_marker_style="^"
):
    """
    Plot ROC curve with thresholds for G-mean and Youden's Index.

    G-mean formula:
    G-mean = sqrt(TPR * (1 - FPR))

    Youden's Index formula:
    Youden's Index = TPR - FPR

    Args:
    y_true: Actual binary labels.
    y_scores: Predicted probabilities.

    Returns:
    gmeans_threshold: Optimal threshold based on G-mean.
    youden_threshold: Optimal threshold based on Youden's Index.
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)

    gmeans = np.sqrt(tpr * (1 - fpr))
    gmeans_threshold = thresholds[np.argmax(gmeans)]
    gmeans_value = gmeans[np.argmax(gmeans)]

    youden_index = tpr - fpr
    youden_threshold = thresholds[np.argmax(youden_index)]
    youden_value = youden_index[np.argmax(youden_index)]

    plt.figure(figsize=figsize, dpi=dpi)
    plt.plot(fpr, tpr, marker=".", lw=linewidth, label=f"LSTM (AUC = {roc_auc:.2f})")

    plt.scatter(
        fpr[np.argmax(gmeans)],
        tpr[np.argmax(gmeans)],
        marker=gmean_marker_style,
        color=gmean_marker_color,
        s=marker_size,
        label=f"G-Mean Threshold ({gmeans_threshold:.3f}, G-Mean={gmeans_value:.3f})",
    )

    plt.scatter(
        fpr[np.argmax(youden_index)],
        tpr[np.argmax(youden_index)],
        marker=youden_marker_style,
        color=youden_marker_color,
        s=marker_size,
        label=f"Youden Index Threshold ({youden_threshold:.3f}, Youden={youden_value:.3f})",
    )

    plt.plot([0, 1], [0, 1], linestyle="--", label="No Skill")
    plt.xlabel("FPR", fontsize=axis_label_fontsize)
    plt.ylabel("TPR", fontsize=axis_label_fontsize)

    plt.legend(loc="best", fontsize=legend_fontsize)

    if output_dir:
        if save_name is not None:
            plt.savefig(os.path.join(output_dir, save_name))
        else:
            plt.savefig(os.path.join(output_dir, "optimal_threshold.png"))
    plt.show()

    return gmeans_threshold, youden_threshold
