import os
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import seaborn as sns
from collections import defaultdict
from typing import Dict, List, Optional, Tuple, Union
from pathlib import Path
import networkx as nx

plt.rcParams.update({
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "legend.fontsize": 10,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
})


def plot_radar_chart(
    metrics: Dict[str, Dict[str, float]],
    categories: List[str],
    save_path: Union[str, Path] = "figs/radar_performance.pdf",
    title: str = "Multi-Dimensional Performance Evaluation",
):
    """Radar chart comparing multiple methods across dimensions (Fig. 5 in paper).

    Args:
        metrics: {method_name: {category: value}}
        categories: ordered list of dimension names
        save_path: output file path (PDF/SVG/PNG)
    """
    n_dims = len(categories)
    angles = np.linspace(0, 2 * np.pi, n_dims, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    colors = sns.color_palette("muted", n_colors=len(metrics))

    for idx, (method, scores) in enumerate(metrics.items()):
        values = [scores.get(cat, 0) for cat in categories]
        values += values[:1]
        ax.fill(angles, values, alpha=0.1, color=colors[idx])
        ax.plot(angles, values, "o-", linewidth=2, color=colors[idx], label=method)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=11)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"], fontsize=9)
    ax.set_title(title, pad=25, fontsize=14, fontweight="bold")
    ax.legend(loc="upper right", bbox_to_anchor=(1.25, 1.1), fontsize=10)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_error_taxonomy(
    configs: List[str],
    error_types: List[str],
    error_data: np.ndarray,
    save_path: Union[str, Path] = "figs/error_taxonomy.pdf",
    title: str = "Error Taxonomy Across Ablation Configurations",
):
    """Stacked bar chart showing error distribution across configurations (Fig. 6).

    Args:
        configs: configuration labels (x-axis)
        error_types: error category labels (legend)
        error_data: shape (len(configs), len(error_types)), values in [0, 100]
        save_path: output file path
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(configs))
    width = 0.6
    colors = sns.color_palette("Set2", n_colors=len(error_types))
    bottom = np.zeros(len(configs))

    bars = []
    for i in range(len(error_types)):
        bar = ax.bar(x, error_data[:, i], width, bottom=bottom, color=colors[i], edgecolor="white", linewidth=0.5)
        bars.append(bar)
        bottom += error_data[:, i]

    ax.set_xlabel("Configuration", fontsize=12)
    ax.set_ylabel("Error Proportion (%)", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(configs, rotation=15, ha="right", fontsize=10)
    ax.legend(bars, error_types, loc="upper right", fontsize=10)
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.3)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_caalm_sensitivity(
    alpha_values: List[float],
    temporal_faithfulness: List[float],
    language_fluency: List[float],
    save_path: Union[str, Path] = "figs/caalm_sensitivity.pdf",
    title: str = "Impact of Maximum Masking Strength on Temporal Faithfulness and Fluency",
):
    """Dual-axis plot showing CAALM sensitivity (Fig. 7).

    Args:
        alpha_values: list of alpha_max values
        temporal_faithfulness: TF1 scores corresponding to each alpha
        language_fluency: fluency scores corresponding to each alpha
        save_path: output file path
    """
    fig, ax1 = plt.subplots(figsize=(8, 5))

    color1 = "#2E86AB"
    ax1.plot(alpha_values, temporal_faithfulness, "o-", color=color1, linewidth=2.5, markersize=7, label="Temporal Faithfulness")
    ax1.set_xlabel(r"Maximum Masking Strength $\alpha_{max}$", fontsize=12)
    ax1.set_ylabel("Temporal Faithfulness (TF1)", fontsize=12, color=color1)
    ax1.tick_params(axis="y", colors=color1)
    ax1.set_ylim(0, 100)

    ax2 = ax1.twinx()
    color2 = "#A23B72"
    ax2.plot(alpha_values, language_fluency, "s--", color=color2, linewidth=2.5, markersize=7, label="Language Fluency")
    ax2.set_ylabel("Language Fluency (F1)", fontsize=12, color=color2)
    ax2.tick_params(axis="y", colors=color2)
    ax2.set_ylim(0, 100)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower left", fontsize=10)

    ax1.axvline(x=0.45, color="gray", linestyle=":", alpha=0.7, label=r"Optimal $\alpha_{max}=0.45$")
    ax1.set_title(title, fontsize=12, fontweight="bold")
    ax1.grid(alpha=0.3)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_tdcr_decay_analysis(
    decay_rates: List[float],
    semantic_scores: List[float],
    temporal_scores: List[float],
    combined_scores: List[float],
    save_path: Union[str, Path] = "figs/tdcr_decay.pdf",
    title: str = "Effect of Decay Parameter on Semantic Relevance and Temporal Accuracy",
):
    """Line plot showing TDCR decay parameter trade-off (Fig. 8).

    Args:
        decay_rates: list of lambda values
        semantic_scores: semantic relevance at each lambda
        temporal_scores: temporal accuracy at each lambda
        combined_scores: combined metric at each lambda
        save_path: output file path
    """
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(decay_rates, semantic_scores, "o-", color="#2E86AB", linewidth=2.5, markersize=6, label="Semantic Relevance")
    ax.plot(decay_rates, temporal_scores, "s--", color="#A23B72", linewidth=2.5, markersize=6, label="Temporal Accuracy")
    ax.plot(decay_rates, combined_scores, "D-.", color="#3D5A80", linewidth=2.5, markersize=6, label="Combined (t-nDCG)")

    optimal_idx = np.argmax(combined_scores)
    ax.axvline(x=decay_rates[optimal_idx], color="gray", linestyle=":", alpha=0.7)
    ax.annotate(
        rf"Optimal $\lambda={decay_rates[optimal_idx]:.2f}$",
        xy=(decay_rates[optimal_idx], combined_scores[optimal_idx]),
        xytext=(decay_rates[optimal_idx] + 0.15, combined_scores[optimal_idx] - 8),
        fontsize=10,
        ha="left",
        arrowprops=dict(arrowstyle="->", color="gray", lw=1.5),
    )

    ax.set_xlabel(r"Decay Rate $\lambda$", fontsize=12)
    ax.set_ylabel("Score (%)", fontsize=12)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.legend(fontsize=10, loc="upper right")
    ax.grid(alpha=0.3)
    ax.set_ylim(0, 100)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_performance_comparison(
    results: Dict[str, Dict[str, float]],
    metric: str = "EM",
    save_path: Union[str, Path] = "figs/performance_comparison.pdf",
    title: str = "Exact Match Accuracy Across Benchmarks",
):
    """Grouped bar chart comparing methods across datasets.

    Args:
        results: {method: {dataset: score}}
        metric: metric name for labeling
        save_path: output file path
        title: chart title
    """
    datasets = list(list(results.values())[0].keys())
    methods = list(results.keys())

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(datasets))
    n_methods = len(methods)
    width = 0.8 / n_methods
    colors = sns.color_palette("muted", n_colors=n_methods)

    for i, method in enumerate(methods):
        values = [results[method][ds] for ds in datasets]
        bars = ax.bar(x + i * width - 0.4 + width / 2, values, width, label=method, color=colors[i], edgecolor="white", linewidth=0.5)
        for bar, v in zip(bars, values):
            if v > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5, f"{v:.1f}", ha="center", va="bottom", fontsize=8)

    ax.set_xlabel("Dataset", fontsize=12)
    ax.set_ylabel(f"{metric} (%)", fontsize=12)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(datasets, fontsize=11)
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim(0, 105)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_calibration_metrics(
    calibration_data: Dict[str, Dict[str, float]],
    save_path: Union[str, Path] = "figs/calibration_metrics.pdf",
    title: str = "Probabilistic Calibration Comparison of Decoding Interventions",
):
    """Grouped bar chart for ECE and Brier Score across decoding methods (Table 3 visual).

    Args:
        calibration_data: {method: {"ECE": value, "Brier Score": value}}
        save_path: output file path
    """
    methods = list(calibration_data.keys())
    metrics_list = ["ECE", "Brier Score"]

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    colors = sns.color_palette("muted", n_colors=len(methods))

    for idx, metric_name in enumerate(metrics_list):
        ax = axes[idx]
        values = [calibration_data[m][metric_name] for m in methods]
        bars = ax.bar(range(len(methods)), values, color=colors, edgecolor="white", linewidth=0.5, width=0.6)
        for bar, v in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.001, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels(methods, rotation=15, ha="right", fontsize=9)
        ax.set_title(metric_name, fontsize=12, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
        if metric_name == "ECE":
            ax.set_ylabel("Expected Calibration Error ↓", fontsize=11)
        else:
            ax.set_ylabel("Brier Score ↓", fontsize=11)

    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_ablation_study(
    ablation_results: Dict[str, Dict[str, float]],
    save_path: Union[str, Path] = "figs/ablation_study.pdf",
    title: str = "Ablation Study: Component Contribution Analysis",
):
    """Horizontal bar chart showing ablation results.

    Args:
        ablation_results: {configuration: {"EM": val, "RCR": val, "Background": val}}
        save_path: output file path
    """
    configs = list(ablation_results.keys())
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    metrics = ["EM", "RCR", "Background"]
    colors = ["#2E86AB", "#E07A5F", "#81B29A"]
    labels = ["Exact Match ↑", "Retraction Citation Rate ↓", "Background Knowledge Retention ↑"]

    for idx, (metric, color, label) in enumerate(zip(metrics, colors, labels)):
        ax = axes[idx]
        values = [ablation_results[c][metric] for c in configs]
        bars = ax.barh(range(len(configs)), values, color=color, edgecolor="white", height=0.6)
        for bar, v in zip(bars, values):
            ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2, f"{v:.1f}", va="center", fontsize=9)
        ax.set_yticks(range(len(configs)))
        ax.set_yticklabels(configs, fontsize=9)
        ax.set_title(label, fontsize=11, fontweight="bold")
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.3)

    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_time_decay_function(
    lambda_values: List[float] = None,
    max_days: int = 3650,
    save_path: Union[str, Path] = "figs/time_decay_function.pdf",
    title: str = "Exponential Time-Decay Function w(t) = exp(-λ · Δt)",
):
    """Plot the exponential decay function used in TDCR.

    Args:
        lambda_values: list of lambda values to plot
        max_days: maximum time difference in days
        save_path: output file path
    """
    if lambda_values is None:
        lambda_values = [0.01, 0.05, 0.1, 0.2, 0.5]

    days = np.linspace(0, max_days, 500)
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = sns.color_palette("viridis", n_colors=len(lambda_values))

    for lmbda, color in zip(lambda_values, colors):
        weights = np.exp(-lmbda * days)
        ax.plot(days / 365, weights, linewidth=2, color=color, label=rf"$\lambda = {lmbda}$")

    ax.set_xlabel("Time Difference (years)", fontsize=12)
    ax.set_ylabel("Decay Weight w(Δt)", fontsize=12)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.legend(fontsize=10, title=r"Decay Rate $\lambda$")
    ax.grid(alpha=0.3)
    ax.set_xlim(0, max_days / 365)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_tkeg_graph_visualization(
    graph: nx.DiGraph,
    save_path: Union[str, Path] = "figs/tkeg_graph.pdf",
    title: str = "Temporal Knowledge Evolution Graph (TKEG)",
    max_nodes: int = 50,
):
    """Visualize a sample TKEG graph showing temporal supersession edges.

    Args:
        graph: NetworkX directed graph with timestamp and weight attributes
        save_path: output file path
        title: chart title
        max_nodes: maximum nodes to display
    """
    if graph.number_of_nodes() == 0:
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.text(0.5, 0.5, "TKEG graph is empty.\nInsert documents to build the graph.", ha="center", va="center", fontsize=14, transform=ax.transAxes)
        ax.set_title(title, fontsize=13, fontweight="bold")
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
        plt.close(fig)
        return

    nodes_to_show = list(graph.nodes())[:max_nodes]
    subgraph = graph.subgraph(nodes_to_show)

    fig, ax = plt.subplots(figsize=(10, 8))

    pos = nx.spring_layout(subgraph, k=2, iterations=50, seed=42)

    timestamps = []
    for n in nodes_to_show:
        ts = subgraph.nodes[n].get("timestamp", "static")
        timestamps.append(ts)

    unique_ts = sorted(set(t for t in timestamps if t != "static"))
    ts_to_color = {ts: i / max(len(unique_ts), 1) for i, ts in enumerate(unique_ts)}
    ts_to_color["static"] = 0.5

    node_colors = [ts_to_color.get(ts, 0.5) for ts in timestamps]
    node_sizes = []
    for n in nodes_to_show:
        deg = subgraph.degree(n)
        node_sizes.append(max(300, deg * 100))

    nx.draw_networkx_nodes(subgraph, pos, ax=ax, node_size=node_sizes, node_color=node_colors, cmap=plt.cm.viridis, alpha=0.85, edgecolors="black", linewidths=0.5)

    edges = subgraph.edges()
    if edges:
        edge_weights = []
        for u, v in edges:
            w = subgraph.edges[u, v].get("weight", 0.5)
            edge_weights.append(w * 3)
        nx.draw_networkx_edges(subgraph, pos, ax=ax, width=edge_weights, alpha=0.5, edge_color="#555555", arrows=True, arrowsize=15, arrowstyle="->", connectionstyle="arc3,rad=0.1")

    labels = {}
    for n in nodes_to_show:
        ts = subgraph.nodes[n].get("timestamp", "")
        label = str(n)[:12]
        labels[n] = f"{label}\n({ts})" if ts else label

    nx.draw_networkx_labels(subgraph, pos, ax=ax, labels=labels, font_size=7)

    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.axis("off")

    sm = plt.cm.ScalarMappable(cmap=plt.cm.viridis, norm=plt.Normalize(0, 1))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, shrink=0.8)
    cbar.set_label("Normalized Timestamp", fontsize=10)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_retraction_citation_rate(
    methods: List[str],
    datasets: List[str],
    rcr_data: np.ndarray,
    save_path: Union[str, Path] = "figs/retraction_citation_rate.pdf",
    title: str = "Retraction Citation Rate Across Methods and Datasets",
):
    """Heatmap showing retraction citation rates.

    Args:
        methods: method labels (rows)
        datasets: dataset labels (columns)
        rcr_data: shape (len(methods), len(datasets)) matrix of RCR values
        save_path: output file path
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(rcr_data, cmap="RdYlGn_r", aspect="auto", vmin=0, vmax=35)

    ax.set_xticks(range(len(datasets)))
    ax.set_yticks(range(len(methods)))
    ax.set_xticklabels(datasets, fontsize=10)
    ax.set_yticklabels(methods, fontsize=9)

    for i in range(len(methods)):
        for j in range(len(datasets)):
            val = rcr_data[i, j]
            ax.text(j, i, f"{val:.1f}%", ha="center", va="center", fontsize=9, color="black" if val > 15 else "white" if val < 8 else "black")

    ax.set_xlabel("Dataset", fontsize=12)
    ax.set_ylabel("Method", fontsize=12)
    ax.set_title(title, fontsize=13, fontweight="bold")
    fig.colorbar(im, ax=ax, label="Retraction Citation Rate (%)", shrink=0.8)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_masking_granularity_comparison(
    granularity_levels: List[str],
    f1_scores: List[float],
    rcr_rates: List[float],
    save_path: Union[str, Path] = "figs/masking_granularity.pdf",
    title: str = "Impact of Logit Masking Granularity on Accuracy and Retraction Rate",
):
    """Dual-axis bar chart comparing different masking granularities (Table 4 visual).

    Args:
        granularity_levels: ['Phrase-level', 'Token-level', 'Word-level']
        f1_scores: F1 scores for each level
        rcr_rates: RCR% for each level
        save_path: output file path
    """
    fig, ax1 = plt.subplots(figsize=(8, 5))
    x = np.arange(len(granularity_levels))
    width = 0.35

    bars1 = ax1.bar(x - width / 2, f1_scores, width, color="#2E86AB", edgecolor="white", label="F1 Score")
    ax1.set_ylabel("F1 Score ↑", fontsize=12, color="#2E86AB")
    ax1.tick_params(axis="y", colors="#2E86AB")
    for bar, v in zip(bars1, f1_scores):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5, f"{v:.1f}", ha="center", va="bottom", fontsize=10, color="#2E86AB")

    ax2 = ax1.twinx()
    bars2 = ax2.bar(x + width / 2, rcr_rates, width, color="#E07A5F", edgecolor="white", label="RCR%")
    ax2.set_ylabel("Retraction Citation Rate % ↓", fontsize=12, color="#E07A5F")
    ax2.tick_params(axis="y", colors="#E07A5F")
    for bar, v in zip(bars2, rcr_rates):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1, f"{v:.1f}", ha="center", va="bottom", fontsize=10, color="#E07A5F")

    ax1.set_xticks(x)
    ax1.set_xticklabels(granularity_levels, fontsize=11)
    ax1.set_title(title, fontsize=12, fontweight="bold")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=10)
    ax1.grid(axis="y", alpha=0.3)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_caalm_mask_effect(
    vocab_size: int = 100,
    save_path: Union[str, Path] = "figs/caalm_mask_effect.pdf",
    title: str = "Confidence-Aware Adaptive Logit Masking (CAALM) Effect",
):
    """Illustrate the effect of CAALM on logit distributions before and after masking.

    Args:
        vocab_size: size of vocabulary subset to visualize
        save_path: output file path
    """
    np.random.seed(42)
    raw_logits = np.random.randn(vocab_size) * 2 + 1
    obsolete_indices = np.random.choice(vocab_size, size=10, replace=False)
    p_nli_values = np.random.uniform(0.6, 0.95, size=len(obsolete_indices))

    alpha_max = 0.45
    beta = 0.5
    masked_logits = raw_logits.copy()
    for idx, p_nli in zip(obsolete_indices, p_nli_values):
        alpha = min(beta * p_nli, alpha_max)
        masked_logits[idx] *= 1.0 - alpha

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    x = np.arange(vocab_size)
    ax1.bar(x, raw_logits, color="#2E86AB", alpha=0.7, width=0.8)
    ax1.scatter(obsolete_indices, raw_logits[obsolete_indices], color="#E07A5F", s=40, zorder=5, label="Obsolete Tokens", edgecolors="black")
    ax1.set_title("Before CAALM Masking", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Token Index", fontsize=10)
    ax1.set_ylabel("Raw Logit Value", fontsize=10)
    ax1.legend(fontsize=9)
    ax1.set_xlim(-1, vocab_size)

    ax2.bar(x, masked_logits, color="#81B29A", alpha=0.7, width=0.8)
    ax2.scatter(obsolete_indices, masked_logits[obsolete_indices], color="#E07A5F", s=40, zorder=5, label="Suppressed Tokens", edgecolors="black")
    ax2.set_title("After CAALM Masking", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Token Index", fontsize=10)
    ax2.set_ylabel("Masked Logit Value", fontsize=10)
    ax2.legend(fontsize=9)
    ax2.set_xlim(-1, vocab_size)

    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_streaming_throughput(
    update_rates: List[int],
    standard_accuracy: List[float],
    dyrag_accuracy: List[float],
    save_path: Union[str, Path] = "figs/streaming_throughput.pdf",
    title: str = "Streaming Verification: Accuracy Under Continuous Document Updates",
):
    """Line plot showing accuracy under varying document update frequencies.

    Args:
        update_rates: documents per minute
        standard_accuracy: Standard RAG accuracy at each rate
        dyrag_accuracy: DyRAG accuracy at each rate
        save_path: output file path
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(update_rates, standard_accuracy, "s--", color="#E07A5F", linewidth=2, markersize=6, label="Standard RAG")
    ax.plot(update_rates, dyrag_accuracy, "o-", color="#2E86AB", linewidth=2.5, markersize=7, label="DyRAG (Ours)")
    ax.fill_between(update_rates, standard_accuracy, dyrag_accuracy, alpha=0.15, color="#2E86AB", label="Improvement")

    ax.set_xlabel("Document Update Rate (docs/min)", fontsize=12)
    ax.set_ylabel("Accuracy (%)", fontsize=12)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    ax.set_xscale("log")

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_architecture_diagram(
    save_path: Union[str, Path] = "figs/architecture_diagram.pdf",
    title: str = "DyRAG Framework Architecture",
):
    """Generate a publication-quality architecture diagram for the DyRAG framework (Fig. 2).

    This creates a structured box-and-arrow diagram showing:
    - Offline pipeline: TKEG construction, Async NLI, Obsolete Cache
    - Online pipeline: Query → Dense Retriever → TDCR → CAALM → LLM
    """
    fig, ax = plt.subplots(1, 1, figsize=(14, 8))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8)
    ax.axis("off")

    box_style = dict(boxstyle="round,pad=0.4", facecolor="#EBF5FB", edgecolor="#2E86AB", linewidth=2)
    box_style_accent = dict(boxstyle="round,pad=0.4", facecolor="#FDF2E9", edgecolor="#E07A5F", linewidth=2)
    box_style_dyrag = dict(boxstyle="round,pad=0.4", facecolor="#E8F8F5", edgecolor="#1ABC9C", linewidth=2.5)

    # Offline Pipeline (top)
    ax.text(7, 7.5, "Offline Epistemic Pipeline", fontsize=13, fontweight="bold", ha="center", va="center")

    # Document Ingestion
    ax.text(1.5, 6.5, "Document\nIngestion", fontsize=10, ha="center", va="center", bbox=box_style)

    # TKEG
    ax.text(4.5, 6.5, "TKEG\nTemporal Knowledge\nEvolution Graph", fontsize=9, ha="center", va="center", bbox=box_style_dyrag)

    # Async NLI
    ax.text(8, 6.5, "Async NLI\nContradiction\nDetection", fontsize=9, ha="center", va="center", bbox=box_style_accent)

    # Obsolete Cache
    ax.text(11.5, 6.5, "Obsolete Entity\nCache (V_obs)", fontsize=9, ha="center", va="center", bbox=box_style_accent)

    # Arrows between offline components
    ax.annotate("", xy=(3, 6.5), xytext=(1.5, 6.5), arrowprops=dict(arrowstyle="->", color="#2E86AB", lw=2))
    ax.annotate("", xy=(6.5, 6.5), xytext=(4.5, 6.5), arrowprops=dict(arrowstyle="->", color="#2E86AB", lw=2))
    ax.annotate("", xy=(10, 6.5), xytext=(8, 6.5), arrowprops=dict(arrowstyle="->", color="#E07A5F", lw=2))

    # Divider
    ax.plot([0, 14], [5.3, 5.3], color="#BDC3C7", linewidth=1.5, linestyle="--")
    ax.text(13.5, 5.1, "Decoupled Boundary", fontsize=8, color="#7F8C8D", ha="right", va="top")

    # Online Pipeline (bottom)
    ax.text(7, 4.8, "Online Inference Pipeline", fontsize=13, fontweight="bold", ha="center", va="center")

    # Query
    ax.text(1, 3.5, "User\nQuery", fontsize=10, ha="center", va="center", bbox=box_style)

    # Dense Retriever
    ax.text(3.5, 3.5, "Dense\nRetriever", fontsize=10, ha="center", va="center", bbox=box_style)

    # TDCR
    ax.text(6.5, 3.5, "TDCR\nTime-Decayed\nContrastive Reranking", fontsize=9, ha="center", va="center", bbox=box_style_dyrag)

    # CAALM
    ax.text(10, 3.5, "CAALM\nAdaptive Logit\nMasking", fontsize=9, ha="center", va="center", bbox=box_style_dyrag)

    # LLM
    ax.text(12.5, 3.5, "LLM\nGenerator", fontsize=10, ha="center", va="center", bbox=box_style)

    # Output
    ax.text(12.5, 1.5, "Temporally\nGrounded\nResponse", fontsize=10, ha="center", va="center", bbox=dict(boxstyle="round,pad=0.4", facecolor="#F0FFF0", edgecolor="#27AE60", linewidth=2))

    # Arrows between online components
    ax.annotate("", xy=(2.2, 3.5), xytext=(1, 3.5), arrowprops=dict(arrowstyle="->", color="#2E86AB", lw=2))
    ax.annotate("", xy=(5, 3.5), xytext=(3.5, 3.5), arrowprops=dict(arrowstyle="->", color="#2E86AB", lw=2))
    ax.annotate("", xy=(8.5, 3.5), xytext=(6.5, 3.5), arrowprops=dict(arrowstyle="->", color="#1ABC9C", lw=2.5))
    ax.annotate("", xy=(11.5, 3.5), xytext=(10, 3.5), arrowprops=dict(arrowstyle="->", color="#1ABC9C", lw=2.5))

    # Arrow from LLM to Output
    ax.annotate("", xy=(12.5, 2.5), xytext=(12.5, 3), arrowprops=dict(arrowstyle="->", color="#27AE60", lw=2))

    # Connection arrow from cache to CAALM
    ax.annotate("", xy=(10, 5.3), xytext=(11.5, 5.3), arrowprops=dict(arrowstyle="->", color="#E07A5F", lw=1.5, linestyle="dotted"))
    ax.annotate("", xy=(10, 4.5), xytext=(10, 5.3), arrowprops=dict(arrowstyle="->", color="#E07A5F", lw=1.5, linestyle="dotted"))
    ax.text(10.8, 5.5, "V_obs", fontsize=8, color="#E07A5F", ha="center")

    # Dual-shield bracket
    ax.plot([5.5, 5.5], [2.5, 4.5], color="#1ABC9C", linewidth=2)
    ax.plot([11, 11], [2.5, 4.5], color="#1ABC9C", linewidth=2)
    ax.plot([5.5, 6], [4.5, 4.5], color="#1ABC9C", linewidth=2)
    ax.plot([11, 10.5], [4.5, 4.5], color="#1ABC9C", linewidth=2)
    ax.plot([5.5, 6], [2.5, 2.5], color="#1ABC9C", linewidth=2)
    ax.plot([11, 10.5], [2.5, 2.5], color="#1ABC9C", linewidth=2)
    ax.text(8.25, 2.2, "Dual-Shield Intervention", fontsize=10, fontweight="bold", ha="center", color="#1ABC9C")

    # Graph traversal to TKEG (online uses TKEG)
    ax.annotate("", xy=(4.5, 4.6), xytext=(4.5, 5.3), arrowprops=dict(arrowstyle="->", color="#2E86AB", lw=1.5, linestyle="dotted"))
    ax.text(4.5, 4.4, "Graph Traversal", fontsize=8, color="#2E86AB", ha="center")

    ax.set_title(title, fontsize=14, fontweight="bold", pad=10)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_aee(
    save_path: Union[str, Path] = "figs/aee.pdf",
    title: str = "Asynchronous Epistemic Evaluation Lifecycle",
):
    """Generate the AEE lifecycle diagram (Fig. 3 in paper).

    Shows the decoupled offline pipeline: document ingestion triggers
    async NLI evaluation against historical nodes, which instantiates
    supersession edges in TKEG and caches obsolete entity vocabularies.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 7)
    ax.axis("off")

    box_in = dict(boxstyle="round,pad=0.4", facecolor="#EBF5FB", edgecolor="#2E86AB", linewidth=2)
    box_nli = dict(boxstyle="round,pad=0.4", facecolor="#FDF2E9", edgecolor="#E07A5F", linewidth=2)
    box_tkeg = dict(boxstyle="round,pad=0.4", facecolor="#E8F8F5", edgecolor="#1ABC9C", linewidth=2)
    box_cache = dict(boxstyle="round,pad=0.4", facecolor="#F5EEF8", edgecolor="#8E44AD", linewidth=2)

    ax.text(1.5, 6.2, "New Document\nIngestion", fontsize=10, ha="center", va="center", bbox=box_in)
    ax.text(4.8, 6.2, "Async NLI\nEngine", fontsize=10, ha="center", va="center", bbox=box_nli)
    ax.text(8.0, 6.2, "TKEG\nUpdate", fontsize=10, ha="center", va="center", bbox=box_tkeg)
    ax.text(10.5, 6.2, "V_obs\nCache", fontsize=10, ha="center", va="center", bbox=box_cache)

    ax.annotate("", xy=(3.2, 6.2), xytext=(2.3, 6.2), arrowprops=dict(arrowstyle="->", color="#2E86AB", lw=2))
    ax.annotate("", xy=(6.4, 6.2), xytext=(5.4, 6.2), arrowprops=dict(arrowstyle="->", color="#E07A5F", lw=2))
    ax.annotate("", xy=(9.2, 6.2), xytext=(8.5, 6.2), arrowprops=dict(arrowstyle="->", color="#1ABC9C", lw=2))

    ax.plot([0.5, 11.5], [5.0, 5.0], color="#BDC3C7", linewidth=1, linestyle="--")
    ax.text(11.3, 4.8, "Offline Pipeline", fontsize=8, color="#7F8C8D", ha="right")

    steps = [
        ("1. Fetch top-k\nhistorical nodes", 1.5, 3.5, "#2E86AB"),
        ("2. NLI pair\n-evaluation", 4.8, 3.5, "#E07A5F"),
        ("3. Instantiate\nsupersession edge", 8.0, 3.5, "#1ABC9C"),
        ("4. Map obsolete\nentities to V_obs", 10.5, 3.5, "#8E44AD"),
    ]
    for label, x, y, color in steps:
        ax.text(x, y, label, fontsize=9, ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=color, linewidth=1.5))
        ax.plot([x, x], [y + 0.5, y + 0.85], color=color, linewidth=1.5)

    ax.plot([0.5, 11.5], [2.2, 2.2], color="#BDC3C7", linewidth=1, linestyle="--")
    ax.text(11.3, 2.0, "Zero-Latency Inference", fontsize=8, color="#7F8C8D", ha="right")

    ax.text(3.0, 1.0, "Contradiction\ndetected", fontsize=9, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#FDEDEC", edgecolor="#E74C3C", linewidth=1.5))
    ax.text(6.5, 1.0, "Edge weight\nw = P_NLI", fontsize=9, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#E8F8F5", edgecolor="#1ABC9C", linewidth=1.5))
    ax.text(9.5, 1.0, "Token indices\ncached with P_NLI", fontsize=9, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#F5EEF8", edgecolor="#8E44AD", linewidth=1.5))

    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_alm(
    save_path: Union[str, Path] = "figs/alm.pdf",
    title: str = "Confidence-Aware Adaptive Logit Masking (CAALM)",
):
    """Generate the ALM schematic (Fig. 4 in paper).

    Shows how CAALM applies NLI-informed smooth penalties to obsolete
    entity logits while preserving valid tokens.
    """
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))

    token_ids = list(range(1, 21))
    raw_logits = np.array([
        2.1, 0.8, 1.5, -0.3, 0.2,
        3.2, 1.1, 0.5, -1.2, 0.7,
        1.8, 2.5, 0.9, -0.6, 1.3,
        0.4, 1.7, 2.0, 0.6, -0.8,
    ], dtype=float)
    obsolete_mask = np.array([0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0])
    p_nli_vals = np.array([0.0, 0.0, 0.0, 0.82, 0.0, 0.0, 0.75, 0.0, 0.0, 0.0,
                           0.91, 0.0, 0.0, 0.0, 0.68, 0.0, 0.0, 0.78, 0.0, 0.0])

    beta = 0.5
    alpha_max = 0.45
    masked_logits = raw_logits.copy()
    for i in range(len(token_ids)):
        if obsolete_mask[i]:
            alpha = min(beta * p_nli_vals[i], alpha_max)
            masked_logits[i] *= (1.0 - alpha)

    colors_raw = ["#2E86AB" if not obsolete_mask[i] else "#E07A5F" for i in range(len(token_ids))]

    axes[0].bar(token_ids, raw_logits, color=colors_raw, edgecolor="white", width=0.7)
    for i, (x, y) in enumerate(zip(token_ids, raw_logits)):
        if obsolete_mask[i]:
            axes[0].annotate(f"v_obs\nP={p_nli_vals[i]:.2f}", (x, y + 0.1), ha="center", va="bottom", fontsize=7, color="#E07A5F")
    axes[0].set_title("Pre-Masking Logits\n(l_j)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Token ID", fontsize=10)
    axes[0].set_ylabel("Logit Value", fontsize=10)
    axes[0].axhline(0, color="gray", linewidth=0.5)
    legend_patches = [
        mpatches.Patch(color="#2E86AB", label="Valid Token"),
        mpatches.Patch(color="#E07A5F", label="Obsolete (V_obs)"),
    ]
    axes[0].legend(handles=legend_patches, fontsize=8, loc="upper right")

    axes[1].bar(token_ids, masked_logits, color=colors_raw, edgecolor="white", width=0.7, alpha=0.6)
    for i, (x, y) in enumerate(zip(token_ids, masked_logits)):
        if obsolete_mask[i]:
            orig = raw_logits[i]
            alpha = min(beta * p_nli_vals[i], alpha_max)
            axes[1].annotate(f"({1-alpha:.2f})", (x, y + 0.05), ha="center", va="bottom", fontsize=7, color="#8E44AD")
    axes[1].set_title("Post-Masking Logits\n(l_tilde_j = l_j * M)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Token ID", fontsize=10)
    axes[1].set_ylabel("Logit Value", fontsize=10)
    axes[1].axhline(0, color="gray", linewidth=0.5)

    x_pos = np.arange(len(token_ids))
    widths = 0.35
    axes[2].bar(x_pos - widths / 2, raw_logits, widths, label="Before", color="#2E86AB", alpha=0.7)
    axes[2].bar(x_pos + widths / 2, masked_logits, widths, label="After", color="#81B29A", alpha=0.7)
    axes[2].scatter([i for i in range(len(token_ids)) if obsolete_mask[i]],
                    raw_logits[obsolete_mask == 1],
                    color="#E07A5F", s=60, zorder=5, edgecolors="black", label="Obsolete Tokens")
    axes[2].set_title("Before vs After CAALM\n(Collapsed View)", fontsize=11, fontweight="bold")
    axes[2].set_xlabel("Token Index", fontsize=10)
    axes[2].set_ylabel("Logit Value", fontsize=10)
    axes[2].set_xticks(x_pos[::3])
    axes[2].set_xticklabels(token_ids[::3])
    axes[2].legend(fontsize=8)
    axes[2].axhline(0, color="gray", linewidth=0.5)

    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_generalization_heatmap(
    methods: List[str],
    model_types: List[str],
    retrieval_types: List[str],
    em_data: np.ndarray,
    save_path: Union[str, Path] = "figs/generalization_heatmap.pdf",
    title: str = "Cross-Architecture Generalization (EM / RCR)",
):
    """Heatmap showing EM/RCR across model and retrieval combinations (Table 5 visual).

    Args:
        methods: method labels
        model_types: model architecture labels
        retrieval_types: ['Dense', 'Lexical']
        em_data: shape (len(methods), len(model_types) * 2) where pairs are EM/RCR for dense then lexical
        save_path: output file path
    """
    n_models = len(model_types)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for ridx, rtype in enumerate(retrieval_types):
        ax = axes[ridx]
        start = ridx * n_models
        end = start + n_models
        display_data = em_data[:, start:end] if em_data.shape[1] >= end else em_data[:, :n_models]

        if display_data.size == 0:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
            continue

        im = ax.imshow(display_data, cmap="YlOrRd", aspect="auto", vmin=0, vmax=100)
        ax.set_xticks(range(n_models))
        ax.set_xticklabels(model_types, fontsize=10)
        ax.set_yticks(range(len(methods)))
        ax.set_yticklabels(methods, fontsize=10)
        ax.set_title(f"{rtype} Retrieval", fontsize=12, fontweight="bold")

        for i in range(len(methods)):
            for j in range(min(display_data.shape[1], n_models)):
                val = display_data[i, j]
                ax.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=9, color="white" if val > 60 else "black")

    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
