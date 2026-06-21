"""
DyRAG Figure Generation Script
Generates figures for the DyRAG paper based on Main_Elsevier.txt.

Usage: python examples/generate_figures.py [--output-dir figs]
"""
import os, sys, argparse, numpy as np

_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _root)

exec(open(os.path.join(_root, "dyrag", "visualize.py")).read())


def main(output_dir: str = "figs"):
    os.makedirs(output_dir, exist_ok=True)
    print(f"Generating DyRAG figures in: {output_dir}/")

    # Fig. 1: Architecture Diagram
    print("[1/7] Architecture diagram...")
    plot_architecture_diagram(save_path=os.path.join(output_dir, "architecture_diagram.pdf"))
    plot_architecture_diagram(save_path=os.path.join(output_dir, "architecture_diagram.png"))

    # Fig. 2: AEE Lifecycle
    print("[2/7] Async epistemic evaluation lifecycle...")
    plot_aee(save_path=os.path.join(output_dir, "aee.pdf"))
    plot_aee(save_path=os.path.join(output_dir, "aee.png"))

    # Fig. 3: ALM Schematic
    print("[3/7] Adaptive logit masking schematic...")
    plot_alm(save_path=os.path.join(output_dir, "alm.pdf"))
    plot_alm(save_path=os.path.join(output_dir, "alm.png"))

    # Fig. 4: Radar Chart
    print("[4/7] Radar performance chart...")
    radar = {m: {k: v / 100.0 for k, v in s.items()} for m, s in {
        "Standard RAG": {"EM": 53.4, "RCR Reduction": 24.1, "Recall": 64.2, "t-nDCG": 44, "Background": 98.8},
        "Time-Filtered": {"EM": 61.2, "RCR Reduction": 8.5, "Recall": 58.7, "t-nDCG": 58, "Background": 82.4},
        "CRAG": {"EM": 68.7, "RCR Reduction": 6.5, "Recall": 68.1, "t-nDCG": 49, "Background": 95.0},
        "GraphRAG": {"EM": 69.2, "RCR Reduction": 6.1, "Recall": 69.8, "t-nDCG": 48, "Background": 96.0},
        "DyRAG (Ours)": {"EM": 79.8, "RCR Reduction": 1.1, "Recall": 79.4, "t-nDCG": 83, "Background": 98.4},
    }.items()}
    plot_radar_chart(radar, ["EM", "RCR Reduction", "Recall", "t-nDCG", "Background"],
                     save_path=os.path.join(output_dir, "radar_performance.pdf"))
    plot_radar_chart(radar, ["EM", "RCR Reduction", "Recall", "t-nDCG", "Background"],
                     save_path=os.path.join(output_dir, "radar_performance.png"))

    # Fig. 5: Error Taxonomy
    print("[5/7] Error taxonomy...")
    plot_error_taxonomy(
        ["Standard\nRAG", "Time-\nFiltered", "Temporal\nRAG", "No-Decay\nRerank", "Mask w/o\nNLI", "Temporal\nRerank Only", "DyRAG\n(Ours)"],
        ["Semantic-Temporal\nConfusion", "Parametric\nOverride", "Retrieval\nMiss", "Other"],
        np.array([[35, 30, 20, 15], [15, 25, 35, 25], [20, 28, 18, 34],
                  [30, 18, 22, 30], [22, 35, 15, 28], [12, 30, 10, 48], [5, 3, 8, 84]]),
        save_path=os.path.join(output_dir, "error_taxonomy.pdf"),
    )

    # Fig. 6: CAALM Sensitivity
    print("[6/7] CAALM sensitivity...")
    plot_caalm_sensitivity(
        [0.0, 0.1, 0.2, 0.3, 0.4, 0.45, 0.5, 0.6, 0.7, 0.8],
        [45, 55, 63, 70, 76, 78, 77.5, 74, 68, 60],
        [98, 97.5, 96.8, 95.5, 93, 91, 88, 82, 74, 65],
        save_path=os.path.join(output_dir, "caalm_sensitivity.pdf"),
    )

    # Fig. 7: TDCR Decay
    print("[7/7] TDCR decay analysis...")
    plot_tdcr_decay_analysis(
        [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
        [85, 72, 58, 48, 40, 34, 28, 22],
        [20, 55, 78, 84, 80, 72, 62, 52],
        [38, 65, 80, 72, 62, 52, 42, 35],
        save_path=os.path.join(output_dir, "tdcr_decay.pdf"),
    )

    print(f"\nDone! 7 paper figures in '{output_dir}/'")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", default="figs")
    args = p.parse_args()
    main(args.output_dir)
