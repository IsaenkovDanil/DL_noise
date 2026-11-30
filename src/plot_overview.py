import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R = "results/runs"
APPROACHES = {
    "CE (no defence)": {"sym0.4": "stage3/ce_sym0.4_seed*", "asym0.4": "stage3/ce_asym0.4_seed*",
                        "c10n-worse": "stage5/methods/ce_c10n-worse_seed*"},
    "label smoothing": {"sym0.4": "stage3/ls_sym0.4_seed*", "asym0.4": "stage3/ls_asym0.4_seed*"},
    "SCE loss": {"sym0.4": "stage3/sce_sym0.4_seed*", "asym0.4": "stage3/sce_asym0.4_seed*",
                 "c10n-worse": "stage5/methods/sce_c10n-worse_seed*"},
    "mixup": {"sym0.4": "stage3/mixup_sym0.4_seed*", "asym0.4": "stage3/mixup_asym0.4_seed*",
              "c10n-worse": "stage5/methods/mixup_c10n-worse_seed*"},
    "loss filter (epoch 10)": {"sym0.4": "stage4/filtered_e10_sym0.4_seed*",
                               "asym0.4": "stage4/filtered_e10_asym0.4_seed*",
                               "c10n-worse": "stage5/filter/filtered_e10_c10n-worse_seed*"},
    "CLIP filter": {"sym0.4": "stage6/clipfilter_sym0.4_seed*", "asym0.4": "stage6/clipfilter_asym0.4_seed*",
                    "c10n-worse": "stage6/clipfilter_c10n-worse_seed*"},
    "CLIP filter + mixup": {"c10n-worse": "stage6/clipfilter_mixup_c10n-worse_seed*"},
    "oracle (only clean labels)": {"sym0.4": "stage4/filtered_oracle_sym0.4_seed*",
                                   "asym0.4": "stage4/filtered_oracle_asym0.4_seed*",
                                   "c10n-worse": "stage5/filter/filtered_oracle_c10n-worse_seed*"},
}
NOISE_TITLES = {"sym0.4": "random noise 40%", "asym0.4": "class-dependent noise 40%\n(20% of all labels)",
                "c10n-worse": "human noise CIFAR-10N worse\n(40% of labels)"}


def collect(runs_root):
    rows = []
    for approach, by_noise in APPROACHES.items():
        for noise, pattern in by_noise.items():
            accs = [json.loads((d / "summary.json").read_text())["final_test_acc"]
                    for d in sorted(Path(runs_root).glob(pattern)) if (d / "summary.json").exists()]
            if accs:
                rows.append({"noise": noise, "approach": approach, "mean": np.mean(accs) * 100,
                             "std": np.std(accs, ddof=1) * 100 if len(accs) > 1 else np.nan, "n_seeds": len(accs)})
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default=R)
    p.add_argument("--clean-run", default="results/runs/baseline_seed0")
    p.add_argument("--out-dir", default="results")
    args = p.parse_args()

    df = collect(args.runs)
    clean = json.loads((Path(args.clean_run) / "summary.json").read_text())["final_test_acc"] * 100
    pd.set_option("display.width", 200)
    print(df.round(2).to_string(index=False))
    print(f"clean labels, all 45k: {clean:.2f}")
    df.to_csv(Path(args.out_dir) / "overview_table.csv", index=False)

    approaches = list(APPROACHES)
    colors = plt.cm.tab10(np.arange(len(approaches)))
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), sharey=True)
    for ax, noise in zip(axes, NOISE_TITLES):
        d = df[df.noise == noise].set_index("approach")
        names = [a for a in approaches if a in d.index]
        x = np.arange(len(names))
        bars = ax.bar(x, d.loc[names, "mean"], yerr=np.nan_to_num(d.loc[names, "std"]), capsize=3,
                      color=[colors[approaches.index(a)] for a in names])
        for b, v in zip(bars, d.loc[names, "mean"]):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.1f}", ha="center", fontsize=8)
        ax.axhline(clean, color="black", linestyle="--", linewidth=1)
        ax.text(len(names) - 0.5, clean + 0.3, f"clean labels {clean:.1f}", ha="right", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=35, ha="right", fontsize=8)
        ax.set_title(NOISE_TITLES[noise], fontsize=10)
        ax.set_ylim(70, 95)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("test accuracy, % (ResNet-18, 30 epochs, last epoch)")
    plt.tight_layout()
    plt.savefig(Path(args.out_dir) / "overview_all_approaches.png", dpi=120)


if __name__ == "__main__":
    main()
