import argparse
import json
from pathlib import Path

import numpy as np

import matplotlib.pyplot as plt
import pandas as pd

BLUE = "#1B365D"
RED = "#B91C1C"
GREY = "#475569"
INK = "#1E293B"
LIGHT_BLUE = "#4C78A8"
GREEN = "#2E8B57"

plt.rcParams.update({
    "font.size": 13,
    "axes.titlesize": 14,
    "axes.labelsize": 13,
    "legend.fontsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def acc_vs_noise(results, out):
    t = pd.read_csv(results / "stage2_table.csv")
    clean = t[(t.type == "sym") & (t.rate == 0)].iloc[0]
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for kind, color, name in [("sym", BLUE, "симметричный"), ("asym", RED, "асимметричный")]:
        d = t[(t.type == kind) & (t.rate > 0)].sort_values("actual_noise")
        x = [0] + list(d.actual_noise * 100)
        final = [clean.final_test * 100] + list(d.final_test * 100)
        best = [clean.best_test * 100] + list(d.best_test * 100)
        ax.plot(x, final, color=color, marker="o", linewidth=2.2, label=f"{name}: последняя эпоха")
        ax.plot(x, best, color=color, marker="o", linewidth=1.4, linestyle="--", alpha=0.8,
                label=f"{name}: лучшая эпоха")
        offset = (8, 6) if kind == "sym" else (-58, -6)
        for xi, yi, r in zip(x[1:], final[1:], d.rate):
            ax.annotate(f"η = {r:.1f}", (xi, yi), textcoords="offset points", xytext=offset,
                        fontsize=11, color=color)
    ax.annotate("одинаковая доля ошибок 20%:\n86.7 против 81.1", xy=(20.3, 80.7), xytext=(21.5, 74.8),
                fontsize=11, color=GREY, arrowprops=dict(arrowstyle="->", color=GREY))
    ax.set_xlabel("доля неверных меток во всём обучающем наборе, %")
    ax.set_ylabel("точность на тесте, %")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", frameon=False)
    plt.tight_layout()
    plt.savefig(out / "slide_acc_vs_noise.png", dpi=220)
    plt.close(fig)


def memorization_long(results, out):
    log = pd.read_csv(results / "runs/long/sym0.4_e100_seed0/log.csv")
    fig, ax = plt.subplots(figsize=(5.8, 5.6))
    ax.plot(log.epoch, log.test_acc * 100, color=INK, linewidth=2.4, label="тест")
    ax.plot(log.epoch, log.train_clean_acc * 100, color=LIGHT_BLUE, linewidth=1.6, label="чистые: верный класс")
    ax.plot(log.epoch, log.noisy_true_pred * 100, color=GREEN, linewidth=1.6, label="испорченные: истинный класс")
    ax.plot(log.epoch, log.noisy_memorized * 100, color=RED, linewidth=2.2, label="испорченные: навязанная метка")
    best = log.loc[log.test_acc.idxmax()]
    ax.axvline(best.epoch, color=GREY, linestyle=":", linewidth=1.2)
    ax.annotate(f"лучшая эпоха {int(best.epoch)}:\n{best.test_acc * 100:.1f}%", (best.epoch, best.test_acc * 100),
                textcoords="offset points", xytext=(8, 22), fontsize=10, color=GREY)
    ax.set_xlabel("эпоха")
    ax.set_ylabel("доля, %")
    ax.set_ylim(0, 102)
    ax.set_title("симметричный шум η = 0.4, 100 эпох")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.16), ncol=2, fontsize=10, frameon=False)
    plt.tight_layout()
    plt.savefig(out / "slide_memorization_long.png", dpi=220)
    plt.close(fig)


def memorization_30(results, out):
    fig, ax = plt.subplots(figsize=(6.4, 5.0))
    runs = [("sym0.2", "#93A9C9", "sym, η = 0.2"), ("sym0.4", LIGHT_BLUE, "sym, η = 0.4"),
            ("sym0.6", BLUE, "sym, η = 0.6"), ("asym0.2", "#E3A0A0", "asym, η = 0.2"),
            ("asym0.4", RED, "asym, η = 0.4")]
    for name, color, label in runs:
        log = pd.read_csv(results / f"runs/{name}_seed0/log.csv")
        ax.plot(log.epoch, log.noisy_memorized * 100, color=color, linewidth=2.0, label=label)
    ax.set_xlabel("эпоха")
    ax.set_ylabel("выучено навязанных меток, %")
    ax.set_title("основной бюджет: 30 эпох")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", fontsize=10, frameon=False, ncol=2)
    ax.set_ylim(0, 74)
    plt.tight_layout()
    plt.savefig(out / "slide_memorization_30.png", dpi=220)
    plt.close(fig)


METHODS = [("ce", "CE", "#475569"), ("ls", "LS", "#94A3B8"),
           ("mixup", "mixup", BLUE), ("sce", "SCE", RED)]
NOISES = [("sym0.4", "симметричный шум 40%"), ("asym0.4", "асимметричный шум 40%")]
SHORT = {"sym0.4": "sym 40%", "asym0.4": "asym 40%"}


def stage3_summaries(results):
    rows = []
    for d in (results / "runs/stage3").iterdir():
        s = json.loads((d / "summary.json").read_text())
        method, noise, _ = d.name.split("_")
        rows.append({"method": method, "noise": noise, **s})
    return pd.DataFrame(rows)


def methods_bars(results, out):
    df = stage3_summaries(results)
    metrics = [("final_test_acc", "последняя эпоха", BLUE), ("es_clean_val_test_acc", "остановка по чистой валидации", LIGHT_BLUE),
               ("es_noisy_val_test_acc", "остановка по зашумлённой валидации", RED),
               ("best_test_acc_oracle", "лучшая эпоха по тесту (потолок)", "#CBD5E1")]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), sharey=True)
    w = 0.2
    for ax, (noise, title) in zip(axes, NOISES):
        x = np.arange(len(METHODS))
        for k, (col, label, color) in enumerate(metrics):
            g = df[df.noise == noise].groupby("method")[col]
            m = [g.mean()[mm] * 100 for mm, _, _ in METHODS]
            sd = [g.std()[mm] * 100 for mm, _, _ in METHODS]
            ax.bar(x + (k - 1.5) * w, m, w, yerr=sd, capsize=2, color=color, label=label)
        ax.set_xticks(x)
        ax.set_xticklabels([name for _, name, _ in METHODS], fontsize=11)
        ax.set_title(title, fontsize=12)
        ax.set_ylim(76, 88)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("точность на тесте, %", fontsize=11)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=10, frameon=False)
    plt.tight_layout(rect=(0, 0.16, 1, 1))
    plt.savefig(out / "slide_methods_bars.png", dpi=220)
    plt.close(fig)


def methods_curves(results, out):
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 4.9), sharex=True)
    for col, (noise, title) in enumerate(NOISES):
        for method, name, color in METHODS:
            logs = [pd.read_csv(d / "log.csv") for d in (results / "runs/stage3").glob(f"{method}_{noise}_seed*")]
            mean = pd.concat(logs).groupby("epoch").mean(numeric_only=True)
            axes[0][col].plot(mean.index, mean.test_acc * 100, color=color, linewidth=1.8, label=name)
            axes[1][col].plot(mean.index, mean.noisy_memorized * 100, color=color, linewidth=1.8, label=name)
        axes[0][col].set_title(title, fontsize=12)
        axes[1][col].set_xlabel("эпоха", fontsize=11)
        for ax in axes[:, col]:
            ax.grid(alpha=0.3)
            ax.tick_params(labelsize=10)
    axes[0][0].set_ylabel("тест, %", fontsize=11)
    axes[1][0].set_ylabel("выучено ошибок, %", fontsize=11)
    axes[0][0].set_ylim(20, 90)
    axes[0][1].set_ylim(20, 90)
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=10.5, frameon=False)
    plt.tight_layout(rect=(0, 0.07, 1, 1))
    plt.savefig(out / "slide_methods_curves.png", dpi=220)
    plt.close(fig)


def noisy_val_check(results, out):
    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    runs = [("sym0.2", 0.2, "#93A9C9", "sym, η = 0.2"), ("sym0.4", 0.4, LIGHT_BLUE, "sym, η = 0.4"),
            ("sym0.6", 0.6, BLUE, "sym, η = 0.6"), ("asym0.4", None, RED, "asym, η = 0.4")]
    xs = np.linspace(20, 95, 50)
    for name, eta, color, label in runs:
        log = pd.read_csv(results / f"runs/{name}_seed0/log.csv")
        ax.scatter(log.val_acc * 100, log.val_noisy_acc * 100, s=14, color=color, label=label, zorder=3)
        if eta is not None:
            ax.plot(xs, (eta / 9 + (1 - 10 * eta / 9) * xs / 100) * 100, color=color, linestyle="--", linewidth=1.2)
    ax.set_xlabel("точность по чистой валидации, %")
    ax.set_ylabel("по зашумлённой валидации, %")
    ax.set_title("точки — эпохи, пунктир — формула", fontsize=12)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9.5, frameon=False, loc="upper left")
    plt.tight_layout()
    plt.savefig(out / "slide_noisy_val_check.png", dpi=220)
    plt.close(fig)


def filtering(results, out):
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.6))
    for col, (noise, title) in enumerate(NOISES):
        pr = pd.read_csv(results / f"stage4_pr_by_epoch_{noise}.csv")
        ax = axes[0][col]
        ax.plot(pr.epoch, pr.precision * 100, color=BLUE, linewidth=2, label="precision = recall")
        ax.plot(pr.epoch, pr.auc * 100, color=GREEN, linewidth=2, label="ROC AUC")
        ax.axvline(10, color=GREY, linestyle=":", linewidth=1)
        ax.set_ylim(0, 102)
        ax.set_title(f"{SHORT[noise]}: качество детектора", fontsize=10.5)
        ax.set_xlabel("эпоха снимка e", fontsize=9.5)
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=9)
        src = results / f"runs/stage4/source_{noise}_seed0"
        lab = np.load(src / "labels.npz")
        losses = np.load(src / "train_losses.npy").astype(np.float32)
        noisy = lab["y_true"] != lab["y_noisy"]
        ax = axes[1][col]
        for e, style in [(10, "-"), (30, "--")]:
            l = losses[e - 1]
            bins = np.linspace(0, np.percentile(l, 99.5), 50)
            ax.hist(l[~noisy], bins=bins, histtype="step", linestyle=style, density=True, color=LIGHT_BLUE,
                    linewidth=1.5, label=f"чистые, эпоха {e}")
            ax.hist(l[noisy], bins=bins, histtype="step", linestyle=style, density=True, color=RED,
                    linewidth=1.5, label=f"испорченные, эпоха {e}")
        ax.set_yscale("log")
        ax.set_title("распределение ℓ (ось Y — лог. шкала)", fontsize=10)
        ax.set_xlabel("ℓ = −ln p(ỹ | x)", fontsize=9.5)
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=9)
    axes[0][0].legend(fontsize=8.5, frameon=False, loc="lower right")
    axes[1][1].legend(fontsize=8, frameon=False, loc="upper right")
    plt.tight_layout()
    plt.savefig(out / "slide_filtering.png", dpi=220)
    plt.close(fig)


CLASSES10 = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]


def c10n_confusion(results, out):
    runs = [("methods/ce_c10n-worse_seed0", "worse: 40% ошибок"), ("rates/ce_c10n-aggre_seed0", "aggre: 9% ошибок"),
            ("rates/ce_c10n-random1_seed0", "random1: 17% ошибок")]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.7))
    for ax, (run, title) in zip(axes, runs):
        lab = np.load(results / "runs/stage5" / run / "labels.npz")
        m = np.zeros((10, 10))
        np.add.at(m, (lab["y_true"], lab["y_noisy"]), 1)
        m = m / m.sum(1, keepdims=True)
        ax.imshow(m, cmap="Blues", vmin=0, vmax=1)
        for i in range(10):
            for j in range(10):
                if m[i, j] >= 0.02:
                    ax.text(j, i, f"{m[i, j] * 100:.0f}", ha="center", va="center", fontsize=8,
                            color="white" if m[i, j] > 0.5 else INK)
        ax.set_xticks(range(10))
        ax.set_yticks(range(10))
        ax.set_xticklabels(CLASSES10, rotation=60, fontsize=9)
        ax.set_yticklabels(CLASSES10, fontsize=9)
        ax.set_xlabel("метка разметчика", fontsize=10)
        ax.set_title(title, fontsize=12)
    axes[0].set_ylabel("истинный класс", fontsize=10)
    fig.suptitle("Эмпирические матрицы переходов P(ỹ | y), %: строка — истинный класс, столбец — метка человека", fontsize=12)
    plt.tight_layout(rect=(0, 0, 1, 0.95), w_pad=0.5)
    plt.savefig(out / "slide_c10n_confusion.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def c10n_vs_synthetic(results, out):
    t = pd.read_csv(results / "stage5_vs_synthetic.csv")
    fig, ax = plt.subplots(figsize=(6.0, 4.3))
    for kind, color, name in [("sym", BLUE, "симметричный"), ("asym", RED, "асимметричный")]:
        d = t[(t.kind == kind) | (t.noise == "sym0.0")].sort_values("actual_noise")
        ax.plot(d.actual_noise * 100, d.final_test * 100, color=color, marker="o", linewidth=2, label=name)
    c = t[t.kind == "c10n"].sort_values("actual_noise")
    ax.scatter(c.actual_noise * 100, c.final_test * 100, marker="*", s=260, color=GREEN, zorder=4,
               label="CIFAR-10N (люди)")
    for _, r in c.iterrows():
        ax.annotate(r.noise.replace("c10n-", ""), (r.actual_noise * 100, r.final_test * 100),
                    textcoords="offset points", xytext=(8, -14), fontsize=10, color=GREEN)
    ax.set_xlabel("доля неверных меток, %")
    ax.set_ylabel("точность CE на тесте, %")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=10, loc="upper right")
    plt.tight_layout()
    plt.savefig(out / "slide_c10n_vs_synthetic.png", dpi=220)
    plt.close(fig)


def c10n_methods_curves(results, out):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.2))
    for method, name, color in [m for m in METHODS if m[0] != "ls"]:
        logs = [pd.read_csv(d / "log.csv") for d in (results / "runs/stage5/methods").glob(f"{method}_c10n-worse_seed*")]
        mean = pd.concat(logs).groupby("epoch").mean(numeric_only=True)
        axes[0].plot(mean.index, mean.test_acc * 100, color=color, linewidth=1.8, label=name)
        axes[1].plot(mean.index, mean.noisy_memorized * 100, color=color, linewidth=1.8, label=name)
    axes[0].set_title("точность на тесте, %", fontsize=11)
    axes[1].set_title("выучено навязанных меток, %", fontsize=11)
    for ax in axes:
        ax.set_xlabel("эпоха", fontsize=10)
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=9)
    axes[1].legend(frameon=False, fontsize=10, loc="upper left")
    plt.tight_layout()
    plt.savefig(out / "slide_c10n_curves.png", dpi=220)
    plt.close(fig)


def suspects_top10(results, out, data_dir="data"):
    import torchvision
    train = torchvision.datasets.CIFAR10(root=data_dir, train=True, download=False)
    d = pd.read_csv(results / "stage6_cifar10_c10n-worse_review.csv").head(10)
    fig, axes = plt.subplots(2, 5, figsize=(10, 6.0))
    for ax, r in zip(axes.ravel(), d.itertuples()):
        ax.imshow(train.data[r.train_idx], interpolation="bicubic")
        ax.axis("off")
        true_name = CLASSES10[train.targets[r.train_idx]]
        ax.set_title(f"#{r.train_idx}\nметка: {r.given_name}\nсоседи: {r.knn_name} ({int(round(r.knn_agree * 10))}/10)\n"
                     f"CLIP: {r.clip_name}\nистина: {true_name}", fontsize=10, loc="left")
    plt.tight_layout()
    plt.subplots_adjust(hspace=0.42)
    plt.savefig(out / "slide_suspects_top10.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def overview(results, out):
    sys_path = Path(__file__).parent
    import sys
    sys.path.insert(0, str(sys_path))
    from plot_overview import collect
    df = collect(results / "runs")
    clean = json.loads((results / "runs/baseline_seed0/summary.json").read_text())["final_test_acc"] * 100
    names = {"CE (no defence)": ("CE", "#475569"), "label smoothing": ("LS", "#94A3B8"), "SCE loss": ("SCE", RED),
             "mixup": ("mixup", BLUE), "loss filter (epoch 10)": ("фильтр\nпо loss", "#C2410C"),
             "CLIP filter": ("фильтр\nCLIP", GREEN), "CLIP filter + mixup": ("CLIP +\nmixup", "#7FBF9E"),
             "oracle (only clean labels)": ("оракул", "#CBD5E1")}
    titles = {"sym0.4": "симметричный шум 40%", "asym0.4": "асимметричный 40% (20% меток)",
              "c10n-worse": "CIFAR-10N worse (40% меток)"}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    for ax, noise in zip(axes, titles):
        d = df[df.noise == noise].set_index("approach")
        keys = [k for k in names if k in d.index]
        x = np.arange(len(keys))
        bars = ax.bar(x, d.loc[keys, "mean"], yerr=np.nan_to_num(d.loc[keys, "std"]), capsize=3,
                      color=[names[k][1] for k in keys])
        for b, v, sd in zip(bars, d.loc[keys, "mean"], np.nan_to_num(d.loc[keys, "std"])):
            ax.text(b.get_x() + b.get_width() / 2, v + sd + 0.4, f"{v:.1f}", ha="center", fontsize=10)
        ax.axhline(clean, color=INK, linestyle="--", linewidth=1)
        ax.text(len(keys) - 0.5, clean + 0.3, f"чистые метки {clean:.1f}", ha="right", fontsize=10)
        ax.set_xticks(x)
        ax.set_xticklabels([names[k][0] for k in keys], fontsize=10)
        ax.set_title(titles[noise], fontsize=12)
        ax.set_ylim(70, 95)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("точность на тесте, %", fontsize=11)
    plt.tight_layout()
    plt.savefig(out / "slide_overview.png", dpi=200)
    plt.close(fig)


RU100 = {"seal": "тюлень", "shark": "акула", "leopard": "леопард", "tiger": "тигр", "porcupine": "дикобраз",
         "butterfly": "бабочка", "possum": "опоссум", "raccoon": "енот", "flatfish": "камбала", "crab": "краб",
         "snake": "змея", "pear": "груша", "camel": "верблюд", "lobster": "омар", "trout": "форель",
         "chimpanzee": "шимпанзе", "rabbit": "кролик", "willow_tree": "ива", "wolf": "волк", "otter": "выдра",
         "baby": "младенец", "girl": "девочка", "worm": "червь", "oak_tree": "дуб"}


def cifar100(data_dir="data"):
    import torchvision
    return (torchvision.datasets.CIFAR100(root=data_dir, train=True, download=False),
            torchvision.datasets.CIFAR100(root=data_dir, train=False, download=False))


def framed(ax, img, color, lw=3):
    ax.imshow(img, interpolation="bicubic")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor(color)
        sp.set_linewidth(lw)


def review_gallery(results, out, data_dir="data"):
    train, _ = cifar100(data_dir)
    v = pd.read_csv(results / "stage6_review_verdicts.csv")
    r = pd.read_csv(results / "stage6_cifar100_review.csv").drop(columns="verdict")
    lab = v[v.kind == "label"].merge(r, left_on="id", right_on="row")
    W, H = 10.0, 7.6
    fig = plt.figure(figsize=(W, H))
    groups = [("wrong", RED, "Метка неверна — 12"), ("ambiguous", "#C2410C", "Неоднозначно — 16"),
              ("correct", GREEN, "Метка верна (ложная тревога) — 22")]
    y = H + 0.45
    g = lab[lab.verdict == "wrong"]
    fig.text(0.1 / W, y / H, groups[0][2], color=RED, fontsize=13, fontweight="bold", va="center")
    size, gap = 1.5, 0.12
    for k, row in enumerate(g.itertuples()):
        cx, cy = k % 6, k // 6
        top = y - 0.85 - cy * (size + 0.75)
        ax = fig.add_axes([(0.1 + cx * (size + gap + 0.03)) / W, (top - size) / H, size / W, size / H])
        framed(ax, train.data[row.id], RED)
        ax.set_title(f"#{row.id}\nметка: {RU100.get(row.given_name, row.given_name)}\n"
                     f"CLIP: {RU100.get(row.clip_name, row.clip_name)}", fontsize=9.5, loc="left", pad=3)
    y = y - 0.85 - 2 * (size + 0.75) + 0.35
    small, sgap = 0.52, 0.08
    for key, color, title in groups[1:]:
        g = lab[lab.verdict == key]
        fig.text(0.1 / W, y / H, title, color=color, fontsize=13, fontweight="bold", va="center")
        for k, row in enumerate(g.itertuples()):
            cx, cy = k % 16, k // 16
            top = y - 0.2 - cy * (small + sgap)
            ax = fig.add_axes([(0.1 + cx * (small + sgap)) / W, (top - small) / H, small / W, small / H])
            framed(ax, train.data[row.id], color, lw=2)
        y = y - 0.2 - ((len(g) - 1) // 16 + 1) * (small + sgap) - 0.3
    plt.savefig(out / "slide_review_gallery.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def dup_conflicts(results, out, data_dir="data"):
    train, test = cifar100(data_dir)
    d = pd.read_csv(results / "stage6_cifar100_duplicates.csv")
    c = d[(d.pixel_mae < 0.02) & (d.test_label != d.train_label)]
    fig, axes = plt.subplots(2, 8, figsize=(12, 3.9))
    for k, row in enumerate(c.itertuples()):
        a, b = axes[k // 4, 2 * (k % 4)], axes[k // 4, 2 * (k % 4) + 1]
        framed(a, test.data[row.test_idx], BLUE, 2)
        framed(b, train.data[row.train_idx], RED, 2)
        a.set_title(f"тест #{row.test_idx}\n«{RU100[row.test_label]}»", fontsize=10.5, color=BLUE)
        b.set_title(f"train #{row.train_idx}\n«{RU100[row.train_label]}»", fontsize=10.5, color=RED)
    plt.tight_layout(w_pad=0.6, h_pad=1.0)
    plt.savefig(out / "slide_dup_conflicts.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def dup_hist(results, out):
    d = pd.read_csv(results / "stage6_cifar100_duplicates.csv")
    s = d.cos_sim.clip(upper=1.0)
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    bins = np.arange(0.85, 1.0011, 0.0025)
    ax.hist(s, bins=bins, color=LIGHT_BLUE, alpha=0.85)
    ax.set_yscale("log")
    ax.axvline(0.95, color=GREY, ls="--", lw=1.5)
    share = (s >= 0.95).mean()
    ax.text(0.9485, 900, f"порог 0.95:\nвыше — {share:.0%} теста", ha="right", fontsize=10.5, color=INK)
    ax.axvspan(0.975, 1.001, color=RED, alpha=0.12)
    for b in (0.98, 0.985, 0.99):
        ax.axvline(b, color=RED, lw=0.8, alpha=0.6)
    ax.text(0.9762, 1500, f"4 диапазона\n≥ 0.975:\n{(s >= 0.975).sum()} карт.", fontsize=10, color=RED, va="top")
    ax.set_xlim(0.85, 1.001)
    ax.set_ylim(0.8, 3000)
    ax.set_xlabel("сходство с ближайшей обучающей (CLIP)", fontsize=11)
    ax.set_ylabel("тестовых картинок (лог. шкала)", fontsize=11)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out / "slide_dup_hist.png", dpi=220)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    p.add_argument("--out-dir", default="results/slides")
    args = p.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    acc_vs_noise(Path(args.results), out)
    memorization_long(Path(args.results), out)
    memorization_30(Path(args.results), out)
    methods_bars(Path(args.results), out)
    methods_curves(Path(args.results), out)
    noisy_val_check(Path(args.results), out)
    filtering(Path(args.results), out)
    c10n_confusion(Path(args.results), out)
    c10n_vs_synthetic(Path(args.results), out)
    c10n_methods_curves(Path(args.results), out)
    suspects_top10(Path(args.results), out)
    overview(Path(args.results), out)
    review_gallery(Path(args.results), out)
    dup_conflicts(Path(args.results), out)
    dup_hist(Path(args.results), out)


if __name__ == "__main__":
    main()
