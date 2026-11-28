import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MODELS = ["yolo11n_pretrained", "sup_day", "sup_day_x2", "pseudo_t30", "pseudo_t50", "pseudo_t70", "oracle", "dino_basic"]
LABELS = {
    "yolo11n_pretrained": "YOLO11n (COCO)",
    "sup_day": "Supervised day",
    "sup_day_x2": "Supervised day ×2",
    "pseudo_t30": "Pseudo τ=0.3",
    "pseudo_t50": "Pseudo τ=0.5",
    "pseudo_t70": "Pseudo τ=0.7",
    "oracle": "Oracle (night GT)",
    "dino_basic": "Grounding DINO",
}
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
CLASS_NAMES = ["car", "pedestrian", "cyclist"]
THRESHOLDS = {"pseudo_t30": 0.3, "pseudo_t50": 0.5, "pseudo_t70": 0.7}


def label(tag: str) -> str:
    return LABELS.get(tag, tag)


def style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
        "text.color": TEXT, "axes.titlecolor": TEXT, "axes.titlesize": 12, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "legend.frameon": False, "figure.dpi": 150,
    })


def bars(ax, groups: list[str], series: dict[str, list[float | None]], colors: list[str], fmt: str = "{:.2f}") -> None:
    n = len(series)
    width = 0.8 / n
    x = np.arange(len(groups))
    for i, (name, vals) in enumerate(series.items()):
        xs = x - 0.4 + width * (i + 0.5)
        h = [v if v is not None else 0 for v in vals]
        ax.bar(xs, h, width=width * 0.92, color=colors[i], label=name, edgecolor=SURFACE, linewidth=1)
        for xi, v in zip(xs, vals):
            if v is None:
                ax.text(xi, 0.005, "n/a", ha="center", va="bottom", fontsize=7, color=TEXT2, rotation=90)
            else:
                ax.text(xi, v, fmt.format(v), ha="center", va="bottom", fontsize=7, color=TEXT2)
    ax.set_xticks(x, groups, rotation=20, ha="right")
    ax.grid(axis="x", visible=False)


def get(metrics: dict, tag: str, split: str, subset: str, key: str):
    r = metrics.get(tag, {}).get(split, {}).get(subset)
    return None if r is None else r.get(key)


def fig_day_night(metrics: dict, subset: str, out: Path) -> None:
    tags = [t for t in MODELS if t in metrics] + [t for t in metrics if t not in MODELS]
    tags = [t for t in tags if any(get(metrics, t, s, subset, "mAP50") is not None for s in ("day_test", "night_test"))]
    if not tags:
        return
    fig, ax = plt.subplots(figsize=(max(7, 1.1 * len(tags)), 4.2))
    bars(ax, [label(t) for t in tags], {
        "Day test": [get(metrics, t, "day_test", subset, "mAP50") for t in tags],
        "Night test": [get(metrics, t, "night_test", subset, "mAP50") for t in tags],
    }, SERIES[:2])
    title = "car + pedestrian" if subset == "car_ped" else "car + pedestrian + cyclist"
    ax.set_title(f"mAP@50, day vs night ({title})")
    ax.set_ylabel("mAP@50")
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    fig.tight_layout()
    fig.savefig(out / f"map50_day_night_{subset}.png")
    plt.close(fig)


def fig_threshold(metrics: dict, out: Path) -> None:
    tags = [t for t in THRESHOLDS if get(metrics, t, "night_test", "all", "mAP50") is not None]
    if not tags:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    refs = [("sup_day", "--"), ("sup_day_x2", ":"), ("oracle", "-.")]
    for ax, key, name in zip(axes, ["mAP50", "mAP50_95"], ["mAP@50", "mAP@50:95"]):
        xs = [THRESHOLDS[t] for t in tags]
        ys = [get(metrics, t, "night_test", "all", key) for t in tags]
        ax.plot(xs, ys, color=SERIES[0], linewidth=2, marker="o", markersize=8,
                markeredgecolor=SURFACE, markeredgewidth=2, label="Pseudo-label student")
        for ref, ls in refs:
            v = get(metrics, ref, "night_test", "all", key)
            if v is not None:
                ax.axhline(v, color=TEXT2, linestyle=ls, linewidth=1.2, label=label(ref))
        ax.set_xticks([0.3, 0.5, 0.7])
        ax.set_xlabel("Teacher confidence threshold τ")
        ax.set_ylabel(name)
        ax.set_title(f"Night test {name} vs τ")
    axes[1].legend(loc="upper left", bbox_to_anchor=(1, 1))
    fig.tight_layout()
    fig.savefig(out / "night_map_vs_threshold.png")
    plt.close(fig)


def fig_pseudo_quality(stats: dict, out: Path) -> None:
    q = stats.get("pseudo_quality") or {}
    if not q:
        return
    ts = sorted(q, key=float)
    xs = [float(t) for t in ts]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for i, key in enumerate(["precision", "recall"]):
        ys = [q[t][key] for t in ts]
        ax.plot(xs, ys, color=SERIES[i], linewidth=2, marker="o", markersize=8, markeredgecolor=SURFACE,
                markeredgewidth=2, label=key.capitalize())
        ax.annotate(key.capitalize(), (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", color=TEXT, fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_xticks(xs)
    ax.set_xlabel("Teacher confidence threshold τ")
    ax.set_ylabel("vs. night ground truth (IoU ≥ 0.5)")
    ax.set_title("Pseudo-label quality on night training images")
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(out / "pseudo_label_quality.png")
    plt.close(fig)


def fig_latency(bench: dict, out: Path) -> None:
    rows = [r for r in bench.get("rows", []) if r["mode"] == "forward"]
    if not rows:
        return
    names = [f"{label(r['model'])}\n{r['input'].removeprefix('1x3x')}" for r in rows]
    vals = [r["p50_ms"] for r in rows]
    fig, ax = plt.subplots(figsize=(max(6, 1.2 * len(rows)), 4.2))
    ax.bar(range(len(rows)), vals, width=0.6, color=SERIES[0], edgecolor=SURFACE)
    for i, r in enumerate(rows):
        ax.text(i, vals[i] * 1.08, f"{vals[i]:.1f} ms\n{r['params'] / 1e6:.1f}M params", ha="center",
                va="bottom", fontsize=7.5, color=TEXT2)
    ax.set_yscale("log")
    ax.set_ylim(top=max(vals) * 6)
    ax.set_xticks(range(len(rows)), names, fontsize=8)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("p50 latency (ms, log scale)")
    meta = bench.get("meta", {})
    ax.set_title(f"Forward latency, batch 1 — {meta.get('device', '')}")
    fig.tight_layout()
    fig.savefig(out / "latency_p50.png")
    plt.close(fig)


def fig_per_class(metrics: dict, out: Path) -> None:
    tags = [t for t in MODELS if t in metrics] + [t for t in metrics if t not in MODELS]
    series = {}
    for t in tags:
        r = metrics[t].get("night_test", {})
        pc = (r.get("all") or r.get("car_ped") or {}).get("per_class", {})
        if pc:
            series[label(t)] = [pc.get(c, {}).get("mAP50") for c in CLASS_NAMES]
    if not series:
        return
    colors = [SERIES[MODELS.index(t) % len(SERIES)] if t in MODELS else TEXT2 for t in tags if label(t) in series]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    bars(ax, CLASS_NAMES, series, colors, fmt="{:.2f}")
    ax.set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES, rotation=0, ha="center")
    ax.set_ylabel("AP@50")
    ax.set_title("Per-class AP@50 on night test")
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    fig.tight_layout()
    fig.savefig(out / "per_class_night_ap50.png")
    plt.close(fig)


def fmt(v, digits: int = 3) -> str:
    return "—" if v is None else f"{v:.{digits}f}"


def table(metrics: dict, bench: dict | None) -> str:
    tags = [t for t in MODELS if t in metrics] + [t for t in metrics if t not in MODELS]
    lines = ["| Model | Split | Classes | mAP@50 | mAP@50:95 | P | R | " + " | ".join(f"AP50 {c}" for c in CLASS_NAMES) + " |",
             "|---|---|---|---|---|---|---|" + "---|" * len(CLASS_NAMES)]
    for t in tags:
        for split in ("day_test", "night_test"):
            for subset in ("all", "car_ped"):
                r = metrics[t].get(split, {}).get(subset)
                if r is None:
                    continue
                pc = r.get("per_class", {})
                cells = [fmt(pc.get(c, {}).get("mAP50")) if c in pc else "—" for c in CLASS_NAMES]
                lines.append(f"| {label(t)} | {split.removesuffix('_test')} | {'3-class' if subset == 'all' else 'car+ped'} | "
                             f"{fmt(r['mAP50'])} | {fmt(r['mAP50_95'])} | {fmt(r['precision'])} | {fmt(r['recall'])} | "
                             + " | ".join(cells) + " |")
    out = "\n".join(lines) + "\n"
    if bench and bench.get("rows"):
        meta = bench.get("meta", {})
        out += (f"\nLatency: {meta.get('device', '')}, torch {meta.get('torch', '')}, batch 1, "
                f"fp16={meta.get('fp16')}, {meta.get('warmup')} warm-up + {meta.get('iters')} timed iterations.\n\n")
        out += "| Model | Mode | Input | p50 (ms) | p99 (ms) | Peak mem (MB) | Params (M) |\n|---|---|---|---|---|---|---|\n"
        for r in bench["rows"]:
            mem = "—" if r["peak_mem_mb"] is None else f"{r['peak_mem_mb']:.0f}"
            out += (f"| {label(r['model'])} | {r['mode']} | {r['input']} | {r['p50_ms']:.2f} | {r['p99_ms']:.2f} | "
                    f"{mem} | {r['params'] / 1e6:.2f} |\n")
    return out


def load(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", type=Path, default=Path("results/metrics.json"))
    ap.add_argument("--benchmark", type=Path, default=Path("results/benchmark.json"))
    ap.add_argument("--stats", type=Path, default=Path("data/datasets/stats.json"))
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()

    style()
    figs = args.out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    metrics, bench, stats = load(args.metrics), load(args.benchmark), load(args.stats)

    if metrics:
        fig_day_night(metrics, "car_ped", figs)
        fig_day_night(metrics, "all", figs)
        fig_threshold(metrics, figs)
        fig_per_class(metrics, figs)
        (args.out / "results_table.md").write_text(table(metrics, bench))
    else:
        print(f"no metrics at {args.metrics}, skipping metric figures")
    if stats:
        fig_pseudo_quality(stats, figs)
    if bench:
        fig_latency(bench, figs)
    for p in sorted(figs.glob("*.png")):
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
