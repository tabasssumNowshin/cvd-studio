#!/usr/bin/env python3
"""Command line of the CVD toolkit: simulate, identify, diff, daltonize, compare, evaluate.

    python cvd.py simulate  --image samples/plate.png --type deuteranopia --out plate_deutan.png
    python cvd.py simulate  --image samples/plate.png --type all --out plate_all_types.png
    python cvd.py identify  --original samples/plate.png --deficient plate_deutan.png
    python cvd.py identify  --deficient plate_deutan.png                 # single-image estimate
    python cvd.py diff      --original samples/plate.png --deficient plate_deutan.png --out plate_diff.png
    python cvd.py daltonize --image samples/plate.png --type deuteranopia --out plate_enhanced.png
    python cvd.py compare   --original samples/plate.png --deficient plate_deutan.png --type deuteranopia --out plate_sheet.png
    python cvd.py evaluate  --samples samples --out results

Images are read and written with OpenCV (BGR on disk, RGB inside). Nothing here is a
medical test: the identification says which of the three simulations an image is
closest to, not what a person sees.
"""
from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cvdlib as C  # noqa: E402

LABEL = {"protanopia": "Protanopia", "deuteranopia": "Deuteranopia", "tritanopia": "Tritanopia"}
ANALYSIS_SIDE, TRAIN_SIDE = 256, 128


# ---------------- image files ----------------
def read_rgb(path: str) -> np.ndarray:
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        sys.exit(f"Could not read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float64) / 255.0


def to_u8(img: np.ndarray) -> np.ndarray:
    return np.clip(C.rhu(np.clip(img, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)


def write_rgb(img: np.ndarray, path: str) -> None:
    if not cv2.imwrite(path, cv2.cvtColor(to_u8(img), cv2.COLOR_RGB2BGR)):
        sys.exit(f"Could not write image: {path}")
    print(f"wrote {path} ({img.shape[1]}x{img.shape[0]})")


def same_size(ref: np.ndarray, cand: np.ndarray) -> tuple[np.ndarray, bool]:
    """Resize the candidate to the reference size when the two differ."""
    if cand.shape[:2] == ref.shape[:2]:
        return cand, False
    return cv2.resize(to_u8(cand), (ref.shape[1], ref.shape[0]), interpolation=cv2.INTER_AREA).astype(np.float64) / 255.0, True


def strip(images: list[np.ndarray], labels: list[str] | None = None) -> np.ndarray:
    """Horizontal strip of same-height 8-bit images (with a small gap)."""
    u8 = [to_u8(im) for im in images]
    h = max(im.shape[0] for im in u8)
    padded = [np.full((h, im.shape[1], 3), 23, np.uint8) if im.shape[0] < h else im for im in u8]
    gap = np.full((h, 6, 3), 23, np.uint8)
    out = padded[0]
    for im in padded[1:]:
        out = np.concatenate([out, gap, im], axis=1)
    return out


# ---------------- helpers ----------------
def score_table(scores: dict) -> list[list[str]]:
    rows = []
    for t in C.TYPES:
        s = scores[t]
        rows.append([LABEL[t], f"{s['dE']['mean']:.2f}", f"{s['dE']['p95']:.1f}", f"{s['mse']:.1f}", f"{s['psnr']:.1f}", f"{s['ssim']:.3f}", f"{s['histCorr']:.3f}"])
    return rows


def print_table(head: list[str], rows: list[list[str]]) -> None:
    widths = [max(len(str(x)) for x in col) for col in zip(head, *rows)]
    for i, row in enumerate([head] + rows):
        print("  ".join(str(x).rjust(w) for x, w in zip(row, widths)))


def match_quality(mean_de: float) -> str:
    return "very close match" if mean_de < 3 else "close match" if mean_de < 8 else "weak match" if mean_de < 15 else "no close match"


def pair_summary(img: np.ndarray, cvd_type: str, strength: float) -> dict:
    small = C.fit_max(img, ANALYSIS_SIDE)
    sep = C.separability(small, cvd_type, strength)
    sep["rescue"] = C.pair_rescue(sep)
    return sep


def print_pairs(sep: dict) -> None:
    n = len(sep["pairs"])
    if not n:
        print("  dominant colour pairs: fewer than two colours")
        return
    rc = sep["rescue"]
    print(f"  dominant colour pairs distinct under the simulated deficiency: {sep['okBefore']} of {n} before, {sep['okAfter']} of {n} after daltonization (dE >= 10)")
    print(f"  confusable pairs rescued: {rc['rescued']} of {rc['confusable']}; distinct pairs lost: {rc['lost']}")
    for p in sorted(sep["pairs"], key=lambda p: p["before"]):
        state = "rescued" if p["before"] < 10 and p["after"] >= 10 else "lost" if p["before"] >= 10 and p["after"] < 10 else "confusable" if p["before"] < 10 else "distinct"
        print(f"    {to_u8(np.array([p['a']]))[0].tolist()} vs {to_u8(np.array([p['b']]))[0].tolist()}  original {p['orig']:5.1f}  before {p['before']:5.1f}  after {p['after']:5.1f}  {state}")


# ---------------- commands ----------------
def cmd_simulate(a: argparse.Namespace) -> None:
    img = read_rgb(a.image)
    if a.type == "all":
        write_rgb(strip([img] + [C.simulate(img, t) for t in C.TYPES]) / 255.0, a.out)
        print("  left to right: original, protanopia, deuteranopia, tritanopia")
    else:
        write_rgb(C.simulate(img, a.type), a.out)


def cmd_daltonize(a: argparse.Namespace) -> None:
    img = read_rgb(a.image)
    write_rgb(C.daltonize(img, a.type, a.strength), a.out)
    print(f"  error-signal daltonization for {LABEL[a.type]}, strength {a.strength:g}")
    print_pairs(pair_summary(img, a.type, a.strength))


def cmd_identify(a: argparse.Namespace) -> None:
    if a.deficient:
        defi = read_rgb(a.deficient)
    if a.original:
        orig = read_rgb(a.original)
        defi, resized = same_size(orig, defi)
        if resized:
            print(f"  deficient image resized to the original's size ({orig.shape[1]}x{orig.shape[0]})")
        small_o, small_d = C.fit_max(orig, ANALYSIS_SIDE), C.fit_max(defi, ANALYSIS_SIDE)
        scores = C.identify_two_image(small_o, small_d)
        means = np.array([scores[t]["dE"]["mean"] for t in C.TYPES])
        best = C.TYPES[int(means.argmin())]
        conf = C.confidence_from_distances(means)
        print(f"Two-image identification (compared at {small_o.shape[1]}x{small_o.shape[0]}): closest simulation is {LABEL[best]} - {match_quality(means.min())}")
        print("  confidence (inverse-distance share): " + ", ".join(f"{LABEL[t]} {100 * conf[i]:.0f}%" for i, t in enumerate(C.TYPES)))
        print("  prediction of each similarity measure alone: " + ", ".join(f"{name} -> {pick}" for name, pick in (("mean dE", LABEL[C.TYPES[int(means.argmin())]]),
              ("MSE", LABEL[min(C.TYPES, key=lambda t: scores[t]['mse'])]), ("SSIM", LABEL[max(C.TYPES, key=lambda t: scores[t]['ssim'])]),
              ("histogram correlation", LABEL[max(C.TYPES, key=lambda t: scores[t]['histCorr'])]))))
        print_table(["Simulation", "mean dE", "dE p95", "MSE", "PSNR", "SSIM", "hist corr"], score_table(scores))
        if a.diff_out:
            cmd_diff(argparse.Namespace(original=a.original, deficient=a.deficient, out=a.diff_out))
        return
    # single-image estimate
    train_dir = a.train_dir or os.path.join(os.path.dirname(os.path.abspath(__file__)), "samples")
    files = sorted(f for f in os.listdir(train_dir) if f.lower().endswith((".png", ".jpg", ".jpeg", ".webp")))
    if not files:
        sys.exit(f"no training images in {train_dir}")
    images, sigs = {}, {}
    for f in files:
        im = C.fit_max(read_rgb(os.path.join(train_dir, f)), TRAIN_SIDE)
        images[f] = im
        sigs[f] = C.scene_signature(im)
    query = C.fit_max(defi, ANALYSIS_SIDE)
    sig = C.scene_signature(query)
    samples = C.build_training_samples(images, augment=3)
    kept = [s for s in samples if C.scene_correlation(sigs[s["source"]], sig) <= 0.9]
    x = C.extract_features(query)
    probs = C.knn_predict(kept, x)
    pred = max(C.TYPES, key=lambda t: probs[t])
    X = np.array([s["x"] for s in kept])
    dist = np.sqrt(((X - X.mean(0) - (x - X.mean(0))) ** 2).sum(1))
    order = np.argsort(dist, kind="stable")[:5]
    print(f"Single-image identification (best effort): nearest simulated class is {LABEL[pred]}")
    print("  probability: " + ", ".join(f"{LABEL[t]} {100 * probs[t]:.0f}%" for t in C.TYPES))
    print(f"  training examples: {len(kept)} (same scene excluded: {len(samples) - len(kept)})")
    print("  nearest neighbours: " + "; ".join(f"{LABEL[kept[i]['label']]} d={dist[i]:.3f} ({kept[i]['source']})" for i in order))
    print("  This estimates which simulation an image resembles; it is not a measurement of anyone's vision.")
    if a.features:
        for name, value in zip(C.FEATURE_NAMES, x):
            print(f"    {name:38s} {value:.4f}")


def cmd_diff(a: argparse.Namespace) -> None:
    orig, defi = read_rgb(a.original), read_rgb(a.deficient)
    defi, resized = same_size(orig, defi)
    if resized:
        print(f"  deficient image resized to the original's size ({orig.shape[1]}x{orig.shape[0]})")
    cmp_ = C.compare_images(orig, defi)
    err = C.error_signal(orig, "deuteranopia")  # error signal against the default simulation
    print(f"Colour difference, original vs deficient image ({orig.shape[1]}x{orig.shape[0]}):")
    print(f"  dE*ab: mean {cmp_['dE']['mean']:.2f}, p95 {cmp_['dE']['p95']:.1f}, max {cmp_['dE']['max']:.1f}; share above 10: {100 * cmp_['dE']['frac10']:.1f}%, above 20: {100 * cmp_['dE']['frac20']:.1f}%")
    print(f"  MSE {cmp_['mse']:.1f}, PSNR {cmp_['psnr']:.1f} dB, SSIM {cmp_['ssim']:.3f}, histogram correlation {cmp_['histCorr']:.3f}")
    if a.out:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import gridspec

        de_map = C.delta_e_map(C.lab(orig), C.lab(defi))
        fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), constrained_layout=True)
        axes[0, 0].imshow(orig); axes[0, 0].set_title("Original"); axes[0, 1].imshow(defi); axes[0, 1].set_title("Deficient image")
        im = axes[1, 0].imshow(de_map, cmap="inferno", vmin=0, vmax=max(10.0, float(np.percentile(de_map, 99)))); axes[1, 0].set_title("dE*ab per pixel")
        fig.colorbar(im, ax=axes[1, 0], shrink=0.85)
        ex = np.abs(err).sum(-1)
        im2 = axes[1, 1].imshow(ex, cmap="viridis", vmin=0, vmax=max(1e-6, float(ex.max()))); axes[1, 1].set_title("Absolute error signal, original - deuteranopia simulation")
        fig.colorbar(im2, ax=axes[1, 1], shrink=0.85)
        for ax in axes.ravel():
            ax.axis("off")
        fig.savefig(a.out, dpi=110)
        plt.close(fig)
        print(f"wrote {a.out}")


def cmd_compare(a: argparse.Namespace) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    orig, defi = read_rgb(a.original), read_rgb(a.deficient)
    defi, _ = same_size(orig, defi)
    enh = C.daltonize(orig, a.type, a.strength)
    panels = [("Original", orig), (f"Simulated {LABEL[a.type]}", C.simulate(orig, a.type)), ("Deficient image (upload)", defi),
              (f"Daltonized for {LABEL[a.type]}", enh), ("Daltonized, as seen", C.simulate(enh, a.type))]
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.5), constrained_layout=True)
    for ax, (title, im) in zip(axes.ravel(), panels):
        ax.imshow(im); ax.set_title(title); ax.axis("off")
    fig.suptitle(f"CVD Studio - error-signal daltonization for {LABEL[a.type]}, strength {a.strength:g}. Not a medical device.", fontsize=11)
    fig.savefig(a.out, dpi=110)
    plt.close(fig)
    print(f"wrote {a.out}")
    print_pairs(pair_summary(orig, a.type, a.strength))


def cmd_evaluate(a: argparse.Namespace) -> None:
    import evaluate

    evaluate.main(a.samples, a.out)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Colour vision deficiency simulation, identification and image enhancement (see commands below).")
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("simulate", help="apply one standard RGB transformation matrix")
    s.add_argument("--image", required=True); s.add_argument("--type", default="deuteranopia", choices=list(C.TYPES) + ["all"]); s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_simulate)
    s = sub.add_parser("identify", help="which deficiency type the deficient image is closest to (two images), or a best-effort estimate from one image")
    s.add_argument("--original"); s.add_argument("--deficient", required=True); s.add_argument("--train-dir", help="folder of training images for the single-image estimate (default: python/samples)")
    s.add_argument("--features", action="store_true", help="print the 17 single-image features"); s.add_argument("--diff-out", help="also write the dE / error-signal figure here")
    s.set_defaults(fn=cmd_identify)
    s = sub.add_parser("diff", help="colour difference analysis: dE, MSE, PSNR, SSIM, histogram correlation, error signal")
    s.add_argument("--original", required=True); s.add_argument("--deficient", required=True); s.add_argument("--out")
    s.set_defaults(fn=cmd_diff)
    s = sub.add_parser("daltonize", help="error-signal enhancement for one deficiency type")
    s.add_argument("--image", required=True); s.add_argument("--type", default="deuteranopia", choices=list(C.TYPES)); s.add_argument("--strength", type=float, default=1.0); s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_daltonize)
    s = sub.add_parser("compare", help="side-by-side sheet: original, simulated, deficient, enhanced (matplotlib)")
    s.add_argument("--original", required=True); s.add_argument("--deficient", required=True); s.add_argument("--type", default="deuteranopia", choices=list(C.TYPES)); s.add_argument("--strength", type=float, default=1.0); s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_compare)
    s = sub.add_parser("evaluate", help="run the test protocol on the sample images (python evaluate.py)")
    s.add_argument("--samples", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "samples")); s.add_argument("--out", default="results")
    s.set_defaults(fn=cmd_evaluate)
    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    args.fn(args)
