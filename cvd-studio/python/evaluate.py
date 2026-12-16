#!/usr/bin/env python3
"""Evaluation of CVD Studio in Python: the protocol of the Evaluate tab.

8 sample images x 3 deficiency types x 5 perturbations = 120 test images with a
known label.
- Two-image identification: each test image is compared with the three
  simulations of its clean original; the smallest mean dE wins.
- Single-image identification: a distance-weighted 7-nearest-neighbour model
  (scikit-learn KNeighborsClassifier on the 17 mean-centred colour features)
  that never saw the source image of the test image (leave-one-image-out).
- Enhancement: dE between dominant colour pairs before and after daltonization.

    python evaluate.py [--samples samples] [--out results]

Writes identification_results.csv, enhancement_results.csv, summary.txt and
confusion_matrices.png into --out. The perturbations use OpenCV encoders, so the
numbers differ slightly from the browser page (which uses the browser's JPEG
encoder and resampler).
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time

import cv2
import numpy as np
from sklearn.metrics import confusion_matrix

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cvdlib as C  # noqa: E402

SIDE, TRAIN_SIDE = 256, 128
LABEL = {"protanopia": "Protanopia", "deuteranopia": "Deuteranopia", "tritanopia": "Tritanopia"}
SHORT = {"protanopia": "Protan.", "deuteranopia": "Deutan.", "tritanopia": "Tritan."}
MEASURES = (("dE", "mean dE", True), ("mse", "MSE", True), ("ssim", "SSIM", False), ("hist", "histogram correlation", False))


def str_seed(s: str) -> int:
    """Same string hash as the page, so the noise sequence is the same."""
    h = 7
    for ch in s:
        h = (h * 31 + ord(ch)) & 0xFFFFFFFF
    return h


def to_u8(img: np.ndarray) -> np.ndarray:
    return np.clip(C.rhu(np.clip(img, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)


def perturbations(seed: str) -> list[tuple[str, str, object]]:
    def jpeg(img):
        # OpenCV's JPEG codec expects BGR on both sides: encode and decode in BGR, convert once.
        # (Encoding an RGB array and converting the result again would swap red and blue.)
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(to_u8(img), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 60])
        return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB).astype(np.float64) / 255.0

    def rescale(img):
        h, w = img.shape[:2]
        half = cv2.resize(to_u8(img), (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA)
        return cv2.resize(half, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float64) / 255.0

    rnd = C.mulberry32(str_seed(seed + "noise"))

    def noise(img):
        values = ((np.array([rnd() for _ in range(img.size)]) - 0.5) * (10.0 / 255.0)).reshape(img.shape)
        return np.clip(img + values, 0.0, 1.0)

    return [("none", "exact simulation", lambda x: x), ("jpeg", "JPEG re-encoded (quality 60%)", jpeg),
            ("rescale", "downscaled 50% and back", rescale), ("bright", "15% brighter", lambda x: np.clip(x * 1.15, 0.0, 1.0)),
            ("noise", "uniform noise of +-5 levels", noise)], {"none": "exact", "jpeg": "JPEG q60", "rescale": "rescaled", "bright": "brighter", "noise": "noise"}


def scorer(base: np.ndarray):
    """Scores a candidate against the three simulations of the clean original."""
    sims = {t: C.simulate(base, t) for t in C.TYPES}
    lab_s = {t: C.lab(sims[t]) for t in C.TYPES}
    y_s = {t: C.luma(sims[t]) for t in C.TYPES}
    hist_s = {t: [C.channel_histogram(sims[t], c) for c in range(3)] for t in C.TYPES}

    def score(cand: np.ndarray) -> tuple[dict, dict]:
        lab_c, y_c = C.lab(cand), C.luma(cand)
        hist = [C.channel_histogram(cand, c) for c in range(3)]
        raw = {t: {"dE": C.delta_e_stats(lab_c, lab_s[t])["mean"], "mse": C.mse(cand, sims[t]), "ssim": C.ssim(y_c, y_s[t]),
                   "hist": sum(C.pearson(hist[c], hist_s[t][c]) for c in range(3)) / 3.0} for t in C.TYPES}
        by = {k: min(C.TYPES, key=lambda t: raw[t][k]) if low else max(C.TYPES, key=lambda t: raw[t][k]) for k, _, low in MEASURES}
        return raw, by

    return score


def load_samples(folder: str) -> list[tuple[str, np.ndarray]]:
    files = sorted(f for f in os.listdir(folder) if f.lower().endswith((".png", ".jpg", ".jpeg")))
    if not files:
        sys.exit(f"no sample images in {folder}")
    out = []
    for f in files:
        bgr = cv2.imread(os.path.join(folder, f), cv2.IMREAD_COLOR)
        if bgr is None:
            sys.exit(f"could not read {f}")
        name = os.path.splitext(f)[0]
        out.append((name, C.fit_max(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float64) / 255.0, SIDE)))
    return out


def main(samples_dir: str, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    samples = load_samples(samples_dir)
    # training set for the single-image model: every sample at 128 px, 9 variants, 3 simulations each
    train_sources = {name: C.fit_max(img, TRAIN_SIDE) for name, img in samples}
    training = C.build_training_samples(train_sources, augment=3)
    X_all = np.array([s["x"] for s in training])
    from sklearn.neighbors import KNeighborsClassifier

    rows = []
    perts, short = perturbations("")
    for name, base in samples:
        score = scorer(base)
        kept = [i for i, s in enumerate(training) if s["source"] != name]
        X, y = X_all[kept], np.array([training[i]["label"] for i in kept])
        model = KNeighborsClassifier(n_neighbors=7, weights="distance").fit(X - X.mean(0), y)
        for t in C.TYPES:
            sim = C.simulate(base, t)
            for pid, pname, fn in perturbations(name + t)[0]:
                cand = fn(sim)
                raw, by = score(cand)
                x = C.extract_features(cand)
                probs = model.predict_proba(x[None] - X.mean(0))[0]
                single = model.classes_[int(probs.argmax())]
                # the library's own k-NN must agree with scikit-learn
                lib = C.knn_predict([training[i] for i in kept], x)
                assert max(lib, key=lib.get) == single, (name, t, pid, lib, single)
                rows.append({"image": name, "true_type": t, "perturbation": pname, "two_image_prediction": by["dE"],
                             "single_image_prediction": single, "single_image_confidence": f"{probs.max():.3f}",
                             "prediction_by_mse": by["mse"], "prediction_by_ssim": by["ssim"], "prediction_by_histogram": by["hist"]})
    with open(os.path.join(out_dir, "identification_results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"{len(rows)} test images in {time.time() - t0:.1f} s")

    # ---- identification ----
    two = np.array([r["two_image_prediction"] for r in rows]); one = np.array([r["single_image_prediction"] for r in rows]); true = np.array([r["true_type"] for r in rows])
    cm_two, cm_one = confusion_matrix(true, two, labels=list(C.TYPES)), confusion_matrix(true, one, labels=list(C.TYPES))
    acc_two, acc_one = float((two == true).mean()), float((one == true).mean())
    lines = [f"Two-image identification: {100 * acc_two:.1f}% correct ({int((two == true).sum())} of {len(rows)})",
             f"Single-image identification: {100 * acc_one:.1f}% correct ({int((one == true).sum())} of {len(rows)})"]
    print("\n".join(lines))

    def show(cm, title):
        print(f"\n{title} (rows: true, columns: predicted)")
        print("          " + "".join(f"{SHORT[t]:>10s}" for t in C.TYPES) + "      total")
        for i, t in enumerate(C.TYPES):
            print(f"{SHORT[t]:>10s}" + "".join(f"{int(v):10d}" for v in cm[i]) + f"{int(cm[i].sum()):11d}")

    show(cm_two, "Confusion matrix, two-image mode"); show(cm_one, "Confusion matrix, single-image mode")
    print("\nAccuracy per perturbation")
    per_pert = []
    for pid, pname, _ in perts:
        idx = [i for i, r in enumerate(rows) if r["perturbation"] == pname]
        a, b = float((two[idx] == true[idx]).mean()), float((one[idx] == true[idx]).mean())
        per_pert.append((pid, pname, len(idx), a, b))
        print(f"  {pname:32s} n={len(idx):3d}  two-image {100 * a:5.1f}%   single-image {100 * b:5.1f}%")
    print("\nEach similarity measure alone (two-image mode)")
    per_measure = []
    for key, mname, _ in MEASURES:
        col = {"dE": "two_image_prediction", "mse": "prediction_by_mse", "ssim": "prediction_by_ssim", "hist": "prediction_by_histogram"}[key]
        pred = np.array([r[col] for r in rows])
        rg = int(((pred != true) & np.isin(pred, ["protanopia", "deuteranopia"]) & np.isin(true, ["protanopia", "deuteranopia"])).sum())
        tri = int((((pred == "tritanopia") | (true == "tritanopia")) & (pred != true)).sum())
        acc = float((pred == true).mean())
        per_measure.append((mname, acc, rg, tri))
        print(f"  {mname:22s} {100 * acc:5.1f}%   protanopia<->deuteranopia errors {rg:2d}   errors involving tritanopia {tri:2d}")
    lines += ["", "Accuracy per perturbation"] + [f"  {pn}: n={n}, two-image {100 * a:.1f}%, single-image {100 * b:.1f}%" for _, pn, n, a, b in per_pert]
    lines += ["", "Each similarity measure alone (two-image mode)"] + [f"  {m}: {100 * acc:.1f}%, protanopia<->deuteranopia errors {rg}, errors involving tritanopia {tri}" for m, acc, rg, tri in per_measure]

    # ---- enhancement ----
    enh_rows, tot = [], {"pairs": 0, "before": 0, "after": 0, "conf": 0, "rescued": 0, "lost": 0}
    print("\nEnhancement: dominant colour pairs distinct (dE >= 10) under the simulated deficiency")
    for name, base in samples:
        for t in C.TYPES:
            sep = C.separability(base, t, 1.0)
            rc = C.pair_rescue(sep)
            n = len(sep["pairs"])
            enh_rows.append({"image": name, "deficiency": t, "pairs": n, "distinct_before": sep["okBefore"], "distinct_after": sep["okAfter"],
                             "confusable_before": rc["confusable"], "rescued": rc["rescued"], "lost": rc["lost"],
                             "mean_pair_dE_before": f"{sep['meanBefore']:.2f}" if n else "", "mean_pair_dE_after": f"{sep['meanAfter']:.2f}" if n else "",
                             "chrom_edge_simulated": f"{C.chrom_edge(C.lab(C.simulate(base, t))):.3f}"})
            for k, v in (("pairs", n), ("before", sep["okBefore"]), ("after", sep["okAfter"]), ("conf", rc["confusable"]), ("rescued", rc["rescued"]), ("lost", rc["lost"])):
                tot[k] += v
            extra = f", {rc['rescued']} of {rc['confusable']} confusable rescued" + (f", {rc['lost']} lost" if rc["lost"] else "")
            print(f"  {name:10s} {LABEL[t]:13s} {sep['okBefore']:2d} -> {sep['okAfter']:2d} of {n:2d}, mean pair dE {sep['meanBefore']:5.1f} -> {sep['meanAfter']:5.1f}{extra}")
    with open(os.path.join(out_dir, "enhancement_results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(enh_rows[0]))
        w.writeheader(); w.writerows(enh_rows)
    enh_lines = [f"Colour pairs distinct under the simulated deficiency: {tot['before']} of {tot['pairs']} before daltonization, {tot['after']} after.",
                 f"Confusable pairs rescued: {tot['rescued']} of {tot['conf']}; distinct pairs lost: {tot['lost']}."]
    print("\n" + "\n".join(enh_lines))
    with open(os.path.join(out_dir, "summary.txt"), "w") as f:
        f.write("\n".join(lines + ["", "Enhancement"] + enh_lines) + "\n")

    # ---- figure ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), constrained_layout=True)
    for ax, cm, title in ((axes[0], cm_two, "Two-image mode"), (axes[1], cm_one, "Single-image mode")):
        ax.imshow(cm, cmap="Blues", vmin=0)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{cm[i, j]}\n{100 * cm[i, j] / max(1, cm[i].sum()):.0f}%", ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "#1a1a1a", fontsize=9)
        ax.set_xticks(range(3), [SHORT[t] for t in C.TYPES]); ax.set_yticks(range(3), [SHORT[t] for t in C.TYPES])
        ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(f"{title}: {100 * (acc_two if ax is axes[0] else acc_one):.1f}% correct")
    x = np.arange(len(per_pert))
    axes[2].bar(x - 0.2, [100 * a for _, _, _, a, _ in per_pert], 0.4, label="two-image")
    axes[2].bar(x + 0.2, [100 * b for _, _, _, _, b in per_pert], 0.4, label="single-image")
    axes[2].set_xticks(x, [short[pid] for pid, _, _, _, _ in per_pert])
    axes[2].set_ylim(0, 105); axes[2].set_ylabel("accuracy (%)"); axes[2].set_title("Accuracy per perturbation"); axes[2].legend(loc="lower right")
    fig.suptitle(f"CVD Studio evaluation on {len(rows)} simulated test images (synthetic input; not a clinical measure)", fontsize=11)
    fig.savefig(os.path.join(out_dir, "confusion_matrices.png"), dpi=110)
    plt.close(fig)
    print(f"\nwrote CSV files, summary.txt and confusion_matrices.png to {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Evaluation of CVD Studio on simulated test images.")
    ap.add_argument("--samples", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "samples"))
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"))
    a = ap.parse_args()
    main(a.samples, a.out)
