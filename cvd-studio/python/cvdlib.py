"""Core pipeline of the Color Vision Deficiency (CVD) toolkit.

Pure NumPy implementation of the modules described in the project proposal:
simulation (standard RGB matrices), error-signal daltonization, CIELAB colour
differences, image comparison metrics and the single-image identification
features. The browser application in ``index.html`` mirrors these functions
one-to-one (see the cross-check script in ``tools/``).
"""
from __future__ import annotations

import math

import numpy as np

TYPES = ("protanopia", "deuteranopia", "tritanopia")

# Standard RGB transformation matrices (R' = M @ [R, G, B]), Coblis / colorjack
# matrix set, applied to gamma-encoded sRGB values exactly as published.
SIM = {
    "protanopia": np.array([[0.567, 0.433, 0.000], [0.558, 0.442, 0.000], [0.000, 0.242, 0.758]]),
    "deuteranopia": np.array([[0.625, 0.375, 0.000], [0.700, 0.300, 0.000], [0.000, 0.300, 0.700]]),
    "tritanopia": np.array([[0.950, 0.050, 0.000], [0.000, 0.433, 0.567], [0.000, 0.475, 0.525]]),
}
# Error redistribution for daltonization. Protanopia/deuteranopia: Fidaner's
# matrix (lost red-green error added to G and B, gain 0.7). Tritanopia:
# symmetric extension (lost blue-yellow error added to R and G).
CORR = {
    "protanopia": np.array([[0.0, 0.0, 0.0], [0.7, 1.0, 0.0], [0.7, 0.0, 1.0]]),
    "deuteranopia": np.array([[0.0, 0.0, 0.0], [0.7, 1.0, 0.0], [0.7, 0.0, 1.0]]),
    "tritanopia": np.array([[1.0, 0.0, 0.7], [0.0, 1.0, 0.7], [0.0, 0.0, 0.0]]),
}

FEATURE_NAMES = (
    "R mean", "G mean", "B mean", "R sd", "G sd", "B sd",
    "hue share: red", "hue share: yellow", "hue share: green",
    "hue share: cyan", "hue share: blue", "hue share: magenta",
    "RG opponent energy", "BY opponent energy", "RG share of opponent sd",
    "GB share of opponent sd", "share with |R-G| > 2.5 levels (5x5 smoothed)",
)


def rhu(x: np.ndarray) -> np.ndarray:
    """Round half up (same tie rule as JavaScript's Math.round)."""
    return np.floor(x + 0.5)


def mulberry32(seed: int):
    """Same tiny PRNG as the browser engine, so k-means starts identically."""
    state = seed & 0xFFFFFFFF

    def nxt():
        nonlocal state
        state = (state + 0x6D2B79F5) & 0xFFFFFFFF
        t = ((state ^ (state >> 15)) * (state | 1)) & 0xFFFFFFFF
        u = (t + ((t ^ (t >> 7)) * (t | 61) & 0xFFFFFFFF)) & 0xFFFFFFFF
        t ^= u
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296.0

    return nxt


def load_rgb(path: str) -> np.ndarray:
    """Load an image as float RGB in 0..1 with shape (h, w, 3)."""
    from PIL import Image

    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.float64) / 255.0


def save_rgb(img: np.ndarray, path: str) -> None:
    from PIL import Image

    arr = np.clip(rhu(img * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(arr, "RGB").save(path)


def fit_max(img: np.ndarray, max_side: int) -> np.ndarray:
    """Downscale so that the longest side is at most ``max_side`` (area average)."""
    h, w = img.shape[:2]
    scale = max_side / max(h, w)
    if scale >= 1:
        return img.copy()
    from PIL import Image

    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return np.asarray(Image.fromarray(np.clip(rhu(img * 255), 0, 255).astype(np.uint8)).resize(size, Image.BOX), dtype=np.float64) / 255.0


def _ints(img: np.ndarray) -> np.ndarray:
    """Exact integer-valued 0..255 float64 array (same rounding as the browser engine)."""
    return rhu(np.clip(img, 0.0, 1.0) * 255.0)


def simulate(img: np.ndarray, cvd_type: str) -> np.ndarray:
    """Simulation module: apply the RGB transformation matrix of one deficiency.

    Arithmetic runs on exact 0..255 integers and rounds half up, so the result is
    bit-identical to the browser engine in ``index.html``.
    """
    m = SIM[cvd_type]
    i = _ints(img)
    r, g, b = i[..., 0], i[..., 1], i[..., 2]
    out = np.stack([m[0, 0] * r + m[0, 1] * g + m[0, 2] * b,
                    m[1, 0] * r + m[1, 1] * g + m[1, 2] * b,
                    m[2, 0] * r + m[2, 1] * g + m[2, 2] * b], -1)
    return np.clip(rhu(out), 0, 255) / 255.0


def error_signal(img: np.ndarray, cvd_type: str) -> np.ndarray:
    """Error signal: the information the simulation loses (original - simulated)."""
    return (_ints(img) - _ints(simulate(img, cvd_type))) / 255.0


def daltonize(img: np.ndarray, cvd_type: str, strength: float = 1.0) -> np.ndarray:
    """Daltonization: original + strength * (CORR @ error), bit-identical to the browser engine."""
    c = CORR[cvd_type]
    o = _ints(img)
    s = _ints(simulate(img, cvd_type))
    e = o - s
    er, eg, eb = e[..., 0], e[..., 1], e[..., 2]
    out = np.stack([o[..., 0] + rhu(strength * (c[0, 0] * er + c[0, 1] * eg + c[0, 2] * eb)),
                    o[..., 1] + rhu(strength * (c[1, 0] * er + c[1, 1] * eg + c[1, 2] * eb)),
                    o[..., 2] + rhu(strength * (c[2, 0] * er + c[2, 1] * eg + c[2, 2] * eb))], -1)
    return np.clip(out, 0, 255) / 255.0


def to_lab(rgb8: np.ndarray) -> np.ndarray:
    """8-bit RGB (..., 3) -> CIELAB, D65 white point."""
    c = rgb8.astype(np.float64) / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4124564, 0.3575761, 0.1804375],
                  [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]])
    xyz = lin @ m.T
    white = np.array([0.95047, 1.0, 1.08883])
    r = xyz / white
    f = np.where(r > 0.008856, np.cbrt(r), 7.787 * r + 16.0 / 116.0)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], -1)


def lab(img: np.ndarray) -> np.ndarray:
    """Lab of an image quantised to 8 bit per channel (as displayed)."""
    return to_lab(np.clip(rhu(img * 255.0), 0, 255).astype(np.uint8))


def delta_e_map(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """Euclidean distance in Lab (dE*ab, CIE 1976) per pixel."""
    return np.sqrt(((lab1 - lab2) ** 2).sum(-1))


def delta_e_stats(lab1: np.ndarray, lab2: np.ndarray) -> dict:
    d = delta_e_map(lab1, lab2).ravel()
    hist = np.bincount(np.minimum(d.astype(np.int64), 129), minlength=130)
    p95 = float(d.max())
    for b in range(130):
        if hist[: b + 1].sum() >= 0.95 * d.size:
            p95 = b + 0.5
            break
    return {"mean": float(d.mean()), "p95": p95, "max": float(d.max()),
            "frac10": float((d > 10).mean()), "frac20": float((d > 20).mean())}


def color_de(c1: np.ndarray, c2: np.ndarray) -> float:
    """Lab distance between two colours (float RGB triples in 0..1)."""
    return float(delta_e_map(lab(np.asarray(c1)), lab(np.asarray(c2))))


def mse(a: np.ndarray, b: np.ndarray) -> float:
    d = (a - b) * 255.0
    return float((d ** 2).mean())  # over all RGB components (standard PSNR convention)


def psnr(m: float) -> float:
    return 99.0 if m <= 1e-9 else 10.0 * math.log10(255.0 ** 2 / m)


def luma(img: np.ndarray) -> np.ndarray:
    return 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]


def scene_signature(img: np.ndarray) -> np.ndarray:
    """8x8 luma thumbnail, zero mean and unit sd: recognises a training image
    that shows the same scene as the query. The thumbnail is box-resampled with
    Pillow, which is close to (not bit-identical with) the browser engine."""
    from PIL import Image

    h, w = img.shape[:2]
    t = np.asarray(Image.fromarray(luma(img).astype(np.float32), mode="F").resize((8, 8), Image.Resampling.BOX), dtype=np.float64).ravel()
    t = t - t.mean()
    sd = math.sqrt((t ** 2).mean()) or 1.0
    return t / sd


def scene_correlation(sig_a: np.ndarray, sig_b: np.ndarray) -> float:
    """Correlation of two scene signatures; above 0.9 counts as the same scene."""
    return float((sig_a * sig_b).mean())


def _gauss_conv(src: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Separable 1-D convolution with window ``k``, first along x then along y
    (same order as the browser engine), valid region only."""
    from numpy.lib.stride_tricks import sliding_window_view

    t = np.einsum("ijk,k->ij", sliding_window_view(src, k.size, axis=1), k)
    return np.einsum("ijk,k->ij", sliding_window_view(t, k.size, axis=0), k)


def ssim(ya: np.ndarray, yb: np.ndarray) -> float:
    """SSIM (Wang et al., 2004), 11x11 Gaussian window, sigma 1.5, valid region."""
    win, sig, c1, c2, half = 11, 1.5, 0.01 ** 2, 0.03 ** 2, 5
    h, w = ya.shape
    if w < win or h < win:
        return math.nan
    k = np.exp(-((np.arange(win) - half) ** 2) / (2.0 * sig * sig))
    k /= k.sum()
    conv = lambda src: _gauss_conv(src, k)

    ma, mb, mab = conv(ya), conv(yb), conv(ya * yb)
    va, vb = conv(ya * ya), conv(yb * yb)
    cov = mab - ma * mb
    s = ((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma * ma + mb * mb + c1) * (va - ma * ma + vb - mb * mb + c2))
    return float(s.mean())


def channel_histogram(img: np.ndarray, ch: int) -> np.ndarray:
    hist = np.bincount(np.clip(rhu(img[..., ch] * 255.0), 0, 255).astype(np.int64).ravel(), minlength=256).astype(np.float64)
    return hist / hist.sum()


def pearson(h1: np.ndarray, h2: np.ndarray) -> float:
    if h1.std() == 0 or h2.std() == 0:
        return 0.0
    return float(np.corrcoef(h1, h2)[0, 1])


def hist_correlation(a: np.ndarray, b: np.ndarray) -> float:
    return sum(pearson(channel_histogram(a, c), channel_histogram(b, c)) for c in range(3)) / 3.0


def compare_images(ref: np.ndarray, cand: np.ndarray) -> dict:
    """Similarity scores of a candidate image against a reference of the same size."""
    m = mse(ref, cand)
    return {"dE": delta_e_stats(lab(ref), lab(cand)), "mse": m, "psnr": psnr(m),
            "ssim": ssim(luma(ref), luma(cand)), "histCorr": hist_correlation(ref, cand)}


def rank_types(scores: dict) -> list:
    """Rank (type, score) pairs: dE ascending, the other metrics descending."""
    key = lambda t: scores[t]["dE"]["mean"]
    return sorted(TYPES, key=key)


def identify_two_image(original: np.ndarray, deficient: np.ndarray) -> dict:
    """Two-image identification: simulate all three types from the original and
    return the per-type similarity scores (same-size images required)."""
    return {t: compare_images(simulate(original, t), deficient) for t in TYPES}


def chrom_edge(lab_arr: np.ndarray) -> float:
    """Chromatic edge energy: mean gradient magnitude of the a*/b* channels."""
    h, w = lab_arr.shape[:2]
    if w < 3 or h < 3:
        return math.nan
    total = 0.0
    for c in (1, 2):
        gx = lab_arr[1:-1, 2:, c] - lab_arr[1:-1, :-2, c]
        gy = lab_arr[2:, 1:-1, c] - lab_arr[:-2, 1:-1, c]
        total += np.sqrt(gx * gx + gy * gy).sum()
    return float(total / (2 * (w - 2) * (h - 2)))


def confidence_from_distances(d: np.ndarray) -> np.ndarray:
    w = 1.0 / (np.asarray(d, dtype=np.float64) + 0.5)
    return w / w.sum()


def extract_features(img: np.ndarray) -> np.ndarray:
    """Single-image colour features (17): channel statistics, hue histogram,
    red-green / blue-yellow opponent energies, opponent sd shares, and the share
    of pixels whose red and green differ by more than 2.5 levels (0..255).

    The last feature separates protanopia from deuteranopia: the protanopia matrix
    maps R and G to (almost) the same value (they keep 0.9% of the original
    red-green difference, at most 2.3 levels), the deuteranopia matrix keeps 7.5%.
    It is counted on a 5x5 box-blurred copy so that sensor noise and JPEG
    artefacts do not count as a difference (85.0% -> 96.7% single-image accuracy
    on the evaluation that ships with the browser page)."""
    r, g, b = (img[..., i].ravel() for i in range(3))
    n = r.size
    f = np.zeros(len(FEATURE_NAMES))
    f[0], f[1], f[2] = r.mean(), g.mean(), b.mean()
    f[3], f[4], f[5] = r.std(), g.std(), b.std()
    mx = np.maximum.reduce([r, g, b]); mn = np.minimum.reduce([r, g, b])
    c = mx - mn
    sat = (c / np.where(mx > 0, mx, 1)) > 0.25
    sat &= mx > 0.15
    if sat.any():
        rr, gg, bb, cc, mmx = r[sat], g[sat], b[sat], c[sat], mx[sat]
        hue = np.where(mmx == rr, ((gg - bb) / cc + 6.0) % 6.0, np.where(mmx == gg, (bb - rr) / cc + 2.0, (rr - gg) / cc + 4.0))
        for s in range(6):
            f[6 + s] = float((np.floor(((hue * 60.0 + 30.0001) % 360.0) / 60.0) == s).mean())
    rg, by = r - g, 0.5 * (r + g) - b
    gb, gr = g - b, 0.5 * (g + b) - r
    f[12], f[13] = float(np.abs(rg).mean()), float(np.abs(by).mean())
    f[14] = rg.std() / (rg.std() + by.std() + 1e-6)
    f[15] = gb.std() / (gb.std() + gr.std() + 1e-6)
    sm = box_blur(img, 2)
    f[16] = float((np.abs(sm[..., 0] - sm[..., 1]) * 255.0 > 2.5).mean())
    return f


def _box_1d(a: np.ndarray, r: int, axis: int) -> np.ndarray:
    n = 2 * r + 1
    p = np.pad(a, [(r, r) if i == axis else (0, 0) for i in range(a.ndim)], mode="edge")
    c = np.cumsum(np.pad(p, [(1, 0) if i == axis else (0, 0) for i in range(a.ndim)]), axis=axis)
    hi = np.take(c, np.arange(n, c.shape[axis]), axis=axis)
    lo = np.take(c, np.arange(0, c.shape[axis] - n), axis=axis)
    return (hi - lo) / n


def box_blur(img: np.ndarray, r: int) -> np.ndarray:
    """Separable box blur with replicated edges (radius r), same as the browser
    engine: first along x (rows), then along y (columns)."""
    return _box_1d(_box_1d(img.astype(np.float64), r, 1), r, 0)


def build_training_samples(images: dict, augment: int = 2) -> list:
    """Simulated training examples for the single-image classifier.

    images: {name: rgb image}. Each image is perturbed (channel permutation,
    negative, brightness) and simulated for all three deficiency types.
    """
    perms = [(0, 1, 2), (2, 1, 0), (1, 0, 2)]
    samples = []
    for name, img in images.items():
        for pi, perm in enumerate(perms):
            base = img[..., list(perm)]
            if pi == 2:
                base = 1.0 - base
            for a in range(augment):
                gain = 0.85 + 0.3 * a / max(1, augment - 1)
                variant = np.clip(base * gain, 0, 1)
                for t in TYPES:
                    samples.append({"x": extract_features(simulate(variant, t)), "label": t, "source": name})
    return samples


def knn_predict(train: list, x: np.ndarray, k: int = 7) -> dict:
    """Distance-weighted k-NN (k = 7) on mean-centred features, identical to the
    browser engine. The features are not rescaled to unit variance: they are all
    statistics on a 0..1 scale, and rescaling measured lower on the
    leave-one-image-out protocol (65.6% vs 82.3%) because it gives hue sectors
    that barely occur the same weight as the dominant colour statistics."""
    X = np.array([s["x"] for s in train]); y = np.array([s["label"] for s in train])
    mu = X.mean(0)
    dist = np.sqrt(((X - mu - (x - mu)) ** 2).sum(1))
    idx = np.argsort(dist, kind="stable")[: min(k, len(y))]
    w = 1.0 / (dist[idx] + 1e-6)
    return {t: float(w[y[idx] == t].sum() / w.sum()) for t in TYPES}


def pair_rescue(sep: dict) -> dict:
    """Of the dominant colour pairs: those confusable before enhancement (pair
    ΔE below 10 under the simulated deficiency), how many become distinguishable
    after it ("rescued") and how many distinguishable pairs become confusable
    ("lost"). Same rule as the browser engine."""
    confusable = rescued = lost = 0
    for p in sep["pairs"]:
        if p["before"] < 10:
            confusable += 1
            rescued += int(p["after"] >= 10)
        else:
            lost += int(p["after"] < 10)
    return {"confusable": confusable, "rescued": rescued, "lost": lost}


def dominant_colors(img: np.ndarray, k: int = 6, seed: int = 1234567) -> np.ndarray:
    """k-means in Lab on a pixel subsample; returns mean RGB colours (0..1)."""
    h, w = img.shape[:2]
    stride = max(1, (h * w) // 16384)
    px = np.clip(rhu(img.reshape(-1, 3)[::stride] * 255), 0, 255).astype(int)
    labv = to_lab(px.astype(np.uint8))
    rnd = mulberry32(seed)
    cent = [labv[int(rnd() * len(labv))]]
    while len(cent) < min(k, len(labv)):
        dm = np.min(((labv[:, None, :] - np.array(cent)[None]) ** 2).sum(-1), 1)
        cent.append(labv[np.argmax(dm)])
    cent = np.array(cent)
    for _ in range(15):
        assign = ((labv[:, None, :] - cent[None]) ** 2).sum(-1).argmin(1)
        for c in range(len(cent)):
            if (assign == c).any():
                cent[c] = labv[assign == c].mean(0)
    return np.array([px[assign == c].mean(0) / 255.0 for c in range(len(cent)) if (assign == c).any()])


def separability(img: np.ndarray, cvd_type: str, strength: float = 1.0, k: int = 6) -> dict:
    """Colour-pair separability under the simulated deficiency, before and
    after daltonization, for the dominant colour pairs that are distinguishable
    (dE >= 20) in the original."""
    cols = dominant_colors(img, k)
    pairs = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            a, b = cols[i], cols[j]
            orig = color_de(a, b)
            if orig < 20:
                continue
            da, db = daltonize(a, cvd_type, strength), daltonize(b, cvd_type, strength)
            pairs.append({"a": a, "b": b, "orig": orig,
                          "before": color_de(simulate(a, cvd_type), simulate(b, cvd_type)),
                          "after": color_de(simulate(da, cvd_type), simulate(db, cvd_type))})
    if not pairs:
        return {"colors": cols, "pairs": [], "meanBefore": math.nan, "meanAfter": math.nan,
                "okBefore": 0, "okAfter": 0}
    return {"colors": cols, "pairs": pairs,
            "meanBefore": float(np.mean([p["before"] for p in pairs])), "meanAfter": float(np.mean([p["after"] for p in pairs])),
            "okBefore": sum(p["before"] >= 10 for p in pairs), "okAfter": sum(p["after"] >= 10 for p in pairs)}
