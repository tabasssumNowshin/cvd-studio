# File guide

What every file in this repository is for, what is inside it, and how the files work together. The project is one pipeline in three shapes: a browser page (`index.html`), a Python package (`python/`), and a notebook (`notebooks/`). The pipeline is: load image → RGB conversion → simulate protanopia, deuteranopia, tritanopia → identify the deficiency → colour difference analysis → daltonization → side-by-side comparison. It is an image-processing demonstration, not a medical test.

## Top level

### `index.html`

The whole web application in one self-contained file (about 1900 lines, no build step, no external requests): open it in a browser or serve it from Vercel. It is generated from source modules that are pasted in, in this order:

1. **Styles** — responsive CSS (single-column below 640 px, scrollable tables, lightbox for image previews).
2. **Markup** — six tabs: *Simulate*, *Identify*, *Compare* (colour difference between original and deficient image), *Enhance* (daltonization), *Compare all* (original, simulated, uploaded, enhanced side by side) and *Evaluate* (the 120-image test protocol).
3. **`CVD` (engine)** — the algorithms: the three simulation matrices, error signal and daltonization, CIELAB conversion and ΔE statistics, MSE/PSNR, SSIM, per-channel histogram correlation, two-image identification, the 17 single-image features, mean-centred 7-nearest-neighbour classification, dominant-colour extraction and pair separability.
4. **`SAMPLES`** — draws the eight built-in sample images procedurally on canvas (Ishihara-style plate, traffic lights, bar chart, pie chart, fruit, map, heatmap, colour palette), so the page ships without image files.
5. **`APP`** — state, tab switching, file upload and drag-and-drop with validation, canvases, downloads.
6. **Views** — one builder per tab, producing the result tables and explanations.
7. **Evaluation** — the test protocol of the *Evaluate* tab (120 simulated test images, confusion matrices, per-perturbation accuracy, enhancement scoring).

Every number the page shows is computed in the browser from the images; nothing is hard-coded.

### `README.md`

The main documentation: what the project does, how to run it (page, Colab, Python), how to push it to GitHub and deploy it on Vercel, a table mapping each requirement of the project proposal to the place that implements it, the algorithms in short, the measured evaluation results, the limits of the method, and the sources of the matrices.

### `FILES.md`

This file.

### `LICENSE`

MIT licence text. You may use, change and redistribute the project freely; keep the notice.

### `.gitignore`

Keeps generated content out of the repository: Python byte-code caches (`__pycache__/`, `*.pyc`), the `results/` folder written by `cvd.py evaluate`, Jupyter checkpoints, Vercel's `.vercel` folder, editor and OS noise.

### `vercel.json`

Vercel configuration for a static site: `cleanUrls` (serves `/identify` style URLs without `.html`), `trailingSlash: false`, and `"framework": null`, which pins the Framework Preset to *Other*. The last one matters: without it, Vercel finds `python/requirements.txt`, assumes the repository is a Python application and fails with `PYTHON_ENTRYPOINT_NOT_FOUND`. No build command or output directory is needed because `index.html` sits at the root.

## `notebooks/`

### `CVD_Studio_Colab.ipynb`

The pipeline as a Google Colab notebook, following the proposal's tool list (Python, Colab, OpenCV, NumPy, Matplotlib, scikit-learn). The first cell locates the `python/` folder (clone the repository or upload the folder) and the later cells run, in order: input and BGR→RGB conversion; simulation of the three deficiencies; two-image identification with confidence and per-measure scores; single-image identification with the 17 features and a scikit-learn cross-check; colour difference analysis (ΔE statistics, MSE, PSNR, SSIM, histogram correlation, error-signal and ΔE figures); daltonization with the rescued/lost colour-pair summary; and the full evaluation with confusion matrices and CSV tables. Colab already has the required libraries, so nothing is installed.

## `python/`

### `cvdlib.py`

The algorithms, shared by the command line and the notebook, and kept numerically identical to the browser engine (verified by a cross-check harness). Groups of functions:

- **Colour maths** — `simulate` (the three RGB matrices), `error_signal` and `daltonize` (error-signal enhancement with strength parameter), `to_lab`/`lab`/`delta_e_map`/`delta_e_stats`/`color_de` (CIELAB ΔE*ab), `mse`, `psnr`, `luma`, `ssim` (11×11 Gaussian-window SSIM).
- **Comparison** — `channel_histogram`, `pearson`, `hist_correlation`, `compare_images` (one report with ΔE, MSE, PSNR, SSIM, histogram correlation), `rank_types`, `identify_two_image` (simulate the original three times, compare at 256 px, rank by mean ΔE).
- **Single-image identification** — `extract_features` (17 colour statistics including the red–green residual share), `build_training_samples` (channel permutations, gain and inversion augmentation from a folder of images), `knn_predict` (mean-centred features, 7 neighbours, inverse-distance weights), `scene_signature`/`scene_correlation` (8×8 thumbnails used to exclude training images from the query's own scene), `confidence_from_distances`.
- **Enhancement scoring** — `dominant_colors` (k-means, seeded), `separability` (ΔE of dominant colour pairs under a simulated deficiency), `pair_rescue` (which confusable pairs are rescued and which distinct pairs are lost).
- **I/O and utilities** — `load_rgb`, `save_rgb`, `fit_max`, `box_blur`, `mulberry32` (seeded RNG used everywhere so results are reproducible).

### `cvd.py`

The command line on top of `cvdlib.py`. Subcommands:

- `simulate --image X --type {protanopia|deuteranopia|tritanopia|all} --out F` — simulated image, or a labelled strip of all three.
- `identify --original O --deficient D [--diff-out F]` — two-image mode: prediction, confidence, per-measure verdicts and the score table; with `--diff-out` it also writes the ΔE figure. `identify --deficient D [--train-dir DIR] [--features]` — single-image mode: trains from a folder of normal images (default `samples/`), excludes the query's own scene, prints the 17 features with `--features`.
- `diff --original O --deficient D [--out F]` — colour difference report and a matplotlib figure (ΔE map, error signal).
- `daltonize --image X --type T [--strength S] --out F` — enhanced image plus the colour-pair summary.
- `compare --original O --deficient D --type T [--strength S] --out F` — a 2×3 sheet: original, simulated, deficient, daltonized, daltonized as seen, ΔE map.
- `evaluate [--samples DIR] [--out DIR]` — runs the full protocol below.

Bad input exits with a non-zero status and a message.

### `evaluate.py`

The test protocol of the *Evaluate* tab, mirrored in Python: 8 sample images × 3 deficiency types × 5 perturbations (exact, JPEG quality 60, downscale 50% and back, 15% brighter, ±5 uniform noise) = 120 test images with a known label. It scores two-image identification, single-image identification (leave-one-image-out: the query's scene is removed from the training set; a scikit-learn `KNeighborsClassifier` on the centred features must agree with the built-in classifier), per-perturbation and per-measure accuracy, confusion matrices, and the enhancement table. It writes `identification_results.csv`, `enhancement_results.csv`, `summary.txt` and `confusion_matrices.png` to the output folder.

### `requirements.txt`

Pinned minimums: numpy, opencv-python, matplotlib, scikit-learn, Pillow. Install with `pip install -r requirements.txt` (Python 3.9+).

### `README.md`

Short usage notes for the package: what each file does, the six commands with examples, and the reminder that nothing here is a medical test.

### `samples/` — eight PNG test images (640×480)

Exported from the page's built-in drawings so the Python evaluation and the page evaluate exactly the same scenes:

- `plate.png` — Ishihara-style number plate made of coloured dots; the classic red–green test case, and the hardest one (the "74" is nearly invisible under protanopia and deuteranopia).
- `traffic.png` — traffic lights with signals, cars and trees; the everyday safety case (red vs green lights).
- `chart.png` — grouped bar chart with legend; how information graphics survive simulation.
- `pie.png` — five coloured pie slices; adjacent-pair confusability.
- `fruit.png` — photo-style still life; natural image statistics for the single-image classifier.
- `map.png` — coloured regions and routes; many categories in one image.
- `heatmap.png` — smooth value-to-colour gradient; tests blue–yellow (tritan) differences.
- `palette.png` — flat colour swatches; the pure colour-discrimination case.

They are inputs, not outputs: the evaluation simulates each one for each deficiency, perturbs the result, and checks whether the system recovers the right label.

## How the pieces relate

`cvdlib.py` and the engine inside `index.html` implement the same algorithms twice — JavaScript for the page, Python for the command line and notebook — and a cross-check harness compares them image by image (409 checks, no failures). `samples/` are the shared test scenes; `evaluate.py` and the page's *Evaluate* tab run the identical protocol on them, which is why both report the same identification scores (98.3% two-image, 96.7% single-image on the 120 test images). The notebook imports the Python modules directly, so it shows the same behaviour with visible figures.
