# CVD Studio

Colour blindness simulation, deficiency identification and image colour enhancement — a static web page (one self-contained `index.html`, no build step), the same pipeline as a Python package, and a Google Colab notebook.

Pipeline: input image and BGR→RGB conversion → simulation of protanopia, deuteranopia and tritanopia with standard RGB transformation matrices → deficiency identification (two-image mode and single-image mode) → colour difference analysis (ΔE in CIELAB, MSE, PSNR, SSIM, histogram correlation, error signal) → daltonization → side-by-side comparison (original, simulated, uploaded, enhanced).

Every file in the repository is explained in [FILES.md](FILES.md).

**Not a medical test.** "Identification" tells which of the three simulations an image resembles most; it does not measure anyone's vision.

## Run it

- **Web page**: open `index.html` in a browser, or push the folder to GitHub and deploy it on Vercel (static site, no build command; `vercel.json` is included). Everything runs in the browser; no image leaves the computer.
- **Colab**: open `notebooks/CVD_Studio_Colab.ipynb`, point it at your copy of `python/` (clone the repository or upload the folder) and run the cells.
- **Python**: `pip install -r python/requirements.txt`, then `python cvd.py --help` in `python/` (see `python/README.md`).

```bash
git init && git add -A && git commit -m "CVD Studio"
git remote add origin https://github.com/<you>/cvd-studio.git && git push -u origin main
```

On Vercel: *Add New Project* → import the repository → Framework preset *Other*, no build command, output directory `.` → Deploy. `vercel.json` already pins this preset (`"framework": null`), because otherwise Vercel finds `python/requirements.txt` and tries to build the repository as a Python application, which fails with `PYTHON_ENTRYPOINT_NOT_FOUND` — the Python code here is meant for Colab and the terminal, not for serving the site. If an older import still shows that error: *Project Settings → Build & Output Settings → Framework Preset: Other*, then redeploy.

## What is in the box

| Requirement of the proposal | Where |
| --- | --- |
| Input image, BGR→RGB conversion | page *Simulate* tab; Python `read_rgb` (OpenCV) |
| Simulation of protanopia, deuteranopia, tritanopia with RGB matrices | tab *Simulate* (`cvd.py simulate`) |
| Deficiency identification, two-image mode (original + deficient), confidence scores | tab *Identify* (`cvd.py identify --original --deficient`) |
| Deficiency identification, single-image mode (colour features + classifier) | tab *Identify*, second part (`cvd.py identify --deficient`) |
| Colour difference analysis: MSE, ΔE in Lab, histogram correlation, SSIM, error signal | tab *Compare* (`cvd.py diff`) |
| Daltonization for the predicted or selected deficiency | tab *Enhance* (`cvd.py daltonize`) |
| Original, simulated, uploaded and enhanced side by side | *Compare* and *Enhance* tabs (`cvd.py compare`) |
| Evaluation of enhancement and identification accuracy | tab *Evaluate* (`cvd.py evaluate`), Colab notebook |
| Tested on Ishihara plates and traffic-light images | sample images `Plate "74"` and `Traffic lights` in the evaluation |

Eight sample images are drawn in the browser (Ishihara-style plate, traffic lights, bar chart, pie chart, fruit, map, heatmap, palette) or can be exported; any image can be uploaded or dragged in. Results (simulated, enhanced, comparison strips, CSV tables) can be downloaded.

## How it works

**Simulation.** Each matrix multiplies the gamma-encoded RGB values (rows: new R, G, B from old R, G, B):

- protanopia `[[0.567, 0.433, 0], [0.558, 0.442, 0], [0, 0.242, 0.758]]`
- deuteranopia `[[0.625, 0.375, 0], [0.700, 0.300, 0], [0, 0.300, 0.700]]`
- tritanopia `[[0.950, 0.050, 0], [0, 0.433, 0.567], [0, 0.475, 0.525]]`

**Two-image identification** compares the deficient image with the three simulations of the original (256 px) by mean ΔE*ab; MSE, SSIM and histogram correlation are reported next to it. The inverse-distance share of the three scores is the confidence.

**Single-image identification** extracts 17 colour statistics (channel means and spreads, hue-sector shares, red–green and blue–yellow opponent energies, the share of the image whose red–green difference survives) and takes distance-weighted 7 nearest neighbours among simulated examples. Examples made from the query's own scene are removed first.

**Daltonization** adds the error signal (original − simulation) shifted towards blue or yellow back to the original (Fidaner's correction matrix for protanopia and deuteranopia; a symmetric extension for tritanopia). The *Enhance* tab shows the enhanced image and how it would look under the simulated deficiency, and counts the dominant colour pairs that become distinguishable (ΔE ≥ 10).

## Measured results (8 samples × 3 types × 5 perturbations = 120 simulated test images)

| | Browser page | Python |
| --- | --- | --- |
| Two-image identification | 98.3% (118/120) | 98.3% (118/120) |
| Single-image identification | 96.7% (116/120) | 96.7% (116/120) |
| Single-image, JPEG re-encoded (q60) | 83.3% | 83.3% |
| Two-image, 15% brighter | 91.7% | 91.7% |
| Mean ΔE as the only measure | 98.3% | 98.3% |
| Histogram correlation as the only measure | 81.7% | 82.5% |
| Colour pairs with ΔE ≥ 10 under the simulated deficiency, before → after | 340 → 342 of 348 | 348 → 351 of 357 |

All remaining mistakes are protanopia ↔ deuteranopia swaps (two-image 2, single-image 4); tritanopia is never missed. Rescaled, brighter and noisy copies are identified correctly in 100% of the cases; the single-image mode is weakest on JPEG (83.3%). Enhancement rescues 8 of 8 (page) or 8 of 9 (Python) confusable pairs but makes 6 or 5 distinct pairs confusable: for these colourful samples, which were mostly distinguishable to begin with, the net gain is small. The two rows differ because the JavaScript and Python implementations pick slightly different dominant colours.

In Python the same protocol with 4:2:0 JPEG (the usual camera format) gave 21 of 24 correct in single-image mode; the browser encoder writes 4:4:4, so the page cannot test that case.

## Limits

- The matrices are applied to gamma-encoded sRGB, the usual approximation of these web matrices, not to linear light.
- Single-image identification is an estimate from colour statistics; it assumes the image was produced by one of these three simulations.
- The tritanopia daltonization matrix is a symmetric extension of the published correction, not a validated one.
- Nothing here diagnoses a person. Use it for images, not for people.

## Sources

- Matrices: https://gist.github.com/Lokno/df7c3bfdc9ad32558bb7 and https://daltonlens.org/opensource-cvd-simulation
- Fidaner, Lin and Ozguven, *Implementation of Daltonization in CIELAB*: http://acorn.stanford.edu/psych221/projects/2005/ofidaner/project_report.pdf and `conv_img.m` in the same folder

## License

MIT (see `LICENSE`).
