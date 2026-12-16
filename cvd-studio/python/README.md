# Python package of CVD Studio

| File | Purpose |
| --- | --- |
| `cvdlib.py` | the algorithms: simulation matrices, error signal, daltonization, CIELAB ΔE, MSE/PSNR/SSIM, histograms, the 17 single-image features, 7-NN, colour-pair separability |
| `cvd.py` | command line: `simulate`, `identify`, `diff`, `daltonize`, `compare`, `evaluate` |
| `evaluate.py` | the test protocol of the page's Evaluate tab (120 simulated test images) |
| `samples/` | the eight sample images of the page, exported as PNG |
| `requirements.txt` | numpy, opencv-python, matplotlib, scikit-learn, Pillow |

    pip install -r requirements.txt
    python cvd.py simulate  --image samples/plate.png --type all --out plate_all_types.png
    python cvd.py identify  --original samples/plate.png --deficient plate_deutan.png
    python cvd.py identify  --deficient plate_deutan.png --features
    python cvd.py diff      --original samples/plate.png --deficient plate_deutan.png --out diff.png
    python cvd.py daltonize --image samples/plate.png --type protanopia --strength 1.5 --out enhanced.png
    python cvd.py compare  --original samples/plate.png --deficient plate_deutan.png --type deuteranopia --out sheet.png
    python cvd.py evaluate  --out results

Images are read as BGR by OpenCV and converted to RGB inside; results are RGB in 0..1.
`identify` without `--original` trains from `samples/` by default (`--train-dir` to use another folder).
Nothing here is a medical test.
