## Confidence cascade, noise test and timing

These scripts reproduce the cascade experiments of the article. Run them in the project folder,
next to `extract_features.py` and `crossgated.py`, after extracting the features.

**1. Cascade accuracy (all folds, three seeds)**

```
python cascade_test.py esc50 --seeds 0 1 2
python cascade_test.py urban --seeds 0 1 2
python analyse_cascade.py esc50
python analyse_cascade.py urban
python make_cascade_figure.py --results results
```

`cascade_test.py` saves, for each clip, the PANNs confidence and the predictions of PANNs and of
CrossGated. `analyse_cascade.py` chooses the threshold on the other folds, and prints the accuracy,
the share of AST calls and the estimated time. `make_cascade_figure.py` draws Figure 3.

**2. Noise test (ESC-50, fold 1)**

```
python noise_test.py extract --data "path/to/ESC-50" --snr 10 --out noise_results
python noise_test.py extract --data "path/to/ESC-50" --snr 0  --out noise_results
python noise_test.py evaluate --out noise_results --tau 0.85
python make_noise_figure.py --results noise_results
```

Use `--noise white`, `--noise pink`, or `--noise urban --noise-data "path/to/UrbanSound8K"` to
change the type of noise. The models are trained on clean data and are not retrained with noise.

**3. Real timing of the cascade (100 clips of fold 1, CPU, 4 threads)**

```
python measure_cascade.py --dataset esc50 --data "path/to/ESC-50"
python measure_cascade.py --dataset urban --data "path/to/UrbanSound8K"
```

The results are saved in `results_cost/cascade_timing_<dataset>.csv`. Compare the speed-up ratios,
not the absolute times, because they depend on the computer.