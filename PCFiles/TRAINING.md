# Gesture training

Use Python 3.11+ from the repository root. Install a PyTorch build suitable
for your GPU, then the remaining requirements.

```bash
python -m pip install -r CNN_geo/training-requirements.txt
python PCFiles/dataset/prepareTrainingMixture.py
python CNN_geo/trainGeometryClassifier.py
```

Preparation downloads the exact processed training archive from the
versioned GitHub release `gesture-training-data-v2`, verifies SHA-256, and
installs it at `.build/trainingData_OAS_v2/`. The trainers also install it
automatically on first use. All three final network trainers use
this dataset by default, with their own sampling recipes. Caches of other archive versions are not reused.

| Source | Training recordings |
|---|---:|
| Original (O) | 475 |
| Augmented (A), temporal augmentation v2 | 4,000 |
| Independent synthetic (S), original physics | 900 |
| Independent synthetic (S), regular boundary v2 | 600 |
| Independent synthetic (S), difficult boundary v2 | 600 |
| Total | 6,575 |

There are also 299 original validation recordings. Each recording
contains 147 samples × 6 axes in Raw/FIR/IIR, with Q6 and Q12 representations.
All generated data are training-only; lineage identifies each augmentation's
original parent and the synthetic generator.

The source fractions are 1/6 O, 2/3 A, 1/6 S (16/64/16 at batch size 96).
Within each source, per-batch class quotas are balanced across available classes; fractional source quotas carry across batches.
For synthetic squares and triangles, the pool proportions are 70% original
physics, 20% regular and 10% difficult. Synthetic circles use original physics
only. Idle and stroke use measured and augmented data. Sampling weights
are stored per recording in the manifest and honored by the shared sampler.

Use `--archive path/to/gesture-training-data-v2.tar` for offline installation.

## Geometric CNN

`CNN_geo/models/geometry_classifier.npz` contains the 1,733-parameter
CNN (11,408 MACs/inference), feature scaler, class order and confirmation
thresholds. Six training seeds achieved 5,373/5,382 correct original
validation predictions (99.83%). All 648 expected continuous detections
were confirmed exactly once, with no incorrect geometric class entries
and all 324 inter-gesture stroke, idle, stroke sequences preserved.
Across all six seeds, the shortest correct run is 31 and the longest
incorrect geometric run is 22 predictions. The validation and calibration recordings were used repeatedly to choose
the model, so these figures are not independent estimates.

For each compensated Q6 window of 147 samples, reconstruct the 3D path,
select 37 fixed time indices and resample to 16 equally spaced arc-length
points. Six channels: squared forward chords at lags 1, 2, 4 and 8,
path length in metres, squared closure. Divide squared distances by
max(path_length, 0.015 m)^2; clamp endpoint indices. No Gaussian smoothing
or coordinate centering. Standardize with checkpoint mean/std and clip ±10.

Conv1d 6→12→12 (kernel 3, stride 1, zero padding 1, ReLU).
Concatenate average pooling (kernel/stride 4) and global maximum pooling
to 60 values; dense 60→16 (ReLU)→5 logits. PyTorch weight layout:
Conv1d (output, input, kernel), Linear (output, input).
Argmax, then confirm a candidate class after 27 consecutive predictions
for square/triangle/circle or 10 for idle/stroke.

Training uses the shared v2 source fractions. Keep 30% of
windows unchanged, shift 45% by ±8 or ±16 samples, and truncate 25%
by ±32, ±48, ±64 or ±80 samples with compensated-zero padding. Assign
truncated geometric examples to stroke if the retained original path
fraction is below 60%; otherwise retain their original label. These
are training augmentations, not new independent S data. Validation
windows get no augmentation. Training with the exported default seed reproduces identical
weights and scaler on the tested GPU/software environment.

A 257-entry mantissa square-root/reciprocal LUT and quarter-wave sine LUT
(24 fractional table bits, 16 interpolation fraction bits) changed one
of 360,036 raw predictions across all six models and 60,006 windows.
No continuous predictions or confirmed transitions changed. The HLS cores
`geometry_features` and `geometry_cnn` use the same tables and match the
fixed-point model bit for bit in C simulation. See
`CNN_geo/models/geometry_classifier_metrics.json` for aggregate metrics.

`trainGeometryClassifier.py` also reports, for the 299 validation recordings, the longest run of the true shape and of
a wrong shape when the window slides over each whole recording (a shape is confirmed after 27 equal predictions).

## Spiking neural network

The deployed SNN is direct_mix_late_pointwise, seed 44, epoch 59. Its quantized export and golden scores are tracked; the following training entry point is a starting point for training a new checkpoint, not a guarantee of reproducing the deployed checkpoint:

```bash
python SNN/sweep_snn_gyro_synthetic.py --noise .2 --synthetic 0.3333333333333333 --workers 1 --threads 2 --seed 44
```

See the [SNN README](../SNN/README.md) for the HLS header output and options.

## Direct CNN

The Direct CNN trains on the same O/A/S mixture as GeoCNN.

```bash
python CNN_direct/cnn_mlp.py
python CNN_direct/direct_cnn_hls_export.py
```

The default Direct CNN is the 12-channel strided model (2,525 trainable
parameters), retaining the six normalized axes and the two squared-magnitude
features. Its checkpoint and scaler are saved under
`CNN_direct/results/strided_12_experiment/`.
Training uses all three filters for 6,575 training recordings and draws
48 weighted batches per epoch. Each batch uses the shared source fractions.
Training applies time warping and gain changes in sensor units. FIR validation
uses the fixed holdout of 299 original recordings. The training script writes
its checkpoint, scaler and draw counts to the architecture-specific results
folder.

The main direct CNN appends squared acceleration and gyroscope magnitudes to
the six per-axis inputs. For each sensor group it computes `x*x + y*y + z*z`
after applying the saved per-axis mean/std normalization; no square root is
used. FPGA inference must use the same normalization order and sum-of-squares
scaling, with enough accumulator width to avoid overflow. The checkpoint and
`preprocessing.npz` identify this input transform.
The exporter folds all three BatchNorm layers, checks its floating-point
reference against PyTorch, then validates 24:9 activations and starts with
12:3 weights. If weight quantization changes a validation prediction, it tries
14:3, 16:3 and 18:3 weights in order, selecting the narrowest format that
matches every PyTorch prediction without saturation or accumulator overflow.
The generated constants and C-simulation vectors are written directly to the
tracked `VitisFiles/hls/CNN_direct/model/` folder, so `git status` will show
them for review and commit. Export metadata remains under
`.build/direct_cnn_hls/`.
The exporter also derives per-layer HLS MAC accumulator widths from a
worst-case bound over the full signed activation range and quantized weights.
The strided HLS core uses three convolutions (8→12, 12→12, 12→12; kernel/stride
7/4, 5/2, 5/2), four rounded average bins plus a global maximum, and a
60→5 classifier.

The checked-in model package is the selected export. Training and exporting overwrite the tracked constants and vectors.

The core lives in `VitisFiles/hls/CNN_direct/` and uses `VitisFiles/hls/tb_window_cnn.cpp`.
Run the repository's Vitis HLS Tcl flow from the root; it builds the bundled model package:

```bash
IMU_BUILD_DIR="$PWD/.build" IMU_HLS_CORE=direct_cnn \
    vitis-run --mode hls --tcl scripts/setup_hls.tcl
```

This C-simulates the core against the fixed-point reference, synthesizes it for
the PYNQ-Z2, and exports its IP for the gesture project.
