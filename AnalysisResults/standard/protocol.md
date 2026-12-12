# Standardized gesture training protocol

This protocol compares GeoCNN, Direct CNN and SNN. The training comparison holds data draws and optimizer updates fixed and scores the float models on the 299 validation recordings. The deployed comparison runs the current HLS implementations with the weights in the repository and scores them on the 500 test recordings.

## Common training settings

| Setting | Value |
|---|---|
| Training export | Verified `gesture-training-data-v2.tar`, SHA-256 `6057008cad53e4b0e51be47037708e7394aa0e1b5b848a2b4084525eb50d8ab5` |
| Training pool | 6,575 recordings from the archive's `train` split, with unfiltered, FIR and IIR views for each recording |
| Source fractions | O 1/6, A 2/3, S 1/6. The pools contain 475 original, 4,000 augmented and 2,100 synthetic recordings |
| Sampling | Repository `Dataset` and `SourceBatchSampler`. Draw with replacement, carry fractional source quotas, balance quotas across each source's available classes, and respect manifest weights within each source/class |
| Matched seeds | 1, 2 and 3. Each seed uses the same stream of recording/filter indices for all networks. The script checks the stream SHA-256 across models |
| Optimization budget | 32 windows per batch, 2,880 gradient updates, 92,160 draws per model and seed |
| Optimizer | AdamW, initial LR 0.003, weight decay 0.001, standard PyTorch betas |
| LR schedule | Cosine annealing over 2,880 updates to 0.0002, advanced after each optimizer step |
| Objective | Cross-entropy, gradient norm clipped at 1 |
| Online augmentation | None. The same archive augmentations enter each model through source A |
| Selection | Random initialization. Save step 2,880 and evaluate its predictions once. The validation recordings score each final float model after training |
| Compute | PyTorch 2.7.1+cu118 on CPU, two intra-op threads, one inter-op thread, sequential runs, deterministic algorithms enabled |

The timing pilot used SNN seed 100 with the same forward/backward pass, batch size, sampler, optimizer and clipping as the experiment. After eight warm-up updates, 48 timed updates averaged 39.113 ms with a 40.813 ms 95th percentile. We chose the deployed recipe's 2,880-update budget for all three models. The pilot projected about 113 seconds of SNN training per seed at the measured mean, plus preprocessing and final inference. It used training windows only.

## Model-specific processing

| Network | Repository definition | Input and model-specific behavior |
|---|---|---|
| GeoCNN | `CNN_geo/trainGeometryClassifier.py` and `CNN_geo/geometryFeatures.py` | Compensated Q6 windows and per-recording sample rates enter the repository's floating-point path reconstruction and geometric feature extractor. Fit feature mean and standard deviation on training windows across all views and feature positions. Use the repository's standard deviation floor and ±10 clipping. |
| Direct CNN | `CNN_direct/cnn_mlp.py`, `StridedIMUCNN` | Convert Q12 integers to float with scale 1/4096. Fit per-axis mean and standard deviation on training windows across all views and time points. The imported model adds the two squared-magnitude channels and keeps its internal batch normalization and 20% dropout. |
| SNN | `SNN/train_snn_gyro_noise.py`, `DirectSNN` | Use the deployed `direct_mix_late_pointwise` layers and threshold parameterization. Convert Q12 integers to float, repeat each sample twice, and keep causal convolution, the deployed leak coefficient, hard spikes, reset to zero and the repository's fast-sigmoid surrogate backward pass. Float convolution, voltage and linear readout replace the quantization-aware forward path. Mean tick scores enter cross-entropy, matching the score scale of the repository's SNN trainer. |

GeoCNN's shift/truncation and relabeling, Direct CNN's time warp/gain and SNN's 20% gyro gain all belong to the networks' own recipes. This protocol applies zero extra input transformations during batch sampling. The SNN's spike-rate penalty is not used, so every model has the same objective.

## Evaluation

The float comparison uses the validation split of `trainingData_mixed/dataset.npz` from the repository. The archive holdout is verified against it by recording ID, label, sample rate and every Q6/Q12 validation window. There are 299 original recordings and 897 recording/filter observations. The deployed comparison uses `TestData/processed/dataset.npz`: 500 recordings, 100 per class, with 1,500 recording/filter observations. Recording IDs and window contents are disjoint from the training and validation recordings.

The adapter takes a `Windows` object containing aligned `q6` and `q12` arrays shaped `[recording, mode, 147, 6]` plus a per-recording `rates` array. It returns integer class IDs shaped `[recording, mode]`. The scorer uses the same order everywhere, with unfiltered, FIR and IIR as the modes and idle, square, triangle, circle and stroke as the classes. PyTorch uses first-index argmax. The HLS entry points' strict comparisons produce the same tie rule.

The scorer reports accuracy and Wilson 95% intervals per filter and pooled, class precision, recall and F1, confusion matrices. Confusion rows are actual classes. A class metric with zero denominator is reported as zero. Float pairs are matched by seed. The seed summary reports the arithmetic mean and sample standard deviation over the three seeds. Pooled intervals are nominal because the three filters share recordings. `filter_effect.py` counts the recordings that turn correct or wrong when the input changes from one filter path to another.

## Reproduce

Run from the repository root with the Python environment of `CNN_geo/training-requirements.txt` (PyTorch, NumPy, SciPy). The training archive is the checksum-pinned release `gesture-training-data-v2`; `PCFiles/dataset/prepareTrainingMixture.py` downloads and verifies it, or pass an offline copy with `--archive`.

```bash
cd AnalysisResults/standard
mkdir -p data results results_test tmp
python3 ../../PCFiles/dataset/prepareTrainingMixture.py --archive /path/to/gesture-training-data-v2.tar --output "$PWD/data/trainingData_OAS_v2"
cp /path/to/gesture-training-data-v2.tar data/gesture-training-data-v2.tar
export VITIS_INCLUDE=/path/to/Vitis/include        # directory that contains ap_int.h
python3 -u evaluate_standard.py --split validation > results/deployed_validation.log 2>&1
python3 -u evaluate_standard.py --split test --dataset ../../TestData/processed/dataset.npz --output results_test > results_test/deployed_test.log 2>&1
python3 filter_effect.py results_test/deployed_test_predictions.csv
python3 -u train_protocol.py --device cpu --benchmark > results/snn_benchmark.log 2>&1
python3 -u train_protocol.py --device cpu --steps 2880 > results/protocol_training.log 2>&1
```

Training checks the pinned archive hash and compares all five installed files with their archive members before loading any training data. For an explicit CUDA run, change `--device cpu` to `--device cuda` and run the benchmark on that device first. The runs reported here used the CPU.

[Evaluation harness](evaluate_standard.py) · [Training script](train_protocol.py)
