# Gesture network comparison

The comparison uses 299 original validation recordings with one 147 × 6 window per filter mode. All accuracy denominators are 299 per filter and 897 pooled. The release archive and the original evaluation export agree on the validation recording IDs, labels, rates and all six window arrays.

| Deliverable | Files |
|---|---|
| Deployed HLS evaluation and common metric code | [evaluate_standard.py](evaluate_standard.py), [hls_infer.cpp](hls_infer.cpp) |
| Standardized training | [train_protocol.py](train_protocol.py), [protocol.md](protocol.md) |
| Results and run provenance | [training progress](results/protocol_training.log), [SNN timing pilot](results/snn_benchmark.json) |

## Protocol

| Setting | Common protocol or model-specific choice |
|---|---|
| Training data | Verified v2 archive. 475 O, 4,000 A and 2,100 S recordings in train, each with unfiltered, FIR and IIR views |
| Sampler | Repository's weighted, class-balanced sampler. Identical recording/filter draws per seed across models. O/A/S fractions 1/6, 2/3, 1/6 |
| Updates | Batch size 32, 2,880 updates per run, seeds 1, 2 and 3. The SNN CPU pilot averaged 39.113 ms over 48 timed steps after eight warm-up steps |
| Optimization | AdamW, initial LR 0.003, cosine schedule to 0.0002, weight decay 0.001, cross-entropy, gradient norm clip 1 |
| Augmentation | Shared archive source A only. GeoCNN shift/truncation, Direct CNN time warp/gain and SNN gyro gain are not applied |
| Checkpoint and scoring | Random initialization. Evaluate the final step once. First-index argmax and identical metric code for float and HLS predictions |
| GeoCNN | Compensated Q6 to floating-point geometry features with the repository extractor and a training-only feature scaler |
| Direct CNN | Q12 to float with a training-only axis scaler. The imported strided CNN adds squared magnitudes and keeps its internal dropout and batch normalization |
| SNN | Q12 to float with two neural ticks per sample. Use the deployed topology and threshold parameterization, keep hard spikes and the surrogate gradient, and run convolution, voltage and readout in float |
| Compute | PyTorch 2.7.1+cu118 on CPU with two intra-op threads. Sequential runs |

## Deployed fixed-point HLS

| Network | Unfiltered | FIR | IIR | Pooled | Pooled Wilson 95% CI |
|---|---:|---:|---:|---:|---:|
| GeoCNN | 299/299 | 299/299 | 299/299 | 897/897 (100%) | 99.57 to 100% |
| Direct CNN | 287/299 | 296/299 | 296/299 | 879/897 (97.99%) | 96.85 to 98.72% |
| SNN | 291/299 | 295/299 | 295/299 | 881/897 (98.21%) | 97.12 to 98.89% |

GeoCNN made zero errors on this validation export. The validation support per filter is 60 idle, 60 square, 60 triangle, 60 circle and 59 stroke. Deployed SNN results describe the event-driven `SNN.cpp` with SHA-256 `896d12953afae84236bcf5dc165cd37fed894d71540d99db8e24e3e605b67121`; its 897 predictions (299 recordings in three input modes) are identical to those of a dense-loop schedule of the same SNN. The prediction file has 2,691 rows, 897 for each network. The harness compiles the sources in the working tree.

Table percentages are truncated to two decimal places. The JSON files retain full precision.

Pooled paired comparisons use the same recording/filter observations for both networks.

| Pair | Only first correct | Only second correct | Exact two-sided p |
|---|---:|---:|---:|
| GeoCNN / Direct CNN | 18 | 0 | 0.00000762939453125 |
| GeoCNN / SNN | 16 | 0 | 0.000030517578125 |
| Direct CNN / SNN | 10 | 12 | 0.8318119049072266 |

Per-mode and pooled results include [Wilson intervals and full metrics](results/deployed_validation_summary.json), [class metrics](results/deployed_validation_per_class.csv), [confusion matrices](results/deployed_validation_confusion.csv), [paired comparisons](results/deployed_validation_mcnemar.csv) and [window predictions](results/deployed_validation_predictions.csv).

## Float training with one recipe

Accuracy is the mean over seeds 1, 2 and 3. The ± values are sample standard deviations in percentage points.

| Network | Unfiltered | FIR | IIR | Pooled |
|---|---:|---:|---:|---:|
| GeoCNN | 99.10% ± 0.19 | 99.77% ± 0.19 | 99.66% ± 0.33 | 99.51% ± 0.23 |
| Direct CNN | 95.31% ± 0.00 | 98.10% ± 0.51 | 98.43% ± 0.38 | 97.28% ± 0.28 |
| SNN | 96.76% ± 1.17 | 98.21% ± 0.19 | 97.88% ± 0.38 | 97.62% ± 0.52 |

| Network | Trainable parameters | Seed 1 pooled | Seed 2 pooled | Seed 3 pooled | Mean ms/update | Training seconds by seed |
|---|---:|---:|---:|---:|---:|---|
| GeoCNN | 1,733 | 895/897 | 891/897 | 892/897 | 1.51 | 4.37, 4.45, 4.27 |
| Direct CNN | 2,525 | 873/897 | 870/897 | 875/897 | 2.24 | 6.75, 6.46, 6.18 |
| SNN | 14,208 | 874/897 | 881/897 | 872/897 | 37.62 | 109.29, 105.88, 109.93 |

Every run completed 2,880 updates with finite losses. Each model saw 15,360 O, 61,440 A and 15,360 S windows per seed. The sampler index hashes match across models for each seed. Update timing includes sampling and optimization and excludes input preparation and final inference.

[Float summary JSON](results/protocol_summary.json) · [Float summary CSV](results/protocol_summary.csv) · Full metrics, including exact paired tests, for [seed 1](results/float_seed1_summary.json), [seed 2](results/float_seed2_summary.json), and [seed 3](results/float_seed3_summary.json). The per-run JSON files contain all losses and settings. The accompanying .pt files contain the final model state and any fitted scaler.

## Exact run commands

See the Reproduce section of [protocol.md](protocol.md). The logged hash check compared the archive with `V2_SHA256` in the repository preparer, and the trainer repeats this check before using the archive.

The evaluator invoked g++ 13.3.0 with `-std=c++14 -O3 -Wno-unknown-pragmas` and the Vitis 2025.2 headers. 

## Limitations

- All recordings come from one person with one sensor setup. The results describe the validation recordings of that person. Generalization to other people or capture setups is unmeasured.
- Deployed checkpoints and HLS export choices reflect each network's own recipe and validation use. Float-to-HLS differences come from training, preprocessing and arithmetic together.
- The three filter observations of each recording are correlated. Recordings of one person can also depend on each other. The pooled Wilson intervals and exact McNemar p-values are nominal window-level statistics. The pairwise p-values are unadjusted for multiple comparisons.
- Three seeds give a descriptive estimate of initialization and sampling variability. The fixed update budget leaves compute per update and parameter counts different and may put the architectures at different points in training.
- The harness runs C++ simulation on already-windowed inputs. Board timing, streaming-window behavior and gesture confirmation are outside this measurement. Training ran on CPU, so the recorded timings describe this CPU setup.
