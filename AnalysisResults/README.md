# Reproducible report measurements

The system has three classifiers: GeoCNN, Direct CNN and SNN.

From the repository root (the hardware collector reads the reports of the Vivado and HLS builds, so run it after those builds have finished):

```sh
python3 -m pip install -r CNN_geo/training-requirements.txt
(cd AnalysisResults/standard && python3 evaluate_standard.py --split test --dataset ../../TestData/processed/dataset.npz --output results_test && python3 filter_effect.py)
python3 AnalysisResults/collect_hardware.py
```

The first command after installation compiles the tracked HLS tops with g++
(set `VITIS_INCLUDE` to the Vitis `include` directory) and runs GeoCNN, Direct
CNN and the SNN on the same
500 test recordings in all three filter modes (1,500 windows),
through one metric code: accuracy with Wilson intervals, class precision,
recall and F1 and confusion matrices. `filter_effect.py` counts the recordings
that turn correct or wrong when the filter path changes.
GeoCNN uses Q6 inputs; the other two use normalized Q12 inputs. This is
fixed-point software inference on windowed recordings, not a continuous
gesture event or on-board test. `standard/train_protocol.py` trains all
three networks in floating point under one shared recipe (same data draws,
same 2,880 updates, three seeds) so that differences between the networks do
not come from different training. `standard/protocol.md` lists what is
identical and what is model-specific, and `standard/RESULT.md` holds the
numbers and the limitations. All recordings come from one person, so the figures
describe that person only.

- `standard/`: the common evaluation harness, the shared training protocol and
  their results (deployed fixed-point models and float models trained with one recipe).
- `classification/`: GeoCNN continuous validation
  (`geo_continuous_validation.json`, threshold 27; original validation
  recordings).
- `hardware/`: HLS latency, estimated resources and timing;
  whole-design placed utilization and post-route timing for the three DFX
  configurations; PR Verify evidence; optimization sweeps.
  HLS BRAM18K estimates and Vivado BRAM36-equivalent tile counts are distinct.
- `dataset/`: exact released sample selection and sampling weights,
  normalization and generator quality reports.

Calibration results and MATLAB filter/sampling analyses are in their tracked
locations. Generate plots from the tracked data rather than committing
duplicate images.

## Dataset and model provenance

Install the training dataset with
`python3 PCFiles/dataset/prepareTrainingMixture.py`. The release archive is
checksum-pinned. The selected generation code is in
`PCFiles/dataset/release/`; `python3 PCFiles/dataset/regenerateRelease.py`
reconstructs the mixture in an ignored directory. On Linux the assembly
was verified against the already generated components: every array matched
the release. A new complete generator run has not been verified.

The final GeoCNN model, all three sets of HLS constants and regression vectors
are tracked. The floating-point training checkpoints and training histories
of the deployed Direct CNN and SNN are not part of the repository. The deployed
integer inference can be reproduced without them.
The SNN recipe and exporter are documented in SNN/README.md.

## Hardware verification

The integration Tcl was run end to end from the tracked sources and the
exported HLS IP (the Vitis HLS export directories under `VitisFiles/hls`):
synthesis, place and route of all three configurations (GeoCNN, Direct CNN,
SNN) met setup and hold timing and PR Verify passed. The reports in `hardware/`
are from that run. The SNN's HLS numbers in `hardware/summary.json` are Vitis HLS
estimates (they overstate LUT and BRAM: 21,403 estimated LUT against 8,033 after
place and route out of context, see `VitisFiles/hls/SNN/README.md`); the
placed utilization is the whole design, static part and network.

The design ran 792,000 back-to-back partial loads in three 600 s stress runs
without a failed load. The gesture firmware ran four 284 s captures
on the same bitstream (53,015 samples, 52,427 result frames) with no deadline
miss, fault, sequence gap or CRC error. The time from a sample frame to its
result frame has a median of 5.99 ms, a 99th percentile of 6.25 ms and a
maximum of 9.07 ms.
