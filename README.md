# Air-drawn gesture recognition on PYNQ-Z2

Draw a circle, square or triangle with a handheld motion sensor. The PYNQ-Z2
reads six axes of motion, classifies the last three seconds and sends the
results to a desktop viewer. Two more classes, **stroke** and **idle**, let
the system describe movement between shapes and pauses.

The project compares **three networks on three versions of the same motion**.
A single FPGA region switches between a geometric CNN, a direct CNN and a
spiking neural network (SNN). Each processes unfiltered, FIR-filtered and
IIR-filtered samples. The board publishes all nine predictions together
about 49 times per second while acquisition continues.

[Try a recording](#try-a-recording) · [How it works](#how-it-works) ·
[Results](#results) · [Build the board project](#build-the-board-project) ·
[Record data](#record-data) · [Train and export](#train-and-export) ·
[Verification](#verification) · [Repository map](#repository-map)

## Try a recording

You can explore the included recordings with Python 3.11 or 3.12. This
path runs on the PC without an FPGA, AMD tools, PyTorch or a dataset download.
Run commands from the repository root. The examples below use Linux.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r PCFiles/gui/requirements.txt
python PCFiles/gui/main.py
```

Choose **filter_circle_01** from the recording list and click **Load**.
Select **FIR** and click near **2.10 s** on the timeline. Compare the three
estimated paths below it. Green marks where the window starts and red where
it ends. The blue intervals show the three circles in this recording.

![Gesture Analyzer replay of three circles, with the window at 2.10 seconds and the Raw, FIR and IIR trajectories side by side](PCFiles/gui/gesture-analyzer.png)

CSV replay runs the bundled floating-point GeoCNN. The other rows show
`n/a` because those predictions were never recorded. Use **Start Recording**
with the [gesture firmware](#build-the-board-project) for all nine streams.
**Save** stores samples, timestamps and predictions in a replayable NPZ file.

## How it works

```mermaid
flowchart LR
    imu["LSM6DSO32 IMU"] -->|SPI| comp["Calibration and gravity removal"]
    comp --> raw["Raw"]
    comp --> fir["FIR"]
    comp --> iir["IIR"]
    raw & fir & iir --> buf["Sync and decimate by 16"]
    buf --> win["147-sample window"]
    win --> nn["One FPGA region<br/>GeoCNN / Direct CNN / SNN"]
    buf -->|Samples| arm["BRAM and ARM firmware"]
    nn -->|9 predictions| arm
    arm -->|UART| gui["Gesture Analyzer"]
```

1. **Measure motion.** The IMU is configured for 833 Hz. The recorded
   calibration measured about 784 samples/s. The FPGA estimates gravity
   during the first second, removes it from acceleration and corrects gyro
   bias. Keep the sensor still during startup.
2. **Form the inputs.** Here **Raw** means compensated motion without a
   low-pass filter. The other paths apply finite impulse response (FIR) and
   infinite impulse response (IIR) filters. The FPGA synchronizes all three,
   keeps every 16th sample and advances each 147-sample window by one sample.
3. **Run the networks.** Dynamic Function eXchange (DFX) changes the network
   in one region of the FPGA. The scheduler alternates GeoCNN → Direct CNN →
   SNN and the reverse order. That takes two swaps per frame. Each network
   sees the same window endpoint and runs Raw, FIR and IIR in that order.
4. **Recognize an event.** The GUI can show individual predictions or wait
   for a stable run. The defaults are 27 consecutive predictions for a shape
   and 10 for idle or stroke. A confirmed event is dated to the first
   prediction in its run.

| Network | Parameters | What it sees |
| --- | ---: | --- |
| [GeoCNN](CNN_geo/) | 1,733 | Reconstructs a 3D trajectory from Q6 motion, resamples by distance and classifies 66 geometric features including chords, path length and closure. |
| [Direct CNN](CNN_direct/) | 2,525 | Uses six normalized Q12 axes and two squared magnitudes. Three strided convolutions feed average and maximum pooling. |
| [SNN](SNN/) | 14,208 | Runs two ticks per Q12 sample. The first convolution reads all six axes. Later layers accumulate weights only for neurons that spike. |

The plots below show a [recorded square](Data/square/square_20261208_100726_227947.csv).
Each heatmap column contains the six values at one instant. The Direct CNN
and SNN receive 147 such columns per window. Q12 values represent normalized
inputs multiplied by 4,096. Q6 represents physical units multiplied by 64.

![FIR acceleration and gyroscope traces for a square, alongside the 147-sample six-axis input heatmap](AnalysisResults/imu_pipeline/square.png)

## Results

### Accuracy on held-out recordings

The [fixed-point evaluation](AnalysisResults/standard/evaluate_standard.py)
runs the deployed C++ HLS functions on **500 test recordings**, 100 per
class. Each recording supplies one window per filter. The last column
counts correct predictions across all three views of those same recordings.

| Deployed network | Raw | FIR | IIR | Correct across views |
| --- | ---: | ---: | ---: | ---: |
| GeoCNN | 97.4% | 97.8% | **98.0%** | 1,466 / 1,500 |
| Direct CNN | 90.6% | 96.0% | **96.6%** | 1,416 / 1,500 |
| SNN | 94.4% | 95.6% | **96.2%** | 1,431 / 1,500 |

GeoCNN classified 490 of 500 recordings correctly with IIR.
Filtering had the largest effect on the Direct CNN. Switching from Raw to
IIR corrected 34 errors and introduced 4, a net gain of 30 recordings.

[Summary and Wilson intervals](AnalysisResults/standard/results_test/deployed_test_summary.csv) ·
[Per-class metrics](AnalysisResults/standard/results_test/deployed_test_per_class.csv) ·
[Confusion matrices](AnalysisResults/standard/results_test/deployed_test_confusion.csv) ·
[Filter changes](AnalysisResults/standard/results_test/filter_effect.json)

All recordings come from one person. Generalization to other users remains
untested. The three views are correlated, so pooled intervals are descriptive.
The fixed gains of the hardware normalizer were fitted on the extrema of the
original recordings, which include the validation recordings and not the test
set. The O/A/S mixture was chosen in earlier development experiments that are
listed in [selection_experiments.csv](AnalysisResults/dataset/selection_experiments.csv)
and are not independent of the test windows.
Window accuracy does not measure continuous gesture detection. The
[replay regression](PCFiles/gui/test_replay.py) slides the window over 12
continuous recordings. With the deployed GeoCNN each of the 36 recording and
filter combinations confirms exactly the expected sequence: three shapes of the
recorded class in the 27 shape runs and no shape in the nine stroke runs. The
hand is confirmed at rest between two shapes. The
[continuous validation](AnalysisResults/classification/geo_continuous_validation.json)
over the 299 full validation streams finds the right shape in 539 of the 540
gesture runs and one run of a wrong shape that is long enough to be confirmed.

### Performance on the board

Four 284-second UART captures recorded 53,015 samples and 52,427 complete
result frames with no reported sequence gaps, CRC errors, missed deadlines
or faults. Host timestamps measured a median **5.99 ms** between receipt of
a sample and its result, 6.25 ms at the 99th percentile and 9.07 ms at most.
This measures response after a window is available. Startup and event
confirmation take additional time.

The [hardware reports](AnalysisResults/hardware/) cover setup and hold
timing, utilization and static design compatibility for all three configurations.
The routed designs met the 8 ns clock target. Vivado utilization includes the
static design and one network. HLS reports estimate individual cores.

### Reproduce the comparison

To draw the four report figures from the saved measurements, install NumPy
and Matplotlib. PNG and SVG files go to `.build/report_figures/`.

```bash
python -m pip install numpy matplotlib
python AnalysisResults/generate_figures.py
```

To recompute the scores, use g++ with C++14 support and the Vitis headers
containing `ap_int.h` and `hls_stream.h`. Set `VITIS_INCLUDE` to your
installation. The following commands keep new results separate from the
published tables.

```bash
export VITIS_INCLUDE=/path/to/2025.2/Vitis/include
cd AnalysisResults/standard
python evaluate_standard.py --split test --dataset ../../TestData/processed/dataset.npz --output tmp/test
python filter_effect.py tmp/test/deployed_test_predictions.csv
diff results_test/deployed_test_predictions.csv tmp/test/deployed_test_predictions.csv
python evaluate_standard.py --split validation --output tmp/validation
cd ../..
```

The evaluator records source and dataset hashes, predictions, confusion
counts and precision, recall and F1 per class. It uses the first class in
case of a tie. The class IDs from 0 to 4 are idle, square, triangle, circle
and stroke.

## Build the board project

Use a **PYNQ-Z2**, an **LSM6DSO32** IMU and matching **Vivado and Vitis
2025.2** installations with Zynq-7000 support (`xc7z020clg400-1`). The
scripts also accept 2026.1 experimentally. All seven HLS cores include their
constants and regression vectors. You can build without training.

The [board constraints](VivadoFiles/PYNQ-Z2%20v1.0.xdc) map SPI chip select
to W14, MISO to Y14, MOSI to T11 and SCLK to T10. BTN0 resets capture and
BTN1 restarts sensor configuration. Connect JTAG and UART.

```bash
./setup.sh check
./setup.sh gesture all
```

If detection fails, set `VIVADO` and `VITIS` to the executable paths.
The Linux gesture build runs HLS C simulation, synthesis and IP export,
recreates the Vivado design from Tcl, implements all three networks, checks
timing and runs PR Verify. It then exports the hardware and builds the
standalone ARM application.

| Stage | Command | Default output |
| --- | --- | --- |
| HLS and block designs | `./setup.sh gesture vivado` | `Vivado/ip/` and `Vivado/GestureIntegration/VivadoIntegration.xpr` |
| Implementation | `./setup.sh gesture hardware` | Full and partial bitstreams and `Vivado/GestureIntegration/GestureIntegration.xsa` |
| Firmware | `./setup.sh gesture software` | `VitisFiles/GestureIntegration/GestureCapture/build/GestureCapture.elf` |

**Program the board separately.** Open the generated workspace in Vitis,
program the full bitstream from `impl_1` and launch `GestureCapture` on
Cortex-A9 core 0. The firmware embeds the three matching partial images.
Never mix full and partial images from different implementations. Open the
GUI, select the UART device (often `/dev/ttyUSB1`) and start recording.
Only one program can use the port at a time.

The setup scripts protect existing projects. For an independent build,
choose fresh directories for the HLS output, Vivado project and Vitis workspace.

```bash
GESTURE_HLS_DIR="$PWD/.build/gesture/hls-build" \
INTEGRATION_BUILD_DIR="$PWD/.build/gesture/hardware" \
INTEGRATION_VITIS_DIR="$PWD/.build/gesture/software" \
./setup.sh gesture all
```

After reimplementing all configurations with unchanged processor interfaces,
`python scripts/update_partial_bitstreams.py` refreshes a compatible existing
workspace. Rebuild the application and program the matching full image.
Regenerate the platform if the hardware interface changed.

<details>
<summary>FPGA integration, memory map and serial protocol</summary>

The [top-level design](VivadoFiles/GestureIntegration/GestureIntegration.tcl)
connects the sensor, parallel data handler, memory writers, inference logic,
processor, DFX controller and reconfigurable network. The static logic
runs at 125 MHz. The configuration port runs at 100 MHz. The processor
provisions the controller at boot. The [scheduler](VivadoFiles/Inference/inference_scheduler.vhd)
requests each swap and the [DFX controller](VivadoFiles/DFX/dfx_control.vhd)
isolates the network until it is ready.

- A 512-entry buffer holds synchronized tuples. The runner sends exactly
  147 accepted 96-bit words per pass. Signed 16-bit lanes run from low to
  high in GX, GY, GZ, AX, AY, AZ order. The network returns a three-bit class.
- The [reader](VitisFiles/application/GestureCapture/capture_reader.h) maps
  two 256-slot rings at `0x40000000` in 16 KiB of block RAM. Each header
  begins with commit count, fault, format magic `0x494D5531` and capacity.
  The sample ring has a 64-byte header and 40-byte slots containing a source
  index and three sets of Q6 channels.
- The result ring begins at byte 10,304. After its 16-byte header, each
  eight-byte slot holds the window-end sequence and packed result. Bits
  0–26 hold nine classes in model order, then filter order. Bits 27–31
  indicate valid, deadline miss, fault, busy and ready. Sample writes have
  priority. Firmware checks for overwrites and resets around each read.
- [Gesture UART](PCFiles/gui/stream.py) uses 4 Mbaud, 8N1, sync `D3 91`,
  a type byte, little-endian 32-bit sequence, payload and CRC16/CCITT-FALSE.
  Samples use 49 bytes. Results, resets and faults use 13 bytes. The GUI
  collects 146 history samples before the requested interval and matches
  results to window-end sequences.

</details>

## Record data

For training captures, build the separate **full-rate acquisition** target.
Without the `gesture` argument, setup builds `IMU_data_transmitter` and
the `DataTransmitter` firmware. It uses a different 19-byte UART protocol.

```bash
./setup.sh all
# On Windows PowerShell use .\setup.ps1 all
```

Both acquisition scripts support `check`, `vivado`, `hardware`, `software`
and `all`. The Vivado project is `Vivado/IMU_data_transmitter/Vivado.xpr`.
The default workspace is `.build/vitis/`. Set `IMU_BUILD_DIR` to change the
build directory or `IMU_XSA` for a software-only rebuild from an existing XSA.

Program the acquisition design, launch `DataTransmitter` and set both
switches off for raw ADC samples. On Linux, run the recorder in a terminal.

```bash
python -m pip install pyserial numpy matplotlib scipy
python PCFiles/acquisition/DataRecorder.py --port /dev/ttyUSB1
```

Press **1** for idle, **2** for square, **3** for triangle, **4** for circle
or **5** for stroke. Press **Esc** to cancel a batch or **Q** to quit.
A class stops after 200 accepted recordings (100 with `--test`); pass a higher
`--repetitions` to record more.
After one second to settle, the recorder saves two seconds before the cue,
three seconds of motion and one second after. Each CSV has a JSON sidecar
with timing, phases and session information.

- `--test` saves independent captures under `TestData/raw/` with four
  seconds of context on each side. `--test --fpga` uses the integrated
  gesture firmware and records its predictions under `TestData/fpga/`.
- [CalibrationRecorder.py](PCFiles/acquisition/CalibrationRecorder.py) guides
  calibration. [DataVisualizer.py](PCFiles/acquisition/DataVisualizer.py)
  shows live readings and [CSVVisualizer.py](PCFiles/acquisition/CSVVisualizer.py)
  opens saved captures.

## Train and export

Use a Python 3.11 or 3.12 environment with a suitable PyTorch build. The
three trainers share the same requirements and checksum-pinned
[training release](https://github.com/PascalBjorstorp/EmbeddedFinalAssignment/releases/tag/gesture-training-data-v2).

```bash
python -m pip install -r CNN_geo/training-requirements.txt
python PCFiles/dataset/prepareTrainingMixture.py
```

The installer verifies SHA-256 and writes `.build/trainingData_OAS_v2/`.
For offline installation pass `--archive /path/to/gesture-training-data-v2.tar`.
The release contains 6,575 training recordings and 299 original validation
recordings. Generated examples are confined to training.

| Source | Training count | Shared sampling fraction |
| --- | ---: | ---: |
| Original measured recordings (O) | 475 | 1/6 |
| Augmented recordings with a measured parent (A) | 4,000 | 2/3 |
| Independent synthetic motion (S) | 2,100 | 1/6 |

The [sampler](PCFiles/dataset/source_sampler.py) balances classes within
each source and uses the manifest weights. Synthetic examples cover square,
triangle and circle. Idle and stroke use measured and augmented data.

### Model recipes

All three networks are trained with the same recipe: cross-entropy, AdamW with
weight decay 0.001, gradient clipping at 1, batches of 32 windows from the
sampler above and a cosine learning rate from 0.003 to 0.0002 over 2,880
updates. The last update is used. There is no early stopping. Every batch
element is used as it is (30%), shifted by 8 or 16 samples in either direction
(45%) or cut to a partial gesture by 32 to 80 samples (25%). Shifted windows are
padded with zero motion, and a square, triangle or circle of which less than 60%
of the path is left is labelled stroke. The three networks see the same draws.
Each network is trained from seeds 1, 2 and 3 and the seed with the most
correct validation windows is deployed: GeoCNN seed 1, Direct CNN seed 3 and
SNN seed 1. Ties go to the lowest seed, as for the GeoCNN seeds 1 and 2. The test
set takes no part in the choice of seeds or recipe.

```bash
cd AnalysisResults/standard
mkdir -p data
curl -L -o data/gesture-training-data-v2.tar \
  https://github.com/PascalBjorstorp/EmbeddedFinalAssignment/releases/download/gesture-training-data-v2/gesture-training-data-v2.tar
python train_protocol.py --device cpu --steps 2880 --output tmp/training
python select_checkpoints.py --protocol tmp/training --output tmp/selected
cd ../..
```

`train_protocol.py` checks the archive hash and that the three networks see
identical recording and filter draws for each seed. It writes a floating-point
checkpoint for every network and seed. The three-seed validation accuracies
are in [protocol_summary.csv](AnalysisResults/standard/results/protocol_summary.csv).
`select_checkpoints.py` picks the seed per network and writes the files the
exporters read. `training_curves.py` repeats the selected training runs,
checks that they end in the stored weights and writes the loss and accuracy
during training to `results/training_curves.json`. The exporters round the weights to the formats of the HLS
cores and write the constants and regression vectors.

```bash
python CNN_geo/geometryCnnModel.py --model AnalysisResults/standard/tmp/selected/geometry_classifier.npz \
  --dataset AnalysisResults/standard/data/trainingData_OAS_v2/dataset.npz
cd CNN_direct
python direct_cnn_hls_export.py \
  --checkpoint ../AnalysisResults/standard/tmp/selected/strided_12_experiment/imu_cnn.pt \
  --preprocessing ../AnalysisResults/standard/tmp/selected/strided_12_experiment/preprocessing.npz \
  --dataset ../AnalysisResults/standard/data/trainingData_OAS_v2/dataset.npz
cd ..
python SNN/export_hls.py --checkpoint AnalysisResults/standard/tmp/selected/snn.pt --output .build/snn-export
cp AnalysisResults/standard/tmp/selected/geometry_classifier.npz CNN_geo/models/
python AnalysisResults/classification/geo_continuous_validation.py
```

The Direct CNN exporter checks that the fixed-point predictions on the 299
FIR validation windows equal the floating-point ones and raises the weight
width from 12 bits if they do not. The SNN exporter writes to a fresh
directory. Copy `direct_weights.h` and `golden_vectors.bin` into
`VitisFiles/hls/SNN/` and rerun the C simulation before deployment. The
`cp` line puts the selected GeoCNN weights where the GUI replay reads them,
and the continuous validation rewrites its json file for them. Retraining
on another machine can give different weights.

The [GeoCNN checkpoint](CNN_geo/models/geometry_classifier.npz) used by the
GUI replay is the deployed model. `CNN_geo/trainGeometryClassifier.py` holds
the GeoCNN model, the window shifts and the continuous validation that the
shared recipe uses. Its own training loop is the earlier stand-alone trainer.

<details>
<summary>Rebuild the datasets, calibration and filters</summary>

- [exportTrainingData.py](PCFiles/dataset/exportTrainingData.py) processes
  raw recordings into aligned windows and full streams. Use
  `python PCFiles/dataset/exportTrainingData.py --output .build/originals`
  for a separate export. The repository retains the combined original
  dataset, manifest and the 299 full streams used by continuous validation.
- [regenerateRelease.py](PCFiles/dataset/regenerateRelease.py) uses
  [release selection and weights](AnalysisResults/dataset/release_selection.csv)
  and the [generators](PCFiles/dataset/release/) to reconstruct the mixture
  under `.build/reconstructed_release/`. Use the pinned download for the
  exact published training data.
- The [operational calibration](AnalysisResults/calibrated_20261207_142139/calibration_operational.json)
  includes gyro bias and gravity gain refinements. The stationary fit from
  `analyzeCalibratedIMU.py` requires Numba and produces `calibration.json`.
  [imu_compensator.py](PCFiles/dataset/imu_compensator.py) generates the HLS
  constants from a chosen calibration and accepts `--vectors` and `--verify`.
- [MATLAB scripts](PCFiles/matlab/) analyze sampling and filter performance
  and render trajectories and network inputs. After editing the FIR or IIR
  coefficient headers, run `python PCFiles/dataset/filterFixed.py` followed
  by `python PCFiles/dataset/filterVectors.py` to refresh constants and vectors.

</details>

## Verification

Run the filter consistency check and firmware ring-buffer tests without a board.

```bash
python PCFiles/dataset/filterFixed.py --check
mkdir -p .build
cc -std=c11 -Wall -Wextra -Werror -IVitisFiles/application \
  -IVitisFiles/application/GestureCapture VitisFiles/application/GestureCapture/tests/test_reader.c \
  -o .build/test_reader
.build/test_reader
```

The SNN has separate class and score tests. With `VITIS_INCLUDE` set as
above, run both against the 1,500 bundled integer-reference windows.

```bash
mkdir -p .build
for test in tb_classify tb_direct; do
  g++ -std=c++14 -O3 -I "$VITIS_INCLUDE" VitisFiles/hls/SNN/{SNN,$test}.cpp -o ".build/$test"
  ".build/$test" VitisFiles/hls/SNN/golden_vectors.bin
done
```

To reproduce the exact reference file from the deployed weights, run
`python SNN/export_hls.py --golden-input VitisFiles/hls/SNN/golden_vectors.bin --output .build/replay`.
The packed file stores 147 × 6 signed 16-bit inputs and five signed 32-bit
scores per window. Its inputs are the 1,500 windows of the processed test set,
so the file is a regression reference. Use the
[test evaluator](#reproduce-the-comparison) for accuracy.

With the AMD tools configured, open `VitisFiles/hls/` in Vitis to simulate,
synthesize or package individual components. The SNN component uses
`hls_config.cfg` for classes and `hls_scores.cfg` for the diagnostic scores.
[RTL testbenches](VivadoFiles/sim/) exercise window stalls, reset, capture,
DFX isolation, scheduling and deadlines. After creating the gesture project,
run `python PCFiles/dataset/testCapture.py --vivado /path/to/Vivado/bin/vivado`
to replay sensor data through the generated RTL and BRAM model.

## Repository map

| Location | Purpose |
| --- | --- |
| [MiniProject.pdf](MiniProject.pdf) | Assignment brief |
| [VivadoFiles](VivadoFiles/) | FPGA source, block designs, constraints, DFX partition and simulation |
| [VitisFiles/hls](VitisFiles/hls/) | Seven HLS components, deployed constants and C simulation fixtures |
| [VitisFiles/application](VitisFiles/application/) | ARM firmware for acquisition and integrated gesture capture |
| [scripts](scripts/) · [Linux setup](setup.sh) · [Windows setup](setup.ps1) | Project creation, implementation, IP export and firmware builds |
| [PCFiles](PCFiles/) | Desktop GUI, serial acquisition, preprocessing, release generators and MATLAB analysis |
| [CNN_geo](CNN_geo/) · [CNN_direct](CNN_direct/) · [SNN](SNN/) | Training, model references and HLS export |
| [Data](Data/) · [trainingData_mixed](trainingData_mixed/) | Original gesture and calibration captures, derived windows and validation streams |
| [TestData](TestData/) | Independent test captures and the processed evaluation dataset |
| [AnalysisResults](AnalysisResults/) | Calibration, release provenance, hardware reports, benchmark scripts and measurements |
