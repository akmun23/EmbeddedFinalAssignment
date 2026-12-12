# Gesture integration

Separate project under `Vivado/GestureIntegration/`. The acquisition project is under `Vivado/IMU_data_transmitter/`. Both reference `Vivado/ip/` and the shared RTL in `VivadoFiles/`.

## Build

Linux: `./setup.sh gesture all` exports seven HLS cores and builds the
matching hardware and firmware. Vivado/Vitis 2025.2 is the verified toolchain.
Open `Vivado/GestureIntegration/VivadoIntegration.xpr` and
`VitisFiles/GestureIntegration/` in their respective tools.

With the HLS IP exported in `Vivado/ip/`, the direct commands are:

```bash
vivado -mode batch -source scripts/setup_integration_vivado.tcl -tclargs 0
vivado -mode batch -source scripts/build_integration_hardware.tcl
vitis -s scripts/setup_integration_vitis.py
```

Use `python3 scripts/update_partial_bitstreams.py` to refresh the embedded partials in an existing compatible Vitis workspace after Vivado builds all three configurations. Rebuild the application and program the matching full bitstream. For changed hardware interfaces regenerate the platform.

Use a fresh `INTEGRATION_BUILD_DIR` and `INTEGRATION_VITIS_DIR` for an
independent build. `INTEGRATION_IP_DIR` selects an exported HLS repository.
The firmware script embeds the three partials (geo, direct, snn) from the same
hardware output directory. Program the board separately. Never mix partials from different implementations.

`NeuralNetwork/DirectSNN.tcl` creates the other two RMs, `CNN_NN` (direct CNN) and `SNN_NN` (`SNNClassify`, returning zero-based classes directly). `impl_1` implements GeoCNN (`config_0`); the child runs
`impl_direct` and `impl_snn` reuse its static part. `build_integration_hardware.tcl` checks timing in all three runs and
writes `geo.bin`, `direct.bin` and `snn.bin`, which the firmware embeds.

## Block designs

The top-level GestureIntegration BD connects six static containers and one reconfigurable container:

- IMU_Data_fetcher (shared with the acquisition project)
- DataHandler_parallel (CDC, compensation, FIR/IIR, synchronization, decimation)
- bramHandling_gesture (sample/result writers and write-priority arbiter sharing one dual-port BRAM)
- Inference (frame/DFX scheduler, tuple window, network runner and normalizer)
- ps_side_gesture (PS, AXI BRAM controller, reset)
- DFX (AMD DFX Controller, ICAP arbiter, configuration control and isolation)
- NeuralNetwork_0 (DFX enabled; initial RM GeoCNN)

Constants and reset OR use inline HDL. The scheduler is connected to the commit events of the circular buffer and the real GeoCNN RM; the network runner takes the same samples as the BRAM writer into its windows. The scheduler remains disarmed until the PS provisions the available real partial bitstreams. No fabricated classifications or reconfiguration acknowledgements are generated.

`NeuralNetwork/GeoCNN.tcl` creates the first RM using the HLS feature extractor and classifier. The 96-bit input stream and 32-bit physical feature stream use ready/valid handshakes. The feature stream carries 27 useful bits. The partition boundary exposes the free-running core's valid, data, ready, result_valid and class signals, plus the shared clock and reset. Capture reset or deasserted `cfg_ready` holds both cores in reset. The RM sees no filter or model ID.

The first DFX configuration is `config_0`, partition `GestureIntegration_i/NeuralNetwork_0`, default RM `GeoCNN_inst_0`. The floorplan in `NeuralNetwork/floorplan.xdc` reserves the bottom-right clock region X1Y0 with reset after reconfiguration and snapping. X1Y1 remains available to static ICAP logic. The build checks timing and static-partition compatibility for all three RMs.

## Acquisition contract

`DataHandler/filter_sync.vhd` joins the compensated Raw, FIR and IIR outputs. `Decimation.vhd` selects indices 0, 16, 32 and so on. The BRAM writer and runner capture the 320-bit tuple on the valid edge. The separate acquisition project records the switch-selected stream at full rate. Filter delays are causal and are not shifted.

AXI base `0x40000000`, 16 KiB aperture, same 125 MHz clock for both BRAM ports. PS reads; PL writes. Header is 64 bytes. Ring holds 256 tuples, each 40 bytes. All words are 32-bit little-endian.

| Offset | Value |
|---|---|
| 0 | Committed tuple count (uint32, modulo 2^32) |
| 4 | Fault word, always 0 (reserved) |
| 8 | Format magic 0x494D5531 |
| 12 | Capacity 256 |
| 64 + 40*(sequence % 256) | Compensated source index |
| slot + 4 | Raw Q6 (3 words) |
| slot + 16 | FIR Q6 (3 words) |
| slot + 28 | IIR Q6 (3 words) |

Per mode: word 0 GX/GY, word 1 GZ/AX, word 2 AY/AZ (low/high halves). PS converts to AX AY AZ GX GY GZ. Source index excludes compensation warm-up. Oldest slot is conservatively reserved by the PS reader; it checks count and fault before/after a read. Reset invalidates history. Acquisition is static and outside the reconfigurable partition.

## Tests

`PCFiles/dataset/testCapture.py` replays recorded ADC samples through the actual generated compensation/FIR/IIR RTL and BRAM model. It checks all three outputs and the committed memory tuples.

Replay vectors contain the ADC sample, compensation-valid flag, expected FIR and IIR samples, decimation-retain flag and expected compensated sample. The acquisition bench reads the first four fields.

```bash
python3 -B PCFiles/dataset/testCapture.py --vivado "$VIVADO"
cc -std=c11 -Wall -Wextra -Werror -IVitisFiles/application -IVitisFiles/application/GestureCapture VitisFiles/application/GestureCapture/tests/test_reader.c -o /tmp/capture_reader_test
/tmp/capture_reader_test
```

`tb_capture_chain.vhd` tests asynchronous arrival ordering, decimation, wrap and the header after reset (XSim). The PS application streams binary samples and predictions at 4 Mbaud, 8N1. It does not run inference or perform individual DFX reconfigurations. The complete firmware provisions the DFX tables at boot; the PC stores the recording.


## Inference contract

`inference_scheduler.vhd` selects a fixed frame endpoint, alternates the network order, requests DFX, flags late samples and publishes all nine results. `network_runner.vhd` executes the three filters for one loaded network, with window readout and normalization. Both are separate RTL cells inside Inference.bd. The scheduler issues run_start and run_normalize. The runner returns run_done with nine class bits (three per filter, Raw/FIR/IIR). The network is free running, so there is no start or idle handshake with it.

`imu_window` (`Inference/window.vhd`) stores the 288-bit Raw/FIR/IIR tuple in a 512-sample ring. The runner replays each 147-sample window three times per network, selecting Raw, FIR and IIR in order, then advances the window by one sample. The first commit after DFX is ready releases the window from reset. The first frame ends 147 commits later (about 3 s). `result_sequence` is the zero-based index of that last commit. The deadline flag records a later commit while the frame is busy.


One transaction = one chronological window of 147 samples, on a 96-bit ready/valid interface (GX GY GZ AX AY AZ, low to high). The static FSM sends exactly 147 accepted samples, then waits for one three-bit class (0 to 4). No model or filter identity enters the NN. Each active network always executes Raw, FIR, IIR in that order. Geometry receives Q6; Direct CNN and SNN receive Q12 from the normalizer. The initial RM is GeoCNN. Across frames the scheduler alternates Geo→Direct→SNN and SNN→Direct→Geo, so the PL scheduler requests two swaps per frame. All nine results use the same snapshotted committed window end, and publish together in fixed model-major/filter-minor order. The late flag is explicit; the fault flag is always 0. Acquisition retains priority on BRAM port B; the PS reads port A independently. All three RMs, the result transport and the PL-controlled ICAPE2 reconfiguration run on the board (see Board test).

The XSim test `sim/tb_inference_scheduler.vhd` checks window sliding, backpressure, normalization, concurrent writes, PS reads, deadline detection and capture reset during a partial transfer. It models RM and DFX latency. `sim/tb_window.vhd` checks stride, repeated passes, a full buffer and output stalls.

```bash
export PATH=<Vivado>/bin:$PATH
xvhdl -2008 VivadoFiles/Inference/window.vhd VivadoFiles/DataHandler/Normalization.vhd VivadoFiles/bramHandling/bram_writer.vhd VivadoFiles/bramHandling/bram_arbiter.vhd VivadoFiles/Inference/network_runner.vhd VivadoFiles/Inference/inference_scheduler.vhd VivadoFiles/DFX/dfx_control.vhd VivadoFiles/sim/tb_inference_scheduler.vhd VivadoFiles/sim/tb_window.vhd
xelab -debug off tb_inference_scheduler -s inference && xsim inference -runall
xelab -debug off tb_window -s window && xsim window -runall
xelab -debug off tb_dfx_control -s dfx && xsim dfx -runall
```

## Result ring and PC communication

The BRAM writer is instantiated a second time for results. Both rings fit in the 16 KiB BRAM aperture. Port B prioritizes acquisition writes, then result writes; the PS uses port A.

Result region starts at byte 10304 (0x2840), immediately after the sample region. The same four-word header holds committed result count, fault, format magic and capacity. Each of the 256 result slots contains two 32-bit words:

- 10320 + 8*(result_ordinal % 256): window-end sample sequence.
- Next word: nine three-bit classes, model-major and filter-minor. Bits 27..31: frame valid, sticky deadline miss, fault, busy, enabled/ready.

Result count advances only after both words are written. The result ordinal is independent of the window-end sequence. Firmware checks both ring counters before/after each read and detects overwrites/resets. The fault words stay 0.

UART packets: sync bytes D3 91, type (1 sample, 2 result, 3 reset, 4 fault), little-endian uint32 sequence, payload and CRC16/CCITT-FALSE (init FFFF). Sample packets are 49 bytes (source index + 18 signed Q6 channels in Raw/FIR/IIR and AX/AY/AZ/GX/GY/GZ order). All other packets are 13 bytes (one uint32 payload). Result payload is the packed status/class word; reset payload is next result ordinal; fault payload encodes the source and code.

Launch `PCFiles/gui/main.py`, use Start Recording, select the UART device and duration (default 10 s). The PC first collects 146 actual history samples, then the requested duration at the measured decimated rate. It waits for the final matching nine-class result, rejects sequence gaps, faults, resets and CRC errors, and saves in the NPZ replay format. Acquisition and inference continue independently of the recording dialog. The firmware does not transmit hardware model IDs or calibration constants; those are not claimed as verified in the recording metadata. On-board UART and three-RM switching are covered in the Board test section.

## Verification

The direct-register fetcher can deliver irregular or duplicate readouts.
The FPGA FIFO serializes the filter transactions and gates writes when
full; the permanent sensor-internal FIFO acquisition is not implemented.

## DFX infrastructure

The static DFX.bd uses AMD DFX Controller v1.0 and ICAP arbiter v1.0. A single virtual socket has three hardware trigger entries: GeoCNN=0, Direct CNN=1, SNN=2. The IP reads the bitstream from DDR via HP0 and drives ICAPE2 X32 at PS FCLK0 (100 MHz). Control and data acquisition run at 125 MHz from PS FCLK1 (see PL clock source). PS GP0 accesses the configuration registers at 0x40020000 and the one-bit arm register at 0x40030000.

`dfx_control.vhd` isolates the partition before raising a trigger, then waits for the VSM to decouple and release the new module before pulsing `cfg_done`. While isolated, it holds `cfg_ready` low and blocks the RM's ready and result_valid. Capture reset clears any partial window in the loaded RM and runner. The DFX controller stays live. If Direct CNN was loaded, the scheduler loads GeoCNN or SNN before starting a new frame.

The firmware embeds the matching partial binaries as little-endian configuration
words in DDR. Startup selects ICAP, flushes caches, programs and reads back
the DFX tables, verifies the initial GeoCNN slot, and arms the static PL.
The default build embeds the partials of all three RMs (GeoCNN, direct CNN, SNN).

`tb_dfx_control` checks arming, triggers, decouple, reset, completion and isolation of ready/result_valid using a simulated VSM.

### PL clock source

Everything in the PL except the ICAP side runs from one 125 MHz clock: GP0, HP0, the DFX controller, the IMU fetcher logic and all RTL and HLS cores. The SPI clock of the IMU fetcher is that clock divided by 24. It is PS FCLK1 (IO PLL 1000 MHz / 8) and leaves the block design on the output port `clk`; `scripts/setup_integration_vivado.tcl` drops the `sysclk` constraints of `PYNQ-Z2 v1.0.xdc` for this design and constrains the 125 MHz / 24 SPI clock derived from FCLK1.

## Board test

All three RMs (Vivado 2025.2, `impl_1`, `impl_direct` and `impl_snn` meet timing at the 8 ns clock) run on the PYNQ-Z2.
Four UART captures of 284 s each after JTAG programming gave 53,015 samples and 52,427 result frames: 49.27 samples/s and 49.27 nine-class results/s, no sequence gaps, no CRC errors, no deadline-miss or fault flag in any result frame and no result stall. The time from a sample frame to its result frame (host timestamps, about 1 ms resolution) has a median of 5.99 ms, a 99th percentile of 6.25 ms and a maximum of 9.07 ms; 1 of the 52,427 frames took longer than 9 ms. A JTAG read of the DFX controller status at the end of each run shows no error; the PL scheduler requests two swaps per frame, so the state field changes between reads. The reconfiguration stress test ran 792,000 back-to-back partial loads in three 600 s runs without a failed load.
Connect via JTAG and UART (usually /dev/ttyUSB1), with the IMU connected according to the XDC.

The GeoCNN is seed 8128. On the 500 test recordings its fixed-point accuracy is 98.2 % (unfiltered), 98.4 % (FIR) and 98.8 % (IIR). The continuous replay of the original validation recordings has 88,032 windows; shortest correct geometric run 32, longest wrong geometric run 14 (confirmation threshold 27).
