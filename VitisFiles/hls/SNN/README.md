# Direct-input SNN for PYNQ-Z2

The `SNN` Vitis HLS component builds `SNNClassify` for `xc7z020clg400-1` with an 8 ns clock and 12 % clock uncertainty. It uses the weights in `direct_weights.h`.

## Frozen checkpoint and verified behavior

- The selected model is `direct_mix_late_pointwise`, seed 44, epoch 59, with 14,208 parameters. See `checkpoint.json` for the weight provenance and validation accuracy.
- Signed Q12 samples are repeated twice and routed through grouped 9-tap Conv-LIF, dense pointwise Conv-LIF, 7-tap dilation-3 Conv-LIF and an integrated weighted spike readout. All history, membranes and sums start at zero each 147-sample window. FIR/IIR, calibration and normalization stay upstream.
- The first layer reads the Q12 samples and is dense: ten lanes of DSP multiplies (`M` in `SNN.cpp`). It is the only stage with DSPs, because the signed Q12 inputs need real multiplications whether or not anything spikes. With `M=5` the same code needs 5 DSP and 7,304 LUT and takes 43,968 clocks for every window (RTL co-simulation, 12 recorded windows; `M=10` takes 25,443 to 35,143 clocks on the same windows). The pointwise layer, the 7-tap dilation-3 layer and the read-out are event-driven. A shift register holds the spike masks of the previous ticks. For every tap the hardware removes the lowest set bit of the mask (`pending & (pending - 1)`) and adds that neuron's 40-wide weight column to 40 accumulators in one clock, so a spike costs one clock for its weight column and a silent neuron costs none (the tick and state update still run). Weights, thresholds, rounding and saturation are the same as in a dense schedule, so the scores are bit-identical; only the latency depends on the data.
- Measured on the host and in RTL: out-of-context post-route at 8 ns the design uses 8,033 LUT, 9,514 FF, 10 DSP and 7 BRAM36 with a 7.09 ns worst path (the dense version: 7,510 LUT, 8,408 FF, 5 DSP, 12.5 BRAM36, 73,567 clocks every time). The RTL co-simulation of 180 recorded windows reports 25,437 / 30,594 / 40,011 clocks (min / mean / max) with exact scores. The HLS worst-case bound of 90,617 clocks would need every neuron to fire in every tick.
- `SNNClassify` accepts 147 transferred 96-bit words (GX, GY, GZ, AX, AY, AZ from low to high) and outputs a zero-based class and valid pulse. `SNN` is the diagnostic top and returns five signed 32-bit integer scores and a zero-based class. Class order is idle, square, triangle, circle, stroke. Ties take the first index. Both tops use the same stream and reset configuration.
- Verified on the host using the repo's real `snn.h`, an arbitrary-precision integer library and a stream simulation shim. Two test executables matched 7,500 raw scores and 1,500 class outputs for the `SNN` top and 1,500 class outputs for `SNNClassify`. Golden scores come from the independent Python integer replay, not from either C++ top. The packed vectors are from the normalized Q12 boundary. The shim does not model RTL backpressure or timing.

## Build and verify

Open the existing `SNN` component in Vitis and use `hls_config.cfg` for C simulation, synthesis and IP packaging. To run the class and score regressions from the terminal, configure the Vitis environment first, then run these commands from the repository root.

```bash
cd VitisFiles/hls/SNN
vitis-run --mode hls --csim --config hls_scores.cfg --work_dir ../../../.build/snn-direct-scores
vitis-run --mode hls --csim --config hls_config.cfg --work_dir ../../../.build/snn-direct-classify
v++ --compile --mode hls --config hls_config.cfg --work_dir ../../../.build/snn-direct-classify
vitis-run --mode hls --package --config hls_config.cfg --work_dir ../../../.build/snn-direct-classify
```

`hls_config.cfg` selects `tb_classify.cpp`. `hls_scores.cfg` selects `tb_direct.cpp`. Both use `golden_vectors.bin`, with 500 windows each for unfiltered, FIR and IIR inputs in that order. The vectors only check that the C++ integer arithmetic equals the independent Python replay; no accuracy figure is derived from them. Each window contains 147×6 little-endian int16 values in model order, followed by five little-endian int32 scores. `import_golden.py` converts an archive of replay vectors into `golden_vectors.bin` without requantizing any values.

## Import into Vivado

Add the packaged `SNNClassify` directory containing `component.xml` to the Vivado IP repository. Source `VivadoFiles/NeuralNetwork/SNN.tcl` to create the `SNN` block design. The Tcl connects the zero-based output directly. If the project already contains the SNN partition, use **Report IP Status → Upgrade Selected** on its `SNNClassify` instance and update the DFX block design container.

Check the DFX partition fit, routed setup and hold slack at 8 ns, and the inference window deadline after replacing the packaged IP. The supplied host tests cover model arithmetic and packed lane order. RTL backpressure and board operation require a hardware build.

`checkpoint.json` records provenance and fixed-point constants. `host_scores.log` and `host_classes.log` contain the supplied portable host verification results. The HLS configurations use the Vitis stream headers. The `host/` shim supports standalone compilation.
