# Direct-input SNN

The deployed SNN is `direct_mix_late_pointwise` (14,208 parameters, seed 44,
epoch 59). The fixed-point weights, their provenance and 1,500 integer-reference
vectors (recorded windows, 500 per input mode) are in `VitisFiles/hls/SNN/`.
It returns zero-based classes.

Install the training requirements and reproduce the selected recipe on Linux:

```bash
python -m pip install -r CNN_geo/training-requirements.txt
python SNN/sweep_snn_gyro_synthetic.py --noise .2 --synthetic 0.3333333333333333 --workers 1 --threads 2 --seed 44
```

This starts from scratch and uses 60 epochs, 48 steps/epoch, batch 32,
20% gyro augmentation and source fractions 2/15 O, 8/15 A, 1/3 S.
The deployed checkpoint was selected using validation; exact training weights
may depend on numerical libraries and CPU scheduling. Export a newly
trained checkpoint into a separate directory:

```bash
python SNN/export_hls.py --checkpoint .build/snn-gyro-synthetic-sweep/synthetic33_noise20/best.pt
```

Check a new export against the C-simulation vectors before using it. The
repository holds the integer export of the deployed model; the float training
checkpoint is not included.
