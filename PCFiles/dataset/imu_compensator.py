#!/usr/bin/env python3
"""Fixed-point IMU calibration + gravity compensation (reference model for the HLS block).

Integer-only counterpart of analyzeCalibratedIMU.py (apply/propagate) and
analyzeFilterSpecifications.m (compensateLocal). VitisFiles/hls/imu_compensate/imu_compensate.cpp is a
line-for-line port of `Compensator.sample()` below, so the two agree bit for bit.

Per raw sample (ax ay az gx gy gz, int16 counts):
  1. calibrate     accel counts -> bias/scale corrected counts
  2. window + gate exact sums over the trailing window; "stationary" test and dwell counters
  3. gyro bias     slow tracking of the gyro bias while strictly stationary
  4. gravity       gyro-align the startup average, propagate with the gyro, adaptive pull towards the accel
  5. output        linear acceleration [m/s^2] and bias-corrected rate [deg/s], int16, 1/64 per LSB

Everything is derived from the MEASURED sample rate in calibration.json (about 783.6 Hz), never
from the nominal 833 Hz.

The arithmetic is sized for one DSP48E1 per multiply: signed 25 x 18 bit operands, sums of at
most 48 bit. `dsp()` rejects wider operands and `fit()` states the width of every signal; the
C++ declares exactly these widths, so an overflow in either shows up here first.

  imu_compensator.py --calibration calibration.json [--vectors raw.csv] [--verify recording/]
rewrites the generated constants in imu_compensate.cpp, optionally writes C-simulation vectors,
optionally replays a whole calibration recording against the floating-point estimator.
"""
import argparse
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HLS_DIR = ROOT / "VitisFiles" / "hls" / "imu_compensate"

A_LSB = .000122          # g per count (+-4 g range), as in analyzeCalibratedIMU.py
W_LSB = .00875           # dps per count (+-250 dps range)
G = 9.80665
INIT_S = 1.0             # gravity initialisation interval (continuousInit_s)
OUT_FRAC = 6             # outputs: 1/64 m/s^2 or 1/64 deg/s per LSB


def rnd(x):
    return int(math.floor(x + .5))


def fit(x, bits, signed=True):
    """x, which must fit in `bits` bit (the width the C++ gives this signal)."""
    lo, hi = (-(1 << bits - 1), (1 << bits - 1) - 1) if signed else (0, (1 << bits) - 1)
    if not lo <= x <= hi:
        raise OverflowError(f"{x} does not fit in {'s' if signed else 'u'}{bits}")
    return x


def dsp(a, b):
    """a * b on one DSP48E1: signed 25 x 18 bit."""
    if not (-2**24 <= a < 2**24 and -2**17 <= b < 2**17 or -2**17 <= a < 2**17 and -2**24 <= b < 2**24):
        raise OverflowError(f"{a} * {b} does not fit the 25 x 18 bit multiplier")
    return a * b


# ----------------------------------------------------------------------------
# Constants derived from calibration.json
# ----------------------------------------------------------------------------
def derive(cal):
    fs = cal["sample_rate_hz"]
    if not 740 < fs < 825:
        raise ValueError(f"sample_rate_hz={fs} is not a measured rate (nominal ODR is not valid here)")
    n = rnd(cal["gate_window_s"] * fs)
    c = {"fs": fs, "L": n, "N0": max(2, rnd(INIT_S * fs))}
    scale, bias = cal["accel_scale_multiplier"], cal["accel_bias_counts"]
    c["SA"] = [rnd(s * 2**23) for s in scale]                                     # u = (raw*SA + CA) >> 23, with rounding
    c["CA"] = [rnd(-b * s * 2**23) + 2**22 for b, s in zip(bias, scale)]
    c["BWI"] = [rnd(b) for b in cal["gyro_bias_counts"]]                          # nominal bias of the stationarity test
    c["BW0"] = [rnd(b * 2**16) for b in cal["gyro_bias_counts"]]                  # bias state start, Q.16 counts
    c["KW"] = rnd(W_LSB * math.pi / 180 / fs / 16 * 2**42)                        # rad per 1/16 count, Q.42
    c["PG"] = rnd(2 * (1 - math.exp(-1 / (fs * cal["gravity_tau_s"]))) * 2**23)   # 2 * accel pull gain, Q.23
    c["MPG"] = rnd(2 * (1 - math.exp(-1 / (fs * cal.get("gravity_motion_tau_s", cal["gravity_tau_s"])))) * 2**23)
    c["BG"] = rnd((1 - math.exp(-1 / (fs * cal["gyro_bias_tau_s"]))) * 2**30)     # gyro bias gain, Q.30
    c["KA"] = rnd(A_LSB * G * 2**OUT_FRAC * 2**20)                                # output LSB per count, Q.20
    c["GG"] = rnd(G * 2**OUT_FRAC * 2**7)                                         # output LSB per g, Q.7
    c["WD"] = rnd(W_LSB * 2**OUT_FRAC * 2**17)                                    # output LSB per count, Q.17
    c["UA"] = rnd(A_LSB * 2**29)                                                  # g per count on a Q.23 vector, Q.6
    c["IS"] = rnd(8 * A_LSB / c["N0"] * 2**36)                                    # sum of N0 coarse counts -> Q.23 g, Q.13
    for name in ("KW", "PG", "MPG", "BG", "KA", "GG", "WD", "UA", "IS"):
        fit(c[name], 18)                                                          # B operand of the multiplier
    a8, w4 = 8 * A_LSB, 4 * W_LSB                                                 # accel / gyro are stored coarse
    c["D"], c["LIM"] = [], []
    for wt, at, mt, dw in ((cal["gate_gyro_rms_dps"], cal["gate_accel_variation_g"],
                            cal["gate_accel_norm_error_g"], cal["gate_dwell_s"]),
                           (cal["gyro_bias_update_gyro_rms_dps"], cal["gyro_bias_update_accel_variation_g"],
                            cal["gyro_bias_update_accel_norm_error_g"], cal["gyro_bias_update_dwell_s"])):
        c["D"].append(rnd(dw * fs))
        # All tests are squared, so no square root is needed:
        #   gyro rms  : sum|w-b|^2 <= n (wt/W)^2
        #   accel var : n sum|a|^2 - |sum a|^2 <= n^2 (at/A)^2
        #   |mean a|  : ((1-mt) n/A)^2 <= |sum a|^2 <= ((1+mt) n/A)^2
        c["LIM"].append((math.floor(n * (wt / w4)**2), math.floor(n * n * (at / a8)**2),
                         math.ceil(((1 - mt) * n / a8)**2), math.floor(((1 + mt) * n / a8)**2)))
        fit(c["LIM"][-1][3], 36, False)           # |sum a| beyond 19 bit per axis is outside the band anyway
    # Confidence ratios in Q15, using constant reciprocals and squared statistics.
    n2 = (n / a8)**2
    a2 = (1 / a8)**2
    limits = [n*(16/w4)**2, n*n*(.10/a8)**2, .16*n2, .16*a2, (.10*2**16)**2]
    shifts = [max(0, int(x).bit_length()-15) for x in limits]
    c["CONF_LIMIT"] = [rnd(x) for x in limits]
    c["CONF_SHIFT"] = shifts
    c["CONF_SCALE"] = [rnd(2**30 * (1<<k)/x) for k,x in zip(shifts,limits)]
    c["MEAN_N2"] = rnd(n2)
    c["SAMPLE_N2"] = rnd(a2)
    c["RECOVERY"] = rnd(2.5*fs)
    c["QUIET_W"] = math.floor(n*(4/w4)**2)
    c["QUIET_V"] = math.floor(n*n*(.025/a8)**2)
    c["QUIET_LO"] = math.ceil((.98*n/a8)**2)
    c["QUIET_HI"] = math.floor((1.02*n/a8)**2)
    return c


# ----------------------------------------------------------------------------
# The compensator, one raw sample at a time
# ----------------------------------------------------------------------------



def unit(v):
    """v / |v| for a vector already close to unit length (Q.23): one Newton step of 1/sqrt,
    v * (1 - (|v|^2 - 1) / 2). No square root, no divider; the error after the step is 1.5 (|v| - 1)^2."""
    vt = [fit(x >> 7, 18) for x in v]
    n2 = fit(sum(dsp(x, x) for x in vt), 36, False)                                 # Q.32
    e = max(-2**17, min(2**17 - 1, (n2 - 2**32 + 2**12) >> 13))                     # (|v|^2 - 1) / 2, Q.20
    return [fit(v[i] - ((dsp(v[i], e) + 2**19) >> 20), 25) for i in range(3)]


def ratio_q15(value, limit, shift, scale):
    if value >= limit:
        return 32768
    return min(32768, (dsp(value >> shift, scale) + 16384) >> 15)


def confidence_factor(value, c, k, squared=False):
    r = ratio_q15(value, c["CONF_LIMIT"][k], c["CONF_SHIFT"][k], c["CONF_SCALE"][k])
    return 32768 - ((dsp(r, r) + 16384) >> 15 if squared else r)


def q15mul(a, b):
    return (dsp(a, b) + 16384) >> 15


class Compensator:
    def __init__(self, c):
        self.c = c
        self.idx = 0                              # samples seen (saturates at RECOVERY)
        self.ring = [None] * c["L"]               # (coarse accel, |accel|^2, |gyro|^2) of the last L samples
        self.pos = 0
        self.prev = (0, 0, 0)                     # previous gyro sample
        self.sum_a = [0, 0, 0]                    # window sums
        self.sum_aa = 0
        self.sum_ww = 0
        self.dwell = [0, 0]                       # consecutive stationary samples: gate, strict
        self.init_a = [0, 0, 0]                   # sum of the coarse accel over the first N0 samples
        self.g = [0, 0, 0]                        # gravity direction, Q.23
        self.bias = list(c["BW0"])                # gyro bias, Q.16 counts

    def sample(self, raw):
        """raw: (ax, ay, az, gx, gy, gz). Returns None during initialisation, else
        (six int16 outputs ax ay az gx gy gz, (gate, bias_tracking))."""
        c = self.c
        accel, gyro = raw[:3], raw[3:]

        # 1. calibrated accel [counts]; the stationarity test works on coarse values (accel / 8, gyro / 4)
        ug = [fit((fit(dsp(accel[i], c["SA"][i]) + c["CA"][i], 41)) >> 23, 17) for i in range(3)]
        cc = [fit((ug[i] + 4) >> 3, 14) for i in range(3)]
        wq = [fit((gyro[i] - c["BWI"][i]) >> 2, 15) for i in range(3)]
        aa = fit(sum(x * x for x in cc), 26, False)
        ww = fit(sum(x * x for x in wq), 28, False)

        # 2. trailing-window sums (exact integers: no drift) and stationarity
        full = self.idx >= c["L"]
        gone = self.ring[self.pos] if full else ([0, 0, 0], 0, 0)
        self.ring[self.pos] = (cc, aa, ww)
        self.pos = (self.pos + 1) % c["L"]
        self.sum_a = [fit(self.sum_a[i] + cc[i] - gone[0][i], 21) for i in range(3)]
        self.sum_aa = fit(self.sum_aa + aa - gone[1], 34, False)
        self.sum_ww = fit(self.sum_ww + ww - gone[2], 36, False)
        fits = all(-2**18 <= x < 2**18 for x in self.sum_a)       # else |sum a| is outside the band: not stationary
        flags = []
        if fits:
            norm2 = fit(sum(dsp(x, x >> 1) * 2 + (x & 1) * x for x in self.sum_a), 38, False)   # x*x = x*(x>>1)*2 + x*(x&1)
            variation = fit(self.sum_aa * c["L"] - norm2, 43)
        for k in range(2):
            lim = c["LIM"][k]
            ok = full and fits and self.sum_ww <= lim[0] and variation <= lim[1] and lim[2] <= norm2 <= lim[3]
            self.dwell[k] = min(self.dwell[k] + 1, c["D"][k]) if ok else 0
            flags.append(self.dwell[k] >= c["D"][k])
        gate, strict = flags

        # 3. Rotate the accumulated acceleration into the current body frame during startup.
        if self.idx < c["N0"]:
            if self.idx:
                bias4 = [fit(self.bias[i] >> 12, 20) for i in range(3)]
                m4 = [fit(((gyro[i] + self.prev[i]) << 3) - bias4[i], 21) for i in range(3)]
                omega = [fit((dsp(m4[i], c["KW"]) + 2**17) >> 18, 18) for i in range(3)]
                a = self.init_a
                self.init_a = [fit(a[i] - ((dsp(omega[(i+1)%3], a[(i+2)%3]) -
                                            dsp(omega[(i+2)%3], a[(i+1)%3]) + 2**23) >> 24), 24)
                               for i in range(3)]
            self.init_a = [fit(self.init_a[i] + cc[i], 24) for i in range(3)]
        v = None
        result = None
        if self.idx == c["N0"] - 1:
            a = self.init_a[:]
            peak = max(map(abs, a))
            while peak > 2**20:
                a = [x >> 1 for x in a]
                peak >>= 1
            while 0 < peak < 2**19:
                a = [x << 1 for x in a]
                peak <<= 1
            v = [fit((dsp(x, c["IS"]) + 2**12) >> 13, 25) for x in a]
            for _ in range(11):
                v = unit(v)
        elif self.idx >= c["N0"]:
            # gyro minus bias, and the mean of this and the previous sample, in 1/16 counts
            bias4 = [fit(self.bias[i] >> 12, 20) for i in range(3)]
            d4 = [fit((gyro[i] << 4) - bias4[i], 21) for i in range(3)]
            m4 = [fit(((gyro[i] + self.prev[i]) << 3) - bias4[i], 21) for i in range(3)]
            if strict:                            # slow bias tracking
                self.bias = [fit(self.bias[i] + ((dsp(d4[i], c["BG"]) + 2**17) >> 18), 32) for i in range(3)]

            omega = [fit((dsp(m4[i], c["KW"]) + 2**17) >> 18, 18) for i in range(3)]
            g = self.g
            v = [fit(g[i] - ((dsp(omega[(i+1)%3], g[(i+2)%3]) -
                                dsp(omega[(i+2)%3], g[(i+1)%3]) + 2**23) >> 24), 25)
                 for i in range(3)]
            v = unit(v)
            conf = 0
            instant = abs(aa - c["SAMPLE_N2"])
            if fits and instant < c["CONF_LIMIT"][3]:
                conf = confidence_factor(self.sum_ww, c, 0)
                conf = q15mul(conf, confidence_factor(max(0, variation), c, 1))
                conf = q15mul(conf, confidence_factor(abs(norm2-c["MEAN_N2"]), c, 2, True))
                conf = q15mul(conf, confidence_factor(instant, c, 3, True))
                quiet = gate and self.sum_ww < c["QUIET_W"] and variation < c["QUIET_V"] and c["QUIET_LO"] < norm2 < c["QUIET_HI"]
                if conf or quiet:
                    measured = unit(unit([fit((dsp(ug[i], c["UA"]) + 32) >> 6, 25) for i in range(3)]))
                    diff = [(measured[i]-v[i]) >> 7 for i in range(3)]
                    innovation = sum(t*t for t in diff) if all(abs(t)<8192 for t in diff) else c["CONF_LIMIT"][4]
                    conf = q15mul(conf, confidence_factor(innovation, c, 4))
                    if quiet:
                        conf = max(conf, 32768 if self.idx < c["RECOVERY"] else 1638)
                    gain = q15mul(c["PG"] if quiet else c["MPG"], conf)
                    v = [fit(v[i] + ((dsp((measured[i]-v[i]) >> 1, gain) + 2**22) >> 23), 25) for i in range(3)]

        if v:
            self.g = unit(v)

        if self.idx >= c["N0"]:
            # outputs: (a - g) in 1/64 m/s^2 and gyro - bias in 1/64 deg/s
            lin = [fit((dsp(ug[i], c["KA"]) - (dsp(self.g[i], c["GG"]) >> 10) + 2**19) >> 20, 16) for i in range(3)]
            rate = [fit((dsp(d4[i], c["WD"]) + 2**20) >> 21, 16) for i in range(3)]
            result = (lin + rate, (int(gate), int(strict)))

        self.idx = min(self.idx + 1, c["RECOVERY"])
        self.prev = tuple(gyro)
        return result


# ----------------------------------------------------------------------------
# Constants for the C++, test vectors, verification
# ----------------------------------------------------------------------------
GENERATED = re.compile(r"// ==== generated.*?// ==== end generated ====\n", re.S)


def emit_constants(path, c, calibration_name):
    def bits(vals):
        return max(abs(v).bit_length() for v in vals) + 1

    def decl(name, vals, signed=True):
        vals = list(vals) if hasattr(vals, "__len__") else [vals]
        t = f"ap_int<{bits(vals)}>" if signed else f"ap_uint<{max(v.bit_length() for v in vals)}>"
        body = ", ".join(f"{v}LL" if abs(v) >= 2**31 else str(v) for v in vals)
        return f"static const {t} {name}[{len(vals)}] = {{{body}}};\n" if len(vals) > 1 else \
               f"static const {t} {name} = {body};\n"

    lim = list(zip(*c["LIM"]))
    text = (f"// ==== generated by PCFiles/dataset/imu_compensator.py from {calibration_name}: do not edit ====\n"
            f"// measured sample rate {c['fs']:.4f} Hz (not the nominal 833 Hz)\n"
            f"constexpr int WINDOW = {c['L']};            // stationarity window [samples]\n"
            f"constexpr int INIT_SAMPLES = {c['N0']};      // gravity initialisation [samples]\n"
            f"static const int DWELL[2] = {{{c['D'][0]}, {c['D'][1]}}};   // stationary samples to open the gate / bias tracking\n"
            + decl("ACCEL_SCALE", c["SA"]) + decl("ACCEL_OFFSET", c["CA"])
            + decl("GYRO_NOMINAL", c["BWI"]) + decl("GYRO_BIAS_START", c["BW0"])
            + decl("GYRO_STEP", c["KW"]) + decl("PULL_GAIN", c["PG"]) + decl("MOTION_PULL_GAIN", c["MPG"]) + decl("BIAS_GAIN", c["BG"])
            + decl("ACCEL_MS2", c["KA"]) + decl("GRAVITY_MS2", c["GG"]) + decl("GYRO_DPS", c["WD"])
            + decl("ACCEL_UNIT", c["UA"]) + decl("INIT_UNIT", c["IS"])
            + "// squared limits of [gate, bias tracking]: gyro energy, accel variation, |sum a|^2 low / high\n"
            + decl("LIMIT_GYRO", lim[0], False) + decl("LIMIT_VARIATION", lim[1])
            + decl("LIMIT_NORM_LO", lim[2], False) + decl("LIMIT_NORM_HI", lim[3], False)
            + decl("CONF_LIMIT", c["CONF_LIMIT"], False)
            + decl("CONF_SHIFT", c["CONF_SHIFT"], False)
            + decl("CONF_SCALE", c["CONF_SCALE"], False)
            + decl("MEAN_N2", c["MEAN_N2"], False) + decl("SAMPLE_N2", c["SAMPLE_N2"], False)
            + decl("QUIET_W", c["QUIET_W"], False) + decl("QUIET_V", c["QUIET_V"], False)
            + decl("QUIET_LO", c["QUIET_LO"], False) + decl("QUIET_HI", c["QUIET_HI"], False)
            + f"constexpr int RECOVERY_SAMPLES = {c['RECOVERY']};\n"
            + "// ==== end generated ====\n")
    src = path.read_text()
    if not GENERATED.search(src):
        raise ValueError(f"{path} has no generated block")
    path.write_text(GENERATED.sub(lambda _: text, src))


def emit_vectors(out_dir, cal, csv_path, n):
    """in: one raw sample per line. expected: per sample 'valid ax ay az gx gy gz gate tracking'."""
    import numpy as np
    z = np.loadtxt(csv_path, delimiter=",", skiprows=1)[:n, 1:].astype(int)
    model = Compensator(derive(cal))
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "imu_comp_in.txt", "w") as fi, open(out_dir / "imu_comp_expected.txt", "w") as fo:
        for row in z:
            fi.write(" ".join(map(str, row)) + "\n")
            o = model.sample(tuple(int(v) for v in row))
            fo.write(" ".join(map(str, [1] + o[0] + list(o[1]) if o else [0] * 9)) + "\n")
    return len(z)


def verify(cal, session):
    """Replay the whole calibration recording through the model and compare with the
    floating-point causal estimator of analyzeCalibratedIMU.py (same constants, same rate)."""
    import numpy as np
    import analyzeCalibratedIMU as A
    gyro = np.array(cal["gyro_bias_dps"])
    cc = np.r_[np.array(cal["accel_bias_counts"]) * A.A_LSB, 1 / np.array(cal["accel_scale_multiplier"])]
    fs = cal["sample_rate_hz"]
    settings = (cal["gate_gyro_rms_dps"], cal["gate_accel_variation_g"],
                cal["gate_accel_norm_error_g"], cal["gate_dwell_s"])
    n_rec = n_smp = flips_g = flips_s = 0
    e_lin = e_gyr = rms_lin = 0.0
    for key, (path, meta) in sorted(A.accepted_files(session).items()):
        if meta["task"]["stage"] == "pose":
            continue
        z = A.read_counts(path)[:, 1:].astype(int)
        model = Compensator(derive(cal))
        outs = [model.sample(tuple(int(v) for v in r)) for r in z]
        a, w = A.physical(np.column_stack((np.zeros(len(z)), z)), cc)
        rec = dict(fs=fs, a=a, w=w, features=A.features(a, w, gyro, fs))
        lin, _, wc, gate, strict, _ = A.apply(rec, gyro, settings, cal["gravity_tau_s"], INIT_S, True, cal.get("gravity_motion_tau_s", cal["gravity_tau_s"]))
        ix = np.array([i for i, o in enumerate(outs) if o])
        la = np.array([outs[i][0][:3] for i in ix]) / 2**OUT_FRAC
        lw = np.array([outs[i][0][3:] for i in ix]) / 2**OUT_FRAC
        fl = np.array([outs[i][1] for i in ix])
        el = np.abs(la - lin[ix] * G)
        n_rec += 1
        n_smp += len(z)
        e_lin = max(e_lin, el.max())
        rms_lin = max(rms_lin, float(np.sqrt(np.mean(el**2))))
        e_gyr = max(e_gyr, np.abs(lw - wc[ix]).max())
        flips_g += int((fl[:, 0] != gate[ix]).sum())
        flips_s += int((fl[:, 1] != strict[ix]).sum())
    print(f"verify: {n_rec} recordings, {n_smp} samples, no multiplier/register overflow")
    print(f"  linear accel vs float: max {e_lin:.4f} m/s^2, worst rms {rms_lin:.5f} (output LSB {2**-OUT_FRAC:.4f})")
    print(f"  gyro vs float: max {e_gyr:.4f} dps (output LSB {2**-OUT_FRAC:.4f})")
    print(f"  gate decisions differing from float: {flips_g}, bias-tracking: {flips_s}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calibration", type=Path, required=True, help="calibration.json from analyzeCalibratedIMU.py")
    ap.add_argument("--hls-dir", type=Path, default=HLS_DIR, help="HLS source folder (default %(default)s)")
    ap.add_argument("--vectors", type=Path, metavar="CSV", help="raw recording to turn into test vectors")
    ap.add_argument("--vector-samples", type=int, default=4000)
    ap.add_argument("--verify", type=Path, metavar="RECORDING", help="calibration recording folder to replay")
    args = ap.parse_args()
    cal = json.loads(args.calibration.read_text())
    c = derive(cal)
    cpp = args.hls_dir / "imu_compensate.cpp"
    emit_constants(cpp, c, args.calibration.name)
    print(f"updated the constants in {cpp} (measured rate {c['fs']:.4f} Hz, window {c['L']} samples)")
    if args.vectors:
        n = emit_vectors(args.hls_dir / "test_data", cal, args.vectors, args.vector_samples)
        print(f"wrote {n} test input samples to {args.hls_dir / 'test_data'}")
    if args.verify:
        verify(cal, args.verify)


if __name__ == "__main__":
    main()
