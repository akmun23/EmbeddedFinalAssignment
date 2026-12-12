#!/usr/bin/env python3
"""Retrain the deployed direct_mix_late_pointwise SNN with training-only gyro noise.

Run from the repository root with python SNN/train_snn_gyro_noise.py --device cuda

Requires the repo's existing training dataset/dependencies (PyTorch, NumPy,
SciPy). No Vitis installation is required. Existing weights are not overwritten.
"""
import argparse
import csv
import json
import math
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import re
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
CLASSES = ("idle", "square", "triangle", "circle", "stroke")
MODES = ("FIR", "IIR", "unfiltered")
Q12 = 4096
I16 = (-32768, 32767)
I32 = (-2147483648, 2147483647)
BASELINE = ROOT / "VitisFiles/hls/SNN/direct_weights.h"
BETA = 28824


def quant(x, limits):
    """Quantization-aware training: Q12 forward, straight-through gradient."""
    code = (x.detach() * Q12).round().clamp(*limits) / Q12
    return code + (x - x.detach())


def round_q12(x):
    code = (x.detach() * Q12).round() / Q12
    return code + (x - x.detach())


class FixedLIF(torch.autograd.Function):
    @staticmethod
    def forward(ctx, drive, threshold):
        # drive [T,B,C], real units, exactly on Q12 grid.
        # Same two round-to-even steps, Q8 state, reset-to-zero and
        # comparison as VitisFiles/hls/SNN/SNN.cpp.
        state = torch.zeros_like(drive[0], dtype=torch.float64)
        voltage = torch.empty_like(drive, dtype=torch.float32)
        spikes = torch.empty_like(voltage)
        gate = threshold.detach().double() * Q12
        for t, current in enumerate(drive.unbind(0)):
            state = (((state * BETA / 2048).round() + current * Q12) / 16).round().clamp(*I16)
            fire = state * 16 >= gate
            voltage[t] = state / 256
            spikes[t] = fire
            state = state.masked_fill(fire, 0)
        ctx.save_for_backward(voltage, spikes, threshold)
        ctx.drive_dtype = drive.dtype
        return spikes

    @staticmethod
    def backward(ctx, grad):
        voltage, spikes, threshold = ctx.saved_tensors
        local = grad / (1 + 10 * (voltage - threshold).abs()).square()
        carry = torch.zeros_like(voltage[0])
        out = torch.empty_like(voltage)
        for t in range(len(voltage)-1, -1, -1):
            out[t] = local[t] + carry * (1 - spikes[t])
            carry = out[t] * (BETA / 32768)
        return out.to(ctx.drive_dtype), -local.sum().to(threshold.dtype)


class DirectSNN(nn.Module):
    """Exactly the deployed 14,208-parameter topology, no rate encoder."""
    def __init__(self):
        super().__init__()
        self.a = nn.Conv1d(6, 40, 9, groups=2)
        self.b = nn.Conv1d(40, 40, 1)
        self.c = nn.Conv1d(40, 40, 7, dilation=3)
        self.readout = nn.Linear(40, 5)
        self.threshold = nn.Parameter(torch.full((3,), math.log((.5-.05)/(4-.5))))

    def thresholds(self):
        return .05 + 3.95 * self.threshold.sigmoid()

    @staticmethod
    def conv_drive(x, layer, fractional):
        # Fractional input needs full precision before ties-to-even rounding.
        # Subsequent spike*Q12 convolutions have integer sums < 2**24.
        w = quant(layer.weight, I16)
        pad = (layer.kernel_size[0] - 1) * layer.dilation[0]
        if fractional:
            dot = F.conv1d(F.pad(x.double(), (pad, 0)), w.double(),
                           dilation=layer.dilation, groups=layer.groups)
            dot = round_q12(dot)
        else:
            dot = F.conv1d(F.pad(x.float(), (pad, 0)), w.float(),
                           dilation=layer.dilation, groups=layer.groups).double()
        return (dot + quant(layer.bias.double(), I32)[None, :, None]).clamp(I32[0]/Q12, I32[1]/Q12)

    def forward(self, x, trace=False):
        # x [B,147,6] in signed Q12 integers, AX AY AZ GX GY GZ.
        x = x.transpose(1, 2).double().repeat_interleave(2, dim=2) / Q12
        gates = quant(self.thresholds(), I16)
        # Trace is useful for independent integer verification.
        hidden = []
        for i, layer in enumerate((self.a, self.b, self.c)):
            drive = self.conv_drive(x, layer, fractional=(i == 0))
            x = FixedLIF.apply(drive.permute(2, 0, 1).contiguous(), gates[i]).permute(1, 2, 0)
            hidden.append(x)
        dot = F.linear(x.transpose(1, 2), quant(self.readout.weight, I16)).double()
        drive = (dot + quant(self.readout.bias.double(), I32)).clamp(I32[0]/Q12, I32[1]/Q12)
        scores = drive.sum(1).clamp(I32[0]/Q12, I32[1]/Q12)
        rate = torch.stack([h.mean() for h in hidden]).mean()
        return scores, hidden if trace else rate


def load_deployed(path):
    """Read the actual committed C++ weights (tap-major) for a fair baseline."""
    text = path.read_text()
    model = DirectSNN()

    def arr(name, shape):
        m = re.search(r"\b" + name + r"\s*(?:\[\d+\])+\s*=\s*\{(.*?)\};", text, re.S)
        if not m:
            raise ValueError(f"Missing {name} in {path}")
        return np.array([int(s) for s in re.findall(r"-?\d+", m.group(1))], dtype=np.int64).reshape(shape)

    with torch.no_grad():
        if not np.all(arr("beta", (3,)) == BETA):
            raise ValueError("Header uses different LIF decays; expected the selected direct SNN.")
        for name, layer, k, cin in (("a", model.a, 9, 3), ("b", model.b, 1, 40), ("c", model.c, 7, 40)):
            w = arr(name + "_w", (40, k, cin)).transpose(0, 2, 1).copy()
            layer.weight.copy_(torch.from_numpy(w) / Q12)
            layer.bias.copy_(torch.from_numpy(arr(name + "_b", (40,))) / Q12)
        model.readout.weight.copy_(torch.from_numpy(arr("o_w", (5,40))) / Q12)
        model.readout.bias.copy_(torch.from_numpy(arr("o_b", (5,))) / Q12)
        threshold = torch.from_numpy(arr("threshold", (3,))).double() / Q12
        model.threshold.copy_(torch.logit((threshold - .05) / 3.95))
        if not np.array_equal((model.thresholds().detach().numpy()*Q12).round(), arr("threshold", (3,))):
            raise ValueError("Could not recover deployed thresholds exactly.")
    return model


def augment_gyro(x, noise, mu, gain, rng, granularity):
    """Multiplicative uniform noise on physical gyro; acceleration unchanged.

    q12 = (q6 - mu_q6)*gain_q20/2**14, so applying gain to physical
    gyro instead of its centered Q12 value requires undoing the offset.
    Operate at the model input (after filtering), not on raw ADC captures.
    """
    if noise == 0:
        return x
    x = x.clone()
    gyro = x[..., 3:].double()
    offset = mu * gain / 16384
    shape = gyro.shape if granularity == "sample" else (gyro.shape[0], 1, 3)
    factor = 1 + (2 * torch.rand(shape, dtype=torch.float64, device=x.device, generator=rng) - 1) * noise
    q = (gyro + offset) * factor - offset
    # RTL normalization rounds half away from zero and saturates to int16.
    q = q.sign() * (q.abs() + .5).floor()
    x[..., 3:] = q.clamp(*I16).to(x.dtype)
    return x


def exact_reference(model, windows):
    """Independent integer replay for a small parity test, not used in training."""
    def codes(p, bounds):
        return np.rint(p.detach().cpu().double().numpy() * Q12).clip(*bounds).astype(np.int64)
    def rd(x, denom):
        q, r = np.divmod(x, denom)
        return q + ((2*r > denom) | ((2*r == denom) & (q % 2 != 0)))
    x = np.repeat(windows.astype(np.int64), 2, axis=1)
    gates = codes(model.thresholds(), I16)
    hidden = []
    for i, layer in enumerate((model.a, model.b, model.c)):
        w = codes(layer.weight, I16)
        b = codes(layer.bias, I32)
        k, d, g = layer.kernel_size[0], layer.dilation[0], layer.groups
        h = (k-1)*d
        padded = np.pad(x, ((0,0),(h,0),(0,0)))
        taps = np.lib.stride_tricks.sliding_window_view(padded, h+1, axis=1)[..., ::d]
        pieces = []
        for j in range(g):
            cin, cout = x.shape[2]//g, len(w)//g
            a = taps[:, :, j*cin:(j+1)*cin, :].reshape(x.shape[0], x.shape[1], -1)
            ww = w[j*cout:(j+1)*cout].reshape(cout, -1)
            pieces.append(a @ ww.T)
        dot = np.concatenate(pieces, axis=-1)
        if i == 0:
            dot = rd(dot, Q12)
        drive = (dot+b).clip(*I32)
        state = np.zeros_like(drive[:,0])
        x = np.empty_like(drive)
        for t in range(drive.shape[1]):
            state = rd(rd(state*BETA, 2048)+drive[:,t], 16).clip(*I16)
            fire = state*16 >= gates[i]
            x[:,t] = fire
            state = np.where(fire, 0, state)
        hidden.append(x)
    w = codes(model.readout.weight, I16)
    b = codes(model.readout.bias, I32)
    return (x @ w.T+b).clip(*I32).sum(1).clip(*I32), hidden


@torch.no_grad()
def verify_integer(model, windows, device):
    model.eval()
    sample = np.asarray(windows[:4], dtype=np.int16)
    scores, hidden = model(torch.from_numpy(sample).to(device), trace=True)
    expected, expected_hidden = exact_reference(model, sample)
    if not np.array_equal(np.rint(scores.cpu().numpy()*Q12), expected):
        raise RuntimeError("QAT scores do not match exact integer replay.")
    for got, want in zip(hidden, expected_hidden):
        if not np.array_equal(got.transpose(1,2).cpu().numpy(), want):
            raise RuntimeError("QAT spikes do not match exact integer replay.")


@torch.no_grad()
def predict(model, x, device, batch):
    model.eval()
    result = []
    for i in range(0, len(x), batch):
        scores, _ = model(torch.as_tensor(x[i:i+batch], device=device))
        result.append(scores.argmax(1).cpu().numpy())
    return np.concatenate(result)


def confusion(y, pred):
    return np.bincount(np.asarray(y, dtype=np.int64)*5 + pred, minlength=25).reshape(5,5)


def accuracy(cm):
    return float(np.trace(cm)/cm.sum())


def summary(cm):
    return {"accuracy": accuracy(cm), "confusion_matrix": cm.tolist(),
            "recall": dict(zip(CLASSES, (cm.diagonal()/cm.sum(1)).tolist()))}


def print_cm(name, cm):
    print(f"\n{name}: accuracy = {accuracy(cm):.2%} ({cm.trace()}/{cm.sum()})")
    print("Rows = true class, columns = predicted class")
    print(f"{'true/pred':>10}" + "".join(f"{c:>10}" for c in CLASSES) + f"{'recall':>10}")
    for c, row, r in zip(CLASSES, cm, cm.diagonal()/cm.sum(1)):
        print(f"{c:>10}" + "".join(f"{n:>10}" for n in row) + f"{r:>10.2%}")


def prepare_test(data, jobs):
    # Reuse the repository's real-test evaluator for identical cue alignment,
    # calibration, compensation, filtering, decimation and Q12 normalization.
    import evaluate_test as ev
    groups = [sorted((data/c).glob("*.csv")) for c in CLASSES]
    if not all(groups):
        raise FileNotFoundError(f"Missing one or more classes in {data}")
    paths = [p for group in groups for p in group]
    y = np.repeat(np.arange(5), [len(g) for g in groups])
    decimation, window, mu, gain = ev.hardware_settings()
    if window != 147 or set(ev.MODES) != set(MODES) or tuple(ev.CLASSES) != CLASSES:
        raise ValueError("Unexpected test window or class map.")
    constants = ev.preprocessing_constants(ev.DEFAULT_CAL)
    tasks = [(p, constants, decimation, window, mu, gain) for p in paths]
    print(f"\nPreprocessing {len(paths)} untouched real test recordings...", flush=True)
    result = []
    if jobs == 1:
        for t in tasks:
            result.append(ev.prepare_recording(t))
            if len(result) % 50 == 0:
                print(f"  {len(result)}/{len(paths)}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=jobs, mp_context=mp.get_context('spawn')) as pool:
            for item in pool.map(ev.prepare_recording, tasks, chunksize=4):
                result.append(item)
                if len(result) % 50 == 0:
                    print(f"  {len(result)}/{len(paths)}", flush=True)
    views = np.stack([r[0] for r in result])
    return {m:views[:,tuple(ev.MODES).index(m)].copy() for m in MODES}, y, paths


def main():
    from PCFiles.dataset.training_dataset import Dataset, DEFAULT_DATASET
    from PCFiles.dataset.source_sampler import SourceBatchSampler
    from PCFiles.dataset.imu_hardware_settings import hardware_settings

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=("auto","cpu","cuda"), default="auto")
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--test-data", type=Path, default=ROOT/"TestData/raw")
    p.add_argument("--out", type=Path, default=ROOT/".build/snn-gyro-noise20")
    p.add_argument("--baseline", type=Path, default=BASELINE)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--steps", type=int, default=48)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seed", type=int, default=44)
    p.add_argument("--noise", type=float, default=.20, help="fractional uniform gyro noise, e.g. .20")
    p.add_argument("--granularity", choices=("sample","window"), default="sample",
                   help="independent per sample/axis or fixed per axis/window gain")
    p.add_argument("--mix", choices=("oas","oa"), default="oas", help="shared release mixture or half O/half A")
    p.add_argument("--jobs", type=int, default=4, help="test preprocessing workers")
    p.add_argument("--threads", type=int, default=4, help="PyTorch CPU threads")
    a = p.parse_args()
    if not 0 <= a.noise <= 1 or min(a.epochs,a.steps,a.batch_size,a.jobs,a.threads) < 1:
        p.error("Noise must be in [0,1] and integer counts must be positive.")
    a.out = a.out.resolve()
    if a.out.exists() and any(a.out.iterdir()):
        p.error(f"Output directory is not empty: {a.out}. Use --out with a new directory.")
    device = torch.device("cuda" if a.device == "auto" and torch.cuda.is_available() else "cpu" if a.device == "auto" else a.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable; use --device cpu or the repository's GPU venv.")
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(a.seed)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    rng = torch.Generator(device=device).manual_seed(a.seed + 100000)
    d = Dataset(a.dataset)
    if d.window_size != 147 or tuple(d.classes) != CLASSES or tuple(d.channels) != ("ax","ay","az","gx","gy","gz"):
        raise ValueError("Dataset does not match the deployed SNN contract.")
    if d.mixture is None:
        raise ValueError("Expected the repository's O/A/S release dataset.")
    dec, window, hw_mu, hw_gain = hardware_settings()
    norm = d.normalization["modes"]["FIR"]
    mu, gain = np.asarray(norm["MU_Q6"]), np.asarray(norm["K_Q20"])
    if window != d.window_size or dec != d.decimation or not np.array_equal(mu,hw_mu) or not np.array_equal(gain,hw_gain):
        raise ValueError("Training export and current hardware normalization/timing disagree.")
    mu = torch.as_tensor(mu[3:], dtype=torch.float64, device=device)
    gain = torch.as_tensor(gain[3:], dtype=torch.float64, device=device)
    if torch.any(gain == 0):
        raise ValueError("Zero gyro normalization gain.")
    train = d.splits == "train"
    if np.any(d.training_only[~train]) or np.any(d.categories[~train] != "O"):
        raise ValueError("Generated examples outside the training split.")
    frac = dict(d.mixture["fractions"]) if a.mix == "oas" else {"O":.5,"A":.5,"S":0.}
    active = train & np.isin(d.categories, [c for c,f in frac.items() if f>0])
    idx = np.repeat(active[train],len(d.modes))
    raw, labels = d.load("mixed", "train")
    tx = torch.from_numpy(raw[idx].copy())
    labels = labels[idx].astype(np.int64)
    ty = torch.from_numpy(labels)
    sources = np.repeat(d.categories[active],len(d.modes))
    weights = np.repeat(d.sampling_weights[active],len(d.modes))
    del raw
    val = {m:d.load(m,"validation") for m in MODES}
    model = DirectSNN().to(device)
    assert sum(p.numel() for p in model.parameters()) == 14208
    baseline = load_deployed(a.baseline).to(device)
    verify_integer(model, val["FIR"][0], device)
    verify_integer(baseline, val["FIR"][0], device)
    a.out.mkdir(parents=True, exist_ok=True)
    settings = {k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
    settings.update(architecture="direct_mix_late_pointwise", parameters=14208, fractions=frac,
                    dataset_fingerprints=d.export_fingerprints, beta_q15=BETA)
    (a.out/"settings.json").write_text(json.dumps(settings,indent=2)+"\n")
    opt = torch.optim.Adam(model.parameters(),lr=.003,weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=a.epochs,eta_min=3e-5)
    print(f"Device {device}; 14,208 parameters; seed {a.seed}; noise ±{a.noise:.0%} ({a.granularity}); mix {frac}",flush=True)
    print(f"{len(tx)} training windows in active pools; {len(val['FIR'][1])} validation recordings per mode",flush=True)
    print("Integer parity checks passed; training from scratch.",flush=True)
    history, best_key, best_path = [], None, a.out/"best.pt"
    # Same late-window selection rule used by the repository's architecture sweep.
    first_eligible = min(a.epochs-1,max(4,math.ceil(a.epochs*.6)-1))
    for epoch in range(1,a.epochs+1):
        start = time.monotonic()
        model.train()
        sampler = SourceBatchSampler(sources,frac,a.batch_size,a.steps,a.seed*100003+epoch,weights=weights,labels=labels)
        total = torch.zeros((),device=device)
        for ix in sampler:
            x = augment_gyro(tx[ix].to(device),a.noise,mu,gain,rng,a.granularity)
            y = ty[ix].to(device)
            opt.zero_grad(set_to_none=True)
            scores, rate = model(x)
            loss = F.cross_entropy((scores/294).float(), y)
            (loss+1e-4*rate).backward()
            nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
            opt.step()
            total += loss.detach()
        sched.step()
        cm = {m:confusion(y,predict(model,x,device,a.batch_size)) for m,(x,y) in val.items()}
        two = cm["FIR"]+cm["IIR"]
        recall = two.diagonal()/two.sum(1)
        row = dict(epoch=epoch,loss=float(total.item()/a.steps),accuracy=accuracy(two),square=float(recall[1]),
                   triangle=float(recall[2]),by_mode={m:summary(z) for m,z in cm.items()})
        history.append(row)
        tail = history[-5:]
        key = (min(min(r["square"],r["triangle"]) for r in tail),sum(r["accuracy"] for r in tail)/len(tail),-epoch)
        if epoch-1>=first_eligible and (best_key is None or key>best_key):
            best_key = key
            torch.save(dict(model=model.state_dict(),epoch=epoch,settings=settings),best_path)
        torch.save(dict(model=model.state_dict(),epoch=epoch,optimizer=opt.state_dict(),scheduler=sched.state_dict(),settings=settings),a.out/"last.pt")
        (a.out/"history.json").write_text(json.dumps(history,indent=2)+"\n")
        print(f"{epoch:03d}/{a.epochs:03d} loss={row['loss']:.4f} validation FIR/IIR={row['accuracy']:.2%} square={row['square']:.2%} triangle={row['triangle']:.2%} ({time.monotonic()-start:.1f}s)",flush=True)

    ck = torch.load(best_path,map_location=device,weights_only=True)
    model.load_state_dict(ck["model"])
    verify_integer(model,val["FIR"][0],device)
    print(f"\nSelected epoch {ck['epoch']} by validation only; integer parity passed.",flush=True)
    # Test data are not read until checkpoint selection is finished.
    test, y, paths = prepare_test(a.test_data.resolve(),a.jobs)
    matrices = {"deployed":{},"retrained":{}}
    predictions = {"deployed":{},"retrained":{}}
    for name, net in (("deployed",baseline),("retrained",model)):
        verify_integer(net,test["FIR"],device)
        for m in MODES:
            pred = predict(net,test[m],device,a.batch_size)
            predictions[name][m] = pred
            matrices[name][m] = confusion(y,pred)
            print_cm(f"{name} / {m}",matrices[name][m])
        matrices[name]["FIR/IIR"] = matrices[name]["FIR"] + matrices[name]["IIR"]
        matrices[name]["all modes"] = matrices[name]["FIR/IIR"] + matrices[name]["unfiltered"]
        print_cm(f"{name} / FIR+IIR pooled",matrices[name]["FIR/IIR"])
    delta = {m:100*(accuracy(matrices["retrained"][m])-accuracy(matrices["deployed"][m])) for m in matrices["deployed"]}
    print(f"\n{'Mode':<13}{'Deployed':>12}{'Retrained':>12}{'Delta (pp)':>13}")
    for m in delta:
        print(f"{m:<13}{accuracy(matrices['deployed'][m]):>12.2%}{accuracy(matrices['retrained'][m]):>12.2%}{delta[m]:>+13.2f}")
    report = dict(settings=settings,selected_epoch=ck["epoch"],recordings=len(y),classes=CLASSES,
                  results={name:{m:summary(cm) for m,cm in z.items()} for name,z in matrices.items()},delta_pp=delta)
    (a.out/"test_results.json").write_text(json.dumps(report,indent=2)+"\n")
    with (a.out/"test_predictions.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["recording","mode","true","deployed","retrained"])
        for i,path in enumerate(paths):
            for m in MODES:
                writer.writerow([str(path.relative_to(a.test_data.resolve())),m,CLASSES[y[i]],CLASSES[predictions['deployed'][m][i]],CLASSES[predictions['retrained'][m][i]]])
    expected = {"FIR":.918,"IIR":.926,"unfiltered":.918}
    if len(y)!=500 or any(abs(accuracy(matrices['deployed'][m])-v)>1e-9 for m,v in expected.items()):
        print("WARNING: deployed baseline differs from the original 500-recording benchmark; check the current test data and weight revision.")
    print(f"\nResults and new checkpoint saved in {a.out}")


if __name__ == "__main__":
    main()
