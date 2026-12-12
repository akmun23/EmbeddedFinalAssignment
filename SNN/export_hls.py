#!/usr/bin/env python3
"""Export the selected direct-input SNN's Q12 weights and independent integer regression vectors."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from train_snn_gyro_noise import DirectSNN, load_deployed, exact_reference, Q12, I16, I32, BETA

ROOT=Path(__file__).resolve().parents[1]
FROZEN=ROOT/"VitisFiles/hls/SNN"
VECTOR=np.dtype([("x","<i2",(147,6)),("scores","<i4",(5,))])
MODES=("unfiltered","FIR","IIR")

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def codes(tensor,bounds):
    return np.rint(tensor.detach().cpu().double().numpy()*Q12).clip(*bounds).astype(np.int64)

def literal(a):
    a=np.asarray(a)
    return "{"+",".join(literal(v) if a.ndim>1 else str(int(v)) for v in a)+"}"

def header(model):
    arrays={"beta":("int32_t",np.full(3,BETA)),"threshold":("int16_t",codes(model.thresholds(),I16))}
    for name in ("a","b","c"):
        layer=getattr(model,name)
        w=codes(layer.weight,I16).transpose(0,2,1).reshape(40,-1)
        if name=="a" and np.abs(w).sum(1).max()>32767:
            raise ValueError("First-layer weight bound exceeds the optimized HLS paired-tap constraint")
        arrays[name+"_w"]=("int16_t",w)
        arrays[name+"_b"]=("int32_t",codes(layer.bias,I32))
    arrays["o_w"]=("int16_t",codes(model.readout.weight,I16))
    arrays["o_b"]=("int32_t",codes(model.readout.bias,I32))
    return "#pragma once\n#include <cstdint>\nnamespace direct_weights {\n"+"\n".join(
        "static constexpr "+kind+" "+name+"".join(f"[{n}]" for n in a.shape)+" = "+literal(a)+";"
        for name,(kind,a) in arrays.items())+"\n}\n"

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,help="Trained DirectSNN checkpoint from the SNN training scripts")
    p.add_argument("--header",type=Path,default=FROZEN/"direct_weights.h",help="Re-export a frozen model if no checkpoint is supplied")
    p.add_argument("--dataset",type=Path,default=ROOT/"TestData/processed/dataset.npz")
    p.add_argument("--golden-input",type=Path,help="Reuse the exact packed input windows of a previous golden file")
    p.add_argument("--output",type=Path,default=ROOT/".build/snn-export")
    a=p.parse_args()
    if a.output.exists() and any(a.output.iterdir()):p.error("Use an empty output directory")
    if a.checkpoint:
        ck=torch.load(a.checkpoint,map_location="cpu",weights_only=True)
        model=DirectSNN()
        model.load_state_dict(ck["model"],strict=True)
        meta={"checkpoint_sha256":digest(a.checkpoint),"seed":ck.get("seed"),"updates":ck.get("steps",ck.get("epoch")),"training_settings":ck.get("settings",{})}
    else:
        model=load_deployed(a.header)
        meta={"source_header_sha256":digest(a.header)}
    model.eval()
    if a.golden_input:
        old=np.fromfile(a.golden_input,dtype=VECTOR)
        windows=old["x"].copy()
    else:
        with np.load(a.dataset) as d:
            assert np.all(d["splits"]=="test")
            windows=np.concatenate([d[m+"_q12"] for m in MODES])
    a.output.mkdir(parents=True,exist_ok=True)
    (a.output/"direct_weights.h").write_text(header(model))
    out=np.empty(len(windows),dtype=VECTOR);out["x"]=windows
    for i in range(0,len(windows),16):
        out["scores"][i:i+16]=exact_reference(model,windows[i:i+16])[0].astype("<i4")
    out.tofile(a.output/"golden_vectors.bin")
    meta.update(vectors=len(windows),golden_sha256=digest(a.output/"golden_vectors.bin"),
                weights_sha256=digest(a.output/"direct_weights.h"),beta_q15=BETA)
    (a.output/"checkpoint.json").write_text(json.dumps(meta,indent=2)+"\n")
    print("Exported",len(windows),"independent integer-reference windows to",a.output)
if __name__=="__main__":
    main()
