#!/usr/bin/env python3
"""Regenerate the selected training mixture from the original export and raw captures.

Use prepareTrainingMixture.py instead to install the immutable, checksum-verified
release. This reconstruction never overwrites that release.
The release selection table fixes the original split, generated IDs and weights.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
META=ROOT/"AnalysisResults/dataset"
WORK=ROOT/".build/reconstructed_release"
CLASSES=("idle","square","triangle","circle","stroke")

def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))

def write_rows(path, data):
    fields=list(dict.fromkeys(k for r in data for k in r))
    with path.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)

def config():
    return json.loads((META/"release_provenance.json").read_text())

def prepare_originals(source,output):
    selected=[r for r in rows(META/"release_selection.csv") if r["category"]=="O"]
    manifest={r["recording_id"]:r for r in rows(source/"manifest.csv")}
    with np.load(source/"dataset.npz") as f:
        ids=f["recording_ids"]
        lookup={str(v):i for i,v in enumerate(ids)}
        ix=[lookup[r["recording_id"]] for r in selected]
        data={k:(f[k][ix] if f[k].ndim and len(f[k])==len(ids) else f[k]) for k in f.files}
    if list(data["splits"])!=[r["split"] for r in selected]:
        raise ValueError("Original split differs from the frozen release")
    output.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output/"dataset.npz",**data)
    write_rows(output/"manifest.csv",[dict(manifest[r["recording_id"]],**r) for r in selected])
    (output/"export_config.json").write_text(json.dumps(config(),indent=2)+"\n")
    shutil.copyfile(META/"normalization.json",output/"normalization.json")

def assemble(originals,augmented,physics,boundary,output):
    selected=rows(META/"release_selection.csv")
    files={"O":originals/"dataset.npz","A":augmented/"dataset.npz",
           "physics":physics/"synthetic_only.npz","regular":boundary/"regular.npz",
           "difficult":boundary/"boundary.npz"}
    arrays={}
    for key,path in files.items():
        with np.load(path) as f:
            arrays[key]={k:f[k] for k in f.files}
    lookup={key:{str(v):i for i,v in enumerate(a["recording_ids"])} for key,a in arrays.items()}
    keys=[r["category"] if r["category"]!="S" else r["source_pool"] for r in selected]
    try:
        index=[lookup[k][r["recording_id"]] for k,r in zip(keys,selected)]
    except KeyError as e:
        raise ValueError("Generated IDs differ from the recorded release selection; check the numerical environment and input data") from e
    orig=arrays["O"]
    data={k:(np.stack([arrays[source][k][i] for source,i in zip(keys,index)])
             if orig[k].ndim and len(orig[k])==len(orig["recording_ids"]) else orig[k]) for k in orig}
    assert list(data["recording_ids"])==[r["recording_id"] for r in selected]
    assert list(data["splits"])==[r["split"] for r in selected]
    measured={r["recording_id"]:r for p in (originals,augmented) for r in rows(p/"manifest.csv")}
    manifest=[]
    for i,r in enumerate(selected):
        label=int(data["labels"][i])
        entry=dict(measured.get(r["recording_id"],{}),**r)
        entry.update(label=CLASSES[label],label_id=label,session=str(data["sessions"][i]),
                     training_only=bool(data["training_only"][i]),sample_rate_hz=float(data["sample_rate_hz"][i]),
                     nn_rate_hz=float(data["nn_rate_hz"][i]))
        manifest.append(entry)
    lineage={}
    for r in rows(augmented/"lineage.csv"):
        lineage[r["id"]]=dict(r,category="A",source_kind="augmentation")
    for r in rows(physics/"lineage.csv"):
        lineage[r["id"]]=dict(r,category="S",source_kind="independent_synthetic",parent="")
    for r in rows(boundary/"lineage.csv"):
        name=f"{CLASSES[int(r['y'])]}/boundary_v2_{r['seed']}"
        lineage[name]=dict(r,id=name,category="S",source_kind="independent_synthetic",parent="")
    output.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output/"dataset.npz",**data)
    write_rows(output/"manifest.csv",manifest)
    write_rows(output/"lineage.csv",[lineage[r["recording_id"]] for r in selected if r["category"]!="O"])
    shutil.copyfile(META/"normalization.json",output/"normalization.json")
    c=config()
    c["reference_dataset_sha256"]=c.pop("dataset_sha256")
    c["dataset_version"]="gesture-training-data-v2-reconstructed"
    c["dataset_sha256"]=hashlib.sha256((output/"dataset.npz").read_bytes()).hexdigest()
    (output/"export_config.json").write_text(json.dumps(c,indent=2)+"\n")
    from training_dataset import Dataset
    Dataset(output/"dataset.npz")
    print("Validated reconstructed mixture:",output)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--originals",type=Path,default=ROOT/"trainingData_mixed")
    p.add_argument("--jobs",type=int,default=4)
    p.add_argument("--assemble-only",action="store_true",help="Reuse already regenerated component datasets")
    a=p.parse_args()
    if a.jobs<1:p.error("--jobs must be positive")
    if not a.assemble_only:
        if WORK.exists():raise RuntimeError(f"Choose a fresh workspace by moving {WORK}; no automatic deletion")
        prepare_originals(a.originals.resolve(),WORK/"originals")
        env=dict(os.environ,GESTURE_GENERATOR_JOBS=str(a.jobs))
        for name in ("augmentation","physics","boundaries"):
            subprocess.run([sys.executable,str(Path(__file__).parent/"release"/(name+".py"))],check=True,cwd=ROOT,env=env)
    assemble(WORK/"originals",WORK/"augmented",WORK/"synthetic_physics",
             WORK/"synthetic_boundary_physics_v2",WORK/"dataset")
if __name__=="__main__":
    main()
