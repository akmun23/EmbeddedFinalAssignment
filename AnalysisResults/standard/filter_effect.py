#!/usr/bin/env python3
"""How many recordings change from wrong to right (or right to wrong) when the input changes from one path to another.

Every recording is classified through the raw (unfiltered), FIR and IIR signal. For one network and two paths,
"gained" counts the recordings that the second path classifies correctly and the first does not, "lost" the
recordings that only the first path classifies correctly.

Usage: python3 filter_effect.py [results_test/deployed_test_predictions.csv]
Writes filter_effect.json next to the predictions file.
"""
import csv
import json
import sys
from pathlib import Path

NETWORKS = ("GeoCNN", "Direct CNN", "SNN")
MODES = ("unfiltered", "FIR", "IIR")
CHANGES = (("unfiltered", "FIR"), ("unfiltered", "IIR"), ("FIR", "IIR"))


def main():
    path = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent / "results_test/deployed_test_predictions.csv")
    correct = {}
    with path.open() as stream:
        for row in csv.DictReader(stream):
            correct.setdefault(row["network"], {}).setdefault(row["mode"], {})[row["recording_id"]] = row["expected"] == row["prediction"]
    result = {}
    for network in NETWORKS:
        result[network] = {}
        for a, b in CHANGES:
            ids = correct[network][a].keys()
            gained = sum(1 for i in ids if not correct[network][a][i] and correct[network][b][i])
            lost = sum(1 for i in ids if correct[network][a][i] and not correct[network][b][i])
            result[network][f"{a}_to_{b}"] = {"gained": gained, "lost": lost}
            print(f"{network}, {a} to {b}: {gained} gained, {lost} lost")
    (path.parent / "filter_effect.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
