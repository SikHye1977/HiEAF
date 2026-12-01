"""Portable, read-only evaluation of released predictions. No model training/inference.

Commands deliberately separate byte/ID validation from metric recomputation.
All paths inside PACKAGE.json are relative to the extracted payload directory.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath
import sys
import time

import numpy as np

METRICS = ("roc_auc", "fake_f1", "real_fpr")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def child(root, relative):
    p = PurePosixPath(relative)
    require(not p.is_absolute() and ".." not in p.parts and ":" not in relative
            and "\\" not in relative, "Unsafe package path: " + relative)
    root = Path(root).resolve()
    result = root.joinpath(*p.parts).resolve()
    require(result.is_relative_to(root), "Path leaves package: " + relative)
    return result


def cohort_hash(ids, labels):
    pairs = sorted((str(i), int(y)) for i, y in zip(ids, labels))
    raw = json.dumps(pairs, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def load_predictions(path, entry):
    """Retain original scores and precision; never infer method/condition from filenames."""
    path = Path(path)
    columns = entry["columns"]
    if entry["format"] == "csv":
        with path.open(encoding="utf-8-sig", newline="") as f:
            records = list(csv.DictReader(f))
        ids = np.asarray([r[entry["id_column"]] for r in records])
        # Parse as float first: int(0.5) must not silently turn an invalid label into 0.
        labels = np.asarray([float(r[entry["label_column"]]) for r in records])
        scores = {m: np.asarray([float(r[c]) for r in records], np.float64)
                  for m, c in columns.items()}
    elif entry["format"] == "npz":
        with np.load(path, allow_pickle=False) as z:
            ids = z[entry["id_column"]].astype(str)
            labels = z[entry["label_column"]].copy()
            if "label_index" in entry:
                labels = labels[:, entry["label_index"]]
            scores = {m: z[c].astype(np.float64) for m, c in columns.items()}
    else:
        raise ValueError("Unsupported prediction format")
    require(ids.ndim == labels.ndim == 1 and len(ids) == len(labels) > 0, "Invalid rows")
    require(len(set(ids.tolist())) == len(ids) and all(ids), "Duplicate/empty sample ID")
    require(np.isin(labels, [0, 1]).all(), "Clip labels must be binary; no implicit filtering")
    require(len(ids) == entry["n"], "Unexpected cohort size")
    require(cohort_hash(ids, labels) == entry["cohort_sha256"], "IDs/labels differ from frozen test cohort")
    for name, p in scores.items():
        require(p.shape == labels.shape and np.isfinite(p).all()
                and ((p >= 0) & (p <= 1)).all(), "Invalid probability: " + name)
    return ids, labels.astype(np.int64), scores


def metrics(labels, probabilities):
    from sklearn.metrics import roc_auc_score
    y, p = np.asarray(labels), np.asarray(probabilities)
    require(y.ndim == p.ndim == 1 and y.shape == p.shape and y.size > 0, "Invalid metric input")
    require(set(y.tolist()) == {0, 1}, "Both clip classes required")
    require(np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all(), "Invalid metric score")
    pred = p >= 0.5
    tn = int(((y == 0) & ~pred).sum())
    fp = int(((y == 0) & pred).sum())
    fn = int(((y == 1) & ~pred).sum())
    tp = int(((y == 1) & pred).sum())
    return dict(n=len(y), real=tn + fp, fake=tp + fn,
                roc_auc=float(roc_auc_score(y, p)), fake_f1=2 * tp / (2 * tp + fp + fn),
                real_fpr=fp / (tn + fp), confusion_matrix=[[tn, fp], [fn, tp]])


def verify(root, package, check_rows=True):
    started = time.monotonic()
    assets = package["assets"]
    require(len({a["path"] for a in assets}) == len(assets), "Duplicate asset path")
    last = 0.0
    for i, a in enumerate(assets, 1):
        p = child(root, a["path"])
        require(p.is_file() and p.stat().st_size == a["bytes"], "Missing/changed file: " + a["path"])
        require(sha(p) == a["sha256"], "SHA256 mismatch: " + a["path"])
        now = time.monotonic()
        if now - last > 5 or i == len(assets):
            elapsed = now - started
            eta = elapsed / i * (len(assets) - i)
            print(f"[VERIFY] {i}/{len(assets)} files elapsed={elapsed:.0f}s ETA~{eta:.0f}s", flush=True)
            last = now
    if check_rows:
        for entry in package["evaluations"]:
            load_predictions(child(root, entry["path"]), entry)
        print(f"[VERIFY] {len(package['evaluations'])} prediction cohorts: IDs, labels and probabilities PASS")


def evaluate(root, package, output, available_only=False):
    if package["missing_evaluations"] and not available_only:
        raise ValueError("Missing published prediction files. Use --available-only for an explicitly partial table; "
                         "see PACKAGE.json missing_evaluations. Summary metrics are never substituted for predictions.")
    output = Path(output).resolve()
    package_root = Path(root).resolve()
    require(not output.is_relative_to(package_root) and not package_root.is_relative_to(output),
            "Choose a separate output folder outside the preserved package")
    require(not output.exists(), "Output exists; choose a new folder to preserve earlier results")
    rows = []
    for i, entry in enumerate(package["evaluations"], 1):
        _, y, scores = load_predictions(child(root, entry["path"]), entry)
        for method, p in scores.items():
            result = metrics(y, p)
            expected = entry["expected"][method]
            for name in METRICS:
                require(abs(result[name] - expected[name]) <= 1e-12,
                        f"Published metric mismatch: {entry['source']}->{entry['target']}/{method}/{name}")
            rows.append(dict(source=entry["source"], target=entry["target"],
                             condition=entry["condition"], method=method, **result))
        print(f"[EVALUATE] {i}/{len(package['evaluations'])} {entry['source']}->{entry['target']} "
              f"condition={entry['condition']}", flush=True)
    output.mkdir(parents=True)
    report = dict(status="PARTIAL" if package["missing_evaluations"] else "COMPLETE",
                  mode="saved_predictions_only", threshold=0.5, positive_class="Fake",
                  rows=rows, missing_evaluations=package["missing_evaluations"])
    (output / "RESULTS.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    fields = ["source", "target", "condition", "method", "n", "ROC-AUC (%)", "Fake F1 (%)", "Real FPR (%)"]
    with (output / "TABLE.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow({**{k: r[k] for k in fields[:5]},
                             **{k: 100 * r[m] for k, m in zip(fields[5:], METRICS)}})
    print(f"[{report['status']}] {len(rows)} verified metric rows written to {output}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["verify", "evaluate"])
    ap.add_argument("--package", type=Path, required=True, help="Extracted payload root containing PACKAGE.json")
    ap.add_argument("--output", type=Path)
    ap.add_argument("--available-only", action="store_true")
    args = ap.parse_args()
    package = read(args.package / "PACKAGE.json")
    require(package["format"] == "hieaf_paper_release_v1", "Unsupported package format")
    verify(args.package, package)
    if args.command == "evaluate":
        require(args.output is not None, "--output is required for evaluate")
        evaluate(args.package, package, args.output, args.available_only)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[FAILED] {exc}", file=sys.stderr)
        raise
