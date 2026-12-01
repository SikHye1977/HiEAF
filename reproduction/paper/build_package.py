"""Collect existing evidence without training, inference, calibration or bootstrap.

Run from the original HiEAF workspace. Output is additive; changed existing files
are rejected. Missing MSOC predictions/checkpoints are explicitly recorded.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path, PureWindowsPath
import shutil
import subprocess
import time
import zipfile

from reproduce import child, cohort_hash, load_predictions, read, require, sha

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATASETS = ("FAV", "AVDF1M", "PGF")
SIZES = {"FAV": (14724, 3147, 3126), "AVDF1M": (14724, 3147, 120327), "PGF": (9948, 2092, 2082)}
NAMES = {"baseline": "X3A", "artifact_affine": "an artifact-only baseline with learned score adjustment",
         "proposed": "HiEAF"}
DISPLAY = {"B": "A", "C": "B"}
ORIGINAL_ROOTS = {
    "FAV": "/home/hdd1/sikhye/deepfake-research/datasets/FakeAVCeleb_v1.2/",
    "AVDF1M": "/home/hdd1/sikhye/deepfake-research/datasets/AV-Deepfake1M/",
    "PGF": "/home/hdd1/sikhye/deepfake-research/datasets/PolyGlotFake/PolyGlotFake/",
}


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def write_new(path, data):
    path = Path(path)
    if path.exists():
        require(path.read_bytes() == data, "Refusing to overwrite changed output: " + str(path))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".partial")
    temp.write_bytes(data)
    temp.replace(path)


class Collector:
    def __init__(self, out):
        self.out = out
        self.payload = out / "payload"
        self.assets = {}
        self.originals = {}
        self.start = time.monotonic()
        self.last = 0.0

    def add(self, source, dest, part="core", expected=None, role="evidence"):
        source = Path(source).resolve()
        require(source.is_file(), "Required source missing: " + str(source))
        original_hash = sha(source)
        if expected:
            require(original_hash == expected, "Historical checksum mismatch: " + str(source))
        target = child(self.payload, dest)
        require(not target.is_relative_to(source) and target != source, "Source/output overlap")
        if target.exists():
            require(sha(target) == original_hash, "Existing package file differs: " + dest)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            temp = target.with_name(target.name + ".partial")
            shutil.copyfile(source, temp)
            require(sha(temp) == original_hash, "Copy mismatch: " + dest)
            temp.replace(target)
        self.originals[str(source)] = original_hash
        self.record(dest, original_hash, target.stat().st_size, part, role, expected)
        return dest

    def generated(self, dest, data, part="core", role="derived_index"):
        target = child(self.payload, dest)
        write_new(target, data)
        self.record(dest, sha(target), target.stat().st_size, part, role, None)
        return dest

    def record(self, dest, digest, size, part, role, expected):
        entry = dict(path=dest, sha256=digest, bytes=size, part=part, role=role)
        if expected:
            entry["historical_sha256"] = expected
        if dest in self.assets:
            require(self.assets[dest]["sha256"] == digest, "Destination collision")
            return
        self.assets[dest] = entry
        now = time.monotonic()
        if now - self.last > 5:
            print(f"[PACKAGE] {len(self.assets)} files; {sum(a['bytes'] for a in self.assets.values())/2**30:.2f} GiB; "
                  f"elapsed={now-self.start:.0f}s; {dest}", flush=True)
            self.last = now

    def tree(self, directory, dest, part, extensions, best_only=True):
        directory = Path(directory)
        require(directory.is_dir(), "Missing evidence directory: " + str(directory))
        for p in sorted(directory.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in extensions:
                continue
            if ".git" in p.parts or "__pycache__" in p.parts:
                continue
            if p.suffix == ".pt" and best_only and p.name != "best.pt":
                continue
            self.add(p, dest + "/" + p.relative_to(directory).as_posix(), part)


def collect_metadata(c):
    pins = read(ROOT / "scripts/msoc_baseline/data_pins.json")
    c.add(ROOT / "configs/fixed_manifests.json", "metadata/configs/fixed_manifests.json", expected=pins["registry"])
    registry = read(ROOT / "configs/fixed_manifests.json")["datasets"]
    for ds, entry in registry.items():
        c.add(ROOT / entry["manifest"], "metadata/" + entry["manifest"], expected=entry["sha256"])
        c.add(ROOT / entry["summary"], "metadata/" + entry["summary"], expected=entry["summary_sha256"])
    c.add(ROOT / "reports/phase0_v1/eligibility_v4.jsonl", "metadata/reports/phase0_v1/eligibility_v4.jsonl",
          expected=pins["eligibility"])
    subset = ROOT / "scripts/trainable_or_3way/subsets/AVDF1M_fav_size_seed42"
    selection = read(subset / "selection.json")
    for name in ["selection.json", *selection["files"]]:
        c.add(subset / name, "metadata/" + (subset / name).relative_to(ROOT).as_posix(),
              expected=selection["files"].get(name))
    pgf = {}
    for kind, entry in pins["pgf"].items():
        rel = PureWindowsPath(entry["path"]).relative_to(PureWindowsPath("D:/datasets/PolyGlotFake")).as_posix()
        c.add(Path(entry["path"]), "metadata/datasets/PolyGlotFake/" + rel, expected=entry["sha256"])
        ix = defaultdict(list)
        for r in read(entry["path"])[entry["key"]]:
            ix[r["filename"]].append(r)
        pgf[kind] = ix

    # Derive compact, portable cohort views. Frozen originals above remain byte-identical.
    selected = {s: {r["sample_id"]: r for r in map(json.loads, (subset/f"{s}.jsonl").read_text().splitlines())}
                for s in ("train", "dev")}
    rows, groups = {}, {}
    for ds, entry in registry.items():
        with (ROOT / entry["manifest"]).open(encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                sid, split, group = r["sample_id"], r["split"], r["group_id"]
                require(split in ("train", "dev", "test") and r["dataset"] == ds, "Bad frozen split")
                key = (ds, group)
                require(key not in groups or groups[key] == split, "Group crosses split")
                groups[key] = split
                if ds == "AVDF1M" and split in selected and sid not in selected[split]:
                    continue
                require(sid not in rows, "Duplicate selected manifest ID")
                rows[sid] = r
    eligible, found = set(), set()
    with (ROOT / "reports/phase0_v1/eligibility_v4.jsonl").open(encoding="utf-8") as f:
        for line in f:
            e = json.loads(line)
            if e["sample_id"] not in rows:
                continue
            sid = e["sample_id"]; r = rows[sid]
            require(sid not in found and e["split"] == r["split"] and e["dataset"] == r["dataset"]
                    and e["manifest_sha256"] == pins["manifests"][r["dataset"]], "Eligibility mismatch")
            found.add(sid)
            if e["eligible"]["paired"]:
                eligible.add(sid)
    require(found == set(rows), "Missing eligibility rows")
    require(all(set(s) <= eligible for s in selected.values()), "Ineligible AVDF1M selected ID")
    cohorts = defaultdict(list)
    for sid in sorted(eligible):
        r = rows[sid]; ds, split = r["dataset"], r["split"]
        path = r["video_path"]
        require(path.startswith(ORIGINAL_ROOTS[ds]), "Unexpected historical media root")
        rel = path[len(ORIGINAL_ROOTS[ds]):]
        require(".." not in Path(rel).parts, "Invalid relative media path")
        v, a, label = r["video_label"], r["audio_label"], r["clip_label"]
        if ds == "PGF":
            kind = "real" if sid.startswith("PGF:real/") else "fake"
            evidence = pgf[kind][Path(rel).name]
            require(bool(evidence), "Missing PGF label evidence")
            if kind == "real":
                v, a = 0, 0
            else:
                sigs = {(x.get("raw_video_name"), x.get("target_lang"), x.get("tts_technique"), x.get("sync_tech")) for x in evidence}
                require(len(sigs) == 1, "Ambiguous PGF label evidence")
                x = evidence[0]
                require(r["group_id"] == "PGF:source-video:" + x["raw_video_name"], "PGF group changed")
                a = 1 if x.get("tts_technique") in {"MicroTts", "Xtts", "Bark", "Tacotron", "Vall"} else None
                v = 1 if x.get("sync_tech") in {"video_retalking", "Wav2Lip"} else None
        require(label in (0, 1), "Missing clip label")
        if v is not None and a is not None:
            require(label == max(v, a), "Clip/modality labels disagree")
        if split != "test":
            require(v is not None and a is not None, "Missing training modality label")
        if ds == "AVDF1M" and split in selected:
            old = selected[split][sid]
            require([v,a,label] == [old["video_label"],old["audio_label"],old["clip_label"]], "Subset label differs")
        cohorts[(ds,split)].append(dict(sample_id=sid,dataset=ds,split=split,group_id=r["group_id"],
            relative_video_path=rel, clip_label=label,video_label=v,audio_label=a))
    summary = {}
    for ds in DATASETS:
        for split, n in zip(("train", "dev", "test"), SIZES[ds]):
            rr = cohorts[ds,split]
            require(len(rr) == n, "Unexpected cohort size: " + ds + "/" + split)
            dest = f"cohorts/{ds}/{split}.jsonl"
            c.generated(dest, b"".join((json.dumps(r,ensure_ascii=False,separators=(",",":"))+"\n").encode() for r in rr))
            summary[ds+"/"+split] = dict(path=dest,n=n,clip_counts=dict(Counter(str(r["clip_label"]) for r in rr)),
                ids_labels_sha256=cohort_hash([r["sample_id"] for r in rr],[r["clip_label"] for r in rr]))
    c.generated("cohorts/SUMMARY.json", json_bytes(summary))
    return summary


def collect_predictions(c, cohorts, msoc_archive=None):
    ref = read(ROOT / "reports/msoc_reference/REFERENCE.json")
    c.add(ROOT / "reports/msoc_reference/REFERENCE.json", "reference/REFERENCE_54.json",
          expected=read(ROOT / "scripts/msoc_baseline/reference_portable.lock.json")["sha256"])
    c.add(ROOT / "reports/msoc_results_analysis_20261126/ANALYSIS.json", "reference/MSOC_ANALYSIS.json")
    grouped = defaultdict(list)
    for row in ref["rows"]:
        grouped[(row["source"], row["target"], row["condition"])].append(row)
    entries = []
    for (source, target, hist), rows in grouped.items():
        metric = ROOT / rows[0]["metrics_path"]
        proof = ref["evidence"][str(metric)]
        c.add(metric, "evidence/" + metric.relative_to(ROOT).as_posix(), expected=proof["metrics_sha256"])
        prediction = metric.parent / "predictions.csv"
        if not prediction.exists():
            prediction = metric.parent / "predictions.npz"
        dest = "evidence/" + prediction.relative_to(ROOT).as_posix()
        c.add(prediction, dest, expected=proof["predictions_sha256"], role="original_predictions")
        if source == "FAV":
            columns = {NAMES[k]:v for k,v in {"baseline":"M0","artifact_affine":"M1","proposed":"M4"}.items()}
        elif source == "AVDF1M":
            columns = {NAMES[k]:v for k,v in {"baseline":"baseline","artifact_affine":"artifact_affine","proposed":"trainable_final"}.items()}
        else:
            columns = {NAMES[k]:hist+"__"+v for k,v in {"baseline":"baseline","artifact_affine":"artifact_affine","proposed":"trainable_final"}.items()}
        entry = dict(source=source,target=target,condition=DISPLAY[hist],historical_condition=hist,
            path=dest,format=prediction.suffix[1:],id_column="sample_id",
            label_column="labels" if prediction.suffix==".npz" else "clip_label",columns=columns,
            n=rows[0]["n"],cohort_sha256=proof["cohort_sha256"],
            expected={NAMES[r["method"]]:{k:r[k] for k in ("roc_auc","fake_f1","real_fpr")} for r in rows})
        if prediction.suffix == ".npz":
            entry["label_index"] = 0
        require(cohorts[target+"/test"]["ids_labels_sha256"] == entry["cohort_sha256"], "Predictions/frozen cohort mismatch")
        load_predictions(c.payload / dest, entry)
        entries.append(entry)

    missing = []
    analysis = read(ROOT / "reports/msoc_results_analysis_20261126/ANALYSIS.json")
    if msoc_archive:
        require(sha(msoc_archive) == analysis["archive_sha256"], "MSOC results ZIP differs from audited archive")
        with zipfile.ZipFile(msoc_archive) as z:
            for source in DATASETS:
                for target in DATASETS:
                    prefix = f"source_{source}/test/{target}/"
                    proof = json.loads(z.read(prefix+"COMPLETE.json"))
                    data = z.read(prefix+"predictions.csv")
                    require(hashlib.sha256(data).hexdigest() == proof["predictions_sha256"], "MSOC predictions changed")
                    dest = "msoc/"+prefix+"predictions.csv"
                    c.generated(dest,data,role="original_predictions")
                    for name in ("COMPLETE.json","metrics.json","IDENTITY.json"):
                        c.generated("msoc/"+prefix+name,z.read(prefix+name),role="original_evidence")
                    expected = next(r for r in analysis["comparison_rows"] if r["source"]==source and r["target"]==target and r["method"]=="MSOC-resnet")
                    entry = dict(source=source,target=target,condition="native MSOC",historical_condition=None,
                        path=dest,format="csv",id_column="sample_id",label_column="clip_label",columns={"MSOC":"fake_score"},
                        n=expected["n"],cohort_sha256=ref["cohorts"][target]["sha256"],
                        expected={"MSOC":{k:expected[k] for k in ("roc_auc","fake_f1","real_fpr")}})
                    load_predictions(c.payload/dest,entry);entries.append(entry)
            for name in z.namelist():
                if name.endswith(".json") and name not in {a[5:] for a in c.assets if a.startswith("msoc/")}:
                    c.generated("msoc/"+name,z.read(name),role="original_evidence")
    else:
        missing = [dict(source=s,target=t,method="MSOC",reason="Audited ZIP on E: is not available; summary is retained separately")
                   for s in DATASETS for t in DATASETS]
    return entries, missing


def collect_models(c, bundle):
    catalogue = []
    fav_run = read(ROOT / "reports/fav_avdf1m_reinforcement_p2_v1/RUN.json")
    fav_heads = ROOT / "reports/trainable_or_fav_v1/seed_42"
    fav_done = read(fav_heads / "COMPLETED.json")
    avdf_run = read(ROOT / "reports/workstation_trainable_final_fusion_v1/source_AVDF1M/seed_42/RUN.json")
    avdf_proof = read(ROOT / "reports/workstation_baseline_full_audio_v2/dev_AVDF1M/RUN.json")["compatibility"]["bundle"]
    pgfroot = ROOT / "reports/trainable_or_pgf_optimized_v1/source_PGF/seed_42"
    pgf_models = read(pgfroot / "MODELS_SELECTED.json")["models"]
    def add(source, branch, mod, p, expected, proof):
        dest = f"weights/{source}/{branch}/{mod}/"+Path(p).name
        c.add(p,dest,"models",expected=expected,role="selected_checkpoint")
        catalogue.append(dict(source=source,branch=branch,modality=mod,path=dest,sha256=expected,selection_evidence=proof))
    for mod in ("video","audio"):
        a = fav_run["assets"][mod]
        add("FAV","artifact",mod,a["path"],a["sha256"],"FAV P2 RUN assets")
        rel = f"heads/{mod}/best.pt"
        add("FAV","emotion",mod,fav_heads/rel,fav_done["files"][rel],"FAV original COMPLETED files")
        rel = f"models/emotion/{mod}/best.pt"
        add("AVDF1M","emotion",mod,ROOT/"reports/trainable_or_3way_fav_size_matched_v1/source_AVDF1M/seed_42"/rel,
            avdf_run["emotion_models"][rel],"AVDF1M final RUN emotion_models")
    for mod, kind, rel in [("video","x3d","x3d_bn_audit_20261102_001/weights/best_state_dict.pth"),
                           ("audio","aasist","aasist/weights/best_state_dict.pth")]:
        add("AVDF1M","artifact",mod,bundle/rel,avdf_proof[kind],"AVDF1M workstation compatibility bundle")
    for k,v in pgf_models.items():
        branch,mod = k.split("/")
        add("PGF",branch,mod,pgfroot/"models"/k/"best.pt",v["sha256"],"PGF MODELS_SELECTED")
    c.generated("weights/CATALOGUE.json",json_bytes(catalogue),"models")
    # Original bundle metadata, loaders and diagnostics preserve its exact evaluation recipe.
    require(sha(bundle/"SHA256SUMS.txt") == avdf_proof["manifest_sha256"], "Workstation bundle manifest changed")
    bundle_pins = {}
    for line in (bundle/"SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, rel = line.split(maxsplit=1)
            bundle_pins[rel.lstrip("*").replace("\\", "/")] = digest
    for p in sorted(bundle.rglob("*")):
        if p.is_file() and p.suffix in {".json",".csv",".txt",".md",".py",".yaml",".yml"} and "__pycache__" not in p.parts:
            rel = p.relative_to(bundle).as_posix()
            c.add(p,"workstation_bundle/"+rel,"models",expected=bundle_pins.get(rel))
    assets = read(ROOT/"reports/hierarchical_score_fusion_gru_temporal_attention_fav_v1/seed_42/RUN.json")["assets"]
    c.add(assets["hse_path"],"pretrained/hsemotion/enet_b0_8_best_afew.pt","models",assets["hse_sha256"])
    seed = Path(assets["seed_path"])
    c.add(seed/"model.pt","pretrained/emotion2vec_plus_seed/model.pt","models",assets["seed_sha256"])
    for name in ("config.yaml","configuration.json","tokens.txt","README.md"):
        c.add(seed/name,"pretrained/emotion2vec_plus_seed/"+name,"models")
    c.generated("weights/MISSING.json",json_bytes([
        dict(method="MSOC",source=s,artifact="best.pt",status="not supplied",user_decision="publish experiment code only")
        for s in DATASETS]),"models")


def collect_evidence(c):
    paper = ROOT/"output/manuscript_hieaf_v21_20261127"
    value = read(paper/"results_source_values.json")
    for name in ("results_source_values.json","figure_data.json","SUPPLEMENTARY_ADDITIONS.json"):
        c.add(paper/name,"manuscript_evidence/"+name,"supplementary")
    for path, expected in value["evidence"].items():
        p = Path(path)
        c.add(p,"evidence/"+p.relative_to(ROOT).as_posix(),"supplementary",
              expected=expected if isinstance(expected,str) else None)
    roots = [
        "reports/six_way_figures_v1",
        "reports/fav_avdf1m_reinforcement_temporal_v1",
        "reports/fav_avdf1m_overlap_sensitivity_v1",
        "reports/diagnostics/split_overlap_audit_20261119",
        "reports/fav_avdf1m_reinforcement_v1/p0",
        "reports/fav_avdf1m_reinforcement_v1/p1",
        "reports/fav_avdf1m_reinforcement_p2_v1/evaluation",
        "reports/fav_avdf1m_reinforcement_p2_v1/reused_evaluation",
        "reports/fav_avdf1m_reinforcement_p2_v1/raw",
        "reports/fav_pgf_common_bc_v1/evaluation",
    ]
    for root in roots:
        c.tree(ROOT/root,"evidence/"+root,"supplementary",{'.json','.jsonl','.csv','.npz','.pt','.md'})
    source_roots = [
        "reports/fav_avdf1m_reinforcement_v1",
        "reports/fav_avdf1m_reinforcement_p2_v1",
        "reports/fav_pgf_common_bc_v1",
        "reports/workstation_trainable_final_fusion_v1/source_AVDF1M/seed_42",
        "reports/trainable_or_pgf_optimized_v1/source_PGF/seed_42",
        "reports/trainable_or_fav_v1/seed_42",
        "reports/trainable_or_3way_fav_size_matched_v1/source_AVDF1M/seed_42",
    ]
    for root in source_roots:
        p = ROOT/root
        for f in sorted(p.glob("*.json")):
            c.add(f,"evidence/"+f.relative_to(ROOT).as_posix())
        if (p/"fusion").is_dir():
            c.tree(p/"fusion","evidence/"+root+"/fusion","core",{'.json'})
    # Preserve branch predictions and coefficient locks, not just rounded paper values.
    for root in [source_roots[3]+"/evaluation",source_roots[4]+"/evaluation"]:
        c.tree(ROOT/root,"evidence/"+root,"core",{'.csv','.npz','.json'})


def collect_code(c):
    revision = subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    files = subprocess.check_output(["git","ls-tree","-r","--name-only",revision],cwd=ROOT,text=True).splitlines()
    for name in files:
        data = subprocess.check_output(["git","show",revision+":"+name],cwd=ROOT)
        c.generated("source/"+name,data,role="git_revision_snapshot")
    for name in ["scripts/trainable_or_3way/prepare_subset.py","requirements-windows.lock.txt","requirements-windows.txt"]:
        c.add(ROOT/name,"source_local_additions/"+name,role="uncommitted_dependency")
    for p in sorted(HERE.glob("*")):
        if p.is_file() and p.suffix in {".py",".md",".txt"} and p.name != "COMMIT_MESSAGE_NOTE.md":
            c.add(p,"tools/"+p.name,role="package_tool")
    c.generated("SOURCE_REVISION.json",json_bytes(dict(git_commit=revision,
        source_snapshot="Committed bytes; unrelated working-tree edits are excluded",
        tools="New uncommitted release tools and explicitly listed local additions are separately hashed",
        historical_training="Original full FAV source snapshot is not complete; no bitwise retraining guarantee")))
    return revision


def archives(c, package_bytes):
    files=[]
    for part in ("core","models","supplementary"):
        target=c.out/("HiEAF_"+part+"_20261201.zip")
        wanted={a["path"]:a for a in c.assets.values() if a["part"]==part}
        if not target.exists():
            temp=target.with_name(target.name+".partial")
            with zipfile.ZipFile(temp,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z:
                z.writestr("payload/PACKAGE.json",package_bytes)
                for i,(name,a) in enumerate(sorted(wanted.items()),1):
                    z.write(c.payload/name,"payload/"+name)
                    if i%150==0:print(f"[ARCHIVE {part}] {i}/{len(wanted)}",flush=True)
            temp.replace(target)
        # Verify ZIP member bytes as well as the unpacked copy; do not extract over originals.
        with zipfile.ZipFile(target) as z:
            require(set(z.namelist())=={"payload/PACKAGE.json",*("payload/"+n for n in wanted)},"Archive member mismatch")
            require(z.read("payload/PACKAGE.json")==package_bytes,"Archive manifest mismatch")
            for name,a in wanted.items():
                h=hashlib.sha256()
                with z.open("payload/"+name) as f:
                    for chunk in iter(lambda:f.read(8*1024*1024),b""):h.update(chunk)
                require(h.hexdigest()==a["sha256"],"Archive checksum mismatch: "+name)
        files.append(dict(file=target.name,bytes=target.stat().st_size,sha256=sha(target),part=part,files=len(wanted)))
        print(f"[ARCHIVE {part}] PASS {target.stat().st_size/2**20:.1f} MiB",flush=True)
    write_new(c.out/"ARCHIVES.json",json_bytes(files))
    write_new(c.out/"SHA256SUMS.txt","".join(f"{r['sha256']}  {r['file']}\n" for r in files).encode())
    return files


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,default=ROOT/"reports/reproduction_package_20261201")
    ap.add_argument("--workstation-bundle",type=Path,default=ROOT.parent/"AVDF1M_X3D_AASIST_Windows_20261102_001")
    ap.add_argument("--msoc-results",type=Path,help="Optional exact previously audited results ZIP; use a new output directory when adding it")
    args=ap.parse_args()
    out=args.output.resolve()
    require(out.is_relative_to(ROOT/"reports") and out!=ROOT/"reports","Output must be a new dedicated directory under reports")
    require(not (out/"PACKAGE_COMPLETE.json").exists(),"Package already completed; choose a new output directory")
    c=Collector(out)
    cohorts=collect_metadata(c)
    evaluations,missing=collect_predictions(c,cohorts,args.msoc_results)
    collect_models(c,args.workstation_bundle.resolve())
    collect_evidence(c)
    revision=collect_code(c)
    package=dict(format="hieaf_paper_release_v1",created="2026-12-01",source_commit=revision,
        assets=sorted(c.assets.values(),key=lambda a:a["path"]),cohorts=cohorts,
        evaluations=evaluations,missing_evaluations=missing,
        display_conditions={"A":"historical B: stored X3D BN, FP32","B":"historical C: per-video X3D BN, FP32"},
        historical_A="Separate FP16 diagnostic; not a main manuscript condition",
        threshold=0.5,positive_class="Fake",msoc_weights="Not supplied; user requested experiment code only",
        scope=dict(main_predictions_available_rows=sum(len(e["columns"]) for e in evaluations),
                   expected_main_rows=63,main_metric_recalculation_executed=False,
                   supplementary="Original results, draws, predictions, selected heads and source code archived; no new statistical run",
                   raw_media="Not included; obtain datasets separately and retain the frozen ID/split lists",
                   raw_media_inference="Historical source code and assets supplied; portable entrypoint evaluates saved predictions only",
                   exact_retraining="Not guaranteed across hardware; complete original FAV source tree is unavailable"))
    data=json_bytes(package)
    write_new(c.payload/"PACKAGE.json",data)
    zipfiles=archives(c,data)
    print("[PRESERVATION] Rechecking original input hashes",flush=True)
    for p,h in c.originals.items():require(sha(p)==h,"Source changed during packaging: "+p)
    write_new(out/"SOURCE_PRESERVATION.json",json_bytes(dict(files=c.originals,status="PASS",originals_modified=False)))
    receipt=dict(status="PACKAGED_WITH_DECLARED_MISSING_MSOC_ASSETS",files=len(c.assets),
        bytes=sum(a["bytes"] for a in c.assets.values()),archives=zipfiles,
        main_prediction_cohorts=len(evaluations),main_metric_rows=sum(len(e["columns"]) for e in evaluations),
        missing_prediction_rows=len(missing),missing_msoc_checkpoints=3,source_preservation="PASS",
        package_sha256=hashlib.sha256(data).hexdigest(),experiments_executed=False,committed=False,
        elapsed_seconds=time.monotonic()-c.start)
    write_new(out/"PACKAGE_COMPLETE.json",json_bytes(receipt))
    print(json.dumps(receipt,indent=2),flush=True)


if __name__=="__main__":
    main()
