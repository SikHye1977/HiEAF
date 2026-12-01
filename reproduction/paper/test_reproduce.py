"""Synthetic safety/metric tests. Does not read or rerun research experiments."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from reproduce import child, cohort_hash, evaluate, load_predictions, metrics, sha, verify


class ReproductionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "payload"
        self.root.mkdir()
        self.ids = ["clip0", "clip1", "clip2", "clip3"]
        self.y = [0, 0, 1, 1]
        self.p = [.1, .5, .4, .9]
        self.entry = dict(source="FAV", target="PGF", condition="A", historical_condition="B",
            path="predictions.csv", format="csv", id_column="sample_id", label_column="label",
            columns={"HiEAF":"score"}, n=4, cohort_sha256=cohort_hash(self.ids,self.y),
            expected={"HiEAF":dict(roc_auc=.75,fake_f1=.5,real_fpr=.5)})
        self.save()

    def save(self):
        with (self.root/"predictions.csv").open("w",newline="",encoding="utf-8") as f:
            w=csv.writer(f);w.writerow(["sample_id","label","score"])
            w.writerows(zip(self.ids,self.y,self.p))

    def package(self,missing=None):
        p=self.root/"predictions.csv"
        return dict(assets=[dict(path=p.name,bytes=p.stat().st_size,sha256=sha(p))],
                    evaluations=[self.entry],missing_evaluations=missing or [])

    def test_metrics_threshold_and_auc(self):
        m=metrics(self.y,self.p)
        self.assertEqual(m["confusion_matrix"],[[1,1],[1,1]])
        self.assertEqual([m[k] for k in ("roc_auc","fake_f1","real_fpr")],[.75,.5,.5])

    def test_csv_and_npz_agree(self):
        ids,y,p=load_predictions(self.root/"predictions.csv",self.entry)
        np.savez(self.root/"predictions.npz",sample_id=ids,labels=np.column_stack([y,y,y]),B__final=p["HiEAF"])
        e={**self.entry,"format":"npz","label_column":"labels","label_index":0,"columns":{"HiEAF":"B__final"}}
        nids,ny,nscore=load_predictions(self.root/"predictions.npz",e)
        np.testing.assert_array_equal(ny,y);np.testing.assert_array_equal(nids,ids)
        np.testing.assert_array_equal(nscore["HiEAF"],p["HiEAF"])

    def test_duplicate_ids_rejected(self):
        self.ids[1]=self.ids[0];self.save()
        with self.assertRaisesRegex(ValueError,"Duplicate"):
            load_predictions(self.root/"predictions.csv",self.entry)

    def test_fractional_label_rejected(self):
        self.y[0]=.5;self.save()
        with self.assertRaisesRegex(ValueError,"binary"):
            load_predictions(self.root/"predictions.csv",self.entry)

    def test_id_label_mismatch_rejected(self):
        self.y=[0,1,0,1];self.save()
        with self.assertRaisesRegex(ValueError,"IDs/labels"):
            load_predictions(self.root/"predictions.csv",self.entry)

    def test_nonfinite_and_out_of_range_rejected(self):
        for p in [float("nan"),float("inf"),-.1,1.1]:
            self.p[0]=p;self.save()
            with self.assertRaisesRegex(ValueError,"Invalid probability"):
                load_predictions(self.root/"predictions.csv",self.entry)

    def test_hash_corruption_rejected(self):
        package=self.package();self.p[0]=.2;self.save()
        with self.assertRaisesRegex(ValueError,"SHA256"):
            verify(self.root,package)

    def test_path_escape_rejected(self):
        for path in ["../outside","/absolute","C:/file","a/../../b","a\\b"]:
            with self.assertRaises(ValueError):child(self.root,path)

    def test_partial_requires_explicit_flag(self):
        with self.assertRaisesRegex(ValueError,"Missing published"):
            evaluate(self.root,self.package([dict(method="MSOC")]),Path(self.tmp.name)/"out")

    def test_available_only_reports_partial_and_preserves_input(self):
        before=sha(self.root/"predictions.csv");out=Path(self.tmp.name)/"out"
        evaluate(self.root,self.package([dict(method="MSOC")]),out,True)
        result=json.loads((out/"RESULTS.json").read_text())
        self.assertEqual(result["status"],"PARTIAL")
        self.assertEqual(result["rows"][0]["condition"],"A")
        self.assertEqual(before,sha(self.root/"predictions.csv"))
        with self.assertRaisesRegex(ValueError,"Output exists"):
            evaluate(self.root,self.package(),out)

    def test_metrics_mismatch_cannot_finish(self):
        self.entry["expected"]["HiEAF"]["roc_auc"]=.9
        out=Path(self.tmp.name)/"out"
        with self.assertRaisesRegex(ValueError,"Published metric mismatch"):
            evaluate(self.root,self.package(),out)
        self.assertFalse(out.exists())

    def test_output_inside_package_rejected(self):
        with self.assertRaisesRegex(ValueError,"separate output"):
            evaluate(self.root,self.package(),self.root/"results")


if __name__=="__main__":
    unittest.main()
