"""
Slide-level labels of the two external cohorts -> labels/{uch,cptac}_slides.csv
(columns slide_id, patient, label, rs). A patient's score is the mean of their slide scores.

  UCH   clinically assayed Oncotype DX: high risk if RS >= 26. Input: the patient annotation
        table of the Zenodo release (https://doi.org/10.5281/zenodo.7490381), columns `slide`, `RS`.
        Re-scans are named "<slide> (2)" and belong to the same patient.
  CPTAC surrogate RS from cptac_surrogate_rs.py: high risk if RS_u >= 12.24. Slides are the
        H&E series in manifests/cptac_idc_series.csv.

    python labels/make_external_labels.py --uch data/raw/uch_annotations.csv \
        --cptac_rs labels/cptac_surrogate_rs.csv --cptac_series manifests/cptac_idc_series.csv
"""
import argparse
import pandas as pd

UCH_CUT, CPTAC_CUT = 26, 12.24


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--uch", default=None)
    ap.add_argument("--cptac_rs", default=None)
    ap.add_argument("--cptac_series", default="manifests/cptac_idc_series.csv")
    ap.add_argument("--out_dir", default="labels")
    a = ap.parse_args()
    if a.uch:
        d = pd.read_csv(a.uch); d = d[d.RS.notna()].copy()
        d["slide_id"] = d.slide.astype(str)
        d["patient"] = d.slide_id.str.replace(r" \(\d+\)$", "", regex=True)
        d["label"] = (d.RS >= UCH_CUT).astype(int); d["rs"] = d.RS
        d[["slide_id", "patient", "label", "rs"]].to_csv(f"{a.out_dir}/uch_slides.csv", index=False)
        print(f"UCH: {len(d)} slides, {d.patient.nunique()} patients, {d.label.sum()} high-risk slides")
    if a.cptac_rs:
        rs = pd.read_csv(a.cptac_rs).drop_duplicates("PATIENT_ID").set_index("PATIENT_ID").RS_unscaled
        s = pd.read_csv(a.cptac_series)
        s = s[s.patient.isin(rs.index)].copy()
        s["rs"] = s.patient.map(rs); s["label"] = (s.rs >= CPTAC_CUT).astype(int)
        s[["slide_id", "patient", "label", "rs"]].to_csv(f"{a.out_dir}/cptac_slides.csv", index=False)
        print(f"CPTAC: {len(s)} slides, {s.patient.nunique()} patients, "
              f"{s.groupby('patient').label.first().sum()} high-risk patients")


if __name__ == "__main__":
    main()
