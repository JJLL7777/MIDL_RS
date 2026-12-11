"""
Download TCGA-BRCA RNA-seq (cBioPortal PanCancer Atlas, RSEM) for the 21 recurrence-score genes,
used by rs_recipe_check.py to validate the CPTAC surrogate RS on TCGA.

    python analysis/fetch_tcga_rna.py --out data/raw/tcga_rsem_21genes.json
"""
import argparse, json, os, urllib.request

API = "https://www.cbioportal.org/api/molecular-profiles/brca_tcga_pan_can_atlas_2018_rna_seq_v2_mrna/" \
      "molecular-data/fetch?projection=SUMMARY"
ENTREZ = [4288, 6790, 332, 891, 4605, 4320, 1515, 2886, 2064, 2099, 5241, 596, 57758, 2944, 968, 573,
          60, 2597, 6175, 2990, 7037]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw/tcga_rsem_21genes.json")
    a = ap.parse_args()
    body = json.dumps({"entrezGeneIds": ENTREZ, "sampleListId": "brca_tcga_pan_can_atlas_2018_all"}).encode()
    req = urllib.request.Request(API, data=body, headers={"Content-Type": "application/json",
                                                          "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        data = json.load(r)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(data, open(a.out, "w"))
    print(f"{len(data)} values -> {a.out}")


if __name__ == "__main__":
    main()
