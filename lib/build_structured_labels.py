#!/usr/bin/env python3
"""Build clean structured pathology labels for every colour fundus image from all.csv.

all.csv holds per-eye, per-region clinical notes (fundus_{disc,macula,vessels,periph}.{od,os})
that are the ground-truth source the MedGemma captions were generated from. For each colour
image we select the relevant eye via eye_match_type, concatenate its four region notes, and
parse them negation-aware into per-finding present/absent flags. This is a far cleaner label
than parsing the generated caption text, and it is localised per region.

Output (kept OUTSIDE the git repo -- image_path carries the PM identifier):
  structured_labels.csv : image_path, p_fundus, eye, <finding flags...>, n_findings, is_normal
No demographic PHI (mrn/dob/zip/race/...) is read or written.
"""
from __future__ import annotations

import argparse
import re
import sys

import pandas as pd

FINDINGS = {
 "drusen": r"drusen", "hemorrhage": r"h(?:a)?emorrhage|dot[- ]blot|\bdbh\b|\birh\b|\bsrh\b",
 "microaneurysm": r"microaneurysm|\bma\b", "exudate": r"exudate",
 "cotton_wool": r"cotton[- ]wool|\bcws?\b", "neovascularization": r"neovascular|\bnv[de]?\b",
 "macular_edema": r"macular (?:edema|oedema)|\bdme\b|\bcme\b",
 "glaucoma_cupping": r"glaucoma|cup[- ]to[- ]disc|cupping|\bc/d\b",
 "peripapillary_atrophy": r"peripapillary atroph|\bppa\b", "vascular_attenuation": r"attenuat|scleros",
 "tortuosity": r"tortuos", "vein_occlusion": r"vein occlusion|\bcrvo\b|\bbrvo\b",
 "artery_occlusion": r"artery occlusion|\bcrao\b|\bbrao\b",
 "retinal_detachment": r"detachment|\brd\b", "tear_hole": r"retinal tear|retinal hole|retinal break|\btear\b",
 "laser_photocoag": r"laser|photocoagulation|\bprp\b", "scar": r"\bscar|chorioretinal scar|\bcrs\b",
 "myelinated_fibers": r"myelinated", "pigment_changes": r"pigment|mottling|\brpe\b|\bchrpe\b",
 "epiretinal_membrane": r"epiretinal membrane|\berm\b|macular pucker",
 "optic_disc_pallor": r"pallor|pale disc|optic atroph", "tilted_disc": r"tilted disc",
}
NEG = re.compile(r"\b(no|without|absence of|absent|negative for|free of|unremarkable|denies|"
                 r"no evidence of|no signs? of|not seen|rules out|wnl|normal)\b", re.I)
MISS = {"", "nan", "none", "null", "na", "n/a"}
REGIONS = ["disc", "macula", "vessels", "periph"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--annotations", required=True, help="all.csv")
    p.add_argument("--clip-scores", required=True, help="fundus_clip_scores.csv (image_path, p_fundus)")
    p.add_argument("--out", required=True)
    return p.parse_args()


def combined_note(row, eye):
    parts = []
    eyes = ["od", "os"] if eye == "ou" else [eye]
    for e in eyes:
        for r in REGIONS:
            v = row.get(f"fundus_{r}.{e}")
            if isinstance(v, str) and v.strip().lower() not in MISS:
                parts.append(v.strip())
    return " ; ".join(parts)


def main():
    a = parse_args()
    usecols = ["image_path", "eye_match_type"] + [f"fundus_{r}.{e}" for r in REGIONS for e in ("od", "os")]
    ann = pd.read_csv(a.annotations, usecols=usecols, low_memory=False)
    clip = pd.read_csv(a.clip_scores, usecols=["image_path", "p_fundus"])
    df = clip.merge(ann, on="image_path", how="inner")
    print(f"colour images joined to annotations: {len(df):,}")

    df["eye"] = df.eye_match_type.map({"OD_matched": "od", "OS_matched": "os", "OU_matched": "ou"}).fillna("od")
    notes = [combined_note(r, e) for r, e in zip(df.to_dict("records"), df.eye)]
    df["_note"] = notes
    has_note = (df["_note"].str.len() > 0)
    print(f"images with a non-empty clinical note: {has_note.sum():,} ({100*has_note.mean():.1f}%)")

    # negation-aware per-finding flag
    def present(note, rxc):
        if not note:
            return False
        return any(rxc.search(s) and not NEG.search(s) for s in re.split(r"[;.,]", note))

    for name, rx in FINDINGS.items():
        rxc = re.compile(rx, re.I)
        df[name] = [present(n, rxc) for n in df["_note"]]

    fcols = list(FINDINGS)
    df["n_findings"] = df[fcols].sum(axis=1).astype(int)
    df["is_normal"] = (df["n_findings"] == 0) & has_note  # has a note but no positive finding
    df["note_missing"] = ~has_note

    out = df[["image_path", "p_fundus", "eye", "n_findings", "is_normal", "note_missing"] + fcols]
    out.to_csv(a.out, index=False)
    print(f"\nwrote -> {a.out}  ({len(out):,} rows, {len(fcols)} finding columns)")
    print(f"\nstudy type among images with notes: normal {int((df.is_normal).sum()):,} | "
          f"pathological {int((df.n_findings>0).sum()):,} | note missing {int((~has_note).sum()):,}")


if __name__ == "__main__":
    sys.exit(main())
