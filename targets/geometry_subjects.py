"""Pick the ten NKI subjects of the individual-geometry strand and fetch their left surfaces.

Rule: rbc.cohort(100, seed=0), the target's own cohort, rebuilt from the public quality-control
table of the NKI_XCP-D index; then the first ten of a random ordering of it by
numpy.random.default_rng(0) (applied to the sorted identifiers), called s01-s10 in the order
drawn. A subject with no usable surface archive would be replaced by the next in a fixed
permutation, and reported.

Nothing identifying goes in the repository. The identifiers, the archives and the extracted
surfaces stay in --root (default /home/user/rbc), outside it, and nothing here prints them.

  python targets/geometry_subjects.py --root /home/user/rbc
"""
import _path  # noqa: F401
import argparse, csv, glob, hashlib, json, os, re, subprocess, tarfile
import numpy as np
import rbc

S3 = "https://fcp-indi.s3.amazonaws.com/data/Projects/RBC/NKI_FreeSurfer/"
WANT = ("lh.white", "lh.pial", "lh.inflated", "lh.sphere.reg", "lh.sulc")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default="/home/user/rbc")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    qc = os.path.join(a.root, "func_qc.tsv")
    if not os.path.exists(qc):
        with open(qc, "wb") as f:
            subprocess.run(["git", "-C", os.path.join(a.root, "NKI_XCP-D"), "show",
                            "HEAD:study-NKI_desc-func_qc.tsv"], stdout=f, check=True)
    with open(qc) as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    for r in rows:
        r["acq_base"] = re.sub(r"VARIANT.*$", "", str(r.get("acq", "")))
    rbc.qc_table = lambda *_: rows
    subs, _ = rbc.cohort(100, seed=0)
    print(f"  cohort rebuilt: {len(subs)} subjects")
    order = np.random.default_rng(a.seed).choice(sorted(subs), len(subs), replace=False).tolist()
    idx = os.path.join(a.root, "nki_freesurfer", "freesurfer")
    picked, skipped = [], 0
    for s in order:
        if len(picked) == a.n:
            break
        s = s if s.startswith("sub-") else "sub-" + s
        hit = glob.glob(os.path.join(idx, f"{s}_ses-BAS1", "*_freesurfer.tar.xz"))
        if len(hit) != 1:
            skipped += 1
            continue
        picked.append((s, os.path.basename(os.readlink(hit[0]))))
    print(f"  {len(picked)} drawn with seed {a.seed}; {skipped} skipped for having no archive")
    with open(os.path.join(a.root, "subjects.json"), "w") as f:
        json.dump({f"s{i+1:02d}": s for i, (s, _) in enumerate(picked)}, f)
    for i, (s, key) in enumerate(picked):
        nm = f"s{i+1:02d}"
        out = os.path.join(a.root, "surf", nm)
        os.makedirs(out, exist_ok=True)
        if all(os.path.exists(os.path.join(out, w)) for w in WANT):
            print(f"  {nm}: already here")
            continue
        tar = os.path.join(a.root, nm + ".tar.xz")
        subprocess.run(["curl", "-sS", "--fail", "--retry", "5", "-o", tar, S3 + key], check=True)
        md5 = hashlib.md5(open(tar, "rb").read()).hexdigest()
        assert md5 == key.split("--")[1].split(".")[0], f"{nm}: checksum mismatch"
        got = set()
        with tarfile.open(tar) as t:
            for m in t:
                b = os.path.basename(m.name)
                if m.isfile() and b in WANT and "/surf/" in "/" + m.name:
                    with open(os.path.join(out, b), "wb") as f:
                        f.write(t.extractfile(m).read())
                    got.add(b)
        os.remove(tar)
        print(f"  {nm}: checksum good, {len(got)} of {len(WANT)} surfaces extracted", flush=True)


if __name__ == "__main__":
    main()
