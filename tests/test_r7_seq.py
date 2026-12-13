"""FASTA genomes at paths that are not UTF-8, or not ASCII under a non-UTF-8 locale: every read
works on the CPU and on the device, and every error is a pymisha.error with a readable message."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import pymisha as pm

torch = pytest.importorskip("torch")
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
SEED = 60427


def _locale_installed(name):
    out = subprocess.run(["locale", "-a"], capture_output=True, text=True, errors="replace").stdout
    want = name.lower().replace("-", "")
    return any(x.lower().replace("-", "") == want for x in out.split())


# (label, environment): LANG=C is coerced to UTF-8 by Python; the no-coercion form keeps ASCII
LOCALES = [
    ("C", {"LC_ALL": "C", "LANG": "C"}),
    ("C-ascii", {"LC_ALL": "C", "LANG": "C", "PYTHONCOERCECLOCALE": "0", "PYTHONUTF8": "0"}),
    ("C.UTF-8", {"LC_ALL": "C.UTF-8", "LANG": "C.UTF-8"}),
    ("en_US.ISO-8859-1", {"LC_ALL": "en_US.ISO-8859-1", "LANG": "en_US.ISO-8859-1"}),
]

# Runs every cell for one locale: prints one JSON line per cell. A cell is "ok", or
# "error: <message>" for a pymisha.error, or "BAD <type>: <message>" for anything else.
_SCRIPT = r'''
import json, os, shutil, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import pymisha as pm

out, device, seed = os.fsencode(sys.argv[1]), sys.argv[2], int(sys.argv[3])
rng = np.random.default_rng(seed)
DIRS = {"ascii": b"asc", "utf8": "d\u00e9\u00fc".encode(), "bytes": b"d\xe9x"}
NAMES = {"ascii": ["chr1", "chr2"], "utf8": ["chr1", "chr\u00e9"]}

def write(p, recs, width=60):
    fa, fai = b"", b""
    for n, s in recs:
        head, body = b">" + n.encode() + b"\n", b"".join(s[i:i + width] + b"\n" for i in range(0, len(s), width))
        fai += b"%s\t%d\t%d\t%d\t%d\n" % (n.encode(), len(s), len(fa) + len(head), width, width + 1)
        fa += head + body
    open(p, "wb").write(fa)
    open(p + b".fai", "wb").write(fai)

def cell(f):
    try:
        return "ok" if f() else "WRONG"
    except pm.error as ex:
        return "error: " + str(ex).replace(os.fsdecode(out), "<OUT>")
    except BaseException as ex:
        return f"BAD {type(ex).__name__}: {ex}"

def kc(seq, end):  # both strands: AC and its reverse complement GT
    return sum(seq[i:i + 2] in ("AC", "GT") for i in range(end))

for dlab, sub in DIRS.items():
    for nlab, names in NAMES.items():
        d = os.path.join(out, sub, nlab.encode())
        os.makedirs(d)
        p = os.path.join(d, b"g.fa")
        seqs = {n: "".join(rng.choice(list("ACGT"), 200 + 30 * i)) for i, n in enumerate(names)}
        write(p, [(n, s.encode()) for n, s in seqs.items()])
        n = names[1]
        iv = pd.DataFrame({"chrom": [n], "start": [0], "end": [len(seqs[n])]})
        res = {"gsetroot": cell(lambda: pm.gsetroot(os.fsdecode(p)) or True)}
        ik = pd.DataFrame({"chrom": [n], "start": [0], "end": [len(seqs[n]) - 10]})
        want = [kc(seqs[n], len(seqs[n]) - 10)]
        res["marker"] = cell(lambda: open(os.path.join(os.fsencode(str(pm._shared._GROOT)), b"seq/fasta_genome"),
                                          "rb").read() == p + b"\n")
        pm.gvtrack_create("kc", None, "kmer.count", kmer="AC")
        res["cpu read"] = cell(lambda: pm.gseq_extract(iv)[0] == seqs[n])
        res["device read"] = cell(lambda: np.asarray(pm.gseq_extract_edited(iv, device=device).cpu()).ravel().tolist()
                                  == ["ACGT".index(c) for c in seqs[n]])
        res["cpu kmer"] = cell(lambda: pm.gextract("kc", ik, iterator=ik)["kc"].tolist() == want)
        res["device kmer"] = cell(lambda: np.asarray(pm.gextract_torch("kc", ik, iterator=ik, device=device,
                                  dtype="float64")["kc"].cpu()).tolist() == want)
        write(p, [(m, s.encode()[:50] if m == n else s.encode()) for m, s in seqs.items()])
        pm.gpu_clear()
        res["shortened cpu"] = cell(lambda: pm.gseq_extract(iv))
        res["shortened device"] = cell(lambda: pm.gseq_extract_edited(iv, device=device))
        res["shortened cpu kmer"] = cell(lambda: pm.gextract("kc", iv, iterator=iv))
        res["shortened device kmer"] = cell(lambda: pm.gextract_torch("kc", iv, iterator=iv, device=device))
        os.rename(p, p + b".gone")
        pm.gpu_clear()
        res["missing cpu"] = cell(lambda: pm.gseq_extract(iv))
        res["missing device"] = cell(lambda: pm.gseq_extract_edited(iv, device=device))
        res["missing cpu kmer"] = cell(lambda: pm.gextract("kc", iv, iterator=iv))
        res["missing device kmer"] = cell(lambda: pm.gextract_torch("kc", iv, iterator=iv, device=device))
        print(json.dumps({"dir": dlab, "names": nlab, **res}))
'''


def _run(tmp_path, env_extra, device):
    env = {k: v for k, v in os.environ.items() if not k.startswith("LC_") and k not in ("PYTHONUTF8",)}
    env.update(env_extra)
    env["PYTHONPATH"] = str(Path(pm.__file__).resolve().parent.parent)
    r = subprocess.run([sys.executable, "-c", _SCRIPT, str(tmp_path), device, str(SEED)], env=env,
                       capture_output=True, timeout=600)
    assert r.returncode == 0, r.stderr.decode(errors="replace")
    return [json.loads(x) for x in r.stdout.decode(errors="replace").splitlines() if x.startswith("{")]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("loc", [x[0] for x in LOCALES])
def test_fasta_paths_and_names_under_every_locale(tmp_path, device, loc):
    env = dict(LOCALES)[loc]
    if loc != "C-ascii" and not _locale_installed(env["LC_ALL"]):
        pytest.skip(f"locale {env['LC_ALL']} is not installed")
    rows = _run(tmp_path, env, device)
    assert len(rows) == 6
    for row in rows:
        where = f"{row['dir']} dir, {row['names']} names: "
        for k in ("gsetroot", "marker", "cpu read", "device read", "cpu kmer", "device kmer"):
            assert row[k] == "ok", where + f"{k}: {row[k]}"
        for k in ("shortened cpu", "shortened device", "shortened cpu kmer", "shortened device kmer"):
            assert row[k].startswith("error: The FASTA <OUT>/"), where + f"{k}: {row[k]}"
            assert "call gsetroot again" in row[k], where + f"{k}: {row[k]}"
        for k in ("missing cpu", "missing device", "missing cpu kmer", "missing device kmer"):
            assert row[k].startswith("error: ") and "g.fa" in row[k], where + f"{k}: {row[k]}"

