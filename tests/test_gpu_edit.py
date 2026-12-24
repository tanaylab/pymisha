"""Tests of pymisha._gpu_edit: edited windows against a plain string version, against
gseq_extract and ggenome_implant, and the payload makers.

Runs on torch's CPU backend, and on CUDA when there is a GPU.
As a script: python tests/test_gpu_edit.py [--n 400]
"""

import os
import tempfile
from collections import Counter

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch") if __name__ != "__main__" else __import__("torch")

import pymisha as pm  # noqa: E402
from pymisha import _gpu_edit as G  # noqa: E402
from pymisha.windows import _in_mask  # noqa: E402

SEED = 60427
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
RC = str.maketrans("ACGTN", "TGCAN")


def apply_strings(genome, chrom, start, L, edits, anchor="left", strand=None):
    """Plain string version. edits: (row, start, end, payload string), applied in the order
    (start, end), ties in list order. anchor: a name or a list of positions."""
    out = []
    for b, (c, st) in enumerate(zip(chrom, start, strict=True)):
        eds = sorted([t[1:] for t in edits if t[0] == b], key=lambda t: t[:2])
        a = anchor[b] if not isinstance(anchor, str) else {"left": st, "right": st + L, "center": st + L // 2}[anchor]
        shift = sum((len(pay) - (e - s)) if e <= a else -max(0, a - s - len(pay)) for s, e, pay in eds if s < a)
        lo = min([st, *[s for s, _, _ in eds]]) - 2 * L - abs(shift)
        hi = max([st + L, *[e for _, e, _ in eds]]) + 2 * L + abs(shift)
        seq = genome[c]

        def ref(i, j, seq=seq):
            return "".join(seq[x] if 0 <= x < len(seq) else "N" for x in range(i, j))

        parts, cur = [], lo
        for s, e, pay in eds:
            parts += [ref(cur, s), pay]
            cur = e
        parts.append(ref(cur, hi))
        w = "".join(parts)[st + shift - lo:][:L]
        if strand is not None and strand[b]:
            w = w[::-1].translate(RC)
        out.append(w)
    return out


def rand_seq(rng, n):
    s = rng.choice(list("ACGT"), n)
    s[rng.random(n) < 0.01] = "N"
    return "".join(s)


def random_case(rng, genome, genome2, off, dev, fixed=False):
    """Random windows and edits of every kind. Returns the arguments of both versions."""
    chroms = list(genome)
    B = int(rng.integers(1, 9))
    L = int(rng.integers(5, 300))
    ci = rng.integers(0, len(chroms), B)
    st = np.array([int(rng.integers(-50, len(genome[chroms[c]]) - L + 50)) for c in ci])
    cpu, parts = [], []
    for b in range(B):
        g = genome[chroms[ci[b]]]
        pos = st[b] - 30
        for _ in range(int(rng.integers(0, 6))):
            pos += int(rng.integers(0, max(2, L // 3)))      # 0: an edit at the end of the one before
            span = int(rng.choice([0, 0, 1, 1, 3, 8, 20]))
            kind = rng.choice(["lit", "copy", "revcomp", "other"])
            s, e = pos, pos + span
            if kind == "lit":
                pay = "".join(rng.choice(list("ACGT"), span if fixed else int(rng.choice([span, span, 0, 1, 5, 12]))))
                parts.append(G.Edits.literal([b], [s], [pay], end=[e], device=dev))
            else:
                m = span if fixed or kind == "revcomp" else int(rng.integers(0, 25))
                ss = s if kind == "revcomp" else int(rng.integers(0, len(g) - m))
                rc = kind == "revcomp" or bool(rng.random() < 0.5)
                if ss < 0 or ss + m > len(g):
                    continue
                pay = (genome2 if kind == "other" else genome)[chroms[ci[b]]][ss:ss + m]
                pay = pay[::-1].translate(RC) if rc else pay
                parts.append(G.Edits.copy([b], [s], [e], [int(off[ci[b]]) + ss], [m], [rc],
                                          buf=2 if kind == "other" else 0, device=dev))
            cpu.append((b, s, e, pay))
            pos = e
    ed = G.Edits.cat(parts) if parts else None
    strand = rng.random(B) < 0.5
    anchor = str(rng.choice(["left", "right", "center", "pos"]))
    if anchor == "pos":
        anchor = [int(st[b] + rng.integers(0, L)) for b in range(B)]
    return [chroms[c] for c in ci], ci, st, L, cpu, ed, strand, anchor


@pytest.fixture(scope="module")
def genomes():
    rng = np.random.default_rng(SEED)
    genome = {c: rand_seq(rng, n) for c, n in zip(["c1", "c2", "c3"], [5000, 3000, 8000], strict=True)}
    genome2 = {c: rand_seq(rng, len(s)) for c, s in genome.items()}
    return genome, genome2


def run_random(dev, genome, genome2, n):
    rng = np.random.default_rng(SEED)
    sq, sq2 = G.Seqs.of(list(genome.values()), dev), G.Seqs.of(list(genome2.values()), dev)
    off = sq.off.cpu().numpy()
    n_edits = n_fixed = 0
    for trial in range(n):
        names, ci, st, L, cpu, ed, strand, anchor = random_case(rng, genome, genome2, off, dev, fixed=trial % 4 == 0)
        exp = apply_strings(genome, names, list(st), L, cpu, anchor, strand)
        if ed is not None and trial % 2:                     # the table in any row order
            keep_ties = torch.argsort(torch.as_tensor(rng.permutation(len(ed)), device=dev))
            same_pos = len({(b, s) for b, s, e, _ in cpu if s == e}) < sum(s == e for _, s, e, _ in cpu)
            if not same_pos:                                 # insertions at one position: order matters
                ed = ed.take(keep_ties)
        codes, ref_pos, eid = G.perturb(sq, ci, st, L, ed, anchor=anchor, strand=strand, extra=[sq2],
                                        maps=True, check=True)
        assert G.decode(codes) == exp, (trial, cpu, list(st), L, anchor, strand)
        # reference bases are the genome at ref_pos; payload bases have an edit id
        rp, cd, ei = ref_pos.cpu().numpy(), codes.cpu().numpy(), eid.cpu().numpy()
        gflat = sq.codes.cpu().numpy()
        for b in range(len(st)):
            m = rp[b] >= 0
            want = gflat[off[ci[b]] + rp[b][m]]
            assert (cd[b][m] == (np.where(want < 4, 3 - want, want) if strand[b] else want)).all()
            assert ((ei[b] >= 0) <= ~m).all()
        if ed is not None:
            n_edits += len(ed)
            if bool((ed.length == ed.end - ed.start).all()):  # both paths agree on equal-length edits
                n_fixed += 1
                c2 = G.perturb(sq, ci, st, L, ed, strand=strand, extra=[sq2], general=True, maps=True)
                for nm, u, v in zip(("codes", "ref_pos", "edit_id"), (codes, ref_pos, eid), c2, strict=True):
                    assert torch.equal(u, v), (nm, trial, cpu, list(st), L, u[u != v], v[u != v])
    return {"trials": n, "edits": n_edits, "equal_length_tables": n_fixed}


@pytest.mark.parametrize("dev", DEVICES)
def test_random_edits_vs_strings(dev, genomes):
    r = run_random(dev, *genomes, 300)
    assert r["edits"] > 1000 and r["equal_length_tables"] > 50


@pytest.mark.parametrize("dev", DEVICES)
def test_same_position(dev):
    sq = G.Seqs.of(["ACGTACGTAC"], dev)
    one = lambda ed, **kw: G.decode(G.perturb(sq, [0], [0], 10, ed, check=True, **kw))[0]  # noqa: E731
    # two insertions at one position keep the table order; an insertion comes before a replaced span
    ed = G.Edits.cat([G.Edits.literal([0], [4], "TT", end=[4], device=dev),
                      G.Edits.literal([0], [4], "GG", end=[4], device=dev)])
    assert one(ed) == "ACGTTTGGAC"
    ed = G.Edits.cat([G.Edits.delete([0], [4], [6], device=dev), G.Edits.literal([0], [4], "TT", end=[4], device=dev)])
    assert one(ed) == "ACGTTTGTAC"
    assert one(ed, anchor="right") == "ACGTTTGTAC"
    ed = G.Edits.cat([G.Edits.literal([0], [2], "AAA", device=dev), G.Edits.literal([0], [4], "C", device=dev)])
    with pytest.raises(ValueError, match="overlap"):
        one(ed)
    with pytest.raises(ValueError, match="end < start"):
        one(G.Edits.delete([0], [5], [4], device=dev))


def run_pymisha(dev):
    """Against gseq_extract (windows, strand) and ggenome_implant (equal-length literal edits)."""
    rng = np.random.default_rng(SEED)
    csz = pm.gintervals_all()
    names, sizes = list(csz["chrom"]), list(csz["end"])
    sq = G.Seqs.of(pm.gseq_extract(csz), dev)
    nw, L = 200, 500
    ci = rng.integers(0, len(names), nw)
    st = np.array([int(rng.integers(0, sizes[c] - L)) for c in ci])
    strand = rng.random(nw) < 0.5
    iv = pd.DataFrame({"chrom": [names[c] for c in ci], "start": st, "end": st + L, "strand": np.where(strand, -1, 1)})
    assert G.decode(G.perturb(sq, ci, st, L, strand=strand)) == [s.upper() for s in pm.gseq_extract(iv)]

    ci = np.sort(rng.integers(0, len(names), 60))
    pos = np.concatenate([np.sort(rng.choice(np.arange(1000, sizes[c] - 2000, 3000), int((ci == c).sum()),
                                             replace=False)) for c in range(len(names))])
    w = rng.integers(5, 30, len(ci))
    donors = ["".join(rng.choice(list("ACGT"), n)) for n in w]
    imp = pd.DataFrame({"chrom": [names[c] for c in ci], "start": pos, "end": pos + w})
    with tempfile.TemporaryDirectory() as td:
        pm.gdb_export_fasta(os.path.join(td, "ref.fa"))
        pm.ggenome_implant(imp, donors, os.path.join(td, "out.fa"), genome_fasta=os.path.join(td, "ref.fa"))
        from pymisha.genome_edit import _read_fasta_chroms
        edited = _read_fasta_chroms(os.path.join(td, "out.fa"))
    L = 300
    st = pos - rng.integers(0, L - 30, len(ci))
    exp = [edited[names[c]][s:s + L].upper() for c, s in zip(ci, st, strict=True)]
    ed = G.Edits.literal(np.arange(len(ci)), pos, donors, device=dev)
    assert G.decode(G.perturb(sq, ci, st, L, ed)) == exp
    assert G.decode(G.perturb(sq, ci, st, L, ed, general=True)) == exp
    return {"windows": nw, "implants": len(ci)}


@pytest.mark.parametrize("dev", DEVICES)
def test_vs_gseq_extract_and_ggenome_implant(dev):
    pm.gdb_init_examples()
    run_pymisha(dev)


@pytest.mark.parametrize("dev", DEVICES)
def test_resident_genome(dev):
    from pymisha import _gpu
    pm.gdb_init_examples()
    r = _gpu.Resident(device=dev, threads=1)
    sq = G.Seqs.genome(r)
    iv = pd.DataFrame({"chrom": ["chr1", "chr2"], "start": [1000, 2000], "end": [1100, 2100]})
    c, s, _ = r.intervals(iv)
    ref = [x.upper() for x in pm.gseq_extract(iv)]
    assert G.decode(G.perturb(sq, c, s, 100)) == ref
    x = G.perturb(sq, c, s, 100, G.Edits.revcomp(sq, c, [0, 1], s + 10, s + 30))
    assert G.decode(x) == [q[:10] + q[10:30][::-1].translate(RC) + q[30:] for q in ref]
    assert torch.equal(G.from_onehot(G.onehot_codes(x)), x)
    assert torch.equal(G.from_onehot(G.onehot_codes(x, channels_last=True), channels_last=True), x)


@pytest.mark.parametrize("dev", DEVICES)
def test_snv_scan_each_rows(dev):
    rng = np.random.default_rng(SEED)
    seqs = [rand_seq(rng, 200), rand_seq(rng, 200)]
    seqs[0] = seqs[0][:52] + "N" + seqs[0][53:]
    sq = G.Seqs.of(seqs, dev)
    ed, win, alt = G.Edits.snv_scan(sq, [0, 1], [50, 60], 10)
    assert len(ed) == 60 and win.tolist() == [0] * 30 + [1] * 30
    x = G.decode(G.perturb(sq, win, torch.zeros_like(win), 200, ed))
    assert len(set(x)) == 60
    for r, s in enumerate(x):
        w, p = r // 30, [50, 60][r // 30] + (r % 30) // 3
        assert [j for j in range(200) if s[j] != seqs[w][j]] == [p] and s[p] == "ACGT"[alt[r]]
    # batches of a long table
    y = sum((G.decode(G.perturb(sq, win[lo:lo + 16], torch.zeros_like(win[lo:lo + 16]), 200, ed.rows(lo, lo + 16)))
             for lo in range(0, 60, 16)), [])
    assert x == y
    # each(): one tile deleted per output row
    tiles = G.Edits.delete([0, 0, 1], [10, 20, 30], [20, 30, 40], device=dev)
    e1, src = tiles.each()
    z = G.decode(G.perturb(sq, src, torch.zeros_like(src), 100, e1))
    assert z == [seqs[0][:10] + seqs[0][20:110], seqs[0][:20] + seqs[0][30:110], seqs[1][:30] + seqs[1][40:110]]


@pytest.mark.parametrize("dev", DEVICES)
def test_pwm(dev):
    gen = torch.Generator(device=dev).manual_seed(SEED)
    prob = torch.tensor([[0.7, 0.1, 0.1, 0.1], [0.05, 0.05, 0.85, 0.05], [0.25, 0.25, 0.25, 0.25]], device=dev)
    smp = G.pwm_sample(prob, 200000, gen)
    freq = torch.stack([(smp == b).float().mean(0) for b in range(4)], 1)
    assert float((freq - prob).abs().max()) < 0.005
    assert G.pwm_consensus(prob)[:2].tolist() == [0, 2]
    sq = G.Seqs.of(["A" * 20], dev)
    x = G.decode(G.perturb(sq, [0, 0], [0, 0], 20, G.Edits.literal([0, 1], [5, 7], smp[:2])))
    assert x[0][5:8] == G.decode(smp[:1])[0] and x[1][7:10] == G.decode(smp[1:2])[0]
    y = G.decode(G.perturb(sq, [0, 0], [0, 0], 20, G.Edits.literal([0, 1], 5, G.pwm_consensus(prob)[None])))
    assert y[0] == y[1] and y[0][5:7] == "AG"


@pytest.mark.parametrize("dev", DEVICES)
def test_markov_sample(dev):
    gen = torch.Generator(device=dev).manual_seed(SEED)
    p = torch.rand(16, 4, device=dev, generator=gen) + 0.1               # order 2
    p = p / p.sum(1, keepdim=True)
    x = G.markov_sample(p.cumsum(1), torch.zeros(4000, dtype=torch.int64, device=dev), 200, gen).long()
    ctx = x[:, :-2] * 4 + x[:, 1:-1]
    n = torch.zeros(16, 4, device=dev).index_put_((ctx.reshape(-1), x[:, 2:].reshape(-1)),
                                                  torch.ones(ctx.numel(), device=dev), accumulate=True)
    assert float((n / n.sum(1, keepdim=True) - p).abs().max()) < 0.01


def kmer_counts(s, k):
    return Counter(s[i:i + k] for i in range(len(s) - k + 1))


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("k", [1, 2])
def test_shuffle(dev, k):
    rng = np.random.default_rng(SEED)
    gen = torch.Generator(device=dev).manual_seed(SEED)
    seqs = [rand_seq(rng, 400) for _ in range(6)]
    seqs[1] = seqs[1][:150] + "NN" + seqs[1][152:]
    seqs[2] = "A" * 400
    sq = G.Seqs.of(seqs, dev)
    row, chrom = [0, 0, 1, 2, 3, 4, 5], [0, 0, 1, 2, 3, 4, 5]
    s, e = np.array([10, 200, 100, 0, 50, 399, 7]), np.array([110, 390, 300, 400, 53, 400, 7])
    ed = G.Edits.shuffle(sq, chrom, row, s, e, k=k, generator=gen)
    x = G.decode(G.perturb(sq, np.arange(6), np.zeros(6, int), 400, ed, check=True))
    changed = 0
    for r, a, b in zip(row, s, e, strict=True):
        old, new = seqs[r][a:b], x[r][a:b]
        assert kmer_counts(old, k) == kmer_counts(new, k)
        assert [i for i, ch in enumerate(old) if ch == "N"] == [i for i, ch in enumerate(new) if ch == "N"]
        changed += old != new
    assert changed >= 3
    assert x[0][:10] + x[0][110:200] + x[0][390:] == seqs[0][:10] + seqs[0][110:200] + seqs[0][390:]


@pytest.mark.parametrize("dev", DEVICES)
def test_shuffle_dinuc_uniform(dev):
    """Every arrangement with the same dinucleotide counts comes up equally often."""
    gen = torch.Generator(device=dev).manual_seed(SEED)
    s = "ACGATCAGTA"
    n = 60000
    got = Counter(G.decode(G.shuffle_codes(G.Seqs.of([s], dev).codes[None].expand(n, -1), 2, gen)))

    def walks(cur, left):
        if not left:
            return {cur}
        out = set()
        for d in set(left):
            if d[0] == cur[-1]:
                rest = list(left)
                rest.remove(d)
                out |= walks(cur + d[1], rest)
        return out

    every = walks(s[0], [s[i:i + 2] for i in range(len(s) - 1)])
    assert set(got) == every and len(every) > 5
    exp = n / len(every)
    chi2 = sum((got[w] - exp) ** 2 / exp for w in every)
    assert chi2 < 3 * len(every), (chi2, len(every))


# --------------------------------------------------------------------------- public functions

def public_case(rng, names, sizes, genome):
    """Random windows of the example DB and an edits DataFrame of every kind, with the string edits."""
    B, L = int(rng.integers(1, 7)), int(rng.integers(30, 200))
    ci = rng.integers(0, len(names), B)
    st = np.array([int(rng.integers(0, sizes[c] - L)) for c in ci])
    iv = pd.DataFrame({"chrom": [names[c] for c in ci], "start": st, "end": st + L,
                       "strand": rng.choice([1, -1], B)})
    frames, cpu, shuffled = [], [], []
    for b in range(B):
        g = genome[names[ci[b]]]
        pos = st[b] + 2
        for _ in range(int(rng.integers(0, 5))):
            pos += int(rng.integers(0, L // 4))
            span = int(rng.choice([0, 1, 4, 9]))
            kind = str(rng.choice(["implant", "insert", "delete", "transplant", "revcomp", "shuffle"]))
            s, e = pos, pos + span
            if kind == "implant":
                pay = "".join(rng.choice(list("ACGT"), span))
                frames.append(pm.gseq_edit_implant(b, s, pay))
            elif kind == "insert":
                pay, e = "".join(rng.choice(list("ACGT"), int(rng.integers(1, 9)))), s
                frames.append(pm.gseq_edit_insert(b, s, pay))
            elif kind == "delete":
                pay = ""
                frames.append(pm.gseq_edit_delete(b, s, e))
            elif kind == "transplant":
                c2 = int(rng.integers(0, len(names)))
                m = int(rng.integers(0, 15))
                a2 = int(rng.integers(0, sizes[c2] - m))
                sd = int(rng.choice([1, -1]))
                pay = genome[names[c2]][a2:a2 + m]
                pay = pay[::-1].translate(RC) if sd == -1 else pay
                frames.append(pm.gseq_edit_transplant(b, s, e, pd.DataFrame(
                    {"chrom": [names[c2]], "start": [a2], "end": [a2 + m], "strand": [sd]})))
            elif kind == "revcomp":
                pay = g[s:e][::-1].translate(RC)
                frames.append(pm.gseq_edit_revcomp(b, s, e))
            else:
                pay = None                                   # filled from the output, then checked
                frames.append(pm.gseq_edit_shuffle(b, s, e, k=int(rng.choice([1, 2])), seed=SEED))
                shuffled.append(len(cpu))
            cpu.append([b, s, e, pay])
            pos = e
    ed = pd.concat(frames, ignore_index=True) if frames else None
    return iv, ed, cpu, shuffled, L


def run_public(dev, n):
    rng = np.random.default_rng(SEED)
    csz = pm.gintervals_all()
    names, sizes = list(csz["chrom"]), list(csz["end"])
    genome = {c: s.upper() for c, s in zip(names, pm.gseq_extract(csz), strict=True)}
    n_ed = 0
    for trial in range(n):
        iv, ed, cpu, shuffled, L = public_case(rng, names, sizes, genome)
        anchor = str(rng.choice(["left", "right", "center"]))
        x, ref_pos, eid = pm.gseq_extract_edited(iv, ed, anchor=anchor, maps=True, device=dev)
        strand = (iv["strand"] == -1).to_numpy()
        if shuffled:                                         # read the shuffled bases off the output
            y, _, eid2 = pm.gseq_extract_edited(iv.assign(strand=1), ed, anchor=anchor, maps=True, device=dev)
            for j in shuffled:
                b, s, e, _ = cpu[j]
                got = "".join("ACGTN"[c] for c in y[b][eid2[b] == j].tolist())
                old = genome[iv["chrom"].iloc[b]][s:e]
                k = int(ed["k"].iloc[j])
                assert len(got) <= len(old)                  # part of it can be outside the window
                if len(got) == len(old):
                    assert kmer_counts(got, k) == kmer_counts(old, k)
                    cpu[j][3] = got
                else:
                    cpu[j][3] = None
            if any(c[3] is None for c in cpu):
                continue
        exp = apply_strings(genome, list(iv["chrom"]), list(iv["start"]), L, [tuple(c) for c in cpu], anchor, strand)
        assert G.decode(x) == exp, (trial, cpu, iv, anchor)
        if ed is not None:
            n_ed += len(ed)
            ids = eid[eid >= 0].unique().tolist()
            assert all(len(cpu[j][3]) > 0 for j in ids)
            oh = pm.gseq_extract_edited(iv, ed, anchor=anchor, onehot=True, device=dev)
            assert oh.shape == (len(iv), 4, L) and torch.equal(G.from_onehot(oh), x)
    return {"trials": n, "edits": n_ed}


@pytest.mark.parametrize("dev", DEVICES)
def test_public_random(dev):
    pm.gdb_init_examples()
    assert run_public(dev, 150)["edits"] > 300


@pytest.mark.parametrize("dev", DEVICES)
def test_public_ism_and_sequences(dev):
    pm.gdb_init_examples()
    iv = pm.gintervals(["1", "2"], [1000, 3000], [1100, 3100])
    ref = [s.upper() for s in pm.gseq_extract(iv)]
    ed = pm.gseq_edit_ism(iv, 40, 60)
    assert list(ed["window"]) == [0] * 60 + [1] * 60 and list(ed["row"]) == list(range(120))
    x = G.decode(pm.gseq_extract_edited(iv.iloc[ed["window"]], ed, device=dev))
    assert len(set(x)) == 120
    for r, s in enumerate(x):
        w, p = r // 60, 40 + (r % 60) // 3
        assert [j for j in range(100) if s[j] != ref[w][j]] == [p] and s[p] == ed["seq"].iloc[r]
    # the same on sequences that are not in the genome: positions are offsets
    ed2 = pm.gseq_edit_ism(ref, 40, 60)
    assert (ed2["start"].to_numpy() == ed["start"].to_numpy() - iv["start"].to_numpy()[ed["window"]]).all()
    assert G.decode(pm.gseq_extract_edited([ref[w] for w in ed2["window"]], ed2, device=dev)) == x
    codes = pm.gseq_extract_edited(ref, device=dev)
    assert G.decode(pm.gseq_extract_edited(codes.cpu().numpy(), device=dev)) == ref
    assert len(pm.gseq_edit_ism(ref)) == 2 * 100 * 3


@pytest.mark.parametrize("dev", DEVICES)
def test_public_errors(dev):
    pm.gdb_init_examples()
    iv = pm.gintervals(1, [1000, 3000], [1100, 3100])
    with pytest.raises(ValueError, match="overlap"):
        pm.gseq_extract_edited(iv, pd.concat([pm.gseq_edit_implant(0, 1010, "ACGT"),
                                              pm.gseq_edit_delete(0, 1012, 1020)]), device=dev)
    with pytest.raises(ValueError, match="rows"):
        pm.gseq_extract_edited(iv, pm.gseq_edit_implant(2, 1010, "A"), device=dev)
    with pytest.raises(ValueError, match="one length"):
        pm.gseq_extract_edited(pm.gintervals(1, [0, 10], [100, 120]), device=dev)
    with pytest.raises(ValueError, match="source"):
        pm.gseq_extract_edited(iv, pm.gseq_edit_transplant(0, 1010, 1020, pm.gintervals(1, 0, 10).assign(chrom="zz")),
                               device=dev)
    with pytest.raises(ValueError, match="sequences for"):
        pm.gseq_edit_implant([0, 1], 5, ["A"])
    with pytest.raises(ValueError, match="transplants need"):
        pm.gseq_extract_edited(["ACGTACGT"], pm.gseq_edit_transplant(0, 1, 2, pm.gintervals(1, 0, 10)), device=dev)


def test_pwm_sample_and_gsynth_device():
    pm.gdb_init_examples()
    p = np.array([[0.7, 0.1, 0.1, 0.1], [0.05, 0.05, 0.85, 0.05], [1, 1, 1, 1]])
    s = pm.gseq_pwm_sample(p, 100000, seed=SEED)
    f = np.array([[sum(x[j] == b for x in s) for b in "ACGT"] for j in range(3)]) / len(s)
    assert np.abs(f - p / p.sum(1, keepdims=True)).max() < 0.006
    assert s[:5] == pm.gseq_pwm_sample(p, 5, seed=SEED)
    model = pm.gsynth_train()
    iv = pm.gintervals(["1", "2"], [0, 5000], [800, 5800])
    x = pm.gsynth_sample(model, intervals=iv, seed=SEED, device="cpu")      # sampled with torch
    assert x.shape == (2, 800) and torch.equal(x, pm.gsynth_sample(model, intervals=iv, seed=SEED, device="cpu"))
    with pytest.raises(ValueError, match="one length"):
        pm.gsynth_sample(model, intervals=pm.gintervals(1, [0, 10], [100, 120]), device="cpu")


@pytest.mark.parametrize("dev", DEVICES)
def test_strand_labels(dev):
    """A strand column of "+"/"-" is read as gseq_extract reads it, for windows and transplant sources."""
    pm.gdb_init_examples()
    iv = pm.gintervals(["1", "2"], [1000, 3000], [1020, 3020]).assign(strand=["-", "+"])
    assert G.decode(pm.gseq_extract_edited(iv, device=dev)) == [s.upper() for s in pm.gseq_extract(iv)]
    src = pm.gintervals("2", 5000, 5008).assign(strand="-")
    x = G.decode(pm.gseq_extract_edited(iv.iloc[[1]], pm.gseq_edit_transplant(0, 3004, 3012, src), device=dev))[0]
    assert x[4:12] == pm.gseq_extract(src)[0].upper()
    with pytest.raises(Exception, match="strand"):           # the error gseq_extract raises
        pm.gseq_extract_edited(iv.assign(strand="x"), device=dev)


def test_many_rows_length_change():
    """More than 2**21 output rows with insertions: every edit lands on its own row."""
    B = 2**21 + 5
    win = np.tile(np.arange(4, dtype=np.uint8), (B, 1))                  # ACGT
    ed = pm.gseq_edit_insert([0, 1, B - 2, B - 1], [1, 2, 1, 2], ["G", "T", "G", "T"])
    x = pm.gseq_extract_edited(win, ed, device="cpu")
    assert G.decode(x[[0, 1, 2, B - 3, B - 2, B - 1]]) == ["AGCG", "ACTG", "ACGT", "ACGT", "AGCG", "ACTG"]
    assert int((x != torch.as_tensor(win)).any(1).sum()) == 4


@pytest.mark.parametrize("dev", DEVICES)
def test_public_arguments(dev):
    pm.gdb_init_examples()
    iv = pm.gintervals(1, [1000, 3000], [1020, 3020])
    ref = [s.upper() for s in pm.gseq_extract(iv)]
    ins = pm.gseq_edit_insert([0, 1], [1010, 3010], "ACGT")
    # anchor: a name, one position for all rows, or one per row
    with pytest.raises(ValueError, match="anchor"):
        pm.gseq_extract_edited(iv, ins, anchor="middle", device=dev)
    with pytest.raises(ValueError, match="anchor"):
        pm.gseq_extract_edited(iv, ins, anchor=[1010, 3010, 5], device=dev)
    with pytest.raises(ValueError, match="anchor"):
        pm.gseq_extract_edited(iv, anchor="middle", device=dev)
    a = pm.gseq_extract_edited(iv.iloc[[0]], ins.iloc[[0]], anchor=1020, device=dev)
    assert torch.equal(a, pm.gseq_extract_edited(iv.iloc[[0]], ins.iloc[[0]], anchor="right", device=dev))
    # unknown chromosome, windows outside the chromosome
    with pytest.raises(ValueError, match="chrZ"):
        pm.gseq_extract_edited(iv.assign(chrom="chrZ"), device=dev)
    size = int(pm.gintervals_all()["end"].iloc[0])
    for bad in (pd.DataFrame({"chrom": "chr1", "start": [-5], "end": [15]}),
                pd.DataFrame({"chrom": "chr1", "start": [size - 10], "end": [size + 10]})):
        with pytest.raises(ValueError, match="chromosome"):
            pm.gseq_extract_edited(bad, device=dev)
    # a bare string is one sequence; an array of strings is strings; codes for the scan
    assert G.decode(pm.gseq_extract_edited("ACGTAC", device=dev)) == ["ACGTAC"]
    assert G.decode(pm.gseq_extract_edited(np.array(ref), device=dev)) == ref
    assert G.decode(pm.gseq_extract_edited(np.array(ref, dtype=object), device=dev)) == ref
    e1 = pm.gseq_edit_ism("ACGTAC")
    assert len(e1) == 18 and set(e1["window"]) == {0}
    codes = pm.gseq_extract_edited(ref, device=dev).cpu().numpy()
    assert pm.gseq_edit_ism(codes, 5, 9).equals(pm.gseq_edit_ism(ref, 5, 9))
    assert pm.gseq_edit_ism(np.array(ref), 5, 9).equals(pm.gseq_edit_ism(ref, 5, 9))


@pytest.mark.parametrize("codes", [np.array([[0.9, 1.9, 2.2, 3.7]]), np.array([[0.0, 1.0]]), np.array([[True, False]])])
def test_ism_refuses_codes_that_are_not_integers(codes):
    # truncated before: 0.9 read as A
    with pytest.raises(ValueError, match="codes must be integers"):
        pm.gseq_edit_ism(codes)
    with pytest.raises(ValueError, match="codes must be integers"):
        pm.gseq_edit_ism(torch.as_tensor(codes))


@pytest.mark.parametrize("dev", DEVICES)
def test_edit_across_the_anchor(dev):
    """A deletion across the window's right end with anchor="right": only the deleted bases left
    of the anchor move the sequence, so the bases before the deletion stay in the window."""
    pm.gdb_init_examples()
    iv = pm.gintervals(1, 1000, 1020)
    g = pm.gseq_extract(pm.gintervals(1, 900, 1100))[0].upper()
    ed = pm.gseq_edit_delete(0, 1015, 1025)
    x, rp, _ = pm.gseq_extract_edited(iv, ed, anchor="right", maps=True, device=dev)
    assert rp[0].tolist() == list(range(995, 1015)) and G.decode(x)[0] == g[95:115]
    x, rp, _ = pm.gseq_extract_edited(iv, ed, anchor="left", maps=True, device=dev)
    assert rp[0].tolist() == list(range(1000, 1015)) + list(range(1025, 1030))
    # a replacement of equal length across the anchor moves nothing
    x = pm.gseq_extract_edited(iv, pm.gseq_edit_implant(0, 1015, "A" * 10), anchor="right", device=dev)
    assert G.decode(x)[0] == g[100:115] + "AAAAA"


def test_gsynth_device_checks_lengths_first(monkeypatch):
    pm.gdb_init_examples()
    model = pm.gsynth_train()
    from pymisha import gsynth
    monkeypatch.setattr(gsynth._pymisha, "pm_gsynth_sample", lambda *a, **k: pytest.fail("sampled before the check"))
    with pytest.raises(ValueError, match="one length"):
        pm.gsynth_sample(model, device="cpu")                # all chromosomes: different lengths


def test_imports_without_torch():
    import subprocess
    import sys
    code = ("import sys; sys.modules['torch'] = None; import pymisha as pm; "
            "pm.gseq_edit_implant(0, 5, 'ACGT'); pm.gseq_pwm_sample([[1, 0, 0, 0]], 2); print('ok')")
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout.strip() == "ok"


if __name__ == "__main__":
    import argparse
    import json

    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    pm.gdb_init_examples()
    rng0 = np.random.default_rng(SEED)
    gen0 = {c: rand_seq(rng0, n) for c, n in zip(["c1", "c2", "c3"], [5000, 3000, 8000], strict=True)}
    gen1 = {c: rand_seq(rng0, len(s)) for c, s in gen0.items()}
    res = {}
    for dev in DEVICES:
        res[dev] = {"random": run_random(dev, gen0, gen1, a.n), "pymisha": run_pymisha(dev)}
        for k in (1, 2):
            test_shuffle(dev, k)
        test_same_position(dev)
        test_snv_scan_each_rows(dev)
        test_pwm(dev)
        test_markov_sample(dev)
        test_shuffle_dinuc_uniform(dev)
        test_resident_genome(dev)
        res[dev]["public"] = run_public(dev, 150)
        test_public_ism_and_sequences(dev)
        test_public_errors(dev)
        test_strand_labels(dev)
        test_public_arguments(dev)
        test_edit_across_the_anchor(dev)
        res[dev]["other"] = "ok"
        print(dev, res[dev], flush=True)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)


@pytest.mark.parametrize("dev", DEVICES)
def test_pad_windows_past_chromosome_ends(dev):
    pm.gdb_init_examples()
    size = int(pm.gintervals_all().set_index("chrom").loc["chr1", "end"])
    iv = pd.DataFrame({"chrom": ["chr1", "chr1"], "start": [-30, size - 70], "end": [70, size + 30]})
    with pytest.raises(ValueError, match="pad=True"):
        pm.gseq_extract_edited(iv, device=dev)
    x, ref_pos, _ = pm.gseq_extract_edited(iv, pad=True, maps=True, device=dev)
    ref = torch.from_numpy(pm.gseq_onehot(iv, pad=True)).float()
    assert torch.equal(pm.gseq_extract_edited(iv, pad=True, onehot=True, device=dev).cpu(), ref)
    assert (x[0, :30] == 4).all() and (x[1, 70:] == 4).all()
    assert (ref_pos[0, :30] == -1).all() and ref_pos[0, 30].item() == 0
    # an edit inside the chromosome, in a padded window
    ed = pm.gseq_edit_implant([0, 1], [10, size - 20], "ACGT")
    y = pm.gseq_extract_edited(iv, ed, pad=True, device=dev).cpu()
    want = x.cpu().clone()
    want[0, 40:44] = torch.tensor([0, 1, 2, 3], dtype=torch.uint8)
    want[1, 50:54] = torch.tensor([0, 1, 2, 3], dtype=torch.uint8)
    assert torch.equal(y, want)


@pytest.mark.parametrize("dev", DEVICES)
def test_mask_reads_genome_bases_as_n(dev):
    pm.gdb_init_examples()
    iv = pm.gintervals(["chr1", "chr1", "chr2"], [1000, 1000, 500], [1100, 1100, 600])
    # unsorted, nested and overlapping intervals; one on a chromosome without windows
    mask = pd.DataFrame({"chrom": ["chr1", "chr1", "chr1", "chr2", "chrX"],
                         "start": [1030, 1010, 1080, 550, 0], "end": [1035, 1040, 1090, 560, 50]})

    def masked(ref_pos, chroms):
        p = ref_pos.cpu().numpy()
        c = np.broadcast_to(np.asarray(chroms)[:, None], p.shape)
        return torch.from_numpy(_in_mask(mask, c, p) & (p >= 0))

    chroms = iv["chrom"].to_numpy()
    x, ref_pos, _ = pm.gseq_extract_edited(iv, maps=True, device=dev)
    y = pm.gseq_extract_edited(iv, mask=mask, device=dev)
    hit = masked(ref_pos, chroms)
    assert hit.sum() == 2 * 40 + 10 and torch.equal(y.cpu(), torch.where(hit, 4, x.cpu()))
    assert torch.equal(pm.gseq_extract_edited(iv, mask=mask.iloc[:0], device=dev), x)

    # every edit kind: what comes from the genome is masked, what you give is not
    src = pd.DataFrame({"chrom": ["chr1"], "start": [1025], "end": [1045], "strand": [1]})
    ed = pd.concat([pm.gseq_edit_implant(0, 1012, "ACGT"),          # inside the mask: kept
                    pm.gseq_edit_transplant(1, 1050, 1070, src),    # source half masked
                    pm.gseq_edit_revcomp(2, 540, 570),              # span across the chr2 mask
                    pm.gseq_edit_shuffle(0, 1080, 1090, k=1, seed=SEED),  # all masked
                    pm.gseq_edit_insert(1, 1095, "TT")])            # length change: general path
    z = pm.gseq_extract_edited(iv, ed, mask=mask, device=dev).cpu()
    assert z[0, 12:16].tolist() == [0, 1, 2, 3]
    assert (z[0, 10:12] == 4).all() and (z[0, 16:40] == 4).all()
    assert (z[0, 80:90] == 4).all()
    plain = pm.gseq_extract_edited(iv, ed, device=dev).cpu()
    assert (z[1, 50:65] == 4).all() and torch.equal(z[1, 65:70], plain[1, 65:70])
    assert (z[2, 50:60] == 4).all() and torch.equal(z[2, 40:50], plain[2, 40:50])

    # ISM: substitutions at masked positions do not depend on the hidden base
    sm = pm.gseq_edit_ism(iv.iloc[[0]], 5, 15, mask=mask)
    assert sm["seq"].tolist()[15:] == list("ACG") * 5
    assert sm["seq"].tolist()[:15] == pm.gseq_edit_ism(iv.iloc[[0]], 5, 15)["seq"].tolist()[:15]

    with pytest.raises(ValueError, match="intervals of the genome"):
        pm.gseq_extract_edited(["ACGT"], mask=mask, device=dev)
    with pytest.raises(ValueError, match="not in the genome"):
        pm.gseq_extract_edited(iv, mask=pd.DataFrame({"chrom": ["chrQ"], "start": [0], "end": [1]}), device=dev)


@pytest.mark.parametrize("dev", DEVICES)
def test_codes_other_than_acgt_read_as_n(dev):
    """Windows, ISM windows and literal payloads given as codes: a value other than 0 to 3 is N."""
    given = np.array([[0, 1, 7, 3, -1, 256, 2]])
    x = pm.gseq_extract_edited(given, device=dev)
    assert x.tolist() == [[0, 1, 4, 3, 4, 4, 2]]
    assert torch.equal(pm.gseq_extract_edited(torch.as_tensor(given, device=dev), device=dev), x)
    hot = pm.gseq_extract_edited(given, onehot=True, device=dev)
    assert hot[0].sum(0).tolist() == [1, 1, 0, 1, 0, 0, 1]
    pd.testing.assert_frame_equal(pm.gseq_edit_ism(given), pm.gseq_edit_ism(["ACNTNNG"]))
    ed = G.Edits.literal(torch.tensor([0], device=dev), torch.tensor([1], device=dev),
                         torch.tensor([[9, -3, 2]], device=dev))
    assert ed.payload.tolist() == [4, 4, 2]
