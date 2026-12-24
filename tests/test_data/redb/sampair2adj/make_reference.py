"""The read pairs of the frozen reference and what sampair2adj.pl makes of them: GATC.pairs.gz and GATC.adj.gz.

usage: make_reference.py <schic2 checkout>

The reads are end-to-end alignments without insertions and deletions: the script gets the 5' end of a
reverse read from the length of its sequence. They lie on the genome of make_genome.py, most of them
within 45 bp of a fragment end of ../old_scripts/GATC.frags.
"""
import gzip
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).parent
SIZES = {"chrM": 16299, "chr1": 30000, "chr2": 202, "chr3": 404, "chr4": 223, "chr5": 549,
         "chr7": 20000059, "chr10_random": 219}
READ = 30


def main():
    schic2 = os.path.abspath(sys.argv[1])
    rng = random.Random(60427)
    ends = {}
    for line in (HERE.parent / "old_scripts" / "GATC.frags").read_text().splitlines():
        _, chrom, start, end = line.split("\t")
        ends.setdefault("chr" + chrom, []).extend((int(start), int(end)))

    def side():
        chrom = rng.choice(list(SIZES))
        near = rng.random() < .8
        pos = rng.choice(ends[chrom]) + rng.randint(-45, 45) if near else rng.randint(1, SIZES[chrom])
        return chrom, min(max(pos, 1), SIZES[chrom]), rng.choice("+-")

    pairs = [(*side(), *side()) for _ in range(6000)]
    pairs += pairs[:200]
    with gzip.GzipFile(HERE / "GATC.pairs.gz", "wb", 9, mtime=0) as fh:
        fh.write(b"## pairs format v1.0\n#columns: readID chrom1 pos1 chrom2 pos2 strand1 strand2\n")
        for i, (c1, p1, s1, c2, p2, s2) in enumerate(pairs):
            fh.write(f"r{i}\t{c1}\t{p1}\t{c2}\t{p2}\t{s1}\t{s2}\n".encode())

    with tempfile.TemporaryDirectory() as tmp:
        for k in (0, 1):
            with open(f"{tmp}/{k}.sam", "w") as fh:
                for i, p in enumerate(pairs):
                    chrom, pos, strand = p[3 * k:3 * k + 3]
                    n = READ if strand == "+" else min(READ, pos)
                    start, flag = (pos, 0) if strand == "+" else (pos - n + 1, 16)
                    fh.write(f"r{i}\t{flag}\t{chrom}\t{start}\t60\t{n}M\t*\t0\t0\t{'A' * n}\t*\n")
                fh.write("last\t4\t*\t0\t0\t*\t*\t0\t0\tA\t*\n")   # the script does not read the last line
        Path(tmp, "index").write_text(f"{tmp}/0.sam\t{tmp}/1.sam\n")
        subprocess.run(["perl", f"-I{schic2}", f"{schic2}/map3c/TG3C/sampair2adj.pl", str(HERE.parent / "old_scripts"),
                        "GATC", f"{tmp}/index", f"{tmp}/adj", "naive", "F", "0"], check=True)
        header, *lines = Path(tmp, "adj").read_text().splitlines()
    lines.sort(key=lambda line: [int(x) for x in line.split("\t")])
    with gzip.GzipFile(HERE / "GATC.adj.gz", "wb", 9, mtime=0) as fh:
        fh.write("".join(f"{line}\n" for line in (header, *lines)).encode())


if __name__ == "__main__":
    main()
