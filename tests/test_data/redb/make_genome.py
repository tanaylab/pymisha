"""The genome and mappability of the frozen reference. usage: make_genome.py <tgdb> <out dir>"""
import gzip
import random
import sys


def fasta(path):
    with open(path) as fh:
        fh.readline()
        return fh.read().replace("\n", "")


def rand(rng, n, alphabet="ACGT"):
    s = "".join(rng.choices(alphabet, k=n))
    return s.replace("GATC", "GAAC").replace("AAGCTT", "AAGGTT")


def main():
    tgdb, out = sys.argv[1:]
    rng = random.Random(60427)
    hg19 = fasta(f"{tgdb}/hg19/seq/chr21.fa")
    genome = {
        "chrM": fasta(f"{tgdb}/mm10/seq/chrM.fa"),
        # both cases
        "chr1": hg19[30_000_000:30_030_000],
        # GATC at base 0, AAGCTT at base 1 of what follows; a fragment of N only; lower case site; two
        # sites in a row; a site at the last base
        "chr2": ("GATC" + rand(rng, 50) + "GATC" + "N" * 60 + "GATCGATC" + "aagctt" + rand(rng, 30)
                 + "gatcAAGCTTAAGCTT" + rand(rng, 20) + "GATC"),
        "chr3": "AGATCT" + rand(rng, 40) + "GATC" + rand(rng, 300) + "GATC" + rand(rng, 33) + "AAGCTT" + rand(rng, 11),
        "chr4": "TAAGCTTA" + rand(rng, 100) + "AAGCTT" + rand(rng, 100) + "gAtC" + rand(rng, 5),
        "chr5": "AAGCTT" + rand(rng, 25) + "AAGCTT" + rand(rng, 500) + "GATC" + rand(rng, 8),
        "chr6": rand(rng, 700),     # no site
        # a fragment of 10 Mb is not written and one of a base less is, for both enzymes
        "chr7": (rand(rng, 30) + "GATCAAGCTT" + "N" * (10_000_000 - 10) + "GATCAAGCTT" + "N" * (10_000_000 - 11)
                 + "GATCAAGCTT" + rand(rng, 20)),
        "chr10_random": (rand(rng, 77) + "GATC" + rand(rng, 100, "ACGTRYK") + "GATC" + rand(rng, 20)
                         + "AAGCTT" + "CC" + "AAGCTT"),
    }
    with gzip.GzipFile(f"{out}/genome.fa.gz", "wb", 9, mtime=0) as fh:
        for chrom, seq in genome.items():
            lines = "\n".join(seq[i:i + 50] for i in range(0, len(seq), 50))
            fh.write(f">{chrom}\n{lines}\n".encode())
    # a mappability of 0 to 5 per 10 bp, with stretches of 200 bp without a value
    with gzip.GzipFile(f"{out}/mapab.bedgraph.gz", "wb", 9, mtime=0) as fh:
        for chrom, seq in genome.items():
            for start in range(0, min(len(seq), 60_000), 10):
                if rng.random() > .3 and (chrom in ("chr2", "chr5") or (start // 200) % 4):
                    fh.write(f"{chrom}\t{start}\t{min(start + 10, len(seq))}\t{rng.randint(0, 5)}\n".encode())


if __name__ == "__main__":
    main()
