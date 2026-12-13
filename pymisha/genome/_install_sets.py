"""Per-set installers for `gdb_install_intervals`.

Each installer assumes `gdb_init(groot)` has been called by the orchestrator
so `pymisha.gintervals_save` writes to the right groot. Installers do NOT
handle overwrite-vs-error themselves - the orchestrator deletes pre-existing
sets via `gintervals_rm` first when `overwrite=True`.

Translator contract: `translator: Callable[[str], str | None]`. Returns the
canonical (groot-side) chrom name, or None if the chrom can't be mapped.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from io import BytesIO

import pandas as pd

from ._gtf import _gtf_to_dataframe
from ._http import _gunzip_bytes

_DEFAULT_GENE_SETS: dict[str, str] = {
    "tss": "tss",
    "exons": "exons",
    "utr3": "utr3",
    "utr5": "utr5",
}

# Map source-specific feature names to the four canonical roles we install.
# Different backends emit different feature column conventions:
#   - Ensembl/GENCODE GTF: transcript / exon / five_prime_utr / three_prime_utr
#   - UCSC ncbiRefSeq.gtf.gz: transcript / exon / 5UTR / 3UTR
#   - NCBI RefSeq GFF3: mRNA / exon / five_prime_UTR / three_prime_UTR
# Canonical role names (`transcript`, `exon`, `five_prime_utr`, `three_prime_utr`)
# are what _install_genes splits on internally.
_FEATURE_CANONICAL: dict[str, str] = {
    "transcript": "transcript",
    "mRNA": "transcript",
    "exon": "exon",
    "five_prime_utr": "five_prime_utr",
    "five_prime_UTR": "five_prime_utr",
    "5UTR": "five_prime_utr",
    "three_prime_utr": "three_prime_utr",
    "three_prime_UTR": "three_prime_utr",
    "3UTR": "three_prime_utr",
}

_RMSK_COLUMNS = ("chrom", "start", "end", "strand", "name", "class", "family")


def _install_genes(
    gtf_bytes: bytes,
    translator: Callable[[str], str | None],
    *,
    gene_sets: dict[str, str] | None = None,
    prefix: str = "",
) -> dict[str, int]:
    """Parse a GTF and write up to 4 misha intervals sets.

    Returns dict of installed_set_name -> row_count.
    Caller must have done `gdb_init(groot)` first. Caller is responsible for
    pre-deleting set names if overwrite is desired.
    """
    import pymisha as pm
    from pymisha.intervals import _unify_intervals

    gene_sets = gene_sets if gene_sets is not None else dict(_DEFAULT_GENE_SETS)

    df = _gtf_to_dataframe(
        gtf_bytes,
        feature_filter=tuple(_FEATURE_CANONICAL.keys()),
    )

    # Canonicalize feature names so downstream splits work regardless of
    # whether the source was Ensembl/GENCODE GTF, UCSC GTF, or NCBI GFF3.
    df["feature"] = df["feature"].map(_FEATURE_CANONICAL)
    df = df[df["feature"].notna()].reset_index(drop=True)

    # Translate chroms; drop rows we can't map.
    df["chrom"] = df["chrom"].map(translator)
    df = df[df["chrom"].notna()].reset_index(drop=True)

    # Gene-name annotations (R misha 5.10.0): `name` = transcript accession,
    # `geneName` = gene symbol. R's -geneNameAsName2 uses the gene_name
    # attribute and falls back to gene_id when absent; we mirror that, leaving a
    # blank when neither is present.
    df["name"] = df["attributes"].map(lambda a: a.get("transcript_id", "") or "")
    df["geneName"] = df["attributes"].map(
        lambda a: a.get("gene_name") or a.get("gene_id") or ""
    )

    # misha strand: 1 / -1; a GTF "." (unknown) becomes 0.
    df["strand"] = df["strand"].map({"+": 1, "-": -1}).fillna(0).astype(int)

    installed: dict[str, int] = {}

    def _save(sub: pd.DataFrame, key: str) -> None:
        if key not in gene_sets:
            return
        if sub.empty:
            return
        name = f"{prefix}{gene_sets[key]}"
        # Same unification as R's gintervals.import_genes: overlapping
        # intervals merge into one, strand becomes 0 where they disagree, and
        # distinct accessions / symbols are concatenated with ";".
        cols = ["chrom", "start", "end", "strand", "name", "geneName"]
        records = [
            (c, s, e, st, [n, g])
            for c, s, e, st, n, g in sub[cols].itertuples(index=False, name=None)
        ]
        out = _unify_intervals(records, ["name", "geneName"])
        assert out is not None  # sub is non-empty
        pm.gintervals_save(out, name)
        installed[name] = len(out)

    # TSS: 1bp interval at transcript start (strand-aware). A transcript with
    # unknown strand has no defined start, so it gets no TSS.
    transcripts = df[(df["feature"] == "transcript") & (df["strand"] != 0)].copy()
    if not transcripts.empty:
        pos_mask = transcripts["strand"] == 1
        # Plus strand: start..start+1; minus: end-1..end (half-open)
        tss = transcripts.copy()
        tss.loc[pos_mask, "end"] = tss.loc[pos_mask, "start"] + 1
        tss.loc[~pos_mask, "start"] = tss.loc[~pos_mask, "end"] - 1
        _save(tss, "tss")

    _save(df[df["feature"] == "exon"], "exons")
    _save(df[df["feature"] == "five_prime_utr"], "utr5")
    _save(df[df["feature"] == "three_prime_utr"], "utr3")

    return installed


def _parse_rmsk_out(rmsk_bytes: bytes) -> pd.DataFrame:
    """Parse a RepeatMasker .out file (possibly gzipped) into a DataFrame.

    Returns the columns of R misha's .parse_rm_out: chrom, start, end,
    strand (1 for "+", -1 otherwise, "C" included), name, class and family
    (the class/family column split at the first slash; family None when
    there is no slash). Coordinates converted to half-open 0-based.
    Skips the header lines and any blank lines.
    """
    data = _gunzip_bytes(rmsk_bytes)
    rows = []
    for raw in BytesIO(data):
        line = raw.decode("utf-8", errors="replace").strip()
        if not line:
            continue
        if line.startswith(("SW", "score", "There")):
            # Header lines.
            continue
        # RepeatMasker .out is whitespace-separated, not tab-separated.
        parts = line.split()
        # Must have at least 11 columns to extract chrom, start, end, name, class.
        if len(parts) < 11:
            continue
        try:
            # 1-based positions in the .out: col 5 = chrom, col 6 = begin,
            # col 7 = end, col 9 = strand, col 10 = name, col 11 =
            # class/family. Python list indices are 4, 5, 6, 8, 9, 10.
            chrom = parts[4]
            start_1 = int(parts[5])
            end_1 = int(parts[6])
        except (ValueError, IndexError):
            continue
        cls, slash, family = parts[10].partition("/")
        rows.append((chrom, start_1 - 1, end_1, 1 if parts[8] == "+" else -1,
                     parts[9], cls, family if slash else None))
    df = pd.DataFrame(rows, columns=list(_RMSK_COLUMNS))
    return df.astype({"start": "int64", "end": "int64", "strand": "int32"})


def _install_rmsk(
    rmsk_bytes: bytes,
    translator: Callable[[str], str | None],
    *,
    prefix: str = "",
    remove: Callable[[list[str]], None] | None = None,
) -> dict[str, int]:
    """Parse a RepeatMasker .out (.gz allowed) and write `<prefix>rmsk` plus a
    subset `<prefix>rmsk_<class>` for every class of the file, as R does: the
    class in lower case, a trailing "?" written as "_qmark". Every set has
    the columns chrom, start, end, strand, name, class, family. `remove`, if
    given, is called before the sets are written with their names and the
    names earlier pymisha releases gave them (the class's case kept).

    Returns dict of installed_set_name -> row_count.
    """
    import pymisha as pm

    df = _parse_rmsk_out(rmsk_bytes)
    if df.empty:
        return {}

    df["chrom"] = df["chrom"].map(translator)
    df = df[df["chrom"].notna()].reset_index(drop=True)
    if df.empty:
        return {}

    from .._name_validation import validate_dotted_name

    sets = {f"{prefix}rmsk": df}
    old_names = []
    classes: dict[str, list[str]] = {}
    for cls, sub in df[df["class"] != ""].groupby("class", sort=True):
        suffix = re.sub(r"\?$", "_qmark", cls)
        name = f"{prefix}rmsk_{suffix.lower()}"
        classes.setdefault(name, []).append(cls)
        sets[name] = sub
        old_names.append(f"{prefix}rmsk_{suffix}")
    # every set name is checked before any set is written
    clash = {n: c for n, c in classes.items() if len(c) > 1}
    if clash:
        raise ValueError("RepeatMasker classes that differ only by case would be installed as one set: "
                         + "; ".join(f"{', '.join(c)} -> {n}" for n, c in clash.items())
                         + "; nothing was installed from the RepeatMasker file")
    for name in sets:
        try:
            validate_dotted_name(name, "interval set name")
        except ValueError as ex:
            raise ValueError(f"RepeatMasker class {classes.get(name, ['rmsk'])[0]!r}: {ex} Nothing was "
                             "installed from the RepeatMasker file") from None

    if remove is not None:
        remove(list(sets) + sorted(set(old_names) - set(sets)))
    installed: dict[str, int] = {}
    for name, sub in sets.items():
        pm.gintervals_save(sub.reset_index(drop=True), name)
        installed[name] = len(sub)
    return installed


def _install_cgi(
    cgi_bytes: bytes,
    translator: Callable[[str], str | None],
    *,
    prefix: str = "",
) -> dict[str, int]:
    """Parse UCSC cpgIslandExt.txt.gz, translate, write `<prefix>cgi`."""
    import pymisha as pm

    data = _gunzip_bytes(cgi_bytes)
    # 11 cols: bin, chrom, chromStart, chromEnd, name, ...
    df = pd.read_csv(
        BytesIO(data),
        sep="\t",
        header=None,
        usecols=[1, 2, 3],
        names=["chrom", "start", "end"],
        dtype={"chrom": str, "start": int, "end": int},
    )
    df["chrom"] = df["chrom"].map(translator)
    df = df[df["chrom"].notna()].reset_index(drop=True)
    if df.empty:
        return {}
    name = f"{prefix}cgi"
    pm.gintervals_save(df, name)
    return {name: len(df)}


def _install_cytoband(
    cytoband_bytes: bytes,
    translator: Callable[[str], str | None],
    *,
    prefix: str = "",
) -> dict[str, int]:
    """Parse UCSC cytoBandIdeo.txt.gz, translate, write `<prefix>cytoband`.

    TODO: band_name and gieStain are dropped here; preserving them would
    require writing an iattr file alongside the intervals set. Deferred
    beyond v0.1.44.
    """
    import pymisha as pm

    data = _gunzip_bytes(cytoband_bytes)
    # 5 cols: chrom, chromStart, chromEnd, name, gieStain.
    df = pd.read_csv(
        BytesIO(data),
        sep="\t",
        header=None,
        names=["chrom", "start", "end", "band_name", "stain"],
        dtype={"chrom": str, "start": int, "end": int, "band_name": str, "stain": str},
    )
    df["chrom"] = df["chrom"].map(translator)
    df = df[df["chrom"].notna()].reset_index(drop=True)
    if df.empty:
        return {}
    name = f"{prefix}cytoband"
    out = df[["chrom", "start", "end"]].copy()
    pm.gintervals_save(out, name)
    return {name: len(out)}


_BLACKLIST_URL = (
    "https://raw.githubusercontent.com/Boyle-Lab/Blacklist/master/lists/{assembly}-blacklist.v2.bed.gz"
)
_BLACKLIST_ASSEMBLIES = frozenset({"hg19", "hg38", "mm10", "dm3", "dm6", "ce10", "ce11"})


def _fetch_blacklist(recipe: dict, blacklist: str | None) -> bytes | None:
    """The bytes of the blacklist BED: the file or URL `blacklist`, else the
    Boyle-Lab list of a `ucsc` recipe's assembly, else None."""
    from pathlib import Path

    from ._http import _open_url

    if blacklist is not None:
        if "://" in blacklist:
            return _open_url(blacklist)
        return Path(blacklist).expanduser().read_bytes()
    assembly = recipe.get("assembly")
    if recipe["source"] == "ucsc" and assembly in _BLACKLIST_ASSEMBLIES:
        return _open_url(_BLACKLIST_URL.format(assembly=assembly))
    return None


def _install_blacklist(
    bed_bytes: bytes,
    translator: Callable[[str], str | None],
    name: str,
) -> dict[str, int]:
    """Parse a BED file (.gz allowed), translate, write the set `name`; a
    fourth column is kept as `type`."""
    import pymisha as pm

    df = pd.read_csv(BytesIO(_gunzip_bytes(bed_bytes)), sep="\t", header=None, comment="#", dtype={0: str})
    df = df.iloc[:, :4]
    df.columns = ["chrom", "start", "end", "type"][: df.shape[1]]
    df["chrom"] = df["chrom"].map(translator)
    df = df[df["chrom"].notna()].reset_index(drop=True)
    if df.empty:
        return {}
    pm.gintervals_save(df, name)
    return {name: len(df)}
