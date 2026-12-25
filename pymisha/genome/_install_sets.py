"""Per-set installers for `gdb_install_intervals`.

Each installer assumes `gdb_init(groot)` has been called by the orchestrator
so `pymisha.gintervals_save` writes to the right groot. The installers
parse the source file first and then save its sets with `_save_sets`, so that a
file that cannot be read leaves the sets of an earlier install in place.

Translator contract: `translator: Callable[[str], str | None]`. Returns the
canonical (groot-side) chrom name, or None if the chrom can't be mapped.
"""
from __future__ import annotations

import csv
import math
import os
import re
from collections.abc import Callable, Iterable
from io import BytesIO
from pathlib import Path

import pandas as pd

from .._log import get_logger
from ._gtf import _gtf_to_dataframe, _iter_gtf_rows
from ._http import _gunzip_bytes

_logger = get_logger(__name__)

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


def _remove_sets(names: Iterable[str]) -> None:
    import pymisha as pm

    for name in names:
        try:
            if pm.gintervals_exists(name):
                pm.gintervals_rm(name)
        except (pm.error, OSError, RuntimeError, ValueError):
            # Best-effort: the new sets are installed all the same, so say that the old one stays.
            _logger.warning("could not remove the interval set %r of an earlier install", name, exc_info=True)


def _rename_set(name: str, new: str) -> None:
    """Rename an interval set to a name that differs only by case, where the two are one file."""
    import _pymisha

    import pymisha as pm

    path = Path(pm.gintervals_path(name))
    target = path.with_name(new.rpartition(".")[2] + path.suffix)
    os.rename(path, target)
    if path.with_suffix(".iattr").exists():     # beside a small set; a big one holds its own
        os.rename(path.with_suffix(".iattr"), target.with_suffix(".iattr"))
    _pymisha.pm_interv_unregister(name)
    _pymisha.pm_interv_register(new)


def _save_sets(sets: dict[str, pd.DataFrame], *, old: Iterable[str] = (), overwrite: bool = False) -> dict[str, int]:
    """Save the sets, by name, and return their row counts. With `overwrite`, a set that exists is
    replaced, in one step, by the new one, and those of the names `old` that are not among `sets`
    are removed once the new ones are saved."""
    import pymisha as pm
    from pymisha import intervals as _intervals
    from pymisha.intervals_attr import _iattr_path

    listed = set(pm.gintervals_ls()) if overwrite else set()
    old = [name for name in old if name in listed and name not in sets]
    # where the file system ignores case (macOS), rmsk_LINE is the file rmsk_line is saved to: it gets
    # the new name first, and is there until the new set replaces it
    new_names = {name.lower(): name for name in sets}
    for name in tuple(old):
        new = new_names.get(name.lower())
        if new is not None and new not in listed and pm.gintervals_exists(new):
            _rename_set(name, new)
            old.remove(name)
    for name, df in sets.items():
        if overwrite and pm.gintervals_exists(name):
            _intervals._replace_intervals_set(df, name)
            _iattr_path(name).unlink(missing_ok=True)   # the attributes of the old set
        else:
            pm.gintervals_save(df, name)
    _remove_sets(old)
    return {name: len(df) for name, df in sets.items()}


_RMSK_COLUMNS = ("chrom", "start", "end", "strand", "name", "class", "family")


def _install_genes(
    gtf_bytes: bytes,
    translator: Callable[[str], str | None],
    *,
    gene_sets: dict[str, str] | None = None,
    prefix: str = "",
    overwrite: bool = False,
) -> dict[str, int]:
    """Parse a GTF and write up to 4 misha intervals sets.

    Returns dict of installed_set_name -> row_count.
    Caller must have done `gdb_init(groot)` first.
    """
    from pymisha.intervals import _unify_intervals

    gene_sets = gene_sets if gene_sets is not None else dict(_DEFAULT_GENE_SETS)

    df = _gtf_to_dataframe(
        gtf_bytes,
        feature_filter=tuple(_FEATURE_CANONICAL.keys()),
    )
    if df.empty and next(_iter_gtf_rows(gtf_bytes), None) is None and any(
            line.strip() and not line.startswith(b"#") for line in _gunzip_bytes(gtf_bytes).splitlines()):
        raise ValueError("The genes file has no GTF or GFF3 line; no gene set was installed")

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

    sets: dict[str, pd.DataFrame] = {}

    def _unify(sub: pd.DataFrame, key: str) -> None:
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
        sets[name] = out

    # TSS: 1bp interval at transcript start (strand-aware). A transcript with
    # unknown strand has no defined start, so it gets no TSS.
    transcripts = df[(df["feature"] == "transcript") & (df["strand"] != 0)].copy()
    if not transcripts.empty:
        pos_mask = transcripts["strand"] == 1
        # Plus strand: start..start+1; minus: end-1..end (half-open)
        tss = transcripts.copy()
        tss.loc[pos_mask, "end"] = tss.loc[pos_mask, "start"] + 1
        tss.loc[~pos_mask, "start"] = tss.loc[~pos_mask, "end"] - 1
        _unify(tss, "tss")

    _unify(df[df["feature"] == "exon"], "exons")
    _unify(df[df["feature"] == "five_prime_utr"], "utr5")
    _unify(df[df["feature"] == "three_prime_utr"], "utr3")

    return _save_sets(sets, old=[f"{prefix}{v}" for v in gene_sets.values()], overwrite=overwrite)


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
    other = False   # whether there is a line that is neither blank, a header nor a row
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
            other = True
            continue
        try:
            # 1-based positions in the .out: col 5 = chrom, col 6 = begin,
            # col 7 = end, col 9 = strand, col 10 = name, col 11 =
            # class/family. Python list indices are 4, 5, 6, 8, 9, 10.
            chrom = parts[4]
            start_1 = int(parts[5])
            end_1 = int(parts[6])
        except (ValueError, IndexError):
            other = True
            continue
        cls, slash, family = parts[10].partition("/")
        rows.append((chrom, start_1 - 1, end_1, 1 if parts[8] == "+" else -1,
                     parts[9], cls, family if slash else None))
    if other and not rows:
        raise ValueError("The RepeatMasker file has no RepeatMasker line; nothing was installed from it")
    df = pd.DataFrame(rows, columns=list(_RMSK_COLUMNS))
    return df.astype({"start": "int64", "end": "int64", "strand": "int32"})


def _rmsk_class_suffix(cls: str) -> str:
    """The class in the name of its set, before it is put in lower case."""
    return re.sub(r"\?$", "_qmark", cls)


def _installed_class_sets(prefix: str) -> list[str]:
    """The `<prefix>rmsk_<class>` sets of the database that an earlier install wrote: those whose
    rows are all of the class of the name (the class in lower case, or, by earlier pymisha releases,
    in its own). Another set named rmsk_... is the user's."""
    import pymisha as pm

    start = f"{prefix}rmsk_"
    found = []
    for name in pm.gintervals_ls():
        if not name.startswith(start):
            continue
        try:
            rows = pm.gintervals_load(name)
        except (pm.error, OSError, RuntimeError, ValueError):
            _logger.warning("could not read the interval set %r, which is left in place", name, exc_info=True)
            continue
        if rows is None or not {"strand", "name", "class", "family"} <= set(rows.columns):
            continue
        classes = rows["class"].dropna().unique()
        if len(classes) == 1 and rows["class"].notna().all():
            suffix = _rmsk_class_suffix(str(classes[0]))
            if name[len(start):] in (suffix, suffix.lower()):
                found.append(name)
    return found


def _install_rmsk(
    rmsk_bytes: bytes,
    translator: Callable[[str], str | None],
    *,
    prefix: str = "",
    overwrite: bool = False,
) -> dict[str, int]:
    """Parse a RepeatMasker .out (.gz allowed) and write `<prefix>rmsk` plus a
    subset `<prefix>rmsk_<class>` for every class of the file, as R does: the
    class in lower case, a trailing "?" written as "_qmark". Every set has
    the columns chrom, start, end, strand, name, class, family. With
    `overwrite` they replace those of an earlier install, and its sets of the
    names earlier pymisha releases gave them (the class's case kept) and of the
    classes the file no longer has (_installed_class_sets) are removed; of a file
    that leaves no row, `<prefix>rmsk` and all its classes.

    Returns dict of installed_set_name -> row_count.
    """
    df = _parse_rmsk_out(rmsk_bytes)
    df["chrom"] = df["chrom"].map(translator)
    df = df[df["chrom"].notna()].reset_index(drop=True)
    if df.empty:
        return _save_sets({}, old=[f"{prefix}rmsk", *_installed_class_sets(prefix)] if overwrite else [],
                          overwrite=overwrite)

    from .._name_validation import validate_dotted_name

    sets = {f"{prefix}rmsk": df}
    old_names = []
    classes: dict[str, list[str]] = {}
    for cls, sub in df[df["class"] != ""].groupby("class", sort=True):
        suffix = _rmsk_class_suffix(cls)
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

    old = sorted({*old_names, *_installed_class_sets(prefix)}) if overwrite else []
    return _save_sets({name: sub.reset_index(drop=True) for name, sub in sets.items()}, old=old, overwrite=overwrite)


def _install_cgi(
    cgi_bytes: bytes,
    translator: Callable[[str], str | None],
    *,
    prefix: str = "",
    overwrite: bool = False,
) -> dict[str, int]:
    """Parse UCSC cpgIslandExt.txt.gz, translate, write `<prefix>cgi`, with the columns R's
    .parse_ucsc_cpg_island keeps after the coordinates: name, length, cpgNum, perCpg, perGc
    and obsExp."""
    data = _gunzip_bytes(cgi_bytes)
    cols = ["bin", "chrom", "start", "end", "name", "length", "cpgNum", "gcNum", "perCpg", "perGc", "obsExp"]
    df = pd.read_csv(
        BytesIO(data),
        sep="\t",
        header=None,
        names=cols,
        usecols=[c for c in cols if c not in ("bin", "gcNum")],
        dtype={"chrom": str, "start": int, "end": int, "name": str},
        quoting=csv.QUOTE_NONE,
        na_values={c: [""] for c in cols[5:]},
        keep_default_na=False,
    )
    df["chrom"] = df["chrom"].map(translator)
    df = df[df["chrom"].notna()].reset_index(drop=True)
    name = f"{prefix}cgi"
    return _save_sets({} if df.empty else {name: df}, old=[name], overwrite=overwrite)


def _install_cytoband(
    cytoband_bytes: bytes,
    translator: Callable[[str], str | None],
    *,
    prefix: str = "",
    overwrite: bool = False,
) -> dict[str, int]:
    """Parse UCSC cytoBandIdeo.txt.gz, translate, write `<prefix>cytoband` with R's columns
    name (the band) and stain (gieStain) after the coordinates."""
    data = _gunzip_bytes(cytoband_bytes)
    # 5 cols: chrom, chromStart, chromEnd, name, gieStain.
    df = pd.read_csv(
        BytesIO(data),
        sep="\t",
        header=None,
        names=["chrom", "start", "end", "name", "stain"],
        dtype={"chrom": str, "start": int, "end": int, "name": str, "stain": str},
        quoting=csv.QUOTE_NONE,
        keep_default_na=False,
    )
    df["chrom"] = df["chrom"].map(translator)
    df = df[df["chrom"].notna()].reset_index(drop=True)
    name = f"{prefix}cytoband"
    return _save_sets({} if df.empty else {name: df}, old=[name], overwrite=overwrite)


_BLACKLIST_URL = (
    "https://raw.githubusercontent.com/Boyle-Lab/Blacklist/master/lists/{assembly}-blacklist.v2.bed.gz"
)
_BLACKLIST_ASSEMBLIES = frozenset({"hg19", "hg38", "mm10", "dm3", "dm6", "ce10", "ce11"})


def _fetch_blacklist(recipe: dict, blacklist: str | None) -> tuple[bytes, str] | None:
    """The bytes of the blacklist BED and the file or URL they were read from: the file
    or URL `blacklist`, else the Boyle-Lab list of a `ucsc` recipe's assembly, else None."""
    from pathlib import Path

    from ._http import _open_url

    if blacklist is not None:
        if "://" in blacklist:
            return _open_url(blacklist), blacklist
        path = Path(blacklist).expanduser()
        return path.read_bytes(), str(path)
    assembly = recipe.get("assembly")
    if recipe["source"] == "ucsc" and assembly in _BLACKLIST_ASSEMBLIES:
        url = _BLACKLIST_URL.format(assembly=assembly)
        return _open_url(url), url
    return None


def _bed_coord(field: str | None) -> float:
    """A BED coordinate as R's as.numeric reads it, NaN when it is not a number."""
    if field is None or "_" in field:   # float() reads "1_000", R does not
        return math.nan
    try:
        return float(field)
    except ValueError:
        return math.nan


def _parse_blacklist_bed(bed_bytes: bytes, file: str) -> pd.DataFrame:
    """A BED file (gzip allowed) as chrom, start, end and, with a fourth column, type (R's
    .parse_blacklist_bed). Empty lines, "#" comments, track and browser lines and a header
    line (a first line whose start and end are not numbers, followed by a line whose are) are
    skipped; any other line whose start or end is not a finite number, whose start is
    negative, or whose end is before its start, is an error. *file* names the file in the
    errors."""
    text = _gunzip_bytes(bed_bytes).decode("utf-8", errors="backslashreplace")
    lines = [
        (no, line) for no, line in enumerate(re.split(r"\r\n|\r|\n", text), 1)
        if line.strip() and not line.startswith("#") and not re.match(r"(track|browser)([ \t]|$)", line)
    ]
    fields = [line.split("\t") for _, line in lines]
    start = [_bed_coord(f[1] if len(f) > 1 else None) for f in fields]
    end = [_bed_coord(f[2] if len(f) > 2 else None) for f in fields]
    if (len(fields) > 1 and math.isnan(start[0]) and math.isnan(end[0])
            and not math.isnan(start[1]) and not math.isnan(end[1])):
        del lines[0], fields[0], start[0], end[0]
    for (no, line), s, e in zip(lines, start, end, strict=True):
        if not (math.isfinite(s) and math.isfinite(e)) or s < 0 or e < s:
            raise ValueError(f"Line {no} of the blacklist {file} is not a BED line (chrom, start, end separated "
                             f"by tabs): {line}")
    if not fields:
        raise ValueError(f"The blacklist {file} has no intervals")
    df = pd.DataFrame({"chrom": [f[0] for f in fields], "start": start, "end": end})
    for col in ("start", "end"):
        if ((df[col] % 1 == 0) & (df[col] < 2**63)).all():
            df[col] = df[col].astype("int64")
    if any(len(f) >= 4 for f in fields):
        df["type"] = [f[3] if len(f) >= 4 else "" for f in fields]
    return df


def _blacklist_rows(
    df: pd.DataFrame,
    translator: Callable[[str], str | None],
    file: str,
    name: str,
    db_chroms: list[str],
) -> pd.DataFrame:
    """The rows of the blacklist BED *df* (read from *file*) with their chromosomes named
    as in the database; rows on a contig the genome does not have are dropped. No row left
    is an error, before any set is installed (R's .blacklist_rows)."""
    named = df["chrom"].map(translator)
    keep = named.notna()
    if not keep.any():
        raise ValueError(
            f"No row of the blacklist {file} is on a chromosome of the database (the file names "
            f"{', '.join(df['chrom'].drop_duplicates().head(5))}; the database has "
            f"{', '.join(db_chroms[:5])}); {name} was not installed"
        )
    out = df[keep].reset_index(drop=True)
    out["chrom"] = named[keep].reset_index(drop=True)
    return out


def _install_blacklist(rows: pd.DataFrame, name: str, *, overwrite: bool = False) -> dict[str, int]:
    """Write the set `name` from the rows of _blacklist_rows."""
    return _save_sets({name: rows}, overwrite=overwrite)
