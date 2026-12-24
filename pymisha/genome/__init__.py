"""pymisha.genome - genome build and install subpackage.

This package implements the registry-based genome resolution and
backend dispatch used by ``gdb_build_genome`` and ``gdb_install_intervals``.

Public API:
- ``gdb_build_genome`` - build a genome database from a recipe (``ucsc``,
  ``ucsc-hub``, ``ncbi``, ``s3``, ``manual``, ``local`` sequence-side
  backends; intervals via ``ucsc``, ``ucsc-hub``, or ``ncbi``).
- ``gdb_install_intervals`` - install annotation sets (``genes``, ``rmsk``,
  ``cgi``, ``cytoband``) into an existing groot from ``ucsc``,
  ``ucsc-hub``, or ``ncbi`` sources.
- ``gdb_install_gc_track`` - build the per-base G or C track from the sequence.
- ``gdb_install_redb`` - build the restriction fragment files and tracks of an
  enzyme from the sequence.
"""

from __future__ import annotations

import csv
import os
import time
import warnings
from pathlib import Path

from .._log import get_logger
from ._redb import gdb_install_redb

_logger = get_logger(__name__)


# the interval sets gdb_install_intervals installs
_SET_NAMES = ("genes", "rmsk", "cgi", "cytoband", "blacklist")
# the sets a source never provides: its fetcher has no file for them
_SETS_NOT_PROVIDED = {"ncbi": {"cgi", "cytoband"}, "ucsc-hub": {"cytoband"}}


def _match_sets(sets) -> tuple[str, ...]:
    """The set names of ``sets``: None or empty is no sets, a string is one name, and each name
    is a set name or the start of exactly one (as R's match.arg: "cyto" is "cytoband", "c" is
    ambiguous). A name that matches no set is an error."""
    if sets is None:
        return ()
    sets = (sets,) if isinstance(sets, str) else tuple(sets)
    out: list[str] = []
    unknown = []
    for x in sets:
        hits = [] if not isinstance(x, str) or not x else \
            [x] if x in _SET_NAMES else [n for n in _SET_NAMES if n.startswith(x)]
        if len(hits) != 1:
            unknown.append(repr(x) + (" (ambiguous)" if len(hits) > 1 else ""))
        elif hits[0] not in out:
            out.append(hits[0])
    if unknown:
        raise ValueError(f"sets must be among {', '.join(_SET_NAMES)} (or the start of one); "
                         f"unknown: {', '.join(unknown)}")
    return tuple(out)


def _check_interval_options(sets, prefix: str, gene_sets: dict[str, str] | None, naming: str | None,
                            blacklist: str | None) -> tuple[tuple[str, ...], str, dict[str, str] | None]:
    """Check the interval-set options of gdb_install_intervals before anything is fetched:
    ``sets`` (known names; a string is one name), ``naming``, the set names that ``prefix``
    and ``gene_sets`` make, and a local ``blacklist`` file. Returns the sets as a tuple and
    the prefix and gene sets to use (those of naming="tgdb")."""
    from .._name_validation import validate_dotted_name

    sets = _match_sets(sets)

    if naming not in (None, "tgdb"):
        raise ValueError(f'naming must be None or "tgdb", got {naming!r}')
    if naming == "tgdb":
        if prefix or gene_sets is not None:
            raise ValueError('naming="tgdb" fixes the set names; do not pass prefix or gene_sets')
        prefix = "intervs.global."
        gene_sets = {"tss": "tss", "exons": "exon", "utr3": "utr3", "utr5": "utr5"}
    if not isinstance(prefix, str):
        raise ValueError(f"prefix must be a string, got {prefix!r}")
    if gene_sets is not None and (not isinstance(gene_sets, dict)
                                  or not all(isinstance(v, str) for v in gene_sets.values())):
        raise ValueError(f"gene_sets must be a dict of set names, got {gene_sets!r}")
    for v in (gene_sets or {"tss": "tss"}).values():
        validate_dotted_name(f"{prefix}{v}", "interval set name")
    if "blacklist" in sets and blacklist is not None and "://" not in blacklist \
            and not Path(blacklist).expanduser().is_file():
        raise FileNotFoundError(f"blacklist file does not exist: {blacklist}")
    return sets, prefix, gene_sets


def _check_sets_provided(sets: tuple[str, ...], src: str, hint: str = "") -> None:
    """Refuse the sets that source ``src`` never provides."""
    missing = sorted(set(sets) & _SETS_NOT_PROVIDED.get(src, set()))
    if missing:
        raise ValueError(f"Source {src!r} does not provide sets {missing}{hint}")


def _check_asset_source(recipe: dict) -> None:
    """Refuse a recipe whose backend supplies no interval assets."""
    src = recipe["source"]
    if src in {"local", "s3"}:
        raise ValueError(
            f"source {src!r} does not provide assets; use ucsc/ucsc-hub/ncbi"
        )
    if src == "manual":
        raise NotImplementedError(
            "source 'manual' interval-asset installation has no scheduled release"
        )
    if src not in {"ucsc", "ucsc-hub", "ncbi"}:
        raise NotImplementedError(f"unsupported source {src!r}")


def gdb_install_intervals(
    groot: str,
    source: str | dict,
    *,
    sets: tuple[str, ...] | str | None = ("genes", "rmsk", "cgi", "cytoband"),
    prefix: str = "",
    gene_sets: dict[str, str] | None = None,
    naming: str | None = None,
    blacklist: str | None = None,
    # Default swaps ``bestRefSeq`` for ``refGene`` because
    # ``bestRefSeq.gtf.gz`` is not consistently published by UCSC.
    gtf_priority: tuple[str, ...] = (
        "ncbiRefSeq", "refGene", "ensGene", "augustus", "xenoRefGene",
    ),
    overwrite: bool = False,
    registry: str | None = None,
    target_chroms: list[str] | None = None,
    target_lengths: list[int] | None = None,
    min_coverage: float = 1.0,
    # R 5.6.16+ default. The multi-pass rescue (length-fill, length-override,
    # name-override, synthetic target_chroms) is needed for any non-trivial
    # assembly; single-pass-only is opt-in.
    match_by_length: bool = True,
    force: bool = False,
    verbose: bool = True,
) -> dict:
    """Install annotation interval sets into an existing groot.

    For a ``ucsc-hub`` or ``ncbi`` source, the other names of the contigs
    (the source's alias table, mapped to the groot's names) are added to
    ``<groot>/chrom_aliases.tsv`` and the groot is opened again, so they name
    its chromosomes, as R misha does. Rows the file has already are kept.

    Parameters
    ----------
    groot : str
        Path to an existing misha groot (must contain ``chrom_sizes.txt``
        and ``seq/``).
    source : str or dict
        Either a registry key (string) or a normalized recipe dict.
        Only ``ucsc``, ``ucsc-hub`` and ``ncbi`` recipes provide interval
        assets. ``local`` and ``s3`` recipes raise ``ValueError`` and
        ``manual`` recipes raise ``NotImplementedError``.
    sets : tuple of str, default ("genes","rmsk","cgi","cytoband")
        Which annotation sets to install; a string is one set, and a name
        may be shortened to the start of one set name (``"cyto"``), as
        R's ``match.arg``. None installs nothing; an empty tuple is an
        error, as in R. ``"blacklist"``
        (the ENCODE blacklist, not installed by default) is also accepted;
        see ``blacklist``. Another name is an error, and so (without
        ``force``) is a set the source never provides (``cgi`` and
        ``cytoband`` from ``ncbi``, ``cytoband`` from ``ucsc-hub``), before
        anything is fetched. ``"rmsk"``
        installs ``<prefix>rmsk`` and one ``<prefix>rmsk_<class>`` per
        RepeatMasker class of the file, the class in lower case and a
        trailing ``?`` written as ``_qmark`` (``rmsk_line``,
        ``rmsk_dna_qmark``), as in R misha, with the columns ``strand``
        (1 or -1), ``name``, ``class`` and ``family`` (missing when the
        class has no family) after the coordinates. With ``overwrite``,
        a set named with the class's case (``rmsk_LINE``, the name earlier
        pymisha releases used) is removed as well, and so is a set of an
        earlier install whose class the file no longer has.
        ``"cgi"`` has the columns ``name``, ``length``, ``cpgNum``,
        ``perCpg``, ``perGc`` and ``obsExp`` after the coordinates, and
        ``"cytoband"`` has ``name`` (the band) and ``stain``.
    prefix : str, default ""
        Prefix prepended to every installed set name.
    gene_sets : dict[str, str], optional
        Override gene-feature output names. Default is
        ``{"tss":"tss","exons":"exons","utr3":"utr3","utr5":"utr5"}``.
    naming : {None, "tgdb"}, default None
        ``"tgdb"`` stores the sets under the names of the Tanay lab
        databases: ``intervs.global.tss``, ``intervs.global.exon``,
        ``intervs.global.utr3``, ``intervs.global.utr5``,
        ``intervs.global.rmsk``, ``intervs.global.rmsk_line`` (one set
        per RepeatMasker class of the file, see ``sets``),
        ``intervs.global.cgi``,
        ``intervs.global.cytoband`` and ``ENCODE.blacklist``. Only the
        names change, not the columns. Cannot be combined with ``prefix``
        or ``gene_sets``.
    blacklist : str, optional
        Path or URL of a BED file (gzip allowed) for the ``"blacklist"``
        set, stored as ``<prefix>blacklist`` with the fourth BED column,
        if there is one, as ``type``. When None, the list is downloaded
        from https://github.com/Boyle-Lab/Blacklist for a ``ucsc`` recipe
        of hg19, hg38, mm10, dm3, dm6, ce10 or ce11; other recipes do not
        provide it. Empty lines, ``#`` comments, track and browser lines
        and a header line are skipped. The file is read before the other
        sets are downloaded, and its rows are matched to the chromosomes
        of the database before any set is installed or removed: a line
        whose start or end is not a finite number, whose start is
        negative or whose end is before its start, a file without
        intervals, and a file with no row on a chromosome of the database
        raise ``ValueError`` and install nothing.
    gtf_priority : tuple of str
        Order in which to try GTF sources under UCSC's ``bigZips/genes/``.
    overwrite : bool, default False
        If True, pre-existing interval sets with the to-be-created names
        are deleted before installation. A set for which the source has no
        interval any more is deleted too, and not written.
    registry : str, optional
        Explicit registry YAML path forwarded to ``_resolve_genome``.
    target_chroms, target_lengths : list, optional
        Override the groot chrom names / lengths used for alias detection
        (otherwise read from ``<groot>/chrom_sizes.txt``).
    min_coverage : float, default 1.0
        Minimum bp-weighted coverage required for an alias column to be
        accepted by ``_resolve_chrom_alias``.
    match_by_length : bool, default True
        When True (R 5.6.16 default), run the four-pass alias rescue:
        length-fill missing canonical cells, length-override misnamed
        cells, name-override across-row collisions, and synthesize rows
        for unmapped ``target_chroms``. Set to False for strict
        single-pass detection.
    force : bool, default False
        If True, install only the available subset when the source can't
        provide every requested set (warns); otherwise raises.
    verbose : bool, default True
        Reserved for future progress output.

    Returns
    -------
    dict with keys ``installed`` (set_name -> row_count), ``skipped``
    (list of unavailable set names), ``failed`` (reserved; currently
    always ``[]``).

    Raises
    ------
    ValueError
        If the source provides no annotations or not every requested set
        (without ``force``), ``naming`` is unknown or combined with
        ``prefix`` or ``gene_sets``, or the blacklist cannot be read (see
        ``blacklist``).

    See Also
    --------
    gdb_build_genome, gdb_install_gc_track

    Examples
    --------
    >>> import pymisha as pm
    >>> pm.gdb_install_intervals("/data/hg38", "hg38")  # doctest: +SKIP
    >>> pm.gdb_install_intervals(  # doctest: +SKIP
    ...     "/data/hg38", "hg38", sets=("genes", "rmsk", "blacklist"), naming="tgdb")
    """
    import _pymisha
    import pandas as pd

    import pymisha as pm

    from ._chrom_alias import (
        _build_translator,
        _chrom_aliases_tsv_frame,
        _identity_translator,
        _merge_chrom_aliases_tsv,
        _resolve_alias_frame,
    )
    from ._install_sets import (
        _blacklist_rows,
        _fetch_blacklist,
        _install_blacklist,
        _install_cgi,
        _install_cytoband,
        _install_genes,
        _install_rmsk,
        _parse_blacklist_bed,
    )
    from ._ucsc import _ucsc_fetch_assets
    from .registry import _normalize_recipe, _resolve_genome, _validate_recipe

    if sets is not None and not isinstance(sets, str):
        sets = tuple(sets)
        if not sets:    # as R's match.arg, which refuses character(0)
            raise ValueError("sets must hold at least one set name, or be None to install nothing")
    sets, prefix, gene_sets = _check_interval_options(sets, prefix, gene_sets, naming, blacklist)
    tgdb = naming == "tgdb"

    # 1. Resolve / normalize / validate the recipe.
    recipe = (
        _resolve_genome(source, registry)
        if isinstance(source, str)
        else _normalize_recipe(source)
    )
    _validate_recipe(recipe)

    # 2-3. Reject backends that don't supply assets.
    _check_asset_source(recipe)
    src = recipe["source"]
    if not force:
        _check_sets_provided(sets, src, "; pass force=True to install only the available subset")
    if not sets:
        return {"installed": {}, "skipped": [], "failed": []}

    # 4. Initialize the groot so the per-set installers see the right _GROOT.
    from .. import _shared

    if Path(groot).is_file():
        pm.gsetroot(str(groot))
    else:
        pm.gdb_init(str(groot))
    _shared._check_writable("install interval sets")

    # 5. Fetch the requested assets: the blacklist first, so that a file that cannot be parsed
    # stops the call before the other downloads, as in R
    blacklist_fetched = _fetch_blacklist(recipe, blacklist) if "blacklist" in sets else None
    blacklist_bed = _parse_blacklist_bed(*blacklist_fetched) if blacklist_fetched is not None else None
    if src == "ucsc":
        assets = _ucsc_fetch_assets(recipe, sets, gtf_priority=gtf_priority)
    elif src == "ucsc-hub":
        from ._hub import _hub_fetch_assets
        assets = _hub_fetch_assets(recipe, sets, gtf_priority=gtf_priority)
    else:  # ncbi
        from ._ncbi import _ncbi_fetch_assets
        assets = _ncbi_fetch_assets(recipe, sets, gtf_priority=gtf_priority)
    assets["blacklist"] = blacklist_bed

    # 6. Detect missing sets vs. the requested set list.
    available = {k for k in sets if assets.get(k) is not None}
    missing = set(sets) - available
    if missing:
        if force:
            warnings.warn(
                f"Skipping sets not provided by source {src!r}: {sorted(missing)}",
                stacklevel=2,
            )
        else:
            raise ValueError(
                f"Source {src!r} does not provide sets {sorted(missing)}; "
                "pass force=True to install only the available subset"
            )

    # 7. Read groot chroms + lengths from chrom_sizes.txt.
    if target_chroms is not None and target_lengths is not None:
        groot_chroms = list(target_chroms)
        groot_lengths = list(target_lengths)
    else:
        chrom_sizes = pd.read_csv(
            Path(groot) / "chrom_sizes.txt",
            sep="\t",
            header=None,
            names=["name", "length"],
            dtype={"name": str, "length": int},
            quoting=csv.QUOTE_NONE,
        )
        groot_chroms = chrom_sizes["name"].tolist()
        groot_lengths = chrom_sizes["length"].tolist()

    # 8. Build the chrom-name translator.
    alias_df = assets.get("chrom_alias")
    frame = _resolve_alias_frame(
        alias_df,
        groot_chroms,
        groot_lengths,
        min_coverage=min_coverage,
        match_by_length=match_by_length,
    )
    translator = _identity_translator(groot_chroms) if frame is None else _build_translator(*frame)

    # The aliases go to <groot>/chrom_aliases.tsv, which the database is then reloaded to
    # read, as R does for the sources whose fetcher gives an alias table (not ucsc there)
    if (src in ("ucsc-hub", "ncbi") and frame is not None and alias_df is not None and not alias_df.empty
            and Path(groot).is_dir()):
        _merge_chrom_aliases_tsv(groot, *_chrom_aliases_tsv_frame(alias_df, frame, match_by_length))
        pm.gdb_init(str(groot))

    # The blacklist rows, named as in the database, before any set is installed or removed: a
    # blacklist with no row on a chromosome of the database stops the call, as in R
    blacklist_name = "ENCODE.blacklist" if tgdb else f"{prefix}blacklist"
    blacklist_rows = None
    if "blacklist" in available and blacklist_fetched is not None:
        blacklist_rows = _blacklist_rows(assets["blacklist"], translator, blacklist_fetched[1], blacklist_name,
                                         groot_chroms)

    # 9. Per-set installation.
    gene_set_map = dict(gene_sets) if gene_sets is not None else {
        "tss": "tss", "exons": "exons", "utr3": "utr3", "utr5": "utr5",
    }

    def _maybe_remove(names: list[str]) -> None:
        if not overwrite:
            return
        for name in names:
            try:
                if pm.gintervals_exists(name):
                    pm.gintervals_rm(name)
            except (_pymisha.error, OSError, RuntimeError, ValueError):
                # Best-effort: don't let a failed pre-delete block install.
                # It does mean overwrite=True may not have overwritten, so say so.
                _logger.warning("could not remove the existing interval set %r before "
                                "installing over it", name, exc_info=True)

    installed: dict[str, int] = {}

    if "genes" in available:
        gene_names = [f"{prefix}{v}" for v in gene_set_map.values()]
        _maybe_remove(gene_names)
        installed.update(
            _install_genes(
                assets["genes"], translator,
                gene_sets=gene_set_map, prefix=prefix,
            )
        )

    if "rmsk" in available:
        installed.update(
            _install_rmsk(assets["rmsk"], translator, prefix=prefix, remove=_maybe_remove if overwrite else None)
        )

    if "cgi" in available:
        _maybe_remove([f"{prefix}cgi"])
        installed.update(
            _install_cgi(assets["cgi"], translator, prefix=prefix)
        )

    if "cytoband" in available:
        _maybe_remove([f"{prefix}cytoband"])
        installed.update(
            _install_cytoband(assets["cytoband"], translator, prefix=prefix)
        )

    if blacklist_rows is not None:
        _maybe_remove([blacklist_name])
        installed.update(_install_blacklist(blacklist_rows, blacklist_name))

    # 10. Provenance file under <groot>/tracks/.misha_install.json (atomic).
    tracks_dir = Path(groot) / "tracks"
    tracks_dir.mkdir(parents=True, exist_ok=True)
    provenance = {
        "source": src,
        "recipe": {k: v for k, v in recipe.items() if not k.startswith("_")},
        "sets_installed": list(installed.keys()),
        "row_counts": installed,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gtf_source": assets.get("genes_source"),
        "skipped_sets": sorted(missing),
    }
    import json
    prov_path = tracks_dir / ".misha_install.json"
    tmp_path = tracks_dir / f".misha_install.json.tmp.{os.getpid()}"
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(provenance, fh, indent=2, sort_keys=False)
    os.replace(tmp_path, prov_path)

    return {"installed": installed, "skipped": sorted(missing), "failed": []}


def gdb_install_gc_track(groot: str, track: str = "seq.G_or_C", *, overwrite: bool = False) -> int:
    """Create the per-base G or C track of a database from its sequence.

    The track is Sparse, as ``seq.G_or_C`` of the Tanay lab databases: one
    1 bp interval with value 1 at every G or C (either case) and nothing
    elsewhere, so the ``sum`` of a window is its number of G and C bases.
    Nothing is downloaded. The track takes 20 bytes per G or C base, about
    25 GB for hg38.

    Parameters
    ----------
    groot : str
        Path to an existing misha database; it becomes the current database.
    track : str, default "seq.G_or_C"
        Name of the track to create.
    overwrite : bool, default False
        Replace an existing track of this name instead of raising.

    Returns
    -------
    int
        The number of G and C bases, which is the number of intervals written.

    Raises
    ------
    ValueError
        If the track exists and ``overwrite`` is False.

    See Also
    --------
    gdb_build_genome, gdb_install_intervals

    Examples
    --------
    >>> import pymisha as pm
    >>> pm.gdb_install_gc_track("/data/mm39")  # doctest: +SKIP
    >>> pm.gvtrack_create("gc", "seq.G_or_C", "sum")  # doctest: +SKIP
    """
    import numpy as np

    import pymisha as pm

    from .. import _shared
    from .. import tracks as _tracks
    from ..figwig import _SPARSE_RECORD, _SPARSE_SIGNATURE

    if Path(groot).is_file():
        pm.gsetroot(str(groot))
    else:
        pm.gdb_init(str(groot))
    _shared._check_writable("install a track")
    chroms = pm.gintervals_all()
    step = 1 << 24  # bases read at a time
    total = 0
    with _tracks._stage_tracks([track], overwrite) as staging, _shared._with_umask():
        stage_dir = staging[0]
        for chrom, size in zip(chroms["chrom"], chroms["end"], strict=True):
            with open(stage_dir / str(chrom), "wb") as fh:
                fh.write(_SPARSE_SIGNATURE)
                for start in range(0, int(size), step):
                    seq = pm.gseq_extract(pm.gintervals(chrom, start, min(start + step, int(size))))[0]
                    bases = np.frombuffer(seq.encode("ascii"), dtype=np.uint8)
                    pos = np.flatnonzero(np.isin(bases, np.frombuffer(b"GCgc", dtype=np.uint8))) + start
                    rec = np.empty(len(pos), dtype=_SPARSE_RECORD)
                    rec["start"], rec["end"], rec["value"] = pos, pos + 1, 1
                    rec.tofile(fh)
                    total += len(pos)
        _tracks._write_created_attrs_at_path(
            stage_dir,
            "contains 1 for when sequence (on strand 1) starts with [GC]",
            f'gdb_install_gc_track(groot, "{track}")',
        )
    return total


def gdb_build_genome(
    name: str,
    *,
    path: str | None = None,
    registry: str | None = None,
    sets: tuple[str, ...] | str | None = (),
    prefix: str = "",
    gene_sets: dict[str, str] | None = None,
    naming: str | None = None,
    blacklist: str | None = None,
    gc_track: bool = False,
    gtf_priority: tuple[str, ...] = (
        "ncbiRefSeq", "refGene", "ensGene", "augustus", "xenoRefGene",
    ),
    chrom_naming: str | None = None,
    target_chroms: list[str] | None = None,
    target_lengths: list[int] | None = None,
    min_coverage: float = 1.0,
    match_by_length: bool = True,
    format: str | None = None,
    verbose: bool = True,
) -> None:
    """Build a genome database from a recipe.

    Resolves ``name`` against the registry chain (explicit arg, then
    ``$PYMISHA_GENOME_REGISTRY``, then ``./misha.yaml``, then the bundled
    ``recipes.yaml``), materializes the sequence-side of a misha groot at
    ``path`` (or ``./<name>`` if ``path`` is None), binds the resulting
    groot via ``gdb_init``, and (when ``sets`` is non-empty) installs the
    requested annotation interval sets.

    Parameters
    ----------
    name : str
        Genome name (registry key) such as ``"hg38"``. A normalized recipe
        dict may also be passed in place of a name for ad hoc builds.
    path : str, optional
        Target groot directory. Defaults to ``./<name>`` in the current
        working directory. For ``manual`` recipes you almost always want
        to pass an explicit ``path``.
    registry : str, optional
        Highest-priority registry YAML file. Must exist if provided.
    sets : tuple of str, optional
        Interval sets to install after the sequence is in place, any of
        ``("genes","rmsk","cgi","cytoband","blacklist")``; only ``ucsc``,
        ``ucsc-hub`` and ``ncbi`` recipes provide them; a string is one set,
        and a name may be shortened to the start of one set name. Another
        name, or a set the source never provides, is an error before
        anything is built. Default ``()`` (or None) skips the install step.
    prefix : str, default ""
        Prefix forwarded to ``gdb_install_intervals``.
    gene_sets : dict, optional
        Forwarded to ``gdb_install_intervals``.
    naming, blacklist : str, optional
        Forwarded to ``gdb_install_intervals``.
    gc_track : bool, default False
        If True, also create the ``seq.G_or_C`` track with
        ``gdb_install_gc_track``.
    gtf_priority : tuple of str
        Forwarded to ``gdb_install_intervals``.
    chrom_naming : str, optional
        Accepted for forward-compatibility; ignored in v0.1.44.
    target_chroms, target_lengths : list, optional
        Forwarded to ``gdb_install_intervals``.
    min_coverage : float, default 1.0
        Forwarded to ``gdb_install_intervals``.
    match_by_length : bool, default True
        Forwarded to ``gdb_install_intervals``. See its docstring for the
        four-pass rescue algorithm.
    format : str, optional
        Database format hint forwarded to FASTA backends
        (``"indexed"`` or ``"per-chromosome"``).
    verbose : bool, default True
        If True, backends may emit progress output.

    Notes
    -----
    Sequence-side backends, by recipe ``source``:

    - ``ucsc``: downloads ``<assembly>/bigZips/<assembly>.fa.gz`` from
      ``https://hgdownload.soe.ucsc.edu/goldenPath`` (about 1 GB for hg38)
      and builds every contig in it under its UCSC name, including
      ``_random``, ``chrUn_`` and ``_alt`` contigs, as R misha does. The
      bundled registry maps hg19, hg38, mm9, mm10, mm39, rn6, rn7, dm6,
      ce11, sacCer3 and danRer11 to this backend.
    - ``ucsc-hub``: the ``<accession>.fa.gz`` of a UCSC GenArk hub.
    - ``ncbi``: the genome FASTA from NCBI Datasets, its contigs named by
      their accessions; the other names of the sequence report (GenBank
      accession, chromosome name, UCSC-style name) are written to
      ``<path>/chrom_aliases.tsv``, as R misha does, so they name the
      chromosomes too.
    - ``s3``: a prebuilt database archive, as ``gdb_create_genome``.
    - ``manual``: an inline FASTA; ``local``: copies an existing groot.

    Examples
    --------
    >>> import pymisha as pm
    >>> pm.gdb_build_genome("hg38", path="/data/genomes/hg38")  # doctest: +SKIP
    >>> pm.gdb_build_genome("mm39", sets=("genes", "rmsk"))  # doctest: +SKIP
    """
    del chrom_naming  # forward-compat shim; unused in v0.1.44

    from ._build_seq import _build_seq
    from .registry import _normalize_recipe, _resolve_genome, _validate_recipe

    recipe = (
        _resolve_genome(name, registry)
        if isinstance(name, str)
        else _normalize_recipe(name)
    )
    _validate_recipe(recipe)
    # the interval-set options are checked before the genome is downloaded and built
    sets = _check_interval_options(sets, prefix, gene_sets, naming, blacklist)[0]
    if sets:
        _check_asset_source(recipe)
        _check_sets_provided(sets, recipe["source"])

    groot = path or name
    _build_seq(recipe, groot, format=format, verbose=verbose)

    from pymisha.db import gdb_init
    gdb_init(str(groot))

    if sets:
        gdb_install_intervals(
            str(groot),
            source=recipe,
            sets=sets,
            prefix=prefix,
            gene_sets=gene_sets,
            naming=naming,
            blacklist=blacklist,
            gtf_priority=gtf_priority,
            target_chroms=target_chroms,
            target_lengths=target_lengths,
            min_coverage=min_coverage,
            match_by_length=match_by_length,
            registry=registry,
            verbose=verbose,
        )

    if gc_track:
        gdb_install_gc_track(str(groot))


__all__ = ["gdb_build_genome", "gdb_install_gc_track", "gdb_install_intervals", "gdb_install_redb"]
