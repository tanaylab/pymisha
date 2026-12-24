"""gdb_install_redb: the restriction fragments of a genome, as text files and tracks.

The files are those of the Tanay lab's map3c scripts (``ReDB.pm``,
``build_re_db.pl``, ``re_frags_to_fends_tab.pl``) and the tracks those of
``gtrack.create_redb_tracks`` (umi4cPackage, schic2), which read the files.
"""

from __future__ import annotations

import contextlib
import os
import re
import shutil
import warnings
from collections.abc import Iterator
from pathlib import Path
from typing import IO, Any

import numpy as np
import pandas as pd

from .._log import PymishaWarning, user_stacklevel

# ReDB.pm's f_offset and r_offset: every fragment is written from 2 bases after the start of one
# site to 2 bases after the start of the next, wherever the enzyme cuts
_CUT_OFFSET = 2
# ReDB.pm's max_frag_len: a longer fragment is not written, and its id is not used
_MAX_FRAGMENT = 10_000_000

_SEQ_STEP = 1 << 24    # bases read at a time
_LINE_STEP = 1 << 16   # fragments formatted at a time
_BATCH = 1 << 18       # fragments written together, of more than one chromosome when they are short


def _check_re_seq(re_seq: Any) -> str:
    """``re_seq`` in upper case, refused unless it is one palindromic site of A, C, G and T."""
    if not isinstance(re_seq, str):
        raise ValueError(f"re_seq must be one recognition sequence, such as 'GATC', got {re_seq!r}")
    seq = re_seq.upper()
    if not re.fullmatch("[ACGT]+", seq):
        raise ValueError(f"re_seq must be one recognition sequence of the bases A, C, G and T, got {re_seq!r}: "
                         "ambiguity codes such as N, and mixes of enzymes, are not supported")
    if len(seq) < 4:
        raise ValueError(f"re_seq must have at least 4 bases, got {re_seq!r}")
    if seq != seq.translate(str.maketrans("ACGT", "TGCA"))[::-1]:
        raise ValueError(f"re_seq must be palindromic (its own reverse complement), got {re_seq!r}: "
                         "sites are searched on the forward strand only")
    return seq


def _read_sequence(chrom: str, size: int) -> bytearray:
    """The sequence of a chromosome in upper case, one byte a base."""
    import pymisha as pm

    out = bytearray(size)
    for start in range(0, size, _SEQ_STEP):
        end = min(start + _SEQ_STEP, size)
        out[start:end] = pm.gseq_extract(pm.gintervals(chrom, start, end))[0].encode("ascii").upper()
    if len(out) != size:
        warnings.warn(f"the sequence of {chrom} has {len(out)} bases, while chrom_sizes.txt says {size}: "
                      "the fragments are those of the sequence", PymishaWarning, stacklevel=user_stacklevel())
    return out


def _find_sites(seq: bytearray, site: bytes) -> np.ndarray:
    """The 0-based starts of the matches of ``site``, overlapping ones included."""
    starts = []
    pos = seq.find(site)
    while pos != -1:
        starts.append(pos)
        pos = seq.find(site, pos + 1)
    return np.array(starts, dtype=np.int64)


class _Fragments:
    """The fragments of one chromosome, by the rules of ReDB.pm's build_from_genome.

    Every site takes the next id, from ``first_id`` on. The fragment that ends at it is left out,
    and the id unused, when the site starts the chromosome or the fragment is too long. What
    follows the last site has no id and is not a fragment."""

    def __init__(self, seq: bytearray, site: bytes, first_id: int) -> None:
        sites = _find_sites(seq, site)
        self.num_sites = len(sites)
        prev = np.concatenate([np.zeros(1, dtype=np.int64), sites])[:-1]
        length = sites - prev
        keep = (sites != 0) & (length < _MAX_FRAGMENT)
        self.id = first_id + np.flatnonzero(keep)
        self.start = prev[keep] + _CUT_OFFSET
        self.end = sites[keep] + _CUT_OFFSET
        self.length = length[keep]
        # the base counts are over [previous site, site), not over the shifted fragment
        self.counts = np.zeros((4, len(self.id)), dtype=np.int64)
        if len(self.id):
            bases = np.frombuffer(seq, dtype=np.uint8)
            bounds = np.concatenate([np.zeros(1, dtype=np.int64), sites])
            for i, base in enumerate(b"ACGT"):
                self.counts[i] = np.add.reduceat(bases == base, bounds, dtype=np.int32)[:-1][keep]
        total = np.maximum(self.counts.sum(axis=0), 1)
        self.gc_thousandths = 1000 * (self.counts[1] + self.counts[2]) // total

    def __len__(self) -> int:
        return len(self.id)


def _mapab_values(expr: str, chroms: list[tuple[str, _Fragments]]) -> list[np.ndarray]:
    """The value of a track expression in every fragment of the chromosomes, as a track holds it
    (float32)."""
    import pymisha as pm

    ends = np.cumsum([len(frags) for _, frags in chroms])
    if not ends[-1]:
        return [np.zeros(0, dtype=np.float32) for _ in chroms]
    start = np.concatenate([frags.start for _, frags in chroms])
    intervals = pd.DataFrame({"chrom": np.repeat([chrom for chrom, _ in chroms], [len(f) for _, f in chroms]),
                              "start": start, "end": np.concatenate([frags.end for _, frags in chroms])})
    got = pm.gextract(expr, intervals, iterator=intervals, colnames=["value"], progress=False)
    if got is None or not np.array_equal(got["start"], start):
        raise ValueError(f"mapab_track {expr!r} does not give one value for each fragment")
    return np.split(np.asarray(got["value"], dtype=np.float32), ends[:-1])


def _write_text(files: dict[str, IO[str]], re_seq: str, chrom: str, frags: _Fragments,
                mapab: np.ndarray | None) -> None:
    """Append a chromosome's lines to the text files."""
    bare = chrom.removeprefix("chr")
    values = {"flen": frags.length, "gc": frags.gc_thousandths}
    if mapab is not None:
        values["map"] = mapab
    for lo in range(0, len(frags), _LINE_STEP):
        part = slice(lo, lo + _LINE_STEP)
        ids, starts, ends = (x[part].tolist() for x in (frags.id, frags.start, frags.end))
        files[f"{re_seq}.frags"].writelines(
            [f"{i}\t{bare}\t{s}\t{e}\n" for i, s, e in zip(ids, starts, ends, strict=True)])
        files[f"{re_seq}.fends"].writelines(
            [f"{2 * i}\t{bare}\t{s}\n{2 * i + 1}\t{bare}\t{e - 1}\n"
             for i, s, e in zip(ids, starts, ends, strict=True)])
        files[f"{re_seq}.frags_cont"].writelines(
            [f"{i}\t{bare}\t{s}\t{e}\t{a}\t{c}\t{g}\t{t}\n" for i, s, e, (a, c, g, t)
             in zip(ids, starts, ends, frags.counts[:, part].T.tolist(), strict=True)])
        for kind, column in values.items():
            nums = column[part].tolist()
            shown = ([str(x) for x in nums] if kind == "flen"
                     else [f"{x / 1000:.15g}" for x in nums] if kind == "gc"
                     else [f"{x:.15g}" for x in nums])
            files[f"{re_seq}_{kind}"].writelines(
                [f"{chrom}\t{s}\t{e}\t{v}\n" for s, e, v in zip(starts, ends, shown, strict=True)])
            files[f"fe{re_seq}_{kind}"].writelines(
                [f"{chrom}\t{s}\t{s + 1}\t{v}\n{chrom}\t{e - 1}\t{e}\t{v}\n"
                 for s, e, v in zip(starts, ends, shown, strict=True)])


def _write_sparse(path: Path, start: np.ndarray, end: np.ndarray, value: np.ndarray) -> None:
    """One chromosome's file of a Sparse track."""
    from ..figwig import _SPARSE_RECORD, _SPARSE_SIGNATURE

    rec = np.empty(len(start), dtype=_SPARSE_RECORD)
    rec["start"], rec["end"], rec["value"] = start, end, value
    with open(path, "wb") as fh:
        fh.write(_SPARSE_SIGNATURE)
        rec.tofile(fh)


def _write_tracks(dirs: dict[str, Path], re_seq: str, chrom: str, frags: _Fragments,
                  mapab: np.ndarray | None, indexed: bool) -> None:
    """A chromosome's files of the fragment tracks and of the fragment end tracks. The two ends of
    a fragment of 1 bp are one interval. A chromosome without fragments has a file only in a
    per-chromosome database: an *indexed* one would hold its 4 bytes of header."""
    if indexed and not len(frags):
        return
    ends = np.empty(2 * len(frags), dtype=np.int64)
    ends[0::2], ends[1::2] = frags.start, frags.end - 1
    distinct = np.ones(len(ends), dtype=bool)
    distinct[1::2] = frags.length != 1
    values = {"flen": frags.length, "gc": frags.gc_thousandths / 1000}
    if mapab is not None:
        values["map"] = mapab
    for kind, column in values.items():
        _write_sparse(dirs[f"redb.{re_seq}_{kind}"] / chrom, frags.start, frags.end, column)
        _write_sparse(dirs[f"redb.fe{re_seq}_{kind}"] / chrom, ends[distinct], ends[distinct] + 1,
                      np.repeat(column, 2)[distinct])


@contextlib.contextmanager
def _stage_files(out_dir: Path, names: list[str], overwrite: bool) -> Iterator[tuple[dict[str, IO[str]], Any]]:
    """Files written in a hidden directory of ``out_dir`` and moved into place together: yields
    them, open, and the function that moves them. If the block fails, before or after the move,
    ``out_dir`` holds what it held."""
    from .. import _shared
    from .._db_trash import _gdb_staging_name, _gdb_trash_sweep_old

    def refuse_existing() -> None:
        found = [n for n in names if os.path.lexists(out_dir / n)]
        if found and not overwrite:
            raise ValueError(f"{out_dir} already has {', '.join(found)}; pass overwrite=True to replace")

    refuse_existing()
    new_dirs = [d for d in (out_dir, *out_dir.parents) if not d.exists()]
    out_dir.mkdir(parents=True, exist_ok=True)
    _gdb_trash_sweep_old(out_dir)     # what a killed call left
    staging = out_dir / _gdb_staging_name("redb")
    old = staging / "replaced"
    files: dict[str, IO[str]] = {}
    moved: list[str] = []

    def publish() -> None:
        for fh in files.values():
            fh.flush()
            os.fsync(fh.fileno())
            fh.close()
        refuse_existing()
        for name in names:
            if os.path.lexists(out_dir / name):
                os.rename(out_dir / name, old / name)
            moved.append(name)
            os.rename(staging / name, out_dir / name)

    try:
        old.mkdir(parents=True)
        for name in names:
            files[name] = open(staging / name, "w", encoding="utf-8", newline="\n")  # noqa: SIM115
        with _shared._thread_progress(None):
            yield files, publish
    except BaseException:
        # what is still in staging was not moved, and what is in old was there before
        for name in names:
            if name in moved and not os.path.lexists(staging / name):
                (out_dir / name).unlink(missing_ok=True)
            if os.path.lexists(old / name):
                os.rename(old / name, out_dir / name)
        for fh in files.values():
            with contextlib.suppress(OSError):
                fh.close()
        shutil.rmtree(staging, ignore_errors=True)
        for d in new_dirs:
            with contextlib.suppress(OSError):
                d.rmdir()
        raise
    shutil.rmtree(staging, ignore_errors=True)


def gdb_install_redb(
    groot: str,
    re_seq: str,
    mapab_track: str | float | None = None,
    redb_dir: str | None = None,
    *,
    overwrite: bool = False,
) -> int:
    """Create the restriction fragment ("redb") files and tracks of a database.

    Finds the sites of one restriction enzyme in the sequence of the database
    and writes its fragments and fragment ends ("fends") as text files and as
    Sparse tracks. The text files are, byte for byte, those of the Tanay lab's
    map3c Perl scripts, for programs that read them:
    ``gtrack_2d_import_contacts(fends=)``, the map3c pipeline, umi4cPackage and
    schic2.

    Parameters
    ----------
    groot : str
        Path to an existing misha database; it becomes the current database
        (one that is current already keeps its virtual tracks). A FASTA file
        gives the text files only: see Notes.
    re_seq : str
        The recognition sequence, in any case: one palindromic sequence of A,
        C, G and T, of 4 bases or more, such as ``"GATC"`` (DpnII, MboI),
        ``"AAGCTT"`` (HindIII) or ``"CATG"`` (NlaIII). Ambiguity codes and
        mixes of enzymes are refused.
    mapab_track : str or number, optional
        Mappability of the fragments: a track, a virtual track or a track
        expression, whose value in each fragment is taken, or a number for all
        fragments. None (the default) writes no ``_map`` files and tracks,
        which umi4cPackage needs.
    redb_dir : str, optional
        Directory of the text files, made if it does not exist. Default:
        ``<groot>/seq/redb``, which is refused when ``<groot>/seq`` is a link
        into another database (as :func:`gdb_create_linked` makes it).
    overwrite : bool, default False
        Replace existing files and tracks of the enzyme instead of raising.
        Without ``mapab_track``, existing ``_map`` files and tracks stay.

    Returns
    -------
    int
        The number of fragments written.

    Raises
    ------
    ValueError
        If ``re_seq`` is not one palindromic site, the genome has no fragment
        of it, or a file or track exists and ``overwrite`` is False.

    See Also
    --------
    gtrack_2d_import_contacts, gdb_install_gc_track

    Notes
    -----
    Files, for the enzyme ``GATC`` (tab-separated, without a header unless one
    is given; the ``_map`` files are written only with ``mapab_track``):

    - ``GATC.frags``: id, chromosome, start, end.
    - ``GATC.fends``, header ``fend chr coord``: the two ends of fragment f are
      fend 2f, at its start, and fend 2f + 1, at its end - 1.
    - ``GATC.frags_cont``: as ``GATC.frags``, then the number of A, C, G and T.
    - ``GATC_flen``, ``GATC_gc`` and ``GATC_map``, header ``chrom start end``
      and ``flen``, ``gc`` or ``redb.GATC_map``: the length, the G+C fraction
      (cut, not rounded, to 3 decimals) and the mappability of each fragment.
    - ``feGATC_flen``, ``feGATC_gc`` and ``feGATC_map``: the same values on two
      lines of 1 bp a fragment, its first and its last base. The last two have
      the header of the fragment file; ``feGATC_flen`` has none, which is an
      error of the old scripts that is kept.

    The tracks ``redb.GATC_flen``, ``redb.GATC_gc``, ``redb.GATC_map`` and
    ``redb.feGATC_flen``, ``redb.feGATC_gc``, ``redb.feGATC_map`` hold the
    values of the files of the same name.

    Properties of the old files that are kept, since their readers rely on them:

    - A fragment runs from 2 bases after the start of one site to 2 bases after
      the start of the next (the first of a chromosome from base 2), for every
      enzyme, wherever it cuts. Its length and base counts are over the bases
      from site to site.
    - What follows the last site of a chromosome is in no file, and so is a
      fragment of 10 Mb or more, such as one over a long run of N.
    - Ids count the sites from 0 over the whole genome, so an unwritten
      fragment of 10 Mb or more, or a site at the start of a chromosome,
      leaves an unused id.
    - ``.frags``, ``.fends`` and ``.frags_cont`` name a chromosome without its
      ``chr``; the other files name it as the database does.
    - A fragment of 1 bp (a site one base after a chromosome's start) has two
      equal lines in the ``fe`` files. The ``fe`` tracks hold it once.

    The chromosomes are in the order of the database (``gintervals_all()``),
    and the ids follow it. The old scripts wrote ``_map`` and ``fe<RE>_map`` in
    this order and the other files in that of a list the user gave them, so
    their ids differ from these unless the two orders are the same. Fend ids
    have a meaning only together with the ``.fends`` file they came from: do
    not use contact files made with one ``.fends`` file with another.

    A fragment without a mappability value has ``nan`` in the ``_map`` files
    and NaN in the ``_map`` tracks.

    Files and tracks are moved into place together at the end, so a call that
    fails leaves what was there before. A FASTA genome has no tracks
    directory and is never written to: ``redb_dir`` is required, the text
    files are written there, and a warning says that no tracks were made.

    The sequence of one chromosome is in memory at a time. For ``GATC`` on mm10
    (6.7 million fragments) with ``mapab_track`` a call took a minute and a half
    and 1.8 GB of memory; the text files take 2.5 GB and the tracks 1.2 GB.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> groot = pm.gdb_info()["path"]
    >>> pm.gdb_install_redb(groot, "GATC")
    1907
    >>> pm.gextract("redb.GATC_flen", pm.gintervals("chr1", 0, 2000), progress=False)
      chrom  start   end  redb.GATC_flen  intervalID
    0  chr1      2  1024          1022.0           1
    1  chr1   1024  2000          1251.0           1
    >>> with open(f"{groot}/seq/redb/GATC.fends") as fh:
    ...     print("".join(fh.readlines()[:4]), end="")  # doctest: +NORMALIZE_WHITESPACE
    fend chr coord
    0 1 2
    1 1 1023
    2 1 1024
    """
    import pymisha as pm

    from .. import _shared
    from .. import tracks as _tracks
    from ..db_create import _other_database_of

    re_seq = _check_re_seq(re_seq)
    if mapab_track is not None and (isinstance(mapab_track, bool)
                                    or not isinstance(mapab_track, (str, int, float, np.number))):
        raise ValueError(f"mapab_track must be a track expression, a number or None, got {mapab_track!r}")
    mapab_expr = None if mapab_track is None else str(mapab_track)

    # a current database is not opened again, which would drop the virtual tracks of mapab_track
    current = (_shared._GROOT is not None and not Path(groot).is_file() and _shared._UROOT is None
               and os.path.realpath(Path(groot).expanduser()) == os.path.realpath(_shared._GROOT)
               and str(Path(_shared._GROOT) / "tracks") == _shared._GWD)
    if Path(groot).is_file():
        pm.gsetroot(str(groot))
    elif not current:
        pm.gdb_init(str(groot))
    root = Path(str(_shared._GROOT))
    fasta = _shared._FASTA

    if redb_dir is not None:
        out_dir = Path(os.path.abspath(Path(redb_dir).expanduser()))
    elif fasta is not None:
        raise ValueError(f"the genome is the FASTA {fasta}, which has no directory to write to: "
                         "pass redb_dir, the directory of the text files (no tracks are made)")
    else:
        owner = _other_database_of(root / "seq", root.resolve())
        if owner is not None:
            raise ValueError(f"{root / 'seq'} is in the database {owner}: pass redb_dir, a directory "
                             "of your own for the text files, or install the files in that database")
        out_dir = root / "seq" / "redb"

    kinds = {"flen": "length", "gc": "gc"}
    if mapab_expr is not None:
        kinds["map"] = "mapability"
    headers = {f"{re_seq}.frags": "", f"{re_seq}.fends": "fend\tchr\tcoord\n", f"{re_seq}.frags_cont": ""}
    descriptions = {}
    for kind, what in kinds.items():
        column = f"redb.{re_seq}_map" if kind == "map" else kind
        header = f"chrom\tstart\tend\t{column}\n"
        headers[f"{re_seq}_{kind}"] = header
        # re_frags_to_fends_tab.pl prints this header to a handle it never opened
        headers[f"fe{re_seq}_{kind}"] = "" if kind == "flen" else header
        descriptions[f"redb.{re_seq}_{kind}"] = f"{re_seq} {'gc content' if kind == 'gc' else 'fragment ' + what}"
        descriptions[f"redb.fe{re_seq}_{kind}"] = f"{re_seq} fragment end {what}"

    track_names = [] if fasta is not None else list(descriptions)
    args = "" if mapab_track is None else f", mapab_track={mapab_track!r}"
    chroms = pm.gintervals_all()
    first_id = total = 0
    with contextlib.ExitStack() as stages:
        stages.enter_context(_shared._with_umask())
        files, publish = stages.enter_context(_stage_files(out_dir, list(headers), overwrite))
        # entered after the files, so that a failure to publish the tracks takes the files back too
        dirs = (dict(zip(track_names, stages.enter_context(_tracks._stage_tracks(track_names, overwrite)),
                         strict=True)) if track_names else {})
        for name, header in headers.items():
            files[name].write(header)
        indexed = _tracks._db_is_indexed(str(root))
        batch: list[tuple[str, _Fragments]] = []

        def write_batch() -> None:
            mapab = [None] * len(batch) if mapab_expr is None else _mapab_values(mapab_expr, batch)
            for (chrom, frags), values in zip(batch, mapab, strict=True):
                _write_text(files, re_seq, chrom, frags, values)
                if dirs:
                    _write_tracks(dirs, re_seq, chrom, frags, values, indexed)
            batch.clear()

        for chrom, size in zip(chroms["chrom"].astype(str), chroms["end"], strict=True):
            frags = _Fragments(_read_sequence(chrom, int(size)), re_seq.encode(), first_id)
            first_id += frags.num_sites
            total += len(frags)
            batch.append((chrom, frags))
            if sum(len(f) for _, f in batch) >= _BATCH or len(batch) >= 1000:
                write_batch()
        if batch:
            write_batch()
        if total == 0:
            raise ValueError(f"the genome has no {re_seq} fragment")
        for name, track_dir in dirs.items():
            _tracks._write_created_attrs_at_path(
                track_dir, descriptions[name], f'gdb_install_redb(groot, "{re_seq}"{args})')
        publish()
    if fasta is not None:
        warnings.warn(f"the genome is the FASTA {fasta}, which has no tracks directory: the files are in "
                      f"{out_dir} and no redb tracks were created", PymishaWarning, stacklevel=user_stacklevel())
    return total
