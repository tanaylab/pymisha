"""The sequence of a second genome: the ``seq=`` argument of :func:`gseq_onehot`,
:func:`gextract_windows`, :class:`ml.WindowDataset` and :func:`gtrack_create_from_model`.

The tracks, the intervals and the coordinates stay those of the open database; only the bases
come from the genome ``seq`` names, which must give every chromosome that is read the same name
and the same size as the open database does.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, NamedTuple

import numpy as _numpy


class SeqSource(NamedTuple):
    """A genome the bases of a read come from."""

    shown: str
    """The path the caller gave, for messages."""
    root: str
    """The database root its sequence is read through: the root given, or the private root
    :func:`pymisha.db._fasta_root` made for a FASTA."""
    sizes: dict[str, int]
    """The size of each of its chromosomes, by the name the open database would give it."""


# the sources resolved so far: the path given -> (what the file system said about it, the source)
_SOURCES: dict[str, tuple[tuple, SeqSource]] = {}


def _stamp(path: str) -> tuple:
    """What a later call compares the file system against: a resolved source is read again when
    the FASTA, its index, the database's chrom_sizes.txt or the path itself changes."""
    st = os.stat(path)
    of = path if os.path.isfile(path) else os.path.join(path, "chrom_sizes.txt")
    inner = os.stat(of)
    index: tuple = ()
    if of == path:
        # the index _fasta_root reads: next to the path as given, else next to the file it points to
        for fai in (f"{path}.fai", f"{os.path.realpath(path)}.fai"):
            if os.path.exists(fai):
                fst = os.stat(fai)
                index = (fst.st_ino, fst.st_mtime_ns, fst.st_size)
                break
    return (st.st_ino, int(inner.st_mtime), inner.st_size, *index)


def source(seq: Any) -> SeqSource:
    """The genome ``seq`` names: a FASTA with its ``.fai`` index, or the root of a database.

    The result is kept, so a call per batch costs a stat of the path. A FASTA is read through a
    private root, as :func:`gsetroot` reads one.
    """
    from . import _pymisha
    from .db import _fasta_root

    if not isinstance(seq, (str, os.PathLike)) or not os.fspath(seq):
        raise ValueError(f"seq must be the path of a FASTA file with a .fai index, or of a genome "
                         f"database root, got {seq!r}")
    shown = os.fspath(seq)
    path = os.path.abspath(os.path.expanduser(shown))
    if not os.path.exists(path):
        raise FileNotFoundError(f"seq: no FASTA file or database root at {shown}")
    try:
        stamp = _stamp(path)
    except OSError:
        stamp = ()
    held = _SOURCES.get(path)
    if held is not None and held[0] == stamp and stamp:
        return held[1]

    if os.path.isdir(path):
        for name in ("chrom_sizes.txt", "seq"):
            if not os.path.exists(os.path.join(path, name)):
                raise FileNotFoundError(f"seq: the directory {shown} has no {name}, so it is not a "
                                        "genome database root")
        root = path
    else:
        root = str(_fasta_root(Path(path)))
    names, sizes = _pymisha.pm_gdb_chrom_order(root)[:2]
    found = SeqSource(shown, root, {str(n): int(s) for n, s in zip(names, sizes, strict=True)})
    _SOURCES[path] = (stamp, found)
    return found


def check(found: SeqSource, names: list[str], sizes: Any) -> None:
    """Refuse a source that does not have the chromosomes a read needs, under the names the open
    database gives them and with the sizes it gives them."""
    for name, size in zip(names, _numpy.asarray(sizes).tolist(), strict=True):
        theirs = found.sizes.get(str(name))
        if theirs is None:
            other = next((n for n in (f"chr{name}", str(name)[3:]) if n in found.sizes), None)
            also = f" (it has {other}; the names must be the database's)" if other else ""
            listed = ", ".join(list(found.sizes)[:5]) + (", ..." if len(found.sizes) > 5 else "")
            raise ValueError(f"seq={found.shown} has no chromosome {name}, which this read needs{also}. "
                             f"Its chromosomes are {listed}")
        if theirs != int(size):
            raise ValueError(f"seq={found.shown} gives {name} {theirs} bp, the database gives it "
                             f"{int(size)} bp. The windows are the database's coordinates, so the "
                             "two genomes must agree on the size of every chromosome that is read")


def root_for(seq: Any, names: list[str], sizes: Any) -> str:
    """The root the bases of a read come from, checked against the chromosomes it reads; the empty
    string when ``seq`` is None, which reads the open database."""
    if seq is None:
        return ""
    found = source(seq)
    check(found, names, sizes)
    return found.root


def record(seq: Any) -> str | None:
    """``seq`` as a saved argument keeps it (a spec, the record of a rank): the absolute path of
    what the caller gave."""
    if seq is None:
        return None
    source(seq)         # it is a genome, and is read once here
    path: str = os.path.abspath(os.path.expanduser(os.fspath(seq)))
    return path
