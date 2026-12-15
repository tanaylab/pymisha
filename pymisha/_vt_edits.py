"""The edits of a virtual track (``gvtrack_create(..., edits=, anchor=)``) as literal edits.

An edits table made by the ``gseq_edit_*`` functions addresses the genome by chromosome (a
``chrom`` column) or a row of the query's iterator (a ``row`` column without ``chrom``). A literal
edit is ``(chrom or row, start, end, seq)``: the bases ``seq`` in place of ``[start, end)``.
Transplants and reverse complements are read from the genome and shuffles are drawn with the
seed rule of ``gseq_extract_edited``, so one table gives the same bases there and here.

A ``chrom`` table is made literal once, at ``gvtrack_create`` (:func:`literal`). A ``row`` table
is kept with its shuffle seeds fixed and made literal at each query against that query's
iterator (:func:`literal_rows`).
"""

from __future__ import annotations

import re
import warnings
from typing import Any

import numpy as np
import pandas as pd

_ANCHORS = ("left", "right", "center")
_OPS = ("seq", "copy", "revcomp", "shuffle")
# the columns an op reads besides start and end
_OP_COLUMNS = {"seq": ("seq",), "copy": ("chrom_src", "start_src", "end_src", "strand_src"),
               "shuffle": ("k", "seed")}
_BASES = re.compile("[ACGTNacgtn]*")
# How far from its row's interval an edit of a row table may lie before query_rows warns that
# nothing reads it, for a virtual track that is not a model: more than any sequence function reads
# past an interval. The warning is for rows numbered wrongly, whose edits are far away.
_FAR = 1000


def refuse(name: str, cfg: dict) -> None:
    """Raise for a virtual track with edits, on a path that does not apply them."""
    if cfg.get("edits") is not None:
        raise NotImplementedError(f"Virtual track {name}: edits are not supported here yet")


def _table(edits: Any, name: str) -> pd.DataFrame:
    """The edits table, checked, with a fresh index (its order decides between insertions)."""
    if not isinstance(edits, pd.DataFrame):
        raise ValueError(f"Virtual track {name}: edits must be a DataFrame made by the gseq_edit_* functions")
    for c in ("start", "end", "op"):
        if c not in edits.columns:
            raise ValueError(f"Virtual track {name}: edits need a '{c}' column (make them with the "
                             f"gseq_edit_* functions)")
    if "chrom" not in edits.columns and "row" not in edits.columns:
        raise ValueError(f"Virtual track {name}: edits need a 'chrom' column (edits of the genome) or a "
                         f"'row' column (edits of the rows of the query's iterator)")
    by = "chrom" if "chrom" in edits.columns else "row"
    if edits[by].isna().any():
        raise ValueError(f"Virtual track {name}: the '{by}' column of edits has missing values; a table "
                         f"addresses every edit by 'chrom' or every edit by 'row'")
    if by == "row" and not _whole(edits["row"]).all():
        raise ValueError(f"Virtual track {name}: the 'row' column of edits must hold whole numbers, "
                         f"the 0-based rows of the query's iterator")
    for c in ("start", "end"):
        bad = np.flatnonzero(~_whole(edits[c]))
        if len(bad):
            raise ValueError(f"Virtual track {name}: the '{c}' of the edit in row {int(bad[0])} of the "
                             f"edits table is {edits[c].iloc[int(bad[0])]!r}; positions must be whole "
                             f"numbers in the int64 range")
    ops = set(map(str, pd.unique(edits["op"])))
    unknown = sorted(ops - set(_OPS))
    if unknown:
        raise ValueError(f"Virtual track {name}: unknown edit op {unknown[0]!r}")
    for op in sorted(ops):
        missing = [c for c in _OP_COLUMNS.get(op, ()) if c not in edits.columns]
        if missing:
            raise ValueError(f"Virtual track {name}: edits with op {op!r} need a '{missing[0]}' column "
                             f"(make them with the gseq_edit_* functions)")
    return edits.reset_index(drop=True)


def _whole(col: pd.Series) -> np.ndarray:
    """Per value of a column, whether it is a finite whole number in the int64 range (a bool is not)."""
    if col.dtype == bool:
        return np.zeros(len(col), dtype=bool)
    v = pd.to_numeric(col, errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
    with np.errstate(invalid="ignore"):
        ok: np.ndarray = np.isfinite(v) & (v == np.floor(v)) & (np.abs(v) < 2.0 ** 63)
    return ok


def _genome() -> tuple[list[str], dict[str, int]]:
    """The chromosome names in genome order, and their sizes."""
    from .intervals import gintervals_all

    g = gintervals_all()
    names = [str(c) for c in g["chrom"]]
    return names, dict(zip(names, g["end"].to_numpy(dtype=np.int64).tolist(), strict=True))


def _canonical(chroms: Any, sizes: dict[str, int], name: str, what: str) -> np.ndarray:
    """Chromosome names as the database's names (an alias such as "1" resolved)."""
    from ._shared import _with_canonical_chroms

    df = _with_canonical_chroms(pd.DataFrame({"chrom": np.asarray(chroms, dtype=object)}))
    out: np.ndarray = df["chrom"].astype(str).to_numpy(dtype=object)
    bad = [c for c in pd.unique(out) if c not in sizes]
    if bad:
        raise ValueError(f"Virtual track {name}: {what} on chromosome {bad[0]}, which is not in the genome")
    return out


def _read(chrom: np.ndarray, start: np.ndarray, end: np.ndarray, minus: Any = None) -> list[str]:
    """The genome at each interval (case kept; reverse complemented where ``minus``); "" for an
    empty one. Every string has the interval's length: bases the sequence file does not hold (a
    file shorter than its chromosome) read as "N", as past a chromosome end."""
    from .sequence import gseq_extract

    out = [""] * len(chrom)
    at = np.flatnonzero(end > start)
    if len(at):
        df = pd.DataFrame({"chrom": chrom[at], "start": start[at], "end": end[at]})
        rev = np.zeros(len(at), dtype=bool) if minus is None else np.asarray(minus, dtype=bool)[at]
        if minus is not None:
            df["strand"] = np.where(rev, -1, 1)
        n = (end - start)[at]
        for i, s, k, r in zip(at.tolist(), gseq_extract(df), n.tolist(), rev.tolist(), strict=True):
            if len(s) < k:      # the missing bases are the interval's last, first when reversed
                s = s.rjust(k, "N") if r else s.ljust(k, "N")
            out[i] = s
    return out


def _torch(name: str) -> Any:
    try:
        import torch
    except ImportError:
        raise ImportError(f"Virtual track {name}: shuffle edits need torch") from None
    return torch


def _shuffled(ed: pd.DataFrame, at: np.ndarray, chrom: np.ndarray, s: np.ndarray, e: np.ndarray,
              name: str) -> list[str]:
    """The bases of the shuffle edits at rows ``at``, drawn as ``gseq_extract_edited`` draws them:
    one generator per (k, seed) in sorted order, each over its edits in table order, on the CPU;
    a negative seed draws from torch's global generator."""
    torch = _torch(name)
    from ._gpu_edit import decode, encode, shuffle_codes

    kk = ed["k"].to_numpy()[at].astype(np.int64)
    seed = ed["seed"].to_numpy()[at].astype(np.int64)
    out = [""] * len(at)
    for k, sd in sorted(set(zip(kk.tolist(), seed.tolist(), strict=True))):
        g = None if sd < 0 else torch.Generator(device="cpu").manual_seed(sd)
        sub = np.flatnonzero((kk == k) & (seed == sd))
        segs = _read(chrom[at[sub]], s[at[sub]], e[at[sub]])
        flat, lens = encode([x.upper() for x in segs])
        codes = np.full((len(sub), int(lens.max())), 4, dtype=np.uint8)
        valid = np.arange(codes.shape[1]) < lens[:, None]
        codes[valid] = flat
        res = decode(shuffle_codes(torch.as_tensor(codes), int(k), g))
        for i, r, n in zip(sub.tolist(), res, lens.tolist(), strict=True):
            out[i] = r[:n]
    return out


def _bases(ed: pd.DataFrame, chrom: np.ndarray, s: np.ndarray, e: np.ndarray, sizes: dict[str, int],
           name: str) -> list[str]:
    """The bases each edit writes, upper case, in table order."""
    op = ed["op"].to_numpy()
    out = [""] * len(ed)

    def put(at: np.ndarray, seqs: list[str]) -> None:
        for i, x in zip(at.tolist(), seqs, strict=True):
            out[i] = x.upper()

    at = np.flatnonzero(op == "seq")
    if len(at):
        seqs = ed["seq"].to_numpy()[at].tolist()
        for i, x in zip(at.tolist(), seqs, strict=True):
            if not isinstance(x, str):
                raise ValueError(f"Virtual track {name}: an edit that writes a sequence has no 'seq' "
                                 f"(row {i} of the edits table)")
            if _BASES.fullmatch(x) is None:
                raise ValueError(f"Virtual track {name}: the 'seq' of the edit in row {i} of the edits "
                                 f"table is {x!r}; bases must be A, C, G, T or N")
        put(at, seqs)
    at = np.flatnonzero(op == "copy")
    if len(at):
        for col in ("start_src", "end_src"):
            if not _whole(ed[col].iloc[at]).all():
                raise ValueError(f"Virtual track {name}: {col} must contain whole numbers in the int64 range")
        src = _canonical(ed["chrom_src"].to_numpy()[at], sizes, name, "a transplant source")
        a = ed["start_src"].to_numpy()[at].astype(np.int64)
        b = ed["end_src"].to_numpy()[at].astype(np.int64)
        if (a < 0).any() or (b < a).any() or (b > np.array([sizes[c] for c in src], dtype=np.int64)).any():
            raise ValueError(f"Virtual track {name}: a transplant source is not an interval inside a "
                             f"chromosome of the genome")
        put(at, _read(src, a, b, ed["strand_src"].to_numpy()[at] == -1))
    at = np.flatnonzero(op == "revcomp")
    if len(at):
        put(at, _read(chrom[at], s[at], e[at], np.ones(len(at), dtype=bool)))
    at = np.flatnonzero(op == "shuffle")
    if len(at):
        put(at, _shuffled(ed, at, chrom, s, e, name))
    return out


def _ref_case(seq: str, ref: str) -> str:
    """``seq`` with each base in the case of the reference base it replaces."""
    if ref.isupper():
        return seq
    if ref.islower():
        return seq.lower()
    return "".join(b.lower() if r.islower() else b for b, r in zip(seq, ref, strict=True))


def _literal(ed: pd.DataFrame, chrom: np.ndarray, group: np.ndarray, sizes: dict[str, int],
             anchor: str | None, name: str, where: Any) -> pd.DataFrame:
    """Literal edits of a checked table: ``chrom`` is the chromosome each edit is on and ``group``
    an integer per edit, equal for edits that address one sequence (edits are sorted by it and
    must not overlap inside it). ``where(i)`` names the sequence of edit i in an error.

    Returns the columns ``at`` (position of the edit in the table), ``start``, ``end``, ``seq``.
    """
    s, e = ed["start"].to_numpy().astype(np.int64), ed["end"].to_numpy().astype(np.int64)
    size = np.array([sizes[c] for c in chrom], dtype=np.int64)
    bad = np.flatnonzero((e < s) | (s < 0) | (e > size))
    if len(bad):
        i = int(bad[0])
        why = "has end < start" if e[i] < s[i] else "is not inside its chromosome"
        raise ValueError(f"Virtual track {name}: the edit [{s[i]}, {e[i]}) of {where(i)} {why}")
    seqs = _bases(ed, chrom, s, e, sizes, name)
    m = np.fromiter((len(x) for x in seqs), dtype=np.int64, count=len(seqs))
    pad = np.zeros(len(seqs), dtype=np.int64)       # N written for reference past the chromosome end
    if anchor is None:
        # every edit keeps the length: (bases + reference after the edit) over the wider of the
        # replaced span and the bases. Past the chromosome end the reference reads as N, and the
        # part of a span that would lie there is not written.
        dropped = np.count_nonzero((s == size) & (m > 0))
        if dropped:
            warnings.warn(
                f"Virtual track {name}: anchor=None dropped {dropped} insertion{'s' if dropped > 1 else ''} "
                "at the chromosome end "
                "because there are no following bases to overwrite",
                UserWarning, stacklevel=3,
            )
        fill = np.maximum(e - s - m, 0)
        after = _read(chrom, e, np.minimum(e + fill, size))
        e = np.minimum(s + np.maximum(e - s, m), size)
        m = e - s
        have = np.fromiter((len(x) + len(f) for x, f in zip(seqs, after, strict=True)), dtype=np.int64,
                           count=len(seqs))
        pad = np.maximum(m - have, 0)
        seqs = [(x + f.upper()).ljust(n, "N")[:n] for x, f, n in zip(seqs, after, m.tolist(), strict=True)]
    keep = (e > s) | (m > 0)        # an edit that replaces nothing by nothing is dropped
    at = np.flatnonzero(keep)
    at = at[np.lexsort((at, e[at] > s[at], s[at], group[at]))]      # insertions first at one start
    g, s, e, m = group[at], s[at], e[at], m[at]
    clash = np.flatnonzero((g[1:] == g[:-1]) & (s[1:] < e[:-1]))
    if len(clash):
        i, j = int(clash[0]), int(clash[0]) + 1
        raise ValueError(f"Virtual track {name}: edits of {where(int(at[i]))} overlap: [{s[i]}, {e[i]}) "
                         f"and [{s[j]}, {e[j]})" + (" (with anchor=None an edit covers the wider of "
                                                    "its span and its bases)" if anchor is None else ""))
    seqs = [seqs[i] for i in at.tolist()]
    same = np.flatnonzero((e - s == m) & (m > 0))       # length kept: the case of the reference
    for i, ref in zip(same.tolist(), _read(chrom[at][same], s[same], e[same]), strict=True):
        seqs[i] = _ref_case(seqs[i], ref)
    for i in np.flatnonzero(pad[at]).tolist():      # the N of the fill stays upper case
        k = int(pad[at][i])
        seqs[i] = seqs[i][:-k] + "N" * k
    return pd.DataFrame({"at": at, "start": s, "end": e, "seq": pd.Series(seqs, dtype=object)})


def literal(edits: pd.DataFrame, anchor: str | None, name: str) -> pd.DataFrame:
    """The literal edits of a ``chrom`` table against the current genome.

    Returns ``chrom`` (the database's name), ``start``, ``end`` (int64) and ``seq`` (the bases
    written in place of ``[start, end)``), sorted by chromosome in genome order, start, insertions
    before the edit that starts at their position, then table order. Bases of an edit that keeps
    the length have the case of the reference bases they replace; others are upper case. With
    ``anchor=None`` every edit is converted to one that keeps the length. Raises ``ValueError``
    naming the virtual track for edits of a chromosome that overlap.
    """
    ed = _table(edits, name)
    if "chrom" not in ed.columns:
        raise ValueError(f"Virtual track {name}: edits have no 'chrom' column")
    names, sizes = _genome()
    chrom = _canonical(ed["chrom"], sizes, name, "an edit")
    cid = {c: i for i, c in enumerate(names)}
    group = np.array([cid[c] for c in chrom], dtype=np.int64)
    out = _literal(ed, chrom, group, sizes, anchor, name, lambda i: f"chromosome {chrom[i]}")
    at = out.pop("at").to_numpy()
    out.insert(0, "chrom", pd.Series(chrom[at], dtype=object))
    return out


def literal_rows(edits: pd.DataFrame, rows: pd.DataFrame, anchor: str | None, name: str) -> pd.DataFrame:
    """The literal edits of a ``row`` table against ``rows``, the intervals of a query's iterator.

    ``row`` is the 0-based position of a row of ``rows``; positions are coordinates on that
    row's chromosome. Returns ``row``, ``chrom`` (of the row), ``start``, ``end`` and ``seq`` as
    :func:`literal`, sorted by row first; edits of one row must not overlap. Raises ``ValueError``
    naming the virtual track for a ``row`` outside ``rows``.
    """
    ed = _table(edits, name)
    if "row" not in ed.columns:
        raise ValueError(f"Virtual track {name}: edits have no 'row' column")
    row = ed["row"].to_numpy().astype(np.int64)
    if len(row) and (row.min() < 0 or row.max() >= len(rows)):
        bad = int(row[(row < 0) | (row >= len(rows))][0])
        raise ValueError(f"Virtual track {name}: edits address row {bad}, but the iterator has "
                         f"{len(rows)} rows (rows are counted from 0)")
    sizes = _genome()[1]
    chrom = _canonical(rows["chrom"].to_numpy()[row], sizes, name, "an iterator row")
    out = _literal(ed, chrom, row, sizes, anchor, name, lambda i: f"row {row[i]}")
    at = out.pop("at").to_numpy()
    out.insert(0, "chrom", pd.Series(chrom[at], dtype=object))
    out.insert(0, "row", row[at])
    return out


def by_row(cfg: dict) -> bool:
    """Whether the virtual track's edits are a ``row`` table."""
    return cfg.get("edits") is not None and cfg.get("edits_by") == "row"


def rows_unsupported(name: str) -> ValueError:
    """The error of a query that cannot apply a ``row`` table."""
    return ValueError(
        f"Virtual track {name}: its edits address rows of the iterator (a 'row' table), which only "
        f"gextract applies (without device=), with an intervals DataFrame as both the intervals and "
        f"the iterator: gextract(expr, lib, iterator=lib)")


def refuse_rows(*exprs: Any) -> None:
    """Raise for a track expression among ``exprs`` (strings, or lists of them; anything else is
    skipped) that uses a virtual track with a ``row`` table. Called by the functions that
    summarise, screen or store an expression: they merge their scope or evaluate it in parts,
    so the rows they scan are not the rows of the caller's iterator."""
    from . import _shared

    if not _shared._VTRACKS:
        return
    from .expr import _find_vtracks_in_expr

    flat = [e for x in exprs for e in (x if isinstance(x, (list, tuple)) else [x]) if isinstance(e, str)]
    for e in flat:
        for name in _find_vtracks_in_expr(e):
            if by_row(_shared._VTRACKS.get(name) or {}):
                raise rows_unsupported(name)


def query_rows(name: str, cfg: dict, intervals: Any, iterator: Any) -> pd.DataFrame:
    """The literal edits (:func:`literal_rows`) of a virtual track with a ``row`` table for a
    query over ``intervals`` with ``iterator``.

    The scan gives each row of an intervals iterator once, with its position as ``intervalID``,
    only when the intervals are the iterator: other intervals cut its rows, merge repeated ones
    and number the result by their own rows. So the iterator must be a DataFrame of intervals and
    the intervals the same object or an equal one (chromosomes by the database's names, starts
    and ends); anything else raises ``ValueError`` naming the virtual track.
    """
    from ._shared import _with_canonical_chroms

    cols = ["chrom", "start", "end"]
    if not isinstance(iterator, pd.DataFrame) or not set(cols) <= set(iterator.columns):
        raise ValueError(
            f"Virtual track {name}: its edits address rows of the iterator (a 'row' table), so the "
            f"iterator must be a DataFrame of intervals, the one given as the intervals too: "
            f"gextract(expr, lib, iterator=lib)")
    same = intervals is iterator
    if not same and isinstance(intervals, pd.DataFrame) and set(cols) <= set(intervals.columns) \
            and len(intervals) == len(iterator):
        a, b = _with_canonical_chroms(intervals[cols]), _with_canonical_chroms(iterator[cols])
        same = all(np.array_equal(a[c].to_numpy(), b[c].to_numpy()) for c in cols)
    if not same:
        raise ValueError(
            f"Virtual track {name}: its edits address rows of the iterator (a 'row' table), so the "
            f"intervals of the query must be the iterator itself: gextract(expr, lib, iterator=lib). "
            f"Other intervals cut and merge the iterator's rows")
    out = literal_rows(cfg["edits"], iterator, cfg.get("anchor"), name)
    far = _FAR
    if cfg.get("kind") == "model":      # its windows reach less than two input windows past a row
        far = 2 * int(cfg["src"].seq_len)
    far += max(abs(int(cfg.get("sshift") or 0)), abs(int(cfg.get("eshift") or 0)))
    warn_far(out, iterator, far, f"Virtual track {name}", "iterator row")
    return out


def warn_far(literal: pd.DataFrame, rows: pd.DataFrame, far: int, who: str, what: str) -> None:
    """Warn (once) for the literal edits of :func:`literal_rows` that lie more than ``far`` bp
    from the interval of the row they address: nothing reads them, which for a ``row`` table
    nearly always means rows numbered wrongly. Edits of a row with a deletion (an edit that writes
    fewer bases than it replaces) are not counted: the deletion can bring them into view."""
    if not len(literal):
        return
    r = literal["row"].to_numpy(dtype=np.int64)
    s, e = literal["start"].to_numpy(dtype=np.int64), literal["end"].to_numpy(dtype=np.int64)
    a = pd.to_numeric(rows["start"]).to_numpy(dtype=np.int64)[r]
    b = pd.to_numeric(rows["end"]).to_numpy(dtype=np.int64)[r]
    shorter = e - s > literal["seq"].str.len().to_numpy(dtype=np.int64)
    deleting = np.isin(r, r[shorter])
    out = np.flatnonzero(((e < a - far) | (s > b + far)) & ~deleting)
    if len(out):
        i = int(out[0])
        warnings.warn(
            f"{who}: {len(out)} of {len(literal)} edits are far from the {what} they address and "
            f"change nothing (the first: [{s[i]}, {e[i]}) for row {r[i]}, which is [{a[i]}, {b[i]}) "
            f"on {literal['chrom'].iloc[i]}); rows are counted from 0", stacklevel=2)


def warn_unseeded(edits: Any, name: str) -> None:
    """Warn for an edits table with shuffles that have no seed: each virtual track made from it
    draws its own bases."""
    if not isinstance(edits, pd.DataFrame) or not {"op", "seed"} <= set(edits.columns):
        return
    seed = pd.to_numeric(edits["seed"], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
    with np.errstate(invalid="ignore"):
        if ((edits["op"] == "shuffle").to_numpy() & (seed < 0)).any():
            warnings.warn(
                f"Virtual track {name}: the edits have shuffles without a seed, so this virtual track "
                f"draws its own bases; give seed= to gseq_edit_shuffle so that virtual tracks built "
                f"from this table read the same bases", stacklevel=3)


def prepare(edits: Any, anchor: str | None, name: str) -> dict[str, Any]:
    """The registry fields of a virtual track's edits: ``edits`` (the literal edits of a ``chrom``
    table, or a ``row`` table with a seed drawn for its unseeded shuffles), ``edits_by``
    ("chrom" or "row") and ``anchor``. A ``row`` column next to ``chrom`` is ignored."""
    if anchor is not None and not (isinstance(anchor, str) and anchor in _ANCHORS):
        raise ValueError(f'Virtual track {name}: anchor must be "left", "right", "center" or None, '
                         f"not {anchor!r}")
    ed = _table(edits, name)
    if "chrom" in ed.columns:
        return {"edits": literal(ed, anchor, name), "edits_by": "chrom", "anchor": anchor}
    if "seed" in ed.columns:
        unseeded = ((ed["op"] == "shuffle") & (ed["seed"] < 0)).to_numpy()
        if unseeded.any():
            ed.loc[unseeded, "seed"] = int(_torch(name).randint(0, 2**31 - 1, (1,)))
    return {"edits": ed, "edits_by": "row", "anchor": anchor}
