"""``gseq_model_score``: a sequence model's output on windows the caller places."""
from __future__ import annotations

import contextlib
from typing import Any

import numpy as np
import pandas as pd

_FN = "gseq_model_score"


@contextlib.contextmanager
def _errors():
    """Errors of the model virtual track code, which name a virtual track, name this function."""
    try:
        yield
    except (ValueError, ImportError, NotImplementedError) as exc:
        msg = str(exc)
        if f"Virtual track {_FN}: " not in msg:
            raise
        raise type(exc)(msg.replace(f"Virtual track {_FN}: ", f"{_FN}: ")) from None


def _whole(windows: pd.DataFrame, col: str) -> np.ndarray:
    from ._vt_edits import _whole as whole

    if not whole(windows[col]).all():       # NaN and infinity: not whole numbers
        raise ValueError(f"{_FN}: the '{col}' column of windows must hold whole numbers")
    out: np.ndarray = pd.to_numeric(windows[col]).to_numpy(dtype=np.float64).astype(np.int64)
    return out


def gseq_model_score(model: Any, windows: pd.DataFrame, edits: pd.DataFrame | None = None,
                     anchor: str | None = "center", heads: list[str] | None = None) -> np.ndarray:
    """
    Run a sequence model on given windows of the genome and return all its output.

    Each window is one input of the model: ``seq_len`` bp read from the genome,
    with ``edits`` applied if given, scored by ``model.score``. The result
    holds every output bin of every head for each window. A model virtual
    track (:func:`gvtrack_create` with a model as ``src``) places the windows
    itself, around the intervals a query reads, and reduces the bins to one
    value per row; here the caller places the windows.

    Parameters
    ----------
    model : object
        A model as :func:`gvtrack_create` takes it: ``seq_len``, ``bin_size``,
        ``track_names`` and ``score(codes)``, with the optional ``batch_size``
        (64 by default), ``cache_key`` and ``heads`` parameter of ``score``.
        ``codes`` is ``(n, seq_len)`` int8: 0..3 = A, C, G, T and 4 for any
        other base and for positions outside the chromosome.
    windows : DataFrame
        Intervals (``chrom``, ``start``, ``end``), one per window, each exactly
        ``model.seq_len`` long. A window may start before the chromosome start
        or run past its end; the positions outside read as N (code 4). Windows
        are read on the plus strand: a ``strand`` of -1 is an error.
    edits : DataFrame, optional
        Edits made by the ``gseq_edit_*`` functions, as ``edits=`` of
        :func:`gvtrack_create`. A table with ``row`` gives each window its own
        edits: ``row`` is the 0-based position of the window in ``windows``
        (``pm.gseq_edit_implant(sites, seqs, row=...)``), and the positions
        are coordinates on that window's chromosome. A table with ``chrom``
        edits the genome: every window takes the edits of its chromosome that
        touch it. Edits of one window (one chromosome) must not overlap.
        Shuffle edits need torch.
    anchor : {"center", "left", "right"} or None
        What stays in place in each window when an edit changes the length:
        the window's middle, start or end, as in :func:`gseq_extract_edited`
        (whose default is ``"left"``). ``None`` makes every edit keep the
        length, as in :func:`gvtrack_create`.
    heads : list of str, optional
        The heads to return, names out of ``model.track_names``, in the order
        given. Default: all of ``model.track_names``, in their order. If
        ``score`` has a ``heads`` parameter it gets these names.

    Returns
    -------
    numpy.ndarray
        ``(len(windows), bins, len(heads))``: per window, the model's output
        bins for each head. Always a numpy array in host memory, also when
        ``score`` returns a tensor on a GPU; it has the floating-point type
        ``score`` returned, except bfloat16, which is returned as float32.
        Bin ``b`` of a window covers ``bin_size`` bp starting at
        ``start + (seq_len - bins * bin_size) // 2 + b * bin_size``.

    Notes
    -----
    Windows are scored in batches of ``model.batch_size``. A window that
    touches no edit is read from the reference. If the model has a
    ``cache_key``, outputs go through the session cache of model outputs
    shared with model virtual tracks (see :func:`gvtrack_cache_clear`): a
    window whose sequence was scored before is not scored again.

    See Also
    --------
    gvtrack_create : A model as a virtual track, with ``edits=``.
    gseq_extract_edited : The edited windows themselves, as base codes.
    gvtrack_cache_clear : Empty the cache of model outputs.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()

    A toy model that returns the GC content of each 16 bp bin of the middle
    32 bp of its 64 bp input, on two windows, and on the same windows with
    16 bp of the second one replaced by A's:

    >>> class GcModel:
    ...     seq_len, bin_size, track_names = 64, 16, ["gc"]
    ...     def score(self, codes):      # (n, 64) codes -> (n, 2 bins, 1 head)
    ...         gc = (codes == 1) | (codes == 2)
    ...         return gc[:, 16:48].reshape(len(codes), 2, 16).mean(axis=2)[:, :, None]
    >>> windows = pm.gintervals("1", [984, 4984], [1048, 5048])
    >>> ref = pm.gseq_model_score(GcModel(), windows)
    >>> ref.shape
    (2, 2, 1)
    >>> ko = pm.gseq_edit_implant(1, 5008, "A" * 16)      # row 1: the second window
    >>> alt = pm.gseq_model_score(GcModel(), windows, ko)
    >>> (alt - ref)[:, :, 0].tolist()
    [[0.0, 0.0], [-0.25, -0.25]]
    """
    from . import _model_vt, _shared, _vt_edits
    from .intervals import gintervals_all

    if not isinstance(windows, pd.DataFrame) or any(c not in windows.columns for c in ("chrom", "start", "end")):
        raise ValueError(f"{_FN}: windows must be a DataFrame of intervals (chrom, start, end)")
    with _errors():
        seq_len, _, bins, span = _model_vt.model_geometry(model, _FN)
    names = [str(h) for h in model.track_names]
    keep = None
    if heads is not None:
        if (not isinstance(heads, (list, tuple)) or not heads or not all(isinstance(h, str) for h in heads)
                or len(set(heads)) != len(heads)):
            raise ValueError(f"{_FN}: heads must be a non-empty list of distinct head names, got {heads!r}")
        unknown = [h for h in heads if h not in names]
        if unknown:
            raise ValueError(f"{_FN}: {unknown[0]!r} is not a head of the model; heads are {', '.join(names)}")
        keep = [names.index(h) for h in heads]

    windows = windows.reset_index(drop=True)
    start, end = _whole(windows, "start"), _whole(windows, "end")
    bad = np.flatnonzero(end - start != seq_len)
    if len(bad):
        i = int(bad[0])
        raise ValueError(f"{_FN}: the window in row {i} is {end[i] - start[i]} bp long; every window "
                         f"must be the model's seq_len ({seq_len} bp)")
    if "strand" in windows.columns:
        minus = np.flatnonzero(windows["strand"].isin([-1, "-", "-1"]).to_numpy())
        if len(minus):
            raise ValueError(f"{_FN}: windows are read on the plus strand, but strand is -1 in row "
                             f"{int(minus[0])}")
    genome = gintervals_all()
    chrom_names = [str(c) for c in genome["chrom"]]
    rows = _shared._with_canonical_chroms(windows[["chrom", "start", "end"]])
    chrom = np.asarray(pd.Index(chrom_names).get_indexer(rows["chrom"].astype(str)), dtype=np.int64)
    if (chrom < 0).any():
        raise ValueError(f"{_FN}: a window on chromosome {rows['chrom'].to_numpy()[chrom < 0][0]}, which "
                         f"is not in the genome")
    off = start + (seq_len - span) // 2
    w = _model_vt.Windows(chrom, start, off, off + span)

    literal = None
    if edits is not None:
        with _errors():
            prep = _vt_edits.prepare(edits, anchor, _FN)
            table, owner = prep["edits"], None
            if prep["edits_by"] == "row":
                row = table["row"].to_numpy().astype(np.int64)
                out_of = row[(row < 0) | (row >= len(rows))]
                if len(out_of):
                    raise ValueError(f"{_FN}: edits address row {int(out_of[0])}, but there are "
                                     f"{len(rows)} windows (rows are counted from 0)")
                table = _vt_edits.literal_rows(table, rows, anchor, _FN)
                _vt_edits.warn_far(table, rows, seq_len, _FN, "window")
                owner = np.arange(len(rows), dtype=np.int64)
        if len(table):
            literal = (table, owner, anchor)
    elif anchor is not None and anchor not in _vt_edits._ANCHORS:
        raise ValueError(f'{_FN}: anchor must be "left", "right", "center" or None, not {anchor!r}')

    with _errors():
        out = _model_vt.run_model(model, w, chrom_names, bins=bins, edits=literal, keep=keep, name=_FN)
    return _model_vt._on_host(out)
