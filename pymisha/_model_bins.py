"""gseq_model_observed and gseq_model_to_intervals: tracks and arrays in a model's output bins."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ._model_score import gseq_model_info, gseq_model_intervals
from ._shared import _checkroot
from .extract import gextract_matrix


def _output_spans(model: Any, windows: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
    """The output interval of each window, and the model's number of bins and bin size."""
    spans = gseq_model_intervals(model, windows)     # checks the model and the windows
    if isinstance(model, dict):
        return spans, int(model["bins"]), int(model["bin_size"])
    size = int(model.bin_size)
    if len(spans) == 0:
        return spans, gseq_model_info(model)["bins"], size
    return spans, int(spans["end"].iloc[0] - spans["start"].iloc[0]) // size, size


def gseq_model_observed(model: Any, windows: pd.DataFrame, tracks: str | list[str], *,
                        pad: bool = False) -> np.ndarray:
    """
    Return track values in the output bins of a sequence model.

    The part of each window that the model's output covers
    (:func:`gseq_model_intervals`) is read with :func:`gextract_matrix` in bins
    of ``bin_size``.

    Parameters
    ----------
    model : object or dict
        A model or the dictionary of :func:`gseq_model_info`, as
        :func:`gseq_model_intervals` takes it. A dictionary needs no model.
    windows : DataFrame
        The model's input windows, as :func:`gseq_model_score` takes them.
    tracks : str or list of str
        One or more track expressions.
    pad : bool, default False
        As in :func:`gextract_matrix`: if True, a bin that is not wholly inside
        its chromosome is NaN, else it is an error.

    Returns
    -------
    numpy.ndarray
        float64 of shape ``(len(windows), bins, n_tracks)``, also for one
        track. Windows are in the order given and tracks in the order of
        *tracks*.

    See Also
    --------
    gseq_model_to_intervals : The values as a table of genomic bins.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> info = dict(seq_len=64, bins=2, bin_size=16)
    >>> windows = pm.gintervals("1", [984, 4984], [1048, 5048])
    >>> pm.gseq_model_observed(info, windows, "dense_track").shape
    (2, 2, 1)
    """
    fn = "gseq_model_observed"
    exprs = [tracks] if isinstance(tracks, str) else tracks
    if not isinstance(exprs, list) or not exprs or not all(isinstance(t, str) for t in exprs):
        raise ValueError(f"{fn}: tracks must be a track expression or a non-empty list of them, got {tracks!r}")
    spans, bins, size = _output_spans(model, windows)
    if len(spans) == 0:      # gextract_matrix takes at least one interval
        _checkroot()
        return np.empty((0, bins, len(exprs)))
    # gextract_matrix drops the last axis for one expression
    out: np.ndarray = gextract_matrix(exprs, spans, iterator=size, pad=pad)
    return out.reshape(len(spans), bins, len(exprs))


def gseq_model_to_intervals(model: Any, windows: pd.DataFrame, values: np.ndarray, *,
                            heads: list[str], include_indices: bool = True) -> pd.DataFrame:
    """
    Return a table of a model's output bins with one column of values per head.

    Parameters
    ----------
    model : object or dict
        A model or the dictionary of :func:`gseq_model_info`, as
        :func:`gseq_model_intervals` takes it. A dictionary needs no model or
        database.
    windows : DataFrame
        The model's input windows, as :func:`gseq_model_score` takes them.
    values : array
        Shape ``(len(windows), bins, len(heads))``: predictions of
        :func:`gseq_model_score`, or tracks of :func:`gseq_model_observed`.
    heads : list of str
        The names of the columns of *values*, in the order of its last axis.
        They are only column names: they are not looked up in the model.
    include_indices : bool, default True
        Keep the ``window_idx`` and ``bin_idx`` columns. With False they are
        left out, and a head may have either name.

    Returns
    -------
    DataFrame
        ``gseq_model_intervals(model, windows, per_bin=True)`` followed by one
        column per name in *heads*, of the dtype of *values*:
        ``values[i, b, j]`` is in row ``i * bins + b`` of column ``heads[j]``.
        Nothing is saved; to save it with :func:`gintervals_save`, pass
        ``include_indices=False`` if ``window_idx`` and ``bin_idx`` are not
        wanted.

    Examples
    --------
    >>> import numpy as np
    >>> import pymisha as pm
    >>> info = dict(seq_len=64, bins=2, bin_size=16)
    >>> windows = pm.gintervals("1", [984], [1048])
    >>> values = np.array([[[0.25], [0.5]]])
    >>> pm.gseq_model_to_intervals(info, windows, values, heads=["atac"])
      chrom  start   end  window_idx  bin_idx  atac
    0  chr1   1000  1016           0        0  0.25
    1  chr1   1016  1032           0        1  0.50
    """
    fn = "gseq_model_to_intervals"
    values = np.asarray(values)
    if (not isinstance(heads, (list, tuple)) or not heads or not all(isinstance(h, str) and h for h in heads)
            or len(set(heads)) != len(heads)):
        raise ValueError(f"{fn}: heads must be a non-empty list of distinct, non-empty names, got {heads!r}")
    spans, bins, _ = _output_spans(model, windows)     # one row per window, not yet per bin
    if not isinstance(include_indices, (bool, np.bool_)):
        raise ValueError(f"{fn}: include_indices must be True or False")
    indices = ("window_idx", "bin_idx")
    taken = [h for h in heads if h in spans.columns or (include_indices and h in indices)]
    if taken:
        raise ValueError(f"{fn}: a head cannot be named {taken[0]!r}, which is a column of the table")
    shape = (len(spans), bins, len(heads))
    if values.shape != shape:
        raise ValueError(f"{fn}: values has shape {values.shape}, expected (windows, bins, heads) = {shape}")
    table = gseq_model_intervals(model, windows, per_bin=True)
    if not include_indices:
        table = table.drop(columns=list(indices))
    columns = pd.DataFrame(values.reshape(len(table), len(heads)), columns=list(heads), copy=True)
    return pd.concat([table, columns], axis=1)
