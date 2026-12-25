"""``gseq_model_score``: a sequence model's output on windows the caller places, and
``gtrack_create_from_model``: its output over the genome as tracks."""
from __future__ import annotations

import contextlib
import hashlib
import heapq
import numbers
import os
import queue
import shutil  # noqa: F401 - the rank tests patch shutil.copyfile through this module
import sys
import threading
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import _ranks, _seq_source
from ._shared import _FORKED_WAIT

_FN = "gseq_model_score"

# ids of the models a worker thread is running, which a call must not use again until it ends
_BUSY: set[int] = set()
_BUSY_LOCK = threading.Lock()


@contextlib.contextmanager
def _errors(fn: str = _FN):
    """Errors of the model virtual track code, which name a virtual track, name function ``fn``."""
    try:
        yield
    except (ValueError, ImportError, NotImplementedError) as exc:
        msg = str(exc)
        if f"Virtual track {fn}: " not in msg:
            raise
        raise type(exc)(msg.replace(f"Virtual track {fn}: ", f"{fn}: ")) from None


def _keep(names: list[str], heads: list[str] | None, fn: str) -> list[int] | None:
    """Indices into ``names`` of the heads asked for; None for all."""
    if heads is None:
        return None
    if (not isinstance(heads, (list, tuple)) or not heads or not all(isinstance(h, str) for h in heads)
            or len(set(heads)) != len(heads)):
        raise ValueError(f"{fn}: heads must be a non-empty list of distinct head names, got {heads!r}")
    unknown = [h for h in heads if h not in names]
    if unknown:
        raise ValueError(f"{fn}: {unknown[0]!r} is not a head of the model; heads are {', '.join(names)}")
    return [names.index(h) for h in heads]


def _head_tracks(names: list[str], heads: Any, prefix: str, suffix: str, fn: str) -> tuple[list[str], list[str]]:
    """The heads to write and the track of each: *heads* is None, a list, or a dict of head -> track."""
    if not isinstance(heads, dict):
        _keep(names, heads, fn)
        found = names if heads is None else list(heads)
        return found, [prefix + h + suffix for h in found]
    if prefix or suffix:
        raise ValueError(f"{fn}: heads as a dict gives the tracks their names; prefix and suffix do not go with it")
    found, tracks = list(heads), list(heads.values())
    _keep(names, found, fn)
    if not all(isinstance(t, str) and t for t in tracks):
        raise ValueError(f"{fn}: heads as a dict must map each head to the name of its track, got {heads!r}")
    twice = [t for i, t in enumerate(tracks) if t in tracks[:i]]
    if twice:
        raise ValueError(f"{fn}: two heads were given the track {twice[0]}")
    return found, tracks


def _canonic(intervals: Any, fn: str) -> pd.DataFrame:
    """The *intervals* of a call, sorted and merged."""
    from .extract import _check_scope_arg, _is_2d_intervals, _maybe_load_intervals_set
    from .intervals import gintervals_canonic

    iv = _maybe_load_intervals_set(_check_scope_arg(intervals))
    if _is_2d_intervals(iv):
        raise ValueError(f"{fn}: intervals must be 1D intervals")
    canonic = gintervals_canonic(iv)
    if canonic is None:
        raise ValueError(f"{fn}: intervals is empty")
    return canonic


def _scope(iv: pd.DataFrame, chrom_names: list[str], sizes: np.ndarray, binsize: int
           ) -> list[tuple[np.ndarray, np.ndarray]]:
    """The bins of *binsize* bp that the intervals *iv* (:func:`_canonic`) overlap, as the starts and
    ends of runs of bins, for each chromosome."""
    chrom = pd.Index(chrom_names).get_indexer(iv["chrom"].astype(str))
    start, end = iv["start"].to_numpy(dtype=np.int64), iv["end"].to_numpy(dtype=np.int64)
    out = []
    for c, size in enumerate(sizes):
        mine = chrom == c
        first, last = start[mine] // binsize, -(-end[mine] // binsize)
        new = np.ones(len(first), dtype=bool)       # the intervals are sorted and disjoint, their bins
        new[1:] = first[1:] > last[:-1]             # may meet
        out.append((first[new] * binsize, np.minimum(last[np.roll(new, -1)] * binsize, size)))
    return out


def _models(model: Any, fn: str) -> list[Any]:
    """The models to run, one per device. A list means one worker per entry."""
    # a model may itself be a tuple (a named tuple with a score method)
    models = list(model) if isinstance(model, (list, tuple)) and not hasattr(model, "score") else [model]
    if not models:
        raise ValueError(f"{fn}: model must be a model or a non-empty list of models")
    if len({id(m) for m in models}) != len(models):
        raise ValueError(f"{fn}: the same model was given twice; each worker needs its own model, "
                         "on its own device")
    return models


def _score_chrom(model: Any, c: int, *, chrom_names: list[str], sizes: np.ndarray, seq_len: int,
                 span: int, step: int, offset: int, bin_size: int, bins: int, keep: list[int] | None,
                 ntracks: int, fn: str, seq_root: str = "", send: Any = None,
                 scope: list[tuple[np.ndarray, np.ndarray]] | None = None) -> np.ndarray | None:
    """One chromosome of output on the model's bins, or None if it holds no bin. With *scope*
    (:func:`_scope`), the bins of the windows whose output meets it."""
    from . import _model_vt

    size = sizes[c]
    start, end = ([0], [size]) if scope is None else scope[c]
    w = _model_vt.plan_grid([c] * len(start), start, end, sizes, seq_len, span, step, bin_size, offset)
    _, bstart, _, win, ob, _ = _model_vt.bins_of(w, span, bin_size, sizes)
    if not len(bstart):
        return None     # no bin from offset on: the writer fills it with NaN
    # The nearest-centre rule can leave a consecutive run even with overlapping windows.
    stream = (send is not None and scope is None and len(w.chrom) > getattr(model, "batch_size", 64)
              and np.all(np.diff(bstart) == bin_size) and np.all(win[1:] >= win[:-1]))
    sent = 0

    def emit(rows: np.ndarray) -> None:
        nonlocal sent
        if len(rows):
            first = int(bstart[sent] // bin_size)
            send(c, rows, (first, sent == 0, sent + len(rows) == len(bstart)))
            sent += len(rows)

    with _errors(fn), _model_vt.in_pieces():    # every window is new: the cache would only evict
        result = _model_vt.run_model(model, w, chrom_names, bins=bins, keep=keep, kept=(win, ob),
                                     name=fn, seq_root=seq_root, emit=emit if stream else None)
        if result is None:
            return None
        out = _model_vt._on_host(result)
    if sent:
        emit(np.asarray(out, dtype=np.float32))
        return None
    dense = np.full((-(-int(size) // bin_size), ntracks), np.nan, dtype=np.float32)
    dense[bstart // bin_size] = out
    dense[~np.isfinite(dense)] = np.nan
    return dense


def _contiguous_columns(dense: np.ndarray) -> Iterable[np.ndarray]:
    """Transpose nearby heads together, in row tiles that fit in cache.

    Each block holds at most 128 MiB or one chromosome column if larger.
    Its column views keep it alive until their writes have finished.
    """
    if dense.flags.f_contiguous:
        yield from dense.T
        return
    width = min(32, max(1, (128 << 20) // (len(dense) * dense.itemsize)))
    for start in range(0, dense.shape[1], width):
        group = dense[:, start:start + width]
        block = np.empty(group.T.shape, dtype=dense.dtype)
        for row in range(0, len(group), 2048):
            block[:, row:row + 2048] = group[row:row + 2048].T
        yield from block
        del block


def _track_columns(dense: np.ndarray, bin_size: int, binsize: int, size: int) -> Iterable[np.ndarray]:
    """The columns of *dense* (one chromosome of *size* bp on the model's bins, as
    :func:`_score_chrom` returns it) on the track's bins of *binsize* bp, one at a time.

    On another bin size than the model's, a track bin is the mean of the model bins it
    overlaps, weighted by the overlap, over those with a value (NaN if none has one), as
    ``write`` of gtrack_writer computes it from the model's bins."""
    if binsize == bin_size:
        return _contiguous_columns(dense)
    from .tracks import _dense_bin_columns

    starts = np.arange(len(dense), dtype=np.int64) * bin_size
    return _dense_bin_columns(starts, np.minimum(starts + bin_size, size), dense, binsize, size)


def _in_scope(columns: Iterable[np.ndarray], runs: tuple[np.ndarray, np.ndarray], binsize: int
              ) -> Iterable[np.ndarray]:
    """*columns* on the track's bins of *binsize* bp, NaN outside *runs* of bins (one chromosome of
    :func:`_scope`)."""
    starts, ends = runs
    outside = None
    for col in columns:
        if outside is None:
            outside = np.ones(len(col), dtype=bool)
            for a, b in zip((starts // binsize).tolist(), (-(-ends // binsize)).tolist(), strict=True):
                outside[a:b] = False
        col[outside] = np.nan
        yield col


def _torch_modes() -> Any:
    """The calling thread's torch grad and inference modes, to enter in a worker thread.

    Both are thread-local, so a model run on a worker thread would otherwise lose a
    ``torch.inference_mode()`` the caller entered around the call.
    """
    # ponytail: grad and inference mode only. Autocast, the current CUDA device and other
    # thread-local torch state stay the model's own business with several models, as
    # tgseq2f's models set them inside score; one model runs in the calling thread.
    torch = sys.modules.get("torch")
    if torch is None:
        return contextlib.nullcontext
    grad, inference = torch.is_grad_enabled(), torch.is_inference_mode_enabled()

    def modes() -> contextlib.ExitStack:
        stack = contextlib.ExitStack()
        stack.enter_context(torch.inference_mode(inference))
        stack.enter_context(torch.set_grad_enabled(grad))
        return stack
    return modes


def _wait(ended: threading.Event, stop: threading.Event) -> None:
    """Wait for *ended* through any interrupt, which sets *stop* and is raised once *ended* is set.

    Not ``Thread.join``: an interrupted join can mark a thread that still runs as stopped
    (seen on Python 3.12), after which ``is_alive`` is False and a join returns at once.
    """
    interrupt: BaseException | None = None
    while not ended.is_set():
        try:
            ended.wait(_FORKED_WAIT)    # not without a limit: see _FORKED_WAIT
        except BaseException as exc:        # noqa: BLE001 - raised below
            stop.set()
            interrupt = interrupt or exc
    if interrupt is not None:
        raise interrupt


def _loads(plan: dict[str, Any]) -> Any:
    """What each chromosome costs to score: its base pairs, or with intervals its windows."""
    from . import _model_vt

    if plan["scope"] is None:
        return plan["sizes"]
    return [len(_model_vt.plan_grid([c] * len(start), start, end, plan["sizes"], plan["seq_len"], plan["span"],
                                    plan["step"], plan["bin_size"], plan["offset"]).chrom)
            for c, (start, end) in enumerate(plan["scope"])]


def _largest_first(sizes: Any) -> list[int]:
    """Chromosome indices, largest first (genome order on a tie)."""
    return sorted(range(len(sizes)), key=lambda c: -int(sizes[c]))


def _score_genome(models: list[Any], writer: Any, plan: dict[str, Any], chroms: list[int], *,
                  stream: bool = False) -> None:
    """Score the chromosomes *chroms* on *models*, in the order given, writing on another thread.

    One model runs in the calling thread, as a model virtual track does, so the caller's
    thread-local state (torch autocast, the current device) and its interrupts apply to it.
    Several models run on a thread each and take chromosomes off a queue, so a model only
    ever holds the chromosome it is scoring. The writes go to a thread of their own, so the
    next chromosome is scored while the last one is still being written. The first failure
    in any thread, whatever its type, stops the others and is raised here, which makes the
    writer roll the tracks back. This returns only once the writer has.
    """
    jobs: queue.Queue = queue.Queue()
    for c in chroms:
        jobs.put(c)
    # At most one batch or chromosome per model waits in the queue.
    scored: queue.Queue = queue.Queue(maxsize=len(models))
    stop = threading.Event()
    failures: list[BaseException] = []
    modes = _torch_modes()

    def guarded(body: Any, ended: threading.Event | None = None) -> Any:
        def run(*args: Any) -> None:
            try:
                with modes():
                    body(*args)
            except BaseException as exc:    # noqa: BLE001 - raised in the calling thread
                failures.append(exc)
                stop.set()
            finally:
                if ended is not None:       # after the failure is recorded
                    ended.set()
        return run

    def send(c: int, dense: np.ndarray, part: tuple[int, bool, bool] | None = None) -> None:
        while not stop.is_set():
            with contextlib.suppress(queue.Full):
                scored.put((c, dense, part), timeout=0.2)
                return

    def score(model: Any) -> None:
        while not stop.is_set():
            try:
                c = jobs.get_nowait()
            except queue.Empty:
                return
            dense = _score_chrom(model, c, send=send if stream else None, **plan)
            if dense is not None:
                send(c, dense)
            del dense       # not held while the next chromosome is scored

    def worker(model: Any) -> None:
        try:
            score(model)
        finally:
            with _BUSY_LOCK:
                _BUSY.discard(id(model))

    def write() -> None:
        files: dict = {}
        try:
            drain(files)
        finally:
            with contextlib.ExitStack() as closing:
                for fout in files.values():
                    closing.callback(fout.close)

    def drain(files: dict) -> None:
        while not stop.is_set():
            try:
                item = scored.get(timeout=0.2)
            except queue.Empty:
                continue
            if item is None:
                return
            c, dense, part = item
            del item
            name = plan["chrom_names"][c]
            if part is not None:
                dense[~np.isfinite(dense)] = np.nan
                writer._write_batch(name, _contiguous_columns(dense), files, *part)
                del dense
                continue
            columns = _track_columns(dense, plan["bin_size"], writer._binsize, writer._sizes[name])
            if plan["scope"] is not None:
                columns = _in_scope(columns, plan["scope"][c], writer._binsize)
            writer._write_dense(name, columns)

    wrote = threading.Event()       # the writer has returned
    writing = threading.Thread(target=guarded(write, wrote), name=f"{plan['fn']} write", daemon=True)
    try:
        writing.start()
        if len(models) == 1:
            score(models[0])
        else:
            workers = [threading.Thread(target=guarded(worker), args=(m,), name=f"{plan['fn']} {i}",
                                        daemon=True) for i, m in enumerate(models)]
            for t, m in zip(workers, models, strict=True):
                try:
                    with _BUSY_LOCK:
                        _BUSY.add(id(m))
                    t.start()
                except BaseException as exc:
                    # An interrupt can come once the thread runs: it scores a chromosome and
                    # frees the model itself. A thread that did not start has no ident.
                    if not isinstance(exc, Exception):
                        for _ in range(100):
                            if t.ident is None:
                                time.sleep(0.01)
                    if t.ident is None:
                        with _BUSY_LOCK:
                            _BUSY.discard(id(m))
                    raise
            for t in workers:   # a worker checks for the stop between chromosomes, not inside one
                while t.is_alive():
                    t.join(_FORKED_WAIT)
        # Wake the writer after the last result. A full queue can outlive a failed
        # writer, so check stop between attempts just as the producers do.
        while not stop.is_set():
            with contextlib.suppress(queue.Full):
                scored.put(None, timeout=0.2)
                break
    except BaseException:       # an interrupt or the one model failing: the workers stop after
        stop.set()              # the chromosome they are on
        raise
    finally:
        if writing.ident is not None:       # started
            _wait(wrote, stop)
    if failures:
        raise failures[0]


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
    keep = _keep(names, heads, _FN)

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


def gtrack_create_from_model(model: Any, heads: list[str] | dict[str, str] | None = None,
                             prefix: str = "", suffix: str = "",
                             stride: int | None = None, description: str = "", overwrite: bool = False,
                             attrs: dict[str, Any] | None = None, offset: int | None = None,
                             rank: int | None = None, world_size: int | None = None,
                             staging: str | os.PathLike[str] | None = None,
                             binsize: int | None = None,
                             seq: str | os.PathLike[str] | None = None,
                             intervals: pd.DataFrame | str | None = None) -> list[str]:
    """
    Write a sequence model's output over the whole genome as Dense tracks, one per head.

    With ``intervals``, only over them: the rest of each track is NaN.

    The model runs once over the genome for all the heads together, one
    chromosome at a time. The values are those :func:`gextract` gives for a
    model virtual track of the head (``pm.gvtrack_create(name, model,
    head=head, stride=stride, offset=offset)``) with ``iterator=model.bin_size``;
    :func:`gtrack_create` over such a virtual track writes one head per call
    and runs the model again for each. With another ``binsize``, a track bin
    holds the mean of those values over the bin, weighted by the overlap.

    Give a list of models, each on its own device, to use several GPUs: they
    take chromosomes off one queue, largest first. Every chromosome is planned
    and batched on its own, so a model is given the same windows in the same
    batches however many models ran and whichever one took the chromosome.

    To use several processes, on one node or several, start ``world_size``
    processes (with ``torchrun``, ``accelerate launch``, a Slurm array, ...)
    and call this function in each with its ``rank`` and the same
    ``world_size`` and ``staging``. Each process scores its share of the
    chromosomes into ``staging`` and creates no track. Once every process has
    returned, one call of :func:`gtrack_create_from_model_finish` creates the
    tracks. A process may hold a list of models too.

    Parameters
    ----------
    model : object or list of objects
        A model as :func:`gvtrack_create` takes it: ``seq_len``, ``bin_size``,
        ``track_names`` and ``score(codes)``, with the optional ``batch_size``
        and ``heads`` parameter of ``score``. It runs on the device it holds.
        A list is one model per device, the same model loaded on each; they
        must agree on ``seq_len``, ``bin_size``, ``batch_size``, ``stride``,
        ``offset``, the number of output bins and ``track_names``, and no
        model may appear twice.
    heads : list of str or dict of str to str, optional
        The heads to write, names out of ``model.track_names``. Default: all.
        A dict gives each head it holds the name of its track, in full:
        ``{"CTCF_ES": "pred.ctcf"}``.
    prefix, suffix : str
        The track of a head is named ``prefix + head + suffix``. Not with a
        dict in ``heads``.
    stride : int, optional
        Distance between windows, a multiple of ``model.bin_size`` no larger
        than the model's output span. Default: the model's ``stride``
        attribute if it has one, else the output span, as in
        :func:`gvtrack_create`. With a smaller stride a bin takes the window
        whose centre is nearest, as in a model virtual track.
    description, overwrite, attrs
        As in :func:`gtrack_writer`.
    offset : int, optional
        Where the output span of the first window starts on each chromosome:
        the spans start at ``offset``, ``offset + stride``, ..., as in
        whole-genome inference whose tiling starts there (tgseq2f's
        ``tile_offset``). A multiple of ``model.bin_size`` smaller than the
        stride. Default: the model's ``offset`` attribute if it has one,
        else 0, as in :func:`gvtrack_create`.
    rank, world_size : int, optional
        The number of this process, from 0 to ``world_size - 1``, and the
        number of processes, as ``torch.distributed`` names them. Every
        process splits the chromosomes the same way: largest first, each to
        the process with the fewest base pairs so far (with ``intervals``, by
        the number of windows to score instead of base pairs). Give both with
        ``staging``.
    seq : str or path-like, optional
        Score the sequence of another genome: a FASTA file with its ``.fai``
        index, as :func:`gsetroot` takes one, or the root of another database
        (a designed genome built on the assembly the database holds, for
        example). The chromosomes, the windows and the tracks written stay
        those of the open database, and the other genome must give every
        chromosome the same name and the same size, else the call is refused.
        With ranks it is one of the arguments they must agree on, by the
        absolute path it was given as.
    staging : str or path-like, optional
        The directory the processes write into, the same for all of them, on
        a filesystem that every process and the call of
        :func:`gtrack_create_from_model_finish` see, outside the database's
        tracks directory. On the database's filesystem the finish call links
        the files into the tracks instead of copying them. It is created if
        missing and outlives the call. It must be empty or hold only the
        files of this same run: a directory with files of a run with other
        arguments, or with other files, is refused.
    binsize : int, optional
        Bin size of the tracks in base pairs, any positive integer: it need
        not be a multiple or a divisor of ``model.bin_size``. Default: the
        model's ``bin_size``. At another bin size a track bin holds the mean
        of the model's bins it overlaps, weighted by the overlap, as the
        ``write`` of :func:`gtrack_writer` computes it from the model's bins.
    intervals : DataFrame or str, optional
        Score only these 1D intervals (or the intervals set of this name).
        Every track bin that overlaps one of them holds the value it has
        without ``intervals``, whole also where an interval covers part of
        it, and every other bin is NaN. Only the windows whose output spans
        those bins are scored. The intervals may overlap and be in any order.
        Default: the whole genome.

    Returns
    -------
    list of str
        The names of the tracks created, in the order of the heads. With
        ``staging``, the names of the tracks that
        :func:`gtrack_create_from_model_finish` will create.

    Notes
    -----
    At the model's ``bin_size``, bins the model does not predict (a last bin
    cut by the chromosome end, the bins before ``offset``) are NaN, and so are
    infinite values, which the virtual track returns as they are. At another
    ``binsize`` the mean is over the model bins with a finite value, and a
    track bin is NaN only if it overlaps none: a track bin across ``offset``,
    or across the end of the last whole model bin of a chromosome, holds the
    mean of its part that the model predicts. The last track bin of a
    chromosome ends at the chromosome end, as in any Dense track. The
    session cache of model outputs is not used.

    One model runs in the calling thread, as a model virtual track does.
    Several models run on a thread each, under the calling thread's torch grad
    and inference modes; other thread-local torch state, such as
    ``torch.autocast`` or the current CUDA device, is not carried over to them,
    so a model that depends on it should set it in its ``score``. Writing runs
    on another thread, so the next chromosome is scored while the last one is
    still being written; at another ``binsize`` that thread also computes
    the track bins.

    Windows are planned a chromosome at a time. Without ``staging``,
    ``intervals`` or another ``binsize``, each batch is written while the
    next one is scored, as long as the model returns NumPy float32 arrays,
    and at most one batch per model waits to be written. From the first
    other result on, and in the other cases, the model's output for the
    remaining windows is held as the model returns it (on the
    device, for a model that returns tensors there), before it becomes one
    float32 array in host memory of the chromosome's bins for the heads
    written.
    Each model can have up to two such arrays waiting to be written, and the
    writer holds one more. At another ``binsize`` the writer computes the
    track bins of a chromosome one track at a time, which takes about 80
    bytes per model bin and per track bin of the chromosome on top (1.6 GB
    for chr1 of hg38 from 32 bp to 20 bp, 20 GB to 1 bp). The whole run must
    fit in host memory this way. With ``intervals`` the model's output is
    held for the windows scored only, and the arrays are still of all the
    chromosome's bins.

    If any model fails, the others stop after the chromosome they are on and no
    track is created. An interrupt returns once the current write ends, with no
    track created unless the tracks were already being published. With several
    models, the models finish the chromosome they are on in the background,
    and a call with any of them is refused until they have.

    With ``staging``, a process writes its chromosomes as the files of the
    tracks into a directory of its own inside ``staging``, and records the
    arguments of the run there: the tracks and heads, the model's
    ``bin_size`` and the tracks' ``binsize``, stride, offset, the model's
    ``seq_len``, ``batch_size`` and output bins, the number of
    processes and the split of the chromosomes, the database's chromosomes
    and their sizes, the directories of the tracks relative to the database's
    root, ``description``, ``overwrite``, ``attrs``, the path of ``seq``
    when one is given, and a checksum of ``intervals`` (sorted and merged)
    when they are given. The path of the
    database and the version of pymisha are not recorded, so the processes
    may run on nodes that mount the database at different paths; ``seq`` is,
    so a run whose genome is mounted at different paths must be given that
    one path. The model
    itself is not compared either: processes given different models that
    agree on all of the above are accepted, and the tracks then mix their
    outputs. A process whose arguments differ from those another process
    recorded is refused when it starts. A process also refuses to start if
    an interval set has the name of a track, or, without ``overwrite``, if a
    track exists. A process that fails removes its files and
    records the failure; one that is killed leaves its files and is seen as
    unfinished. Run that rank again: it starts over and replaces what it wrote
    before, and the files of the other ranks are kept. If the process it
    replaces is still running, that process removes its files when it ends
    and raises ``ValueError`` (or the interrupt that stopped it) without
    recording anything, so it cannot undo the new run's record. pymisha
    never removes a
    staging directory, nor the files of another run in it: to change the
    arguments, give another directory or remove this one.

    See Also
    --------
    gtrack_create_from_model_finish : Create the tracks of the processes.
    gtrack_writer : Write values computed elsewhere chromosome by chromosome.
    gvtrack_create : A model as a virtual track.
    gseq_model_score : A model's output on windows the caller places.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> class GcModel:
    ...     seq_len, bin_size, track_names = 64, 16, ["gc"]
    ...     def score(self, codes):
    ...         gc = (codes == 1) | (codes == 2)
    ...         return gc[:, 16:48].reshape(len(codes), 2, 16).mean(axis=2)[:, :, None]
    >>> pm.gtrack_create_from_model(GcModel(), prefix="pred_")
    ['pred_gc']
    >>> pm.gtrack_rm("pred_gc", force=True)

    Only over two intervals, into a track of another name:

    >>> pm.gtrack_create_from_model(GcModel(), heads={"gc": "gc_at_peaks"},
    ...                             intervals=pm.gintervals("1", [1000, 5000], [1200, 5200]))
    ['gc_at_peaks']
    >>> pm.gsummary("gc_at_peaks")[["Total intervals", "NaN intervals"]].astype(int).tolist()
    [62500, 62474]
    >>> pm.gtrack_rm("gc_at_peaks", force=True)
    """
    from . import _model_vt
    from .intervals import gintervals_all
    from .tracks import gtrack_writer

    fn = "gtrack_create_from_model"
    if not isinstance(prefix, str) or not isinstance(suffix, str):
        raise ValueError(f"{fn}: prefix and suffix must be strings")
    if binsize is not None and not _model_vt._positive_int(binsize):
        raise ValueError(f"{fn}: binsize must be a positive integer, got {binsize!r}")
    ranked = _ranks.rank_args(rank, world_size, staging, fn)
    models = _models(model, fn)
    with _BUSY_LOCK:
        busy = any(id(m) in _BUSY for m in models)
    if busy:
        raise ValueError(f"{fn}: a model is still scoring a chromosome for an interrupted call; "
                         "call again once it has finished")
    with _errors(fn):
        seq_len, bin_size, bins, span = _model_vt.model_geometry(models[0], fn)
        names = [str(h) for h in models[0].track_names]
        batch, own = getattr(models[0], "batch_size", 64), getattr(models[0], "stride", None)
        own_offset = getattr(models[0], "offset", None)
        for m in models[1:]:
            _model_vt.check_model(m, fn)
            if [str(h) for h in m.track_names] != names:
                raise ValueError(f"{fn}: the models must have the same track_names, in the same order")
            if (_model_vt.model_geometry(m, fn) != (seq_len, bin_size, bins, span)
                    or getattr(m, "batch_size", 64) != batch or getattr(m, "stride", None) != own
                    or getattr(m, "offset", None) != own_offset):
                raise ValueError(f"{fn}: the models must agree on seq_len, bin_size, batch_size, stride, "
                                 "offset and the number of output bins; they are meant to be the same "
                                 "model on several devices")
        if stride is None:      # as gvtrack_create: the model's own stride, else the whole span
            stride = own
        if stride is not None and not _model_vt._positive_int(stride):
            raise ValueError(f"{fn}: stride must be a positive integer, got {stride!r}")
        step = _model_vt.resolve_stride({"stride": stride}, span, bin_size, fn)
        if offset is None:      # the model's own offset, else 0
            offset = 0 if own_offset is None else own_offset
        if not isinstance(offset, numbers.Integral) or isinstance(offset, (bool, np.bool_)) or offset < 0:
            raise ValueError(f"{fn}: offset must be a non-negative integer, got {offset!r}")
        offset = _model_vt.resolve_offset({"offset": offset}, step, bin_size, fn)
    binsize = bin_size if binsize is None else int(binsize)
    written, tracks = _head_tracks(names, heads, prefix, suffix, fn)
    keep = None if heads is None else _keep(names, written, fn)
    canonic = None if intervals is None else _canonic(intervals, fn)
    genome = gintervals_all()
    chrom_names = [str(c) for c in genome["chrom"]]
    sizes = genome["end"].to_numpy(dtype=np.int64)
    plan = {
        "chrom_names": chrom_names, "sizes": sizes,
        "seq_len": seq_len, "span": span, "step": step, "offset": offset, "bin_size": bin_size, "bins": bins,
        "keep": keep, "ntracks": len(tracks), "fn": fn,
        "scope": None if canonic is None else _scope(canonic, chrom_names, sizes, binsize),
        # the tracks are over every chromosome, so the whole genome must match
        "seq_root": _seq_source.root_for(seq, chrom_names, sizes),
    }

    if ranked is not None:
        rank_, world, path = ranked
        _ranks.outside_tracks(path, fn)
        run = _run(plan, tracks, written, names, batch, binsize, world, description, overwrite, attrs, fn,
                   _seq_source.record(seq), canonic)
        _score_rank(models, plan, run, rank_, path, fn)
        return tracks
    with gtrack_writer(tracks, binsize, description, overwrite, attrs) as writer:
        _score_genome(models, writer, plan, _largest_first(_loads(plan)), stream=binsize == bin_size)
    return tracks


def _split(sizes: list[int], world_size: int) -> list[int]:
    """The rank of each chromosome, given what each costs (:func:`_loads`): largest first, each to
    the rank with the least so far, the lowest rank on a tie. Every rank computes the same split."""
    owner = [0] * len(sizes)
    loads = [(0, r) for r in range(world_size)]        # a heap
    for c in _largest_first(sizes):
        load, r = heapq.heappop(loads)
        owner[c] = r
        heapq.heappush(loads, (load + int(sizes[c]), r))
    return owner


def _share(run: dict[str, Any], rank: int) -> list[int]:
    """The chromosomes of *rank* in the split of *run*, largest first, as indices."""
    return [c for c in _largest_first(run["sizes"]) if run["split"][c] == rank]


def _run(plan: dict[str, Any], tracks: list[str], heads: list[str], names: list[str], batch: int,
         binsize: int, world_size: int, description: str, overwrite: bool, attrs: dict[str, Any] | None,
         fn: str, seq: str | None = None, intervals: pd.DataFrame | None = None) -> dict[str, Any]:
    """The arguments of a run of ranks. A new argument goes here, into _MODEL's keys, and into
    _MODEL's defaults with the value that records of earlier versions stand for."""
    return _ranks.run_of(
        tracks, world_size, description, overwrite, attrs, fn,
        heads=heads, track_names=names,
        seq_len=int(plan["seq_len"]), bin_size=int(plan["bin_size"]), bins=int(plan["bins"]),
        span=int(plan["span"]), batch_size=int(batch), stride=int(plan["step"]), offset=int(plan["offset"]),
        binsize=binsize, seq=seq, intervals=None if intervals is None else _checksum(intervals),
        split=_split([int(s) for s in _loads(plan)], world_size))


def _checksum(iv: pd.DataFrame) -> str:
    """A checksum of the intervals of :func:`_canonic`, whose chromosomes are named as the database's."""
    text = "\n".join(f"{c}\t{s}\t{e}" for c, s, e in zip(iv["chrom"], iv["start"], iv["end"], strict=True))
    return hashlib.sha256(text.encode()).hexdigest()


def _check_shares(records: _ranks.Records, run: dict[str, Any], fn: str) -> None:
    """Each rank scored its share of the chromosomes of the split, and no other."""
    chroms = run["chroms"]
    times: dict[str, int] = dict.fromkeys(chroms, 0)
    for r in range(run["world_size"]):
        rec = records[r]
        share = [chroms[c] for c in _share(run, r)]
        written = rec.get("written")
        if (rec.get("chroms") != share or not isinstance(written, list)
                or len(set(written)) != len(written) or not set(written) <= set(share)):
            raise ValueError(f"{fn}: rank {r} did not score its share of the chromosomes; run it again")
        for c in share:
            times[c] += 1
    off = [c for c, n in times.items() if n != 1]
    if off:
        raise ValueError(f"{fn}: chromosome {off[0]} was scored by {times[off[0]]} ranks, not 1")


# What a run of gtrack_create_from_model records
_MODEL = _ranks.Form(
    "gtrack_create_from_model", function=None, binsize="binsize", did="scored", check=_check_shares,
    keys=("tracks", "heads", "track_names", "seq_len", "bin_size", "bins", "span", "batch_size", "stride",
          "offset", "binsize", "seq", "intervals", "world_size", "split", "chroms", "sizes", "track_dirs",
          "description", "overwrite", "attrs"),
    # pymisha 0.37.0 knew none of these: its tracks have the model's bin size, from the database's
    # sequence over the whole genome
    defaults=lambda plan: {"binsize": plan.get("bin_size"), "seq": None, "intervals": None})


def _score_rank(models: list[Any], plan: dict[str, Any], run: dict[str, Any], rank: int, path: Path,
                fn: str) -> None:
    """Score this rank's share of the chromosomes into a directory of its own in *path*."""
    mine = _share(run, rank)
    loads = _loads(plan)
    with _ranks.rank_files(_MODEL, run, rank, path, fn, share=[run["chroms"][c] for c in mine]) as writer:
        _score_genome(models, writer, plan, sorted(mine, key=lambda c: -int(loads[c])))


def gtrack_create_from_model_finish(staging: str | os.PathLike[str]) -> list[str]:
    """
    Create the tracks that the processes of a :func:`gtrack_create_from_model` run wrote into ``staging``.

    Call it once every process (``rank`` 0 to ``world_size - 1``) has
    returned, in the database the processes ran in (which may be mounted at
    another path here) and in the directory (:func:`gdir_cd`) they ran in.
    The database is recognized by its chromosomes and their sizes. The
    tracks take the ``binsize``, ``description`` and ``attrs`` the processes
    were given, and are published as one unit, as :func:`gtrack_writer`
    publishes them: if anything fails, no track is created, and the tracks
    being replaced (``overwrite=True``) are kept.

    Parameters
    ----------
    staging : str or path-like
        The ``staging`` directory of the processes.

    Returns
    -------
    list of str
        The names of the tracks created, in the order of the heads.

    Raises
    ------
    ValueError
        If a process has not run, has not finished (it is still running, or
        was killed) or failed; if the processes were given different
        arguments, or a process did not write its share of the chromosomes;
        if the chromosomes of the working database, their sizes or the
        directory the tracks would be created in are not those of the
        processes; if the run was
        already published; if ``staging`` holds files
        :func:`gtrack_create_from_model` did not write; or, as in
        :func:`gtrack_writer`, if a track exists and the processes were not
        given ``overwrite=True``.

    Notes
    -----
    A chromosome file of a track is a hard link to the file in ``staging``
    where the two are on one filesystem, and a copy otherwise. Nothing in
    ``staging`` changes until the tracks are published, so after a failure
    the call can be made again once its cause is fixed. Once the tracks are
    published, their files are removed from ``staging``, and the records of
    the run stay there with one of the publication: a second call, or a
    process of another run given the same directory, is refused. The
    directory itself is not removed.

    See Also
    --------
    gtrack_create_from_model : Score the genome, or one process's share of it.
    gtrack_writer : Write values computed elsewhere chromosome by chromosome.

    Examples
    --------
    >>> import shutil, tempfile
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> class GcModel:
    ...     seq_len, bin_size, track_names = 64, 16, ["gc"]
    ...     def score(self, codes):
    ...         gc = (codes == 1) | (codes == 2)
    ...         return gc[:, 16:48].reshape(len(codes), 2, 16).mean(axis=2)[:, :, None]
    >>> staging = tempfile.mkdtemp()

    Each rank runs in a process of its own, started by a launcher; here they
    run one after the other:

    >>> for rank in range(2):
    ...     _ = pm.gtrack_create_from_model(GcModel(), prefix="pred_", rank=rank, world_size=2,
    ...                                     staging=staging)
    >>> pm.gtrack_create_from_model_finish(staging)
    ['pred_gc']
    >>> pm.gtrack_rm("pred_gc", force=True)
    >>> shutil.rmtree(staging)
    """
    return _ranks.publish(_MODEL, staging, "gtrack_create_from_model_finish")
