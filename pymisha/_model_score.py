"""``gseq_model_score``: a sequence model's output on windows the caller places, and
``gtrack_create_from_model``: its output over the genome as tracks."""
from __future__ import annotations

import contextlib
import datetime
import errno
import heapq
import json
import numbers
import os
import queue
import re
import secrets
import shutil
import socket
import sys
import threading
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ._log import user_stacklevel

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
                 ntracks: int, fn: str) -> np.ndarray | None:
    """One chromosome of output on the track's bins, or None if it holds no bin."""
    from . import _model_vt

    size = sizes[c]
    w = _model_vt.plan_grid([c], [0], [size], sizes, seq_len, span, step, bin_size, offset)
    _, bstart, _, win, ob, _ = _model_vt.bins_of(w, span, bin_size, sizes)
    if not len(bstart):
        return None     # no bin from offset on: the writer fills it with NaN
    with _errors(fn), _model_vt.in_pieces():    # every window is new: the cache would only evict
        out = _model_vt._on_host(_model_vt.run_model(model, w, chrom_names, bins=bins, keep=keep,
                                                     kept=(win, ob), name=fn))
    dense = np.full((-(-int(size) // bin_size), ntracks), np.nan, dtype=np.float32)
    dense[bstart // bin_size] = out
    dense[~np.isfinite(dense)] = np.nan
    return dense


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
            ended.wait()
        except BaseException as exc:        # noqa: BLE001 - raised below
            stop.set()
            interrupt = interrupt or exc
    if interrupt is not None:
        raise interrupt


def _largest_first(sizes: Any) -> list[int]:
    """Chromosome indices, largest first (genome order on a tie)."""
    return sorted(range(len(sizes)), key=lambda c: -int(sizes[c]))


def _score_genome(models: list[Any], writer: Any, plan: dict[str, Any], chroms: list[int] | None = None) -> None:
    """Score every chromosome on *models*, largest first, writing on another thread.

    One model runs in the calling thread, as a model virtual track does, so the caller's
    thread-local state (torch autocast, the current device) and its interrupts apply to it.
    Several models run on a thread each and take chromosomes off a queue, so a model only
    ever holds the chromosome it is scoring. The writes go to a thread of their own, so the
    next chromosome is scored while the last one is still being written. The first failure
    in any thread, whatever its type, stops the others and is raised here, which makes the
    writer roll the tracks back. This returns only once the writer has. *chroms* limits the
    chromosomes scored, in the order given.
    """
    jobs: queue.Queue = queue.Queue()
    for c in _largest_first(plan["sizes"]) if chroms is None else chroms:
        jobs.put(c)
    # ponytail: one writer thread. The filer sets the write rate, not this code, and the bound
    # keeps at most one scored chromosome per model waiting in the queue.
    scored: queue.Queue = queue.Queue(maxsize=len(models))
    stop = threading.Event()
    done = threading.Event()        # every model has returned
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

    def score(model: Any) -> None:
        while not stop.is_set():
            try:
                c = jobs.get_nowait()
            except queue.Empty:
                return
            dense = _score_chrom(model, c, **plan)
            if dense is None:
                continue
            while not stop.is_set():        # waits here rather than growing the queue
                with contextlib.suppress(queue.Full):
                    scored.put((plan["chrom_names"][c], dense), timeout=0.2)
                    break
            del dense       # not held while the next chromosome is scored

    def worker(model: Any) -> None:
        try:
            score(model)
        finally:
            with _BUSY_LOCK:
                _BUSY.discard(id(model))

    def write() -> None:
        while not stop.is_set():
            finished = done.is_set()        # read before the get: no put can follow it
            try:
                name, dense = scored.get(timeout=0.2)
            except queue.Empty:
                if finished:
                    return
                continue
            writer._write_dense(name, (dense[:, j] for j in range(plan["ntracks"])))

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
                with _BUSY_LOCK:
                    _BUSY.add(id(m))
                try:
                    t.start()
                except BaseException:
                    with _BUSY_LOCK:
                        _BUSY.discard(id(m))
                    raise
            for t in workers:   # a worker checks for the stop between chromosomes, not inside one
                t.join()
    except BaseException:       # an interrupt or the one model failing: the workers stop after
        stop.set()              # the chromosome they are on
        raise
    finally:
        done.set()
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


def gtrack_create_from_model(model: Any, heads: list[str] | None = None, prefix: str = "", suffix: str = "",
                             stride: int | None = None, description: str = "", overwrite: bool = False,
                             attrs: dict[str, Any] | None = None, offset: int | None = None,
                             rank: int | None = None, world_size: int | None = None,
                             staging: str | os.PathLike[str] | None = None) -> list[str]:
    """
    Write a sequence model's output over the whole genome as Dense tracks, one per head.

    The model runs once over the genome for all the heads together, one
    chromosome at a time. The values are those :func:`gextract` gives for a
    model virtual track of the head (``pm.gvtrack_create(name, model,
    head=head, stride=stride, offset=offset)``) with ``iterator=model.bin_size``;
    :func:`gtrack_create` over such a virtual track writes one head per call
    and runs the model again for each.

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
    heads : list of str, optional
        The heads to write, names out of ``model.track_names``. Default: all.
    prefix, suffix : str
        The track of a head is named ``prefix + head + suffix``.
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
        the process with the fewest base pairs so far. Give both with
        ``staging``.
    staging : str or path-like, optional
        The directory the processes write into, the same for all of them, on
        a filesystem that every process and the call of
        :func:`gtrack_create_from_model_finish` see, outside the database's
        tracks directory. On the database's filesystem the finish call links
        the files into the tracks instead of copying them. It is created if
        missing and outlives the call. It must be empty or hold only the
        files of this same run: a directory with files of a run with other
        arguments, or with other files, is refused.

    Returns
    -------
    list of str
        The names of the tracks created, in the order of the heads. With
        ``staging``, the names of the tracks that
        :func:`gtrack_create_from_model_finish` will create.

    Notes
    -----
    The tracks have the model's ``bin_size``. Bins the model does not predict
    (a last bin cut by the chromosome end, the bins before ``offset``) are
    NaN, and so are infinite values, which the virtual track returns as they
    are. The session cache of model outputs is not used.

    One model runs in the calling thread, as a model virtual track does.
    Several models run on a thread each, under the calling thread's torch grad
    and inference modes; other thread-local torch state, such as
    ``torch.autocast`` or the current CUDA device, is not carried over to them,
    so a model that depends on it should set it in its ``score``. Writing runs
    on another thread, so the next chromosome is scored while the last one is
    still being written.

    Memory grows with the largest chromosome. While a chromosome is scored its
    windows are planned at once (more of them at a smaller stride) and the
    model's output for all of them is held, as the model returns it (on the
    device, for a model that returns tensors there), before it becomes one
    float32 array in host memory of the chromosome's bins for the heads
    written.
    Each model can have up to two such arrays waiting to be written, and the
    writer holds one more. The whole run must fit in host memory this way.

    If any model fails, the others stop after the chromosome they are on and no
    track is created. An interrupt returns once the current write ends, with no
    track created unless the tracks were already being published. With several
    models, the models finish the chromosome they are on in the background,
    and a call with any of them is refused until they have.

    With ``staging``, a process writes its chromosomes as the files of the
    tracks into a directory of its own inside ``staging``, and records the
    arguments of the run there: the tracks and heads, bin size, stride,
    offset, the model's ``seq_len``, ``batch_size`` and output bins, the number of
    processes and the split of the chromosomes, the database's chromosomes
    and their sizes, the directories of the tracks relative to the database's
    root, ``description``, ``overwrite`` and ``attrs``. The path of the
    database and the version of pymisha are not recorded, so the processes
    may run on nodes that mount the database at different paths. The model
    itself is not compared either: processes given different models that
    agree on all of the above are accepted, and the tracks then mix their
    outputs. A process whose arguments differ from those another process
    recorded is refused when it starts. Without ``overwrite``, a process also refuses to
    start if a track exists. A process that fails removes its files and
    records the failure; one that is killed leaves its files and is seen as
    unfinished. Run that rank again: it starts over and replaces what it wrote
    before, and the files of the other ranks are kept. pymisha never removes a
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
    """
    from . import _model_vt
    from .intervals import gintervals_all
    from .tracks import gtrack_writer

    fn = "gtrack_create_from_model"
    if not isinstance(prefix, str) or not isinstance(suffix, str):
        raise ValueError(f"{fn}: prefix and suffix must be strings")
    ranked = _rank_args(rank, world_size, staging, fn)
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
    keep = _keep(names, heads, fn)
    tracks = [prefix + h + suffix for h in (names if heads is None else heads)]
    genome = gintervals_all()
    plan = {
        "chrom_names": [str(c) for c in genome["chrom"]],
        "sizes": genome["end"].to_numpy(dtype=np.int64),
        "seq_len": seq_len, "span": span, "step": step, "offset": offset, "bin_size": bin_size, "bins": bins,
        "keep": keep, "ntracks": len(tracks), "fn": fn,
    }

    if ranked is not None:
        rank_, world, path = ranked
        _outside_tracks(path, fn)
        run = _run(plan, tracks, names if heads is None else list(heads), names, batch, world,
                   description, overwrite, attrs, fn)
        _score_rank(models, plan, run, rank_, path, fn)
        return tracks
    with gtrack_writer(tracks, bin_size, description, overwrite, attrs) as writer:
        _score_genome(models, writer, plan)
    return tracks


# The staging directory of gtrack_create_from_model's ranks. All of it is private:
#   rank-<r>.json           the record of rank r: the arguments of the run ("plan"), its
#                           state (running, failed or done), and the directory of its files
#   rank-<r>.<token>/       the files of one run of rank r, as <track>/<chrom>
#   finished.json           written by gtrack_create_from_model_finish once it has published
#   .<name>.<token>         a record being written, renamed over <name> when complete
_STAGING_FORMAT = 1
_STAGING_ENTRY = re.compile(r"rank-(0|[1-9][0-9]*)(\.json|\.[0-9a-f]{12})|finished\.json"
                            r"|\.(rank-(0|[1-9][0-9]*)|finished)\.json\.[0-9a-f]{12}"
                            r"|\.nfs[0-9a-fA-F]+")      # what NFS renames a file removed while open to
_RECORD = re.compile(r"rank-(0|[1-9][0-9]*)\.json")
_DATA = re.compile(r"rank-(0|[1-9][0-9]*)\.[0-9a-f]{12}")
# os.link errors that mean the filesystem cannot link these two paths
_NO_LINK = {errno.EXDEV, errno.EPERM, errno.EMLINK, errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOSYS}


def _rank_args(rank: Any, world_size: Any, staging: Any, fn: str) -> tuple[int, int, Path] | None:
    """``(rank, world_size, staging)`` checked, or None when none of them is given."""
    from . import _model_vt

    given = [x is not None for x in (rank, world_size, staging)]
    if not any(given):
        return None
    if not all(given):
        raise ValueError(f"{fn}: rank, world_size and staging go together; give all three or none")
    if not _model_vt._positive_int(world_size):
        raise ValueError(f"{fn}: world_size must be a positive integer, got {world_size!r}")
    if (not isinstance(rank, numbers.Integral) or isinstance(rank, (bool, np.bool_))
            or not 0 <= int(rank) < int(world_size)):
        raise ValueError(f"{fn}: rank must be an integer from 0 to world_size - 1 ({int(world_size) - 1}), "
                         f"got {rank!r}")
    return int(rank), int(world_size), _staging_path(staging, fn)


def _staging_path(staging: Any, fn: str) -> Path:
    path = os.fspath(staging) if isinstance(staging, (str, os.PathLike)) else None
    if not isinstance(path, str) or not path:
        raise ValueError(f"{fn}: staging must be the path of a directory, got {staging!r}")
    return Path(os.path.abspath(path))


def _outside_tracks(path: Path, fn: str) -> None:
    """Refuse a staging directory where a database scan would read it."""
    from . import _shared

    real = os.path.realpath(path)
    for root in (_shared._GROOT, _shared._UROOT):
        if root is None:
            continue
        tracks = os.path.realpath(os.path.join(root, "tracks"))
        if real == tracks or real.startswith(tracks + os.sep):
            raise ValueError(f"{fn}: the staging directory {path} is inside the tracks directory of the "
                             f"database {root}; give a directory outside it")


def _split(sizes: list[int], world_size: int) -> list[int]:
    """The rank of each chromosome: largest first, each to the rank with the fewest base pairs
    so far, the lowest rank on a tie. Every rank computes the same split."""
    owner = [0] * len(sizes)
    loads = [(0, r) for r in range(world_size)]        # a heap
    for c in _largest_first(sizes):
        load, r = heapq.heappop(loads)
        owner[c] = r
        heapq.heappush(loads, (load + int(sizes[c]), r))
    return owner


def _run(plan: dict[str, Any], tracks: list[str], heads: list[str], names: list[str], batch: int,
         world_size: int, description: str, overwrite: bool, attrs: dict[str, Any] | None,
         fn: str) -> dict[str, Any]:
    """The arguments of a run of ranks, as its records hold them."""
    from .tracks import _validate_track_name, _writer_attrs

    for t in tracks:
        _validate_track_name(t)
    if attrs is not None and not isinstance(attrs, dict):
        raise ValueError(f"{fn}: attrs must be a dict of attribute name -> value")
    if attrs and not all(isinstance(k, str) and k for k in attrs):
        raise ValueError(f"{fn}: attrs keys must be non-empty strings")
    sizes = [int(s) for s in plan["sizes"]]
    run = {
        "track_dirs": _track_dirs(tracks),
        "tracks": tracks, "heads": heads, "track_names": names,
        "seq_len": int(plan["seq_len"]), "bin_size": int(plan["bin_size"]), "bins": int(plan["bins"]),
        "span": int(plan["span"]), "batch_size": int(batch), "stride": int(plan["step"]),
        "offset": int(plan["offset"]),
        "chroms": plan["chrom_names"], "sizes": sizes,
        "world_size": world_size, "split": _split(sizes, world_size),
        "description": str(description), "overwrite": bool(overwrite),
        "attrs": _writer_attrs(tracks, attrs),
    }
    out: dict[str, Any] = json.loads(json.dumps(run))      # as a record reads back
    return out


def _track_dirs(tracks: list[str]) -> list[str]:
    """The directories the tracks are created in, relative to the working database's root, so
    that a database mounted at another path on another node gives the same."""
    from . import _shared
    from .tracks import _track_dir_for_create

    root = os.path.realpath(str(_shared._GROOT))
    return [os.path.relpath(os.path.realpath(_track_dir_for_create(t)), root) for t in tracks]


def _write_json(path: Path, name: str, obj: Any) -> None:
    """Write ``path / name`` whole or not at all: other processes read it at any time."""
    from .tracks import _fsync_dir

    tmp = path / f".{name}.{secrets.token_hex(6)}"
    try:
        with open(tmp, "w") as f:
            json.dump(obj, f, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path / name)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise
    _fsync_dir(path)


def _records(path: Path, fn: str) -> dict[int, dict[str, Any]]:
    """The records of the ranks in a staging directory, by rank. Any file gtrack_create_from_model
    did not write is an error: the directory is someone else's."""
    out: dict[int, dict[str, Any]] = {}
    for entry in sorted(os.listdir(path)):
        if not _STAGING_ENTRY.fullmatch(entry):
            raise ValueError(f"{fn}: {path} holds {entry!r}, which gtrack_create_from_model did not write; "
                             "give a new or empty staging directory")
        m = _RECORD.fullmatch(entry)
        if m is None:
            continue
        rank = int(m.group(1))
        try:
            with open(path / entry) as f:
                rec = json.load(f)
        except (OSError, ValueError) as exc:
            raise ValueError(f"{fn}: cannot read {path / entry}: {exc}") from None
        data = _DATA.fullmatch(str(rec.get("data"))) if isinstance(rec, dict) else None
        if (data is None or int(data.group(1)) != rank or rec.get("format") != _STAGING_FORMAT
                or rec.get("rank") != rank or not isinstance(rec.get("plan"), dict)):
            raise ValueError(f"{fn}: {path / entry} is not a record of this version of "
                             "gtrack_create_from_model")
        out[rank] = rec
    return out


# the arguments of a run in the order a difference is reported, the one a user changed first
_RUN_KEYS = ("tracks", "heads", "track_names", "seq_len", "bin_size", "bins", "span", "batch_size", "stride",
             "offset", "world_size", "split", "chroms", "sizes", "track_dirs", "description", "overwrite", "attrs")


def _differs(theirs: dict[str, Any], ours: dict[str, Any], who: str, us: str) -> str:
    """The first argument two runs differ in, as a phrase."""
    keys = [*_RUN_KEYS, *sorted((set(theirs) | set(ours)) - set(_RUN_KEYS))]
    key = next(k for k in keys if theirs.get(k) != ours.get(k))
    a, b = theirs.get(key), ours.get(key)
    if len(repr(a)) + len(repr(b)) <= 100:
        return f"{who} has {key} {a!r}, {us} {b!r}"
    return f"{who} and {us} differ in {key}"


def _published(path: Path) -> str | None:
    """How the finish call described the publication of a staging directory, or None."""
    try:
        with open(path / "finished.json") as f:
            done = json.load(f)
    except (FileNotFoundError, NotADirectoryError):
        return None
    except (OSError, ValueError):
        return f"{path} was already published"
    if not isinstance(done, dict):
        return f"{path} was already published"
    return (f"{path} was already published on {done.get('date')}, as the tracks "
            f"{', '.join(map(str, done.get('tracks', [])))}")


def _score_rank(models: list[Any], plan: dict[str, Any], run: dict[str, Any], rank: int, path: Path,
                fn: str) -> None:
    """Score this rank's share of the chromosomes into a directory of its own in *path*."""
    from . import _shared
    from .tracks import _ensure_track_absent, _fsync_tree, _TrackWriter

    if os.path.lexists(path) and not path.is_dir():
        raise ValueError(f"{fn}: staging must be a directory, but {path} is not one")
    records = _records(path, fn) if path.is_dir() else {}
    published = _published(path)
    if published is not None:
        raise ValueError(f"{fn}: {published}; give another staging directory")
    for r, rec in sorted(records.items()):
        if rec["plan"] != run:
            raise ValueError(f"{fn}: {path} holds the files of a run with other arguments: "
                             f"{_differs(rec['plan'], run, f'its rank {r}', 'this call')}. Give another "
                             "staging directory, or remove this one if that run is abandoned")
    tracks = run["tracks"]
    if not run["overwrite"]:        # what the publication would refuse, before the scoring
        for t in tracks:
            _ensure_track_absent(t)
    with _shared._with_umask():
        path.mkdir(parents=True, exist_ok=True)
    data = path / f"rank-{rank}.{secrets.token_hex(6)}"
    record = {"format": _STAGING_FORMAT, "rank": rank, "plan": run, "data": data.name, "state": "running",
              "host": socket.gethostname(), "pid": os.getpid()}
    _write_json(path, f"rank-{rank}.json", record)
    _remove_data(path, rank)        # this rank's earlier runs, finished or not: it starts over
    mine = [c for c in _largest_first(run["sizes"]) if run["split"][c] == rank]
    writer = None
    try:
        with _shared._with_umask():
            for t in tracks:
                (data / t).mkdir(parents=True)
        writer = _TrackWriter(tracks, [data / t for t in tracks], run["bin_size"])
        _score_genome(models, writer, plan, mine)
        _fsync_tree(data)
    except BaseException as exc:
        if writer is not None:
            writer._close()
        shutil.rmtree(data, ignore_errors=True)
        with contextlib.suppress(Exception):
            _write_json(path, f"rank-{rank}.json",
                        {**record, "state": "failed", "error": f"{type(exc).__name__}: {exc}"})
        raise
    chroms = [run["chroms"][c] for c in mine]
    _write_json(path, f"rank-{rank}.json", {**record, "state": "done", "chroms": chroms,
                                             "written": [c for c in chroms if c in writer._written]})


def _remove_data(path: Path, rank: int | None = None) -> None:
    """Remove the files of *rank* (of every rank if None) from the staging directory *path*."""
    for entry in os.listdir(path):
        m = _DATA.fullmatch(entry)
        if m is not None and (rank is None or int(m.group(1)) == rank):
            shutil.rmtree(path / entry, ignore_errors=True)


def _place(src: Path, dst: Path, size: int, link: bool, mode: int, fn: str) -> bool:
    """Put the staged file *src* at *dst*, a hard link if *link*, else a copy. Returns whether
    links work."""
    try:
        got = os.stat(src).st_size
    except FileNotFoundError:
        raise ValueError(f"{fn}: {src} is missing; run its rank again") from None
    if got != size:
        raise ValueError(f"{fn}: {src} holds {got} bytes, not {size}; run its rank again")
    if link:
        try:
            os.link(src, dst)
            return True
        except OSError as exc:
            if exc.errno not in _NO_LINK:
                raise
    shutil.copyfile(src, dst)
    os.chmod(dst, mode)
    return False


def gtrack_create_from_model_finish(staging: str | os.PathLike[str]) -> list[str]:
    """
    Create the tracks that the processes of a :func:`gtrack_create_from_model` run wrote into ``staging``.

    Call it once every process (``rank`` 0 to ``world_size - 1``) has
    returned, in the database the processes ran in (which may be mounted at
    another path here) and in the directory (:func:`gdir_cd`) they ran in.
    The database is recognized by its chromosomes and their sizes. The
    tracks take the ``description`` and ``attrs`` the processes were given,
    and are published as one unit, as :func:`gtrack_writer` publishes them:
    if anything fails, no track is created, and the tracks being replaced
    (``overwrite=True``) are kept.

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
    from . import _shared
    from .intervals import gintervals_all
    from .tracks import _end_writer, _stage_tracks, _TrackWriter

    fn = "gtrack_create_from_model_finish"
    _shared._checkroot()
    path = _staging_path(staging, fn)
    if not path.is_dir():
        raise ValueError(f"{fn}: there is no directory {path}")
    records = _records(path, fn)
    published = _published(path)
    if published is not None:
        raise ValueError(f"{fn}: {published}")
    if not records:
        raise ValueError(f"{fn}: no rank of gtrack_create_from_model has written to {path}")
    first = min(records)
    run = records[first]["plan"]
    for r, rec in sorted(records.items()):
        if rec["plan"] != run:
            raise ValueError(f"{fn}: the ranks in {path} were given different arguments: "
                             f"{_differs(rec['plan'], run, f'rank {r}', f'rank {first}')}")
    world = run["world_size"]
    problems = []
    for r in range(world):
        got = records.get(r)
        if got is None:
            problems.append(f"rank {r} has not run")
        elif got.get("state") == "running":
            problems.append(f"rank {r} has not finished (it started on {got.get('host')} as process "
                            f"{got.get('pid')}, and is still running or was killed)")
        elif got.get("state") == "failed":
            problems.append(f"rank {r} failed ({got.get('error')})")
        elif got.get("state") != "done":
            problems.append(f"rank {r} is in an unknown state")
    if problems:
        raise ValueError(f"{fn}: the tracks of {path} cannot be created: {'; '.join(problems)}. Run "
                         f"{'that rank' if len(problems) == 1 else 'those ranks'} again, then {fn} again")

    chroms, sizes, split = run["chroms"], run["sizes"], run["split"]
    order = _largest_first(sizes)
    times: dict[str, int] = dict.fromkeys(chroms, 0)
    for r in range(world):
        rec = records[r]
        share = [chroms[c] for c in order if split[c] == r]
        written = rec.get("written")
        if (rec.get("chroms") != share or not isinstance(written, list)
                or len(set(written)) != len(written) or not set(written) <= set(share)):
            raise ValueError(f"{fn}: rank {r} did not score its share of the chromosomes; run it again")
        if not (path / rec["data"]).is_dir():
            raise ValueError(f"{fn}: the files of rank {r} ({path / rec['data']}) are missing; run it again")
        for c in share:
            times[c] += 1
    off = [c for c, n in times.items() if n != 1]
    if off:
        raise ValueError(f"{fn}: chromosome {off[0]} was scored by {times[off[0]]} ranks, not 1")

    groot = str(_shared._GROOT)
    genome = gintervals_all()
    if [str(c) for c in genome["chrom"]] != chroms or [int(e) for e in genome["end"]] != sizes:
        raise ValueError(f"{fn}: the chromosomes of the working database {groot} or their sizes are not "
                         "those the ranks scored; call gsetroot on the ranks' database first")
    tracks: list[str] = run["tracks"]
    for t, here, planned in zip(tracks, _track_dirs(tracks), run["track_dirs"], strict=True):
        if here != planned:
            raise ValueError(f"{fn}: the track {t} would be created at {here} in the database, but the ranks "
                             f"ran for {planned}; call gdir_cd to the directory the ranks ran in")

    bin_size = run["bin_size"]
    size_of = dict(zip(chroms, sizes, strict=True))
    with _stage_tracks(tracks, run["overwrite"]) as stage_dirs:
        writer = _TrackWriter(tracks, stage_dirs, bin_size, groot)
        link = True
        for r in range(world):
            data = path / records[r]["data"]
            for chrom in records[r]["written"]:
                nbytes = 4 + 4 * -(-size_of[chrom] // bin_size)
                for t, stage_dir in zip(tracks, stage_dirs, strict=True):
                    link = _place(data / t / chrom, stage_dir / chrom, nbytes, link, writer._mode, fn)
                writer._written.add(chrom)
        _end_writer(writer, run["description"], run["attrs"])

    try:
        _write_json(path, "finished.json", {"format": _STAGING_FORMAT, "tracks": tracks,
                                            "date": datetime.datetime.now().ctime(),
                                            "host": socket.gethostname()})
    except OSError as exc:
        warnings.warn(f"{fn}: the tracks were created, but {path} could not be marked as published "
                      f"({exc}); remove it", stacklevel=user_stacklevel())
    else:
        _remove_data(path)      # the tracks hold them now
    return tracks
