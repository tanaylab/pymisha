"""``gseq_model_score``: a sequence model's output on windows the caller places."""
from __future__ import annotations

import contextlib
import queue
import sys
import threading
from typing import Any

import numpy as np
import pandas as pd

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
                 span: int, step: int, bin_size: int, bins: int, keep: list[int] | None,
                 ntracks: int, fn: str) -> np.ndarray | None:
    """One chromosome of output on the track's bins, or None if it holds no bin."""
    from . import _model_vt

    size = sizes[c]
    w = _model_vt.plan_grid([c], [0], [size], sizes, seq_len, span, step, bin_size)
    _, bstart, _, win, ob, _ = _model_vt.bins_of(w, span, bin_size, sizes)
    if not len(bstart):
        return None     # shorter than a bin: the writer fills it with NaN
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


def _score_genome(models: list[Any], writer: Any, plan: dict[str, Any]) -> None:
    """Score every chromosome on *models*, largest first, writing on another thread.

    One model runs in the calling thread, as a model virtual track does, so the caller's
    thread-local state (torch autocast, the current device) and its interrupts apply to it.
    Several models run on a thread each and take chromosomes off a queue, so a model only
    ever holds the chromosome it is scoring. The writes go to a thread of their own, so the
    next chromosome is scored while the last one is still being written. The first failure
    in any thread, whatever its type, stops the others and is raised here, which makes the
    writer roll the tracks back. This returns only once the writer has.
    """
    jobs: queue.Queue = queue.Queue()
    for c in sorted(range(len(plan["sizes"])), key=lambda c: -int(plan["sizes"][c])):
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
                             attrs: dict[str, Any] | None = None) -> list[str]:
    """
    Write a sequence model's output over the whole genome as Dense tracks, one per head.

    The model runs once over the genome for all the heads together, one
    chromosome at a time. The values are those :func:`gextract` gives for a
    model virtual track of the head (``pm.gvtrack_create(name, model,
    head=head, stride=stride)``) with ``iterator=model.bin_size``;
    :func:`gtrack_create` over such a virtual track writes one head per call
    and runs the model again for each.

    Give a list of models, each on its own device, to use several GPUs: they
    take chromosomes off one queue, largest first. Every chromosome is planned
    and batched on its own, so a model is given the same windows in the same
    batches however many models ran and whichever one took the chromosome.

    Parameters
    ----------
    model : object or list of objects
        A model as :func:`gvtrack_create` takes it: ``seq_len``, ``bin_size``,
        ``track_names`` and ``score(codes)``, with the optional ``batch_size``
        and ``heads`` parameter of ``score``. It runs on the device it holds.
        A list is one model per device, the same model loaded on each; they
        must agree on ``seq_len``, ``bin_size``, ``batch_size``, the number of
        output bins and ``track_names``, and no model may appear twice.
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

    Returns
    -------
    list of str
        The names of the tracks created, in the order of the heads.

    Notes
    -----
    The tracks have the model's ``bin_size``. Bins the model does not predict
    (a last bin cut by the chromosome end) are NaN, and so are infinite
    values, which the virtual track returns as they are. The session cache of
    model outputs is not used.

    One model runs in the calling thread, as a model virtual track does.
    Several models run on a thread each, under the calling thread's torch grad
    and inference modes; other thread-local torch state, such as
    ``torch.autocast`` or the current CUDA device, is not carried over to them,
    so a model that depends on it should set it in its ``score``. Writing runs
    on another thread, so the next chromosome is scored while the last one is
    still being written.

    Memory grows with the largest chromosome. While a chromosome is scored its
    windows are planned at once (more of them at a smaller stride) and the
    model's output for all of them is held, as the model returns it, before it
    becomes one float32 array of the chromosome's bins for the heads written.
    Each model can have up to two such arrays waiting to be written, and the
    writer holds one more. The whole run must fit in host memory this way.

    If any model fails, the others stop after the chromosome they are on and no
    track is created. An interrupt returns once the current write ends, with no
    track created unless the tracks were already being published. With several
    models, the models finish the chromosome they are on in the background,
    and a call with any of them is refused until they have.

    See Also
    --------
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
        for m in models[1:]:
            _model_vt.check_model(m, fn)
            if [str(h) for h in m.track_names] != names:
                raise ValueError(f"{fn}: the models must have the same track_names, in the same order")
            if (_model_vt.model_geometry(m, fn) != (seq_len, bin_size, bins, span)
                    or getattr(m, "batch_size", 64) != batch or getattr(m, "stride", None) != own):
                raise ValueError(f"{fn}: the models must agree on seq_len, bin_size, batch_size, stride "
                                 "and the number of output bins; they are meant to be the same model on "
                                 "several devices")
        if stride is None:      # as gvtrack_create: the model's own stride, else the whole span
            stride = own
        if stride is not None and not _model_vt._positive_int(stride):
            raise ValueError(f"{fn}: stride must be a positive integer, got {stride!r}")
        step = _model_vt.resolve_stride({"stride": stride}, span, bin_size, fn)
    keep = _keep(names, heads, fn)
    tracks = [prefix + h + suffix for h in (names if heads is None else heads)]
    genome = gintervals_all()
    plan = {
        "chrom_names": [str(c) for c in genome["chrom"]],
        "sizes": genome["end"].to_numpy(dtype=np.int64),
        "seq_len": seq_len, "span": span, "step": step, "bin_size": bin_size, "bins": bins,
        "keep": keep, "ntracks": len(tracks), "fn": fn,
    }

    with gtrack_writer(tracks, bin_size, description, overwrite, attrs) as writer:
        _score_genome(models, writer, plan)
    return tracks
