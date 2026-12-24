"""gextract_variants: a track expression under single-base substitutions.

Port of R misha's ``R/compute-variants.R``.
"""

from __future__ import annotations

import inspect
import warnings
from typing import Any

import numpy as _numpy
import pandas as _pandas

from . import _model_vt, _shared
from ._safe_eval import UnsafeExpressionError, _eval_namespaces, compile_safe_expression
from ._shared import _checkroot, _coerce_score_thresh, _df2pymisha, _pymisha, _seq_upper
from .expr import _expr_safe_name, _parse_expr_vars
from .extract import _build_vtracks_dict, _can_vtracks_use_cpp, _implicit_iterator, gextract
from .intervals import _normalize_chroms, gintervals_all
from .sequence import gseq_extract
from .vtracks import _compute_vtrack_values, _substitution_spec

_BASES = ("A", "C", "G", "T")
# The three alternative bases of each reference base, in _BASES order.
_ALTS = {"A": ("C", "G", "T"), "C": ("A", "G", "T"), "G": ("A", "C", "T"), "T": ("A", "C", "G")}


def _expr_vtracks(expr: str) -> set[str]:
    _, _, used_vtracks, _ = _parse_expr_vars(
        expr, _shared._track_names_set(), set(_shared._VTRACKS)
    )
    return used_vtracks


def _takes_variants(func) -> bool:
    """Whether *func* has a parameter named ``variants``, passable by keyword, with a default
    (``**kwargs`` alone does not count): ``.ref`` calls it without one."""
    try:
        p = inspect.signature(func).parameters.get("variants")
    except (TypeError, ValueError):
        return False
    return p is not None and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY) and p.default is not p.empty


def _gvariants_sources(expr: str) -> tuple[list[str], list[str]]:
    """The model and the function virtual tracks of *expr*; raises for a function that has no
    parameter named ``variants``."""
    models, funcs = [], []
    for vt in sorted(_expr_vtracks(expr)):
        cfg = _shared._VTRACKS[vt]
        if cfg.get("kind") == "function":
            if not _takes_variants(cfg["src"]):
                raise ValueError(
                    f"Virtual track {vt}: a function source in gextract_variants needs a "
                    "parameter named variants with a default, which takes the substitutions"
                )
            funcs.append(vt)
        elif cfg.get("kind") == "model":
            models.append(vt)
    return models, funcs


def _gvariants_model_keys(models: list[str], runs: dict) -> dict[str, tuple[tuple, tuple]]:
    """Per model virtual track, its run key (model, stride, shifts, as frame_values keys its
    runs) and the model's geometry, cached in *runs*."""
    out = {}
    for vt in models:
        cfg = _shared._VTRACKS[vt]
        model = cfg["src"]
        geometry = runs.get(("geometry", id(model)))
        if geometry is None:
            geometry = runs["geometry", id(model)] = _model_vt.model_geometry(model, vt)
        stride = _model_vt.resolve_stride(cfg, geometry[3], geometry[1], vt)
        out[vt] = ((id(model), stride, int(cfg.get("sshift") or 0), int(cfg.get("eshift") or 0)), geometry)
    return out


def _gvariants_model_heads(models: list[str], runs: dict) -> dict[tuple, list[int]]:
    """Per run key, the heads its model virtual tracks read."""
    heads: dict[tuple, set[int]] = {}
    for vt, (key, _) in _gvariants_model_keys(models, runs).items():
        heads.setdefault(key, set()).add(_model_vt.head_index(_shared._VTRACKS[vt], vt))
    return {k: sorted(v) for k, v in heads.items()}


def _gvariants_frames(b: _pandas.DataFrame, ss: int, es: int):
    """Chromosome index, chromosome sizes, and the frames (rows shifted, cut to the chromosome)."""
    genome = gintervals_all()
    chrom_size = genome["end"].to_numpy(dtype=_numpy.int64)
    c = _pandas.Index(genome["chrom"].astype(str)).get_indexer(b["chrom"].astype(str)).astype(_numpy.int64)
    fs = _numpy.maximum(b["start"].to_numpy(dtype=_numpy.int64) + ss, 0)
    fe = _numpy.minimum(b["end"].to_numpy(dtype=_numpy.int64) + es, chrom_size[c])
    return c, chrom_size, fs, fe


def _gvariants_model_cost(b: _pandas.DataFrame, models: list[str], runs: dict) -> _numpy.ndarray:
    """Per bin, the planned model output of one evaluation of it: over the runs, windows of its
    frame x bins x heads read."""
    keys = _gvariants_model_keys(models, runs)
    cost = _numpy.zeros(len(b))
    for key, heads in _gvariants_model_heads(models, runs).items():
        geometry = next(g for k, g in keys.values() if k == key)
        _, stride, ss, es = key
        _, _, fs, fe = _gvariants_frames(b, ss, es)
        n = fe - fs
        m = _numpy.maximum(-_numpy.floor_divide(-(n - stride), 2 * stride), 0)     # as plan_frames
        cost += _numpy.where(n > 0, 2 * m + 1, 0) * geometry[2] * len(heads)
    return cost


def _gvariants_groups(cost: _numpy.ndarray, limit: int) -> _numpy.ndarray:
    """Group of each item, in order: a new group starts when the next item would take the
    group's total cost over *limit*."""
    group = _numpy.empty(len(cost), dtype=_numpy.int64)
    g, total = 0, 0.0
    for i, c in enumerate(cost.tolist()):
        if total and total + c > limit:
            g, total = g + 1, 0.0
        group[i] = g
        total += c
    return group


def _gvariants_model_reach(
    bins: _pandas.DataFrame, models: list[str], runs: dict
) -> tuple[_numpy.ndarray, _numpy.ndarray]:
    """Per bin, the [lo, hi) the input windows of the model virtual tracks cover (their
    union's hull, cut to the chromosome); lo = hi for a bin with no window."""
    c, chrom_size, _, _ = _gvariants_frames(bins, 0, 0)
    lo = _numpy.full(len(bins), _numpy.iinfo(_numpy.int64).max)
    hi = _numpy.full(len(bins), _numpy.iinfo(_numpy.int64).min)
    for key, geometry in set(_gvariants_model_keys(models, runs).values()):
        seq_len, bin_size, _, span = geometry
        _, stride, ss, es = key
        _, _, fs, fe = _gvariants_frames(bins, ss, es)
        ok = _numpy.flatnonzero(fe > fs)
        w, frame = _model_vt.plan_frames(c[ok], fs[ok], fe[ok], chrom_size, seq_len, span, stride, bin_size)
        ws = _numpy.asarray(w.seq_start, dtype=_numpy.int64)
        _numpy.minimum.at(lo, ok[frame], ws)
        _numpy.maximum.at(hi, ok[frame], ws + seq_len)
    none = lo > hi
    lo, hi = _numpy.maximum(lo, 0), _numpy.minimum(hi, chrom_size[c])
    lo[none] = hi[none] = 0
    return lo, _numpy.maximum(hi, lo)


def _gvariants_range_pairs(b: _pandas.DataFrame, lo: _numpy.ndarray, hi: _numpy.ndarray,
                           variants: _pandas.DataFrame, chrom_rank: dict) -> _pandas.DataFrame:
    """bin, pos, ref, alt, ok: each variant paired with every bin whose [lo, hi) contains it,
    sorted by bin, pos and alt. *variants* is sorted by chromosome rank and position."""
    vkey = _numpy.array([chrom_rank[c] for c in variants["chrom"]], dtype=_numpy.int64) << 40
    vkey += variants["pos"].to_numpy(dtype=_numpy.int64)
    bkey = _numpy.array([chrom_rank[c] for c in b["chrom"].astype(str)], dtype=_numpy.int64) << 40
    first = _numpy.searchsorted(vkey, bkey + lo)
    last = _numpy.searchsorted(vkey, bkey + hi)
    rbin, vi = _model_vt._ranges(first, last - first)
    r = variants.iloc[vi][["pos", "ref", "alt", "ok"]].reset_index(drop=True)
    r.insert(0, "bin", rbin)
    return r.sort_values(["bin", "pos", "alt"], kind="mergesort").reset_index(drop=True)


def _gvariants_reach(expr: str) -> _numpy.ndarray:
    """One row (lo, hi) per sequence vtrack in *expr*: a bin [s, e) of that
    vtrack reads [s + lo, e + hi)."""
    seq_vtracks = {vt for vt in _expr_vtracks(expr) if _shared._VTRACKS[vt].get("src") is None}
    x = _pymisha.pm_gvariants_reach(expr, _build_vtracks_dict(seq_vtracks))
    if not len(x):
        raise ValueError(
            f'Expression "{expr}" has no sequence virtual track, so no substitution can change it'
        )
    return _numpy.asarray(x, dtype=_numpy.int64).reshape(-1, 2)


def _gvariants_eval(
    expr: str,
    chroms: Any,
    starts: Any,
    ends: Any,
    pos: Any,
    base: Any,
    runs: dict | None = None,
) -> _numpy.ndarray:
    """The value of *expr* on each row, with base *base* (0..3 = A, C, G, T;
    ``_model_vt.NO_SUB`` = none) at position *pos* while the row is computed. Rows sorted by
    chromosome and start. *runs* caches the model runs and geometry of model
    virtual tracks (see :func:`_model_vt.frame_values`).

    A substitution is a one-base edit of its row: a sequence virtual track reads each row with
    its row's edit, as a library's rows are read, and a model scores on edited sequence only
    the windows of a row that hold its substitution, taking the others from the run on the
    reference.

    Evaluated the way gextract() evaluates *expr*: in the C++ scanner, or, when
    a virtual track needs pymisha's Python path (a filter, or a source other
    than the sequence or a track), variable by variable and then in Python.
    """
    rows = _pandas.DataFrame({"chrom": [str(c) for c in chroms], "start": starts, "end": ends})
    pos = _numpy.asarray(pos, dtype=_numpy.int64)
    base = _numpy.asarray(base, dtype=_numpy.int64)
    expr_eval, tracks, vtracks, _ = _parse_expr_vars(
        expr, _shared._track_names_set(), set(_shared._VTRACKS)
    )
    models = {vt for vt in vtracks if _shared._VTRACKS[vt].get("kind") == "model"}
    if not models and (not vtracks or _can_vtracks_use_cpp(vtracks)):
        specs = _build_vtracks_dict(vtracks) if vtracks else None
        if specs:
            sub_spec = _substitution_spec(pos, base)
            for vt, spec in specs.items():
                if _shared._VTRACKS[vt].get("src") is None:     # a sequence virtual track
                    spec.update(sub_spec)
        out: _numpy.ndarray = _pymisha.pm_gextract_variants(expr, _df2pymisha(rows), specs)
        return out

    ns: dict[str, Any] = {}
    for t in tracks:
        ns[_expr_safe_name(t)] = _pymisha.pm_gextract_variants(t, _df2pymisha(rows), None)
    runs = {} if runs is None else runs
    keys = _gvariants_model_keys(sorted(models), runs)
    users: dict[tuple, dict[str, tuple]] = {}
    if models:
        # the substitutions as literal edits of their rows, for the per-frame path of a model
        at = _numpy.flatnonzero(base >= 0)
        literal = _pandas.DataFrame({
            "row": at, "chrom": rows["chrom"].to_numpy(dtype=object)[at], "start": pos[at], "end": pos[at] + 1,
            "seq": _numpy.array(list(_BASES), dtype=object)[base[at]]})
        edits = (literal, True, None) if len(at) else None
        # every model virtual track of the call shares one run per model, stride and shifts,
        # which keeps only the heads the expression reads
        for vt in sorted(models):
            users.setdefault(keys[vt][0], {})[vt] = (_model_vt.head_index(_shared._VTRACKS[vt], vt), edits)
    row_ids = _numpy.arange(len(rows), dtype=_numpy.int64)
    for vt in vtracks:
        if vt in models:
            cfg = {**_shared._VTRACKS[vt], "runs": runs, "users": users[keys[vt][0]], "one_run": True}
            ns[_expr_safe_name(vt)] = _model_vt.frame_values(vt, cfg, rows, rows=row_ids)
            continue
        if _shared._VTRACKS[vt].get("kind") == "function":
            ns[_expr_safe_name(vt)] = _model_vt.frame_values(vt, _shared._VTRACKS[vt], rows, subs=(pos, base))
            continue
        ns[_expr_safe_name(vt)] = _numpy.asarray(
            _compute_vtrack_values(vt, rows, subs=(pos, base)), dtype=float
        )
    code = compile_safe_expression(expr_eval, {"np", "numpy", "CHROM", "START", "END", *ns})
    coords = {
        "CHROM": rows["chrom"].to_numpy(dtype=object),
        "START": rows["start"].to_numpy(dtype=_numpy.int64),
        "END": rows["end"].to_numpy(dtype=_numpy.int64),
    }
    out = _numpy.empty(len(rows), dtype=float)
    step = _shared._config_count("eval_buf_size")
    for lo in range(0, len(rows), step):
        sl = slice(lo, lo + step)
        local_ns = {"np": _numpy, "numpy": _numpy, **{k: v[sl] for k, v in {**coords, **ns}.items()}}
        val = eval(code, *_eval_namespaces(local_ns))
        out[sl] = _numpy.full(len(out[sl]), val) if _numpy.isscalar(val) else _numpy.asarray(val, dtype=float)
    return out


def gextract_variants(
    expr: str,
    intervals: _pandas.DataFrame | str,
    variants: _pandas.DataFrame | None = None,
    iterator: Any = None,
    score_thresh: float | None = None,
    colnames: str | None = None,
    device: Any = None,
) -> _pandas.DataFrame | None:
    """Evaluate a track expression under single-base substitutions.

    For each iterator bin, evaluates *expr* once on the reference genome and
    once for every single-base substitution the bin's sequence virtual tracks
    read: all three alternative bases at each base in reach (the default), or
    the variants listed in *variants*.

    A bin ``[s, e)`` of a sequence virtual track reads
    ``[s + sshift, e + eshift + W - 1)``, where the shifts come from
    :func:`gvtrack_iterator` and ``W - 1`` is added when the track extends
    (``extend=True``, motif or model width ``W``). ``pwm.edit_distance``
    with ``max_indels`` reads further: it ends ``max_indels`` bases later. A
    substitution is paired with every bin whose
    reach, the union over the expression's sequence virtual tracks, contains
    it. Tracks and non-sequence virtual tracks in *expr* are read as usual, so
    they contribute the same value to both columns. The substituted base takes
    the case of the reference base, so ``masked.*`` tracks see the same mask.
    Only single-base substitutions are supported.

    A model virtual track (a sequence model as source, see
    :func:`gvtrack_create`) is scored by a row on the windows its interval
    (after the shifts) gets as an intervals iterator, one window centred on
    it when it is no longer than the stride: ``.ref`` on the unedited
    windows, ``.alt`` with the substitution applied, so the difference is the
    variant's effect alone. A function source (a function of intervals as
    source) is called as ``f(rows)`` for ``.ref`` and as
    ``f(rows, variants=df)`` for ``.alt``, ``df`` aligned row by row with
    ``rows`` (same order and index), with columns ``chrom``, ``start`` (the
    0-based position of the substitution), ``ref`` and ``alt``; the function
    must have a parameter named ``variants`` with a default.

    Models and function sources do not add to the reach of the other
    sequence virtual tracks. Without any other sequence virtual track, a
    model pairs a row with the variants inside its input windows, and with
    ``variants=None`` with every alternative base at every base of the
    row's interval after the shifts (bases that are N skipped, cut to the
    chromosome). Function sources alone pair a row with the substitutions
    inside its interval after the shifts, from *variants* or all of them.

    A model scores each substitution on the windows of the row whose input
    holds it; the row's other windows are taken from the reference run. With
    ``variants=None`` that is at most ``3 x L x L / stride`` window
    evaluations for a row of ``L`` bp (in a row much shorter than the
    model's input every window holds every substitution). Use rows about one
    stride long (for example ``iterator=<stride>``). With a ``cache_key``
    on the model (see :func:`gvtrack_create`) windows already scored in the
    session, the reference ones among them, are not scored again.

    A virtual track created with ``edits=`` is refused.

    The substituted values are computed in one process. For genome-scale runs,
    split *intervals* by chromosome and run the pieces in parallel.

    Run genome-wide, every bin returns about three rows per base in reach. To
    find the bins one substitution can move across a threshold, screen first
    with a bound (for example from ``potts.max`` virtual tracks with
    ``max_edits=1``) and pass the result as *intervals*, with *score_thresh*.

    Parameters
    ----------
    expr : str
        A track expression with at least one sequence virtual track (a
        sequence, model or function source).
    intervals : DataFrame or str
        Genomic scope, as in :func:`gextract`.
    variants : DataFrame, optional
        None for every substitution in reach (for a model or function
        source alone, in the row itself), or a DataFrame with columns
        ``chrom``, ``start`` (0-based), ``ref`` and ``alt``, such as the output
        of :func:`gintervals_import_vcf`. A variant whose ``ref`` does not
        match the genome gets a warning and NaN in ``<name>.alt``;
        ``<name>.ref`` keeps the reference value.
    iterator : int or str, optional
        Track expression iterator, as in :func:`gextract`.
    score_thresh : float, optional
        If given, keep only the rows where the reference value and the
        substituted value fall on different sides of it.
    colnames : str, optional
        Name used for the value columns, ``<name>.ref`` and ``<name>.alt``;
        the expression itself by default.
    device : optional
        None evaluates natively. A torch device (for example ``"cuda"``)
        evaluates the reference and every substituted row with
        :func:`gextract_torch`; values agree with it, within float rounding
        of the native ones. Model and function sources are refused.

    Returns
    -------
    DataFrame or None
        One row per (bin, substitution): the bin's ``chrom``, ``start`` and
        ``end``; the substitution's ``pos`` (0-based), ``ref`` and ``alt``;
        ``<name>.ref`` and ``<name>.alt``; and ``intervalID`` as in
        :func:`gextract`. None when there is no row.

    See Also
    --------
    gextract, gvtrack_create, gintervals_import_vcf

    Examples
    --------
    >>> import numpy as np
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> pssm = np.array([[0.7, 0.1, 0.1, 0.1],
    ...                  [0.1, 0.7, 0.1, 0.1],
    ...                  [0.1, 0.1, 0.7, 0.1]])
    >>> pm.gvtrack_create("motif", None, "pwm.max", pssm=pssm, bidirect=False)
    >>> res = pm.gextract_variants("motif", pm.gintervals("1", 100, 102), iterator=1)
    >>> res.columns.tolist()
    ['chrom', 'start', 'end', 'pos', 'ref', 'alt', 'motif.ref', 'motif.alt', 'intervalID']
    >>> pm.gvtrack_rm("motif")
    """
    _checkroot()
    from ._r_expr import translate

    if isinstance(expr, str):
        colnames = expr if colnames is None else colnames
        expr = translate(expr)
    return _gextract_variants_impl(expr, intervals, variants, iterator, score_thresh, colnames, device=device)


def _gextract_variants_impl(
    expr: Any,
    intervals: Any,
    variants: Any,
    iterator: Any,
    score_thresh: Any,
    colnames: Any,
    chunk: int | None = None,
    device: Any = None,
) -> _pandas.DataFrame | None:
    if not isinstance(expr, str):
        raise ValueError("gextract_variants takes a single track expression")
    from .summary import _validate_expr_security

    try:    # with no variable of the caller, as gextract(vars={}) below
        _validate_expr_security(expr)
    except UnsafeExpressionError as exc:
        raise _shared._unsafe_expression_error(expr, exc) from exc
    name = expr if colnames is None else colnames
    if not isinstance(name, str):
        raise ValueError("colnames must be a single string")
    if score_thresh is not None:
        score_thresh = _coerce_score_thresh(score_thresh)
    for vt in sorted(_expr_vtracks(expr)):
        if _shared._VTRACKS[vt].get("edits") is not None:
            raise ValueError(f"gextract_variants: virtual track {vt} has edits of its own")
    models, funcs = _gvariants_sources(expr)
    if device is not None and (models or funcs):
        raise NotImplementedError("gextract_variants: model and function sources are not supported on torch")
    # Models and function sources do not join the reach of the sequence virtual tracks. Without
    # one, a bin pairs with the variants in a model's input windows, or, with variants=None or
    # function sources alone, with the bases of the bin itself after the shifts.
    has_seq = any(_shared._VTRACKS[vt].get("src") is None for vt in _expr_vtracks(expr))
    if has_seq or not (models or funcs):
        reach = _gvariants_reach(expr)
    elif models and variants is not None:
        reach = None
    else:
        reach = _numpy.array([[int(_shared._VTRACKS[vt].get(k) or 0) for k in ("sshift", "eshift")]
                              for vt in models or funcs], dtype=_numpy.int64)
    if variants is not None:
        variants = _gvariants_check(variants)
        # Checked once, against the genome, whether or not any bin reads them.
        if len(variants):
            genome_ref = gseq_extract(_pandas.DataFrame({
                "chrom": variants["chrom"], "start": variants["pos"], "end": variants["pos"] + 1,
            }))
            variants["ok"] = _numpy.char.upper(_numpy.asarray(genome_ref, dtype=str)) == variants["ref"].to_numpy()
        else:
            variants["ok"] = _numpy.zeros(0, dtype=bool)
        n_bad = int((~variants["ok"]).sum())
        if n_bad:
            warnings.warn(
                f"{n_bad} of {len(variants)} variants have a ref that does not match the "
                "genome; their substituted values are NA",
                stacklevel=3,
            )

    # vars={}: the expression must not pick up this function's locals. No
    # progress bar: this is the short part of the run.
    # A model's .ref is scored on the row's own windows, not read from gextract: gextract("0")
    # gives the rows only.
    if models:
        it = _implicit_iterator([expr]) if iterator is None else iterator
        bins = gextract("0", intervals, iterator=it, colnames=["value"], vars={}, progress=False)
    else:
        bins = gextract(expr, intervals, iterator=iterator, colnames=["value"], vars={}, progress=False,
                        device=device)
    if bins is None or not len(bins):
        return None
    bins = bins.reset_index(drop=True)
    chrom_rank = {c: i for i, c in enumerate(gintervals_all()["chrom"].astype(str))}
    runs: dict = {}     # model geometry and runs, shared by the chunks' evaluations
    pairs = None
    if reach is None:
        # model only: every pair is known up front, in one chunk; its evaluation is split by
        # _model_vt.MAX_BINS below
        assert variants is not None
        v = variants.assign(rank=variants["chrom"].map(chrom_rank)).sort_values(["rank", "pos"], kind="mergesort")
        lo, hi = _gvariants_model_reach(bins, models, runs)
        pairs = _gvariants_range_pairs(bins, lo, hi, v, chrom_rank)
        if not len(pairs):
            return None
        starts = _numpy.zeros(1, dtype=_numpy.int64)
    else:
        if chunk is None:
            # About 3e6 (bin, substitution) rows per chunk, whatever the reach.
            span = int(reach[:, 1].max() - reach[:, 0].min() + (bins["end"] - bins["start"]).max())
            span = max(1, span)
            chunk = max(1, 3_000_000 // (3 * span))
        starts = _numpy.arange(0, len(bins), chunk)
    ends = _numpy.r_[starts[1:], len(bins)]

    out = []
    for frm, to in zip(starts.tolist(), ends.tolist(), strict=True):
        b = bins.iloc[frm:to].reset_index(drop=True)
        b_chrom = b["chrom"].astype(str).to_numpy()
        if pairs is not None:
            pb = pairs["bin"].to_numpy()
            r = pairs.iloc[_numpy.searchsorted(pb, frm):_numpy.searchsorted(pb, to)].reset_index(drop=True)
            r["bin"] -= frm
        elif variants is None:
            assert reach is not None
            r = _gvariants_saturate(_gvariants_bin_positions(b, reach))
            r["ok"] = True
        else:
            assert reach is not None
            p = _gvariants_bin_positions(b, reach, with_ref=False)
            if not len(p):
                continue
            # Only the variants this chunk can reach go into the join.
            v = variants[
                variants["chrom"].isin(set(b_chrom[_numpy.unique(p["bin"].to_numpy())]))
                & (variants["pos"] >= p["pos"].min())
                & (variants["pos"] <= p["pos"].max())
            ]
            # and only the positions that hold one of them: p has a row for every base each bin
            # reads. Matching the position alone keeps every row the join keeps.
            p = p[p["pos"].isin(v["pos"])].copy()
            p["chrom"] = b_chrom[p["bin"].to_numpy()]
            r = p.merge(v, on=["chrom", "pos"])
            r = r.sort_values(["bin", "pos", "alt"], kind="mergesort")
            r = r[["bin", "pos", "ref", "alt", "ok"]].reset_index(drop=True)
        if not len(r):
            continue
        rbin = r["bin"].to_numpy()
        alt_value = _numpy.full(len(r), _numpy.nan)
        e = _numpy.flatnonzero(r["ok"].to_numpy(dtype=bool))
        # With a model, each bin's unedited value is evaluated too, in the same call: rows
        # [0, len(ub)) are the bins with no substitution, the rest the substituted ones.
        ub = _numpy.unique(rbin) if models else _numpy.zeros(0, dtype=_numpy.int64)
        b_start = b["start"].to_numpy(dtype=_numpy.int64)
        eb = _numpy.r_[ub, rbin[e]]
        ev = _numpy.empty(len(eb))
        if len(eb):
            alt_codes = _pandas.Series(r["alt"].to_numpy()[e]).map({x: i for i, x in enumerate(_BASES)})
            ev_pos = _numpy.r_[b_start[ub], r["pos"].to_numpy(dtype=_numpy.int64)[e]]
            ev_base = _numpy.r_[_numpy.full(len(ub), _model_vt.NO_SUB), alt_codes.to_numpy(dtype=_numpy.int64)]
            # The engine needs rows sorted by chromosome and start; gextract's
            # bins need not be (overlapping intervals repeat a stretch).
            ranks = _numpy.array([chrom_rank[c] for c in b_chrom], dtype=_numpy.int64)
            # With a model, rows are evaluated in groups of at most _model_vt.MAX_BINS planned
            # output bins x heads read (a row larger than that is refused): bin by bin, its
            # unedited row first.
            group = _numpy.zeros(len(eb), dtype=_numpy.int64)
            if models:
                cost = _gvariants_model_cost(b, models, runs)[eb]
                _model_vt._check_bins(models[0], int(cost.max()))
                by_bin = _numpy.lexsort((_numpy.arange(len(eb)) >= len(ub), eb))
                group[by_bin] = _gvariants_groups(cost[by_bin], _model_vt.MAX_BINS)
            for g in _numpy.unique(group):
                rows = _numpy.flatnonzero(group == g)
                order = rows[_numpy.lexsort((b_start[eb[rows]], ranks[eb[rows]]))]
                rows_args = (expr, b_chrom[eb[order]], b_start[eb[order]], b["end"].to_numpy()[eb[order]],
                             ev_pos[order], ev_base[order])
                if device is None:
                    ev[order] = _gvariants_eval(*rows_args, runs)
                else:
                    from ._gpu import variants_eval

                    ev[order] = variants_eval(device, *rows_args)
            alt_value[e] = ev[len(ub):]
        sel = b.iloc[rbin].reset_index(drop=True)
        if models:
            sel["value"] = ev[_numpy.searchsorted(ub, rbin)]
        res = _pandas.DataFrame({
            "chrom": sel["chrom"],
            "start": sel["start"],
            "end": sel["end"],
            "pos": r["pos"].to_numpy(dtype=_numpy.int64),
            "ref": r["ref"].to_numpy(),
            "alt": r["alt"].to_numpy(),
            "ref_value": sel["value"],
            "alt_value": alt_value,
            "intervalID": sel["intervalID"],
        })
        if score_thresh is not None:
            rv = res["ref_value"].to_numpy(dtype=float)
            av = res["alt_value"].to_numpy(dtype=float)
            with _numpy.errstate(invalid="ignore"):
                keep = ~_numpy.isnan(rv) & ~_numpy.isnan(av) & ((rv >= score_thresh) != (av >= score_thresh))
            res = res[keep]
        out.append(res)

    if not out:
        return None
    res = _pandas.concat(out, ignore_index=True)
    if not len(res):
        return None
    return res.rename(columns={"ref_value": f"{name}.ref", "alt_value": f"{name}.alt"})


def _gvariants_bin_positions(
    bins: _pandas.DataFrame, reach: _numpy.ndarray, with_ref: bool = True
) -> _pandas.DataFrame:
    """One row per (bin, position) a bin reads, sorted, with the genome base
    (upper case) at it unless *with_ref* is False. *bins* has chrom, start,
    end; *reach* is _gvariants_reach()'s array."""
    sizes = gintervals_all()
    size_of = dict(zip(sizes["chrom"].astype(str), sizes["end"].astype(_numpy.int64), strict=True))
    chrom_size = _numpy.array([size_of[c] for c in bins["chrom"].astype(str)], dtype=_numpy.int64)
    starts = bins["start"].to_numpy(dtype=_numpy.int64)
    ends = bins["end"].to_numpy(dtype=_numpy.int64)

    all_bin, all_pos = [], []
    for lo, hi in reach:
        frm = _numpy.maximum(starts + lo, 0)
        n = _numpy.maximum(_numpy.minimum(ends + hi, chrom_size) - frm, 0)
        bin_idx = _numpy.repeat(_numpy.arange(len(bins)), n)
        offset = _numpy.arange(int(n.sum())) - _numpy.repeat(_numpy.cumsum(n) - n, n)
        all_bin.append(bin_idx)
        all_pos.append(frm[bin_idx] + offset)
    pbin = _numpy.concatenate(all_bin)
    ppos = _numpy.concatenate(all_pos)
    order = _numpy.lexsort((ppos, pbin))
    pbin, ppos = pbin[order], ppos[order]
    keep = _numpy.ones(len(pbin), dtype=bool)
    keep[1:] = (pbin[1:] != pbin[:-1]) | (ppos[1:] != ppos[:-1])
    p = _pandas.DataFrame({"bin": pbin[keep], "pos": ppos[keep]})
    if not with_ref:
        return p

    span_lo = _numpy.maximum(starts + reach[:, 0].min(), 0)
    span_hi = _numpy.minimum(ends + reach[:, 1].max(), chrom_size)
    has = _numpy.flatnonzero(span_hi > span_lo)
    seq_off = _numpy.zeros(len(bins), dtype=_numpy.int64)
    genome = b""
    if len(has):
        seqs = gseq_extract(_pandas.DataFrame({
            "chrom": bins["chrom"].astype(str).to_numpy()[has],
            "start": span_lo[has],
            "end": span_hi[has],
        }))
        lens = _numpy.array([len(s) for s in seqs], dtype=_numpy.int64)
        seq_off[has] = _numpy.cumsum(lens) - lens
        genome = _seq_upper("".join(seqs)).encode("latin-1")
    pb = p["bin"].to_numpy()
    idx = seq_off[pb] + p["pos"].to_numpy() - span_lo[pb]
    p["ref"] = _numpy.frombuffer(genome, dtype="S1")[idx].astype(str) if len(idx) else _numpy.zeros(0, dtype=str)
    return p


def _gvariants_saturate(p: _pandas.DataFrame) -> _pandas.DataFrame:
    """Three rows per A/C/G/T position, one per alternative base."""
    p = p[p["ref"].isin(_BASES)]
    ref = p["ref"].to_numpy()
    return _pandas.DataFrame({
        "bin": _numpy.repeat(p["bin"].to_numpy(), 3),
        "pos": _numpy.repeat(p["pos"].to_numpy(), 3),
        "ref": _numpy.repeat(ref, 3),
        "alt": [a for x in ref for a in _ALTS[x]],
    })


def _gvariants_check(variants: Any) -> _pandas.DataFrame:
    """chrom (canonical), pos, ref, alt (upper case), one row per variant."""
    if not isinstance(variants, _pandas.DataFrame) or not {"chrom", "start", "ref", "alt"} <= set(
        variants.columns
    ):
        raise ValueError(
            "variants must be a DataFrame with columns chrom, start, ref and alt "
            "(gintervals_import_vcf() output works)"
        )
    ref = variants["ref"].astype(str).str.upper().to_numpy()
    alt = variants["alt"].astype(str).str.upper().to_numpy()
    bad = _numpy.flatnonzero(~_numpy.isin(ref, _BASES) | ~_numpy.isin(alt, _BASES))
    if len(bad):
        i = bad[0]
        raise ValueError(
            f"variants row {variants.index[i]}: only single-base substitutions are supported "
            f'(ref and alt each one of A, C, G, T); got ref "{variants["ref"].iloc[i]}", '
            f'alt "{variants["alt"].iloc[i]}"'
        )
    same = _numpy.flatnonzero(ref == alt)
    if len(same):
        raise ValueError(f"variants row {variants.index[same[0]]}: ref and alt are the same base")
    start = variants["start"]
    if (
        not _pandas.api.types.is_numeric_dtype(start)
        or _pandas.api.types.is_bool_dtype(start)
        or start.isna().any()
        or (start < 0).any()
        or (start != _numpy.floor(start)).any()
    ):
        raise ValueError("variants: start must be a non-negative whole number (0-based)")
    start_v = _shared._checked_int64(start, "variants: start")
    chrom = _numpy.asarray(_normalize_chroms(variants["chrom"].tolist()), dtype=object)
    sizes = gintervals_all()
    size_of = dict(zip(sizes["chrom"].astype(str), sizes["end"].astype(_numpy.int64), strict=True))
    past = _numpy.flatnonzero(start_v >= _numpy.array([size_of[c] for c in chrom], dtype=_numpy.int64))
    if len(past):
        i = past[0]
        raise ValueError(f"variants row {variants.index[i]}: start {start_v[i]} is past the end of {chrom[i]}")
    return _pandas.DataFrame({"chrom": chrom, "pos": start_v, "ref": ref, "alt": alt})
