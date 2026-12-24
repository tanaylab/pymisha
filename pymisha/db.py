"""Database initialization and example DB helpers."""

from __future__ import annotations

import atexit
import contextlib
import csv
import os
import re
import shutil
import struct
import tempfile
import warnings
from pathlib import Path

import pandas as pd

from . import _shared
from ._log import get_logger
from ._shared import CONFIG, _checkroot, _pymisha

_logger = get_logger(__name__)

_EXAMPLE_TMP_DIRS: list[str] = []


def _cleanup_example_tmpdirs():
    for tmp in _EXAMPLE_TMP_DIRS:
        # Interpreter teardown: nothing can be done about a failure here, and
        # a warning at exit is noise, so this one reports at debug only.
        try:
            shutil.rmtree(tmp, ignore_errors=True)
        except Exception:
            _logger.debug("failed to remove example temp dir %s", tmp, exc_info=True)


atexit.register(_cleanup_example_tmpdirs)


def gdb_init(path: str, userpath: str | None = None):
    """
    Initialize connection to a misha genomic database.

    Loads the genome database at the given path and makes it available for
    all subsequent genomic operations. Must be called before any other
    pymisha function that accesses track data.

    The names of the database's tracks and interval sets are read from its
    ``.db.cache``, the file R misha keeps them in, when the cache is not marked
    dirty and ``.db.cache.stamps`` beside it shows that no directory under
    ``tracks`` changed since the cache was written. Otherwise ``tracks`` is
    scanned and the names are written to both files, as R misha writes
    ``.db.cache``, for the next session of either package (nothing is written
    to a database root that cannot be written). The user root (``userpath``)
    is always scanned.

    A chromosome can be named by its name in the database or by an alias:
    the name with or without the ``chr`` prefix (``1`` for ``chr1``), ``M``,
    ``MT`` and ``chrM`` for the mitochondrion, and, as in R misha, the
    aliases of ``<path>/chrom_aliases.tsv`` (written by
    :func:`gdb_build_genome` and :func:`gdb_install_intervals` for NCBI and
    UCSC hub genomes), such as ``NC_000001.11`` for ``chr1``. The file is read when a name is first
    met that is neither a chromosome nor a built-in alias, so opening a
    database is not slowed by it; ``gdb_init`` reads it again after it
    changes (:func:`gdb_reload` does not). Its format is described in the
    manual, under File Formats.

    When the current user owns ``tracks/``, opening removes the leftovers
    of interrupted writes in it that are older than 24 hours: ``.trash.*``
    entries of removals whose background deletion was killed, and hidden
    staging directories (``.<name>.tmp.<host>-<pid>.<random>``) of track
    writers that died before renaming them into place. A staging directory
    whose process on this host is gone is removed at once. Opening a
    database of another user's removes nothing in it (R misha's
    ``gsetroot`` removes the leftovers of any database it can write), and
    :func:`gdir_cd`, :func:`gdataset_load` and :func:`gdb_reload` remove
    no leftovers in any database.

    Parameters
    ----------
    path : str
        Path to the root directory of the genome database.
    userpath : str, optional
        Path to a user-writable database root. New tracks are created
        here; interval sets are still saved under ``path``, as in misha.
        If None, defaults to ``path``.

    Returns
    -------
    None

    See Also
    --------
    gdb_reload : Refresh track lists after external changes.
    gdb_unload : Disconnect from the database and clear all state.
    gdb_info : Return metadata about the database.
    gsetroot : Alternative entry point with directory validation.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()  # initializes a real test DB
    """
    # absolute, so an os.chdir() later doesn't move the database
    db_path = Path(os.path.abspath(Path(path).expanduser()))
    if userpath:
        userpath = os.path.abspath(Path(userpath).expanduser())
    if not db_path.exists():
        raise FileNotFoundError(f"Database path does not exist: {path}")
    # The database is read and checked first (its chromosomes, and its seq/genome.idx
    # against them, as R's gsetroot does): one that fails leaves the loaded one loaded.
    warning = _pymisha.pm_dbinit(str(db_path), userpath or "", CONFIG)
    _shared._GROOT = str(db_path)
    _shared._DB_GEN += 1
    _shared._UROOT = userpath
    _shared._FASTA = _fasta_of_root(db_path)
    _shared._GWD = str(db_path / "tracks")
    _shared._GDATASETS = []
    _shared._GDATASET_CHROMS = {}
    _shared._VTRACKS = _shared._VtrackRegistry()
    _shared._GVTRACKS = {}

    # Clear interval scan cache from previous session
    from .dataset import _clear_dataset_scan_cache
    _clear_dataset_scan_cache()
    # Track-type cache must also be reset when switching dbs.
    from .tracks import _clear_computed_track_cache
    _clear_computed_track_cache()
    # Track-names cache (Python list/set view over C++ track_cache).
    from ._shared import _clear_track_names_cache
    _clear_track_names_cache()
    # Memoized 2D-interval-verify chrom-size lookup (keyed by root, but
    # cleared here too rather than relying solely on that key changing).
    from .intervals import _clear_chrom_sizes_cache
    _clear_chrom_sizes_cache()

    if warning:
        warnings.warn(warning, stacklevel=2)

    # Leftovers of interrupted writes, removed only from a tracks/ of this user's: another
    # user's database is opened to read it, and its leftovers are its owner's to remove.
    from pymisha._db_trash import _gdb_trash_sweep_old, _owned_by_current_user
    tracks_dir = db_path / "tracks"
    if tracks_dir.is_dir() and _owned_by_current_user(tracks_dir):
        _gdb_trash_sweep_old(tracks_dir, max_age_hours=24.0)


def gdb_reload():
    """
    Reload the database, refreshing track lists and metadata.

    Re-scans the database root directories for newly created or removed
    tracks and interval sets. Call this after the database changed on disk
    during the session (e.g., tracks created by R misha or another process).
    An error that names a track that is on disk but not listed ends with its
    directory and the advice to call this.
    The names found are written to the ``.db.cache`` of the working database
    and of each loaded dataset, as R misha's ``gdb.reload()`` writes them.

    Returns
    -------
    None

    Raises
    ------
    RuntimeError
        If no database is currently initialized.

    See Also
    --------
    gdb_init : Initialize a database connection.
    gdb_unload : Disconnect from the database entirely.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> pm.gdb_reload()
    """
    _checkroot()
    _pymisha.pm_dbreload()
    # the track indexes read so far, as R's gdb.reload(rescan = TRUE) drops them: a track another
    # session replaced is read from its files on disk
    _pymisha.pm_clear_dir_caches()
    # Python-side dataset scan cache must be cleared on reload; the C++
    # side rescans tracks via pm_dbreload but the Python cache of track/
    # interval-set names per groot becomes stale. (R 5.6.30 c82b01f0.)
    from .dataset import _clear_dataset_scan_cache
    _clear_dataset_scan_cache()
    # Track-type cache for _check_computed_tracks: track types are read
    # from pm_track_info, which now picks up tracks added/removed by the
    # rescan, but the cache may hold stale entries for removed tracks.
    from .tracks import _clear_computed_track_cache
    _clear_computed_track_cache()
    from ._shared import _clear_track_names_cache
    _clear_track_names_cache()
    from .intervals import _clear_chrom_sizes_cache
    _clear_chrom_sizes_cache()


def _set_gwd(path: str) -> None:
    """Make path the working directory (gdir_cd) and list the names under it."""
    _pymisha.pm_dbsetgwd(path)
    _shared._GWD = path
    gdb_reload()


def gdb_mark_cache_dirty():
    """
    Mark the database cache as dirty so the next reload forces a rescan.

    In R misha, this writes a dirty flag beside the database's ``.db.cache``
    (``.db.cache.dirty.<token>``, and ``.db.cache.dirty`` for earlier
    versions) so that the next ``gsetroot()`` or ``gdb.reload(rescan=FALSE)``
    knows it must re-scan the file system. pymisha does the same: it
    rescans the database in-process and then writes the flags, so the next
    :func:`gdb_init` or :func:`gsetroot` of a pymisha or R misha session
    sharing this database rescans it too.

    This function is provided for API compatibility with R misha scripts
    that call ``gdb.mark_cache_dirty()``. On a FASTA genome (``gsetroot``
    on a FASTA file) it does nothing, as in R.

    Returns
    -------
    None

    Raises
    ------
    RuntimeError
        If no database is currently initialized.

    See Also
    --------
    gdb_reload : Immediately rescan the database.
    gdb_init : Initialize a database connection.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> pm.gdb_mark_cache_dirty()   # forces rescan on next reload
    """
    _checkroot()
    if _shared._FASTA is not None:   # a FASTA genome has no tracks to rescan, as in R
        return
    _pymisha.pm_dbreload()
    _shared._touch_db_cache_dirty()


def gdb_unload():
    """
    Unload the database, clearing all state.

    Disconnects from the currently active genome database and resets all
    internal state including the database root paths, working directory,
    datasets, and virtual tracks. After calling this function, a new
    :func:`gdb_init` call is required before any genomic operations.

    Returns
    -------
    None

    See Also
    --------
    gdb_init : Initialize a new database connection.
    gdb_reload : Refresh without disconnecting.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> pm.gdb_unload()
    """
    _pymisha.pm_dbunload()
    _shared._GROOT = None
    _shared._DB_GEN += 1
    _shared._UROOT = None
    _shared._FASTA = None
    _shared._GWD = None
    _shared._GDATASETS = []
    _shared._GDATASET_CHROMS = {}
    _shared._VTRACKS = _shared._VtrackRegistry()
    _shared._GVTRACKS = {}

    from .dataset import _clear_dataset_scan_cache
    _clear_dataset_scan_cache()
    from .tracks import _clear_computed_track_cache
    _clear_computed_track_cache()
    from ._shared import _clear_track_names_cache
    _clear_track_names_cache()
    from .intervals import _clear_chrom_sizes_cache
    _clear_chrom_sizes_cache()


def gdb_examples_path():
    """
    Return the path to the example database if available.

    Checks the following locations in order:
    1) PYMISHA_EXAMPLES_DB environment variable
    2) pymisha/examples/trackdb/test (if packaged)
    3) tests/testdb/trackdb/test (repo checkout)

    Returns
    -------
    str
        Absolute path to the example database root directory.

    Raises
    ------
    FileNotFoundError
        If the example database cannot be located in any of the
        searched locations.

    See Also
    --------
    gdb_init_examples : Initialize the example database.
    gdb_init : Initialize a custom database.

    Examples
    --------
    >>> import pymisha as pm
    >>> path = pm.gdb_examples_path()  # doctest: +ELLIPSIS
    >>> path  # doctest: +SKIP
    """
    env = os.environ.get("PYMISHA_EXAMPLES_DB")
    if env:
        return env

    here = Path(__file__).resolve()
    candidates = [
        here.parent / "examples" / "trackdb" / "test",
        here.parents[1] / "tests" / "testdb" / "trackdb" / "test",
    ]

    for candidate in candidates:
        if candidate.exists():
            return str(candidate)

    raise FileNotFoundError(
        "Example database not found. Set PYMISHA_EXAMPLES_DB to a trackdb/test directory."
    )


def gagent_guides_path():
    """
    Return the directory of the agent guides installed with pymisha.

    The guides are Markdown references for LLM coding agents that write
    pymisha code: ``pymisha-core.md`` (concepts and everyday recipes),
    ``pymisha-anti-patterns.md`` (silent pitfalls), ``pymisha-advanced.md``
    (2D / Hi-C, PWM, import and export, new genomes) and
    ``skills/importing-tracks/SKILL.md``. The installed copy matches the
    installed pymisha version.

    Returns
    -------
    str
        Absolute path to the directory holding the guides.

    Raises
    ------
    FileNotFoundError
        If the guides are not part of this installation.

    See Also
    --------
    gdb_examples_path : Get the path to the example database.

    Examples
    --------
    >>> import os
    >>> import pymisha as pm
    >>> sorted(f for f in os.listdir(pm.gagent_guides_path()) if f.endswith(".md"))
    ['pymisha-advanced.md', 'pymisha-anti-patterns.md', 'pymisha-core.md']
    """
    path = Path(__file__).resolve().parent / "agent_guides"
    if not path.is_dir():
        raise FileNotFoundError(f"Agent guides not found at {path}")
    return str(path)


# The file that the private root of a FASTA genome carries (src/GenomeSeqFetch.h): only such a
# root reads seq/genome.fa; an ordinary database reads its own sequence files
FASTA_ROOT_MARKER = "seq/fasta_genome"


def _is_fasta_root(root) -> bool:
    """Whether ``root`` is the private root that gsetroot made for a FASTA file."""
    return (Path(root) / FASTA_ROOT_MARKER).exists()


def _fasta_of_root(root) -> str | None:
    """The FASTA of the private root that gsetroot made for it, None for any other root."""
    try:
        return os.fsdecode((Path(root) / FASTA_ROOT_MARKER).read_bytes().rstrip(b"\r\n"))
    except FileNotFoundError:
        return None


def _fasta_shown(root) -> tuple[str, str]:
    """The user's FASTA and .fai behind the private root of a FASTA genome, for messages: the
    FASTA from the marker, the index from the link to it."""
    fa = Path(root) / "seq" / "genome.fa"
    fasta = _fasta_of_root(root) or str(fa)
    try:
        fai = os.readlink(f"{fa}.fai")
    except OSError:
        fai = f"{fa}.fai"
    return fasta, fai


_INT64_MAX = (1 << 63) - 1


def _read_fai(fai: Path, fasta_size: int, shown: str | None = None) -> list[list[str]]:
    """The rows of a .fai, checked against a FASTA of ``fasta_size`` bytes: five columns, a name
    of UTF-8 text without spaces or control characters (chrom_sizes.txt must give it back),
    the length, offset, line bases and line bytes as digits only (as R's ``^[0-9]+$``) of at
    most 2^63-1, and for a non-empty record a line width that holds and a record that ends
    within the file. Lines end at LF, CRLF or a lone CR, and a line of only spaces and tabs is
    skipped (as R reads it, and the C++ reader, which checks the same). Raises pymisha.error
    naming the index (``shown``, default ``fai``) and the contig."""
    shown = shown or str(fai)
    try:
        with open(fai, "rb") as f:
            data = f.read()
    except OSError as ex:
        raise _pymisha.error(f"Failed to open {shown}: {ex.strerror}") from None
    rows, seen = [], set()
    for line in re.split(rb"\r\n|\r|\n", data):
        if not line.strip(b" \t"):
            continue
        r = line.split(b"\t")
        name = r[0].decode("utf-8", "backslashreplace")

        def bad(why, name=name):
            raise _pymisha.error(f"Invalid FASTA index {shown}, contig {name}: {why}")

        if len(r) != 5:
            bad("expected 5 tab-separated columns (name, length, offset, line bases, line bytes)")
        try:
            r[0].decode("utf-8")
        except UnicodeDecodeError:
            bad("the name is not UTF-8 text")
        if not r[0] or re.search(rb"[\x00-\x20\x7f]", r[0]):
            bad("the name is empty or has a space or a control character")
        if r[0] == b"NA" or b'"' in r[0]:
            bad('the name NA and names with a double quote cannot be used (R misha refuses them)')
        if not all(re.fullmatch(rb"[0-9]+", x) for x in r[1:]):
            if all(re.fullmatch(rb"-?[0-9]+", x) for x in r[1:]):
                bad("the length, offset, line bases and line bytes must not be negative")
            bad("the length, offset, line bases and line bytes must be integers (digits only)")
        size, off, lb, lby = (int(x) for x in r[1:])
        if max(size, off, lb, lby) > _INT64_MAX:
            bad("the length, offset, line bases and line bytes must be at most 2^63-1")
        if size > 0:
            if lb <= 0:
                bad("line bases must be positive")
            if not 0 <= lby - lb <= 2:
                bad("line bytes must be line bases plus 0, 1 or 2")
            if off + size + (lby - lb) * ((size - 1) // lb) > fasta_size:
                bad("the record runs past the end of the FASTA")
        if name in seen:
            bad("the contig appears more than once")
        seen.add(name)
        rows.append([name] + [x.decode() for x in r[1:]])
    return rows


def _fasta_root(fasta: Path) -> Path:
    """A private root for a FASTA in the temporary directory: chrom_sizes.txt (from the .fai),
    an empty read-only tracks/ and seq/genome.fa linked to the FASTA, which the sequence readers
    read through its index. The root is removed when the process that made it ends."""
    import atexit
    import shutil
    import stat
    import tempfile

    given = fasta.absolute()
    fasta = fasta.resolve()
    for x in (given, fasta):
        if "\n" in str(x) or "\r" in str(x):    # the marker holds the path on one line
            raise ValueError(f"The FASTA path {str(x)!r} has a line break; gsetroot needs a path without one "
                             "(rename the FASTA or link it from such a path)")
    compressed = f"{fasta} is compressed: gsetroot reads an uncompressed FASTA with a .fai index"
    if fasta.suffix.lower() in (".gz", ".bgz", ".bz2", ".xz", ".zst"):
        raise ValueError(compressed)
    try:
        with open(fasta, "rb") as f:
            magic = f.read(2)
    except OSError as ex:
        raise _pymisha.error(f"Failed to open {given}: {ex.strerror}") from None
    if magic == b"\x1f\x8b":      # gzip or bgzip, whatever the name
        raise ValueError(compressed)
    # the index next to the path as given (a link), else next to the file it points to
    fai = next((f for f in (Path(f"{given}.fai"), Path(f"{fasta}.fai")) if f.exists()), None)
    if fai is None:
        raise FileNotFoundError(f"{given} has no index {given.name}.fai; make one with 'samtools faidx {given}'")
    rows = _read_fai(fai, fasta.stat().st_size)
    if not rows:
        raise ValueError(f"{fai} is not a FASTA index (name, length, offset, line bases, line bytes)")
    root = Path(tempfile.mkdtemp(prefix="pymisha-fasta-"))
    pid = os.getpid()

    def remove(path=root):
        if os.getpid() != pid:      # a forked child leaves its parent's root alone
            return
        for d in (path, path / "tracks"):
            if d.exists():
                d.chmod(stat.S_IRWXU)
        shutil.rmtree(path, ignore_errors=True)

    atexit.register(remove)
    (root / "chrom_sizes.txt").write_text("".join(f"{r[0]}\t{r[1]}\n" for r in rows), encoding="utf-8")
    (root / "seq").mkdir()
    (root / FASTA_ROOT_MARKER).write_bytes(os.fsencode(fasta) + b"\n")     # the name's bytes: C++ errors show them
    (root / "seq" / "genome.fa").symlink_to(fasta)
    (root / "seq" / "genome.fa.fai").symlink_to(fai)
    (root / "tracks").mkdir()
    for d in (root / "tracks", root):       # nothing is written here: refused with a message first
        d.chmod(stat.S_IRUSR | stat.S_IXUSR)
    return root


def _gsetroot_fasta(fasta: Path) -> None:
    """Open a FASTA as the genome: a genome without tracks, read through the private root
    :func:`_fasta_root` makes for it."""
    gdb_init(str(_fasta_root(fasta)))


def gsetroot(groot, subdir=None, rescan=False, **kwargs):
    """
    Set the database root directory with validation.

    Connects to a genome database after verifying that the directory
    exists and contains the required ``tracks/`` and ``seq/``
    subdirectories. This matches the R ``gsetroot()`` interface and is
    the recommended entry point when working interactively, since it
    provides clear error messages for invalid database paths.

    Parameters
    ----------
    groot : str
        Path to the genome database root directory, or to a FASTA file with its ``.fai``
        index (``samtools faidx``), next to the path given or, for a link, next to the file it
        points to. A FASTA is a genome without tracks: the chromosomes are
        its sequences, and every sequence function (:func:`gseq_extract`, sequence virtual
        tracks, :func:`gseq_extract_edited`, ...) reads it through the index. Creating tracks,
        interval sets or directories needs a database (:func:`gdb_create` makes one from the
        FASTA).
    subdir : str, optional
        Sub-directory within ``tracks/`` to use as working directory
        after initialization.
    dir : str, optional
        Backward-compatible alias for ``subdir``.
    rescan : bool, default False
        If True, force a rescan of the database after initialization,
        whatever its ``.db.cache`` shows. Equivalent to calling
        :func:`gdb_reload` after :func:`gdb_init`.

    Returns
    -------
    None

    Raises
    ------
    FileNotFoundError
        If ``groot`` does not exist, is missing the required
        ``tracks/`` or ``seq/`` subdirectories, or is a FASTA without a ``.fai``.

    See Also
    --------
    gdb_init : Lower-level initializer without directory validation.
    gdb_reload : Refresh track lists without re-initializing.

    Examples
    --------
    >>> import pymisha as pm
    >>> pm.gsetroot(pm.gdb_examples_path())
    """
    if "dir" in kwargs:
        if subdir is not None:
            raise ValueError("Specify only one of 'subdir' or 'dir'")
        subdir = kwargs.pop("dir")
    if kwargs:
        bad = ", ".join(sorted(kwargs))
        raise TypeError(f"Unexpected keyword argument(s): {bad}")

    p = Path(groot)
    if not p.exists():
        raise FileNotFoundError(f"Database directory does not exist: {groot}")
    if p.is_file():
        if subdir is not None:
            raise ValueError("a FASTA genome has no tracks directory, so no subdir")
        _gsetroot_fasta(p)
        if rescan:
            gdb_reload()
        return
    if not (p / "tracks").exists():
        raise FileNotFoundError(
            f"Database directory '{groot}' does not contain a 'tracks' subdirectory. "
            "This does not appear to be a valid misha database."
        )
    if not (p / "seq").exists():
        raise FileNotFoundError(
            f"Database directory '{groot}' does not contain a 'seq' subdirectory. "
            "This does not appear to be a valid misha database."
        )

    # Validate chrom_sizes.txt BEFORE gdb_init clears the current session, so a
    # missing/malformed/empty file leaves the previously-loaded database intact
    # instead of unloading it on a failed gsetroot. R M11.
    chrom_sizes_path = p / "chrom_sizes.txt"
    if not chrom_sizes_path.exists():
        raise FileNotFoundError(
            f"Database directory '{groot}' does not contain a chrom_sizes.txt file. "
            "This does not appear to be a valid misha database."
        )
    if len(_read_chrom_sizes_rows(str(chrom_sizes_path))) == 0:
        raise ValueError("chrom_sizes.txt file does not contain any chromosomes")

    gdb_init(str(p.resolve()))

    if subdir is not None:
        from .gdir import gdir_cd

        gdir_cd(subdir)

    if rescan:
        gdb_reload()


def gdb_init_examples(copy=True):
    """
    Initialize the example database (mirrors R's gdb.init_examples).

    Parameters
    ----------
    copy : bool, default True
        If True, copy the example DB into a temp dir before initializing.
        This avoids mutating the repo data when running examples.

    Returns
    -------
    str
        Path to the initialized example DB.

    See Also
    --------
    gdb_examples_path : Get the path to the example database.
    gdb_init : Initialize a custom database.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> pm.gtrack_ls()  # doctest: +NORMALIZE_WHITESPACE
    ['array_track', 'dense_track', 'rects_track', 'sparse_track', 'subdir.dense_track2']
    """
    src = Path(gdb_examples_path())
    if copy:
        tmpdir = Path(tempfile.mkdtemp(prefix="pymisha-example-"))
        _EXAMPLE_TMP_DIRS.append(tmpdir)
        dst = tmpdir / "trackdb" / "test"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, dst)
        gdb_init(str(dst))
        return str(dst)

    gdb_init(str(src))
    return str(src)


def gdb_info(groot: str | None = None):
    """
    Return high-level information about a misha database.

    Inspects a genome database directory and returns metadata including
    the storage format, number of chromosomes, total genome size, and a
    table of per-chromosome sizes. Can be used to validate a database
    path without fully initializing a connection.

    Parameters
    ----------
    groot : str, optional
        Path to a database root directory. If ``None``, uses the
        currently initialized database.

    Returns
    -------
    dict
        Dictionary with keys:

        - ``path`` (str) -- Resolved absolute path to the database.
        - ``is_db`` (bool) -- Whether the path is a valid misha database.
        - ``error`` (str) -- Present only when ``is_db`` is False;
          describes why validation failed.
        - ``format`` (str) -- ``"indexed"`` or ``"per-chromosome"``.
          Present only when ``is_db`` is True.
        - ``num_chromosomes`` (int) -- Number of chromosomes.
          Present only when ``is_db`` is True.
        - ``genome_size`` (int) -- Sum of all chromosome sizes.
          Present only when ``is_db`` is True.
        - ``chromosomes`` (pandas.DataFrame) -- Two-column table with
          ``chrom`` and ``size``. Present only when ``is_db`` is True.

    Raises
    ------
    ValueError
        If ``groot`` is None and no database is currently initialized.

    See Also
    --------
    gdb_init : Initialize a database connection.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> info = pm.gdb_info()
    >>> info["num_chromosomes"]
    3
    >>> info["genome_size"]
    1000000
    """
    if groot is None:
        if _shared._GROOT is None:
            raise ValueError(
                "No database is currently active. Call gdb_init() or pass groot."
            )
        groot = _shared._GROOT

    db_path = str(Path(groot).expanduser().resolve(strict=False))

    if not os.path.isdir(db_path):
        return {
            "path": db_path,
            "is_db": False,
            "error": "Directory does not exist",
        }

    chrom_sizes_path = os.path.join(db_path, "chrom_sizes.txt")
    if not os.path.exists(chrom_sizes_path):
        return {
            "path": db_path,
            "is_db": False,
            "error": "Not a misha database (chrom_sizes.txt not found)",
        }

    try:
        chrom_sizes = pd.read_csv(
            chrom_sizes_path,
            sep="\t",
            header=None,
            names=["chrom", "size"],
            dtype={"chrom": str, "size": "int64"},
            quoting=csv.QUOTE_NONE,
        )
    except (OSError, ValueError):
        # ValueError covers pandas' ParserError / EmptyDataError / the dtype
        # coercion, OSError the unreadable file - the two ways a chrom_sizes.txt
        # is genuinely "invalid". Anything else is a bug and should surface.
        _logger.debug("chrom_sizes.txt at %s is unreadable", chrom_sizes_path, exc_info=True)
        return {
            "path": db_path,
            "is_db": False,
            "error": "Invalid chrom_sizes.txt format",
        }

    if chrom_sizes.empty:
        return {
            "path": db_path,
            "is_db": False,
            "error": "Invalid chrom_sizes.txt format",
        }

    is_indexed = (
        os.path.exists(os.path.join(db_path, "seq", "genome.idx"))
        and os.path.exists(os.path.join(db_path, "seq", "genome.seq"))
    )

    return {
        "path": db_path,
        "is_db": True,
        "format": "indexed" if is_indexed else "per-chromosome",
        "num_chromosomes": int(len(chrom_sizes)),
        "genome_size": int(chrom_sizes["size"].sum()),
        "chromosomes": chrom_sizes,
    }


def _read_chrom_sizes_rows(chrom_sizes_path):
    rows = []
    with open(chrom_sizes_path, encoding="utf-8") as fh:
        for line_num, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) != 2:
                raise ValueError(
                    f"Invalid chrom_sizes.txt format at line {line_num}: expected 2 columns"
                )
            chrom = parts[0].strip()
            if not chrom:
                raise ValueError(
                    f"Invalid chrom_sizes.txt format at line {line_num}: empty chromosome name"
                )
            try:
                size = int(parts[1])
            except ValueError as exc:
                raise ValueError(
                    f"Invalid chrom_sizes.txt format at line {line_num}: invalid size"
                ) from exc
            if size < 0:
                raise ValueError(
                    f"Invalid chrom_sizes.txt format at line {line_num}: size must be non-negative"
                )
            rows.append((chrom, size))
    return rows


def _resolve_seq_file(seq_dir, chrom):
    candidates = [chrom]
    if chrom.startswith("chr"):
        candidates.append(chrom[3:])
    else:
        candidates.append(f"chr{chrom}")

    for name in candidates:
        path = seq_dir / f"{name}.seq"
        if path.exists():
            return path

    tried = ", ".join(f"{candidate}.seq" for candidate in candidates)
    raise FileNotFoundError(
        f"Missing sequence file for chromosome '{chrom}' (tried: {tried})"
    )


def _iter_genome_idx_entries(index_path):
    with open(index_path, "rb") as fh:
        header = fh.read(24)
        if len(header) != 24:
            raise ValueError("Invalid genome.idx header")
        magic, version, num_entries, _checksum = struct.unpack("<8sIIQ", header)
        if magic != b"MISHAIDX":
            raise ValueError("Invalid genome.idx magic")
        if version != 1:
            raise ValueError(f"Unsupported genome.idx version {version}")
        if num_entries > 20000000:
            raise ValueError("Invalid genome.idx entry count")

        entries = []
        for _ in range(num_entries):
            id_and_len = fh.read(6)
            if len(id_and_len) != 6:
                raise ValueError("Truncated genome.idx entry table")
            chrom_id, name_len = struct.unpack("<IH", id_and_len)

            name_bytes = fh.read(name_len)
            if len(name_bytes) != name_len:
                raise ValueError("Truncated genome.idx contig name")

            tail = fh.read(24)
            if len(tail) != 24:
                raise ValueError("Truncated genome.idx entry table")
            offset, length, _reserved = struct.unpack("<QQQ", tail)

            try:
                name = name_bytes.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ValueError("Invalid UTF-8 contig name in genome.idx") from exc
            entries.append((chrom_id, name, offset, length))

    entries.sort(key=lambda item: item[0])
    return entries


def _stream_wrapped_sequence(out_fh, seq_fh, chrom, length, line_width, chunk_size):
    pending = b""
    remaining = int(length)

    while remaining > 0:
        to_read = min(chunk_size, remaining)
        chunk = seq_fh.read(to_read)
        if len(chunk) != to_read:
            raise OSError(
                f"Failed reading sequence for chromosome {chrom}: "
                f"expected {to_read} bytes, got {len(chunk)}"
            )

        merged = pending + chunk
        full_len = (len(merged) // line_width) * line_width
        if full_len:
            block = merged[:full_len]
            out_fh.write(
                b"\n".join(
                    block[i: i + line_width] for i in range(0, full_len, line_width)
                )
            )
            out_fh.write(b"\n")
        pending = merged[full_len:]
        remaining -= to_read

    if pending:
        out_fh.write(pending)
        out_fh.write(b"\n")


@contextlib.contextmanager
def _temporary_db_root(groot):
    if groot is None:
        _checkroot()
        yield
        return

    root_path = Path(groot).expanduser()
    if not root_path.exists():
        raise FileNotFoundError(f"Database directory does not exist: {groot}")
    target_root = str(root_path.resolve(strict=False))

    old_root = _shared._GROOT
    old_user = _shared._UROOT
    old_gwd = _shared._GWD
    old_datasets = list(_shared._GDATASETS)
    old_dataset_chroms = dict(_shared._GDATASET_CHROMS)
    old_vtracks = _shared._copy_vtracks(_shared._VTRACKS)
    old_gvtracks = _shared._copy_vtracks(_shared._GVTRACKS)

    old_root_resolved = (
        str(Path(old_root).expanduser().resolve(strict=False))
        if old_root is not None
        else None
    )
    if old_root_resolved == target_root:
        yield
        return

    gdb_init(target_root)
    try:
        yield
    finally:
        if old_root is None:
            gdb_unload()
        else:
            gdb_init(old_root, old_user)
            _shared._GDATASETS = list(old_datasets)
            _shared._GDATASET_CHROMS = dict(old_dataset_chroms)
            _shared._pymisha.pm_dbsetdatasets(old_datasets)
            _set_gwd(old_gwd)
            _shared._VTRACKS = old_vtracks
            _shared._GVTRACKS = old_gvtracks


@contextlib.contextmanager
def gwith_db(groot):
    """
    Work in another database for the duration of a ``with`` block.

    Inside the block ``groot`` is the current database and starts with no
    virtual tracks, as after :func:`gdb_init`. On exit, also when the block
    raises, the previous database, its working directory, datasets and
    virtual tracks are restored. If ``groot`` is already the current
    database, nothing changes.

    Parameters
    ----------
    groot : str or Path
        Root directory of the database to use inside the block.

    Raises
    ------
    FileNotFoundError
        If ``groot`` does not exist.

    See Also
    --------
    gdb_init : Initialize a database for the session.
    gwith_config : Set ``CONFIG`` values for a ``with`` block.
    gwith_vtracks : Undo virtual track changes made in a ``with`` block.

    Examples
    --------
    >>> import pymisha as pm
    >>> with pm.gwith_db(pm.gdb_examples_path()):
    ...     n = len(pm.gintervals_all())
    """
    if groot is None:
        raise TypeError("gwith_db needs a database root")
    with _temporary_db_root(groot):
        yield


def gdb_export_fasta(
    file=None,
    groot=None,
    line_width=80,
    chunk_size=1000000,
    overwrite=False,
    verbose=False,
):
    """
    Export database genome sequence to a multi-FASTA file.

    Writes every chromosome of the database as one FASTA record named by
    its database name. The bases are written as stored (case and N kept).
    The file is written to a temporary file in the output directory and
    renamed into place at the end, so a failed export leaves no partial
    file behind.

    Parameters
    ----------
    file : str or os.PathLike
        Output FASTA file path. Its directory must exist.
    groot : str, optional
        Database root to export. If None, exports the currently active DB.
        Another root is exported without changing the active database.
    line_width : int, default 80
        Number of bases per FASTA line.
    chunk_size : int, default 1000000
        Number of bases to read per I/O chunk.
    overwrite : bool, default False
        If True, replace an existing output file.
    verbose : bool, default False
        If True, print per-chromosome progress.

    Returns
    -------
    str
        Output FASTA path (with ``~`` expanded).

    Raises
    ------
    ValueError
        If *file* is missing or empty, *line_width* or *chunk_size* is not a
        positive integer, the database has no chromosomes, or its genome is
        already a FASTA file (:func:`gsetroot` on a FASTA).
    FileNotFoundError
        If the output directory, *groot*, its ``seq`` directory or its
        ``chrom_sizes.txt`` does not exist.
    FileExistsError
        If *file* exists and *overwrite* is False.

    See Also
    --------
    gseq_extract : Extract the sequence of intervals.
    ggenome_implant : Write a genome FASTA with regions replaced.
    gdb_create : Create a database from a FASTA file.

    Examples
    --------
    >>> import os, tempfile
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> out = pm.gdb_export_fasta(os.path.join(tempfile.mkdtemp(), "genome.fa"))
    >>> with open(out) as fh:
    ...     print(fh.readline().strip())
    >chr1
    """
    usage = (
        "Usage: gdb_export_fasta(file, groot=None, line_width=80, "
        "chunk_size=1000000, overwrite=False, verbose=False)"
    )
    if file is None or not isinstance(file, (str, os.PathLike)):
        raise ValueError(usage)
    file_str = os.fspath(file)
    if file_str == "":
        raise ValueError(usage)

    try:
        line_width = int(line_width)
    except (TypeError, ValueError) as exc:
        raise ValueError("line_width must be a positive integer") from exc
    if line_width < 1:
        raise ValueError("line_width must be a positive integer")

    try:
        chunk_size = int(chunk_size)
    except (TypeError, ValueError) as exc:
        raise ValueError("chunk_size must be a positive integer") from exc
    if chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")

    out_path = Path(file_str).expanduser()
    out_dir = out_path.parent
    if not out_dir.exists():
        raise FileNotFoundError(f"Output directory does not exist: {out_dir}")
    if out_path.exists() and not overwrite:
        raise FileExistsError(
            f"Output file already exists: {out_path}. Use overwrite=True to replace it."
        )

    tmp_fd, tmp_name = tempfile.mkstemp(
        prefix="pymisha_export_",
        suffix=".fasta",
        dir=str(out_dir),
    )
    os.close(tmp_fd)
    tmp_path = Path(tmp_name)

    try:
        with _temporary_db_root(groot):
            db_root = Path(_shared._GROOT).expanduser().resolve(strict=False)
            seq_dir = db_root / "seq"
            if not seq_dir.is_dir():
                raise FileNotFoundError(f"seq directory does not exist: {seq_dir}")
            if _is_fasta_root(db_root):
                raise ValueError(f"the genome is a FASTA file already: {(seq_dir / 'genome.fa').resolve()}")

            genome_idx = seq_dir / "genome.idx"
            genome_seq = seq_dir / "genome.seq"
            chrom_sizes_path = db_root / "chrom_sizes.txt"
            if not chrom_sizes_path.exists():
                raise FileNotFoundError(
                    f"chrom_sizes.txt not found: {chrom_sizes_path}"
                )

            with open(tmp_path, "wb") as out_fh:
                if genome_idx.exists() and genome_seq.exists():
                    entries = _iter_genome_idx_entries(genome_idx)
                    if not entries:
                        raise ValueError("No chromosomes found in the database")
                    with open(genome_seq, "rb") as seq_fh:
                        for _chrom_id, chrom, offset, length in entries:
                            if verbose:
                                print(f"Exporting {chrom} ({length} bp)")
                            out_fh.write(f">{chrom}\n".encode())
                            seq_fh.seek(offset)
                            _stream_wrapped_sequence(
                                out_fh,
                                seq_fh,
                                chrom,
                                length,
                                line_width,
                                chunk_size,
                            )
                else:
                    if not _read_chrom_sizes_rows(chrom_sizes_path):
                        raise ValueError("No chromosomes found in the database")
                    # the chromosomes as gintervals_all gives them: canonical names, by id
                    names, sizes, file_names, _ = _pymisha.pm_gdb_chrom_order(str(db_root))
                    for chrom, length, file_name in zip(names, sizes, file_names, strict=True):
                        seq_path = _resolve_seq_file(seq_dir, file_name)
                        if verbose:
                            print(f"Exporting {chrom} ({length} bp)")
                        out_fh.write(f">{chrom}\n".encode())
                        with open(seq_path, "rb") as seq_fh:
                            _stream_wrapped_sequence(
                                out_fh,
                                seq_fh,
                                chrom,
                                length,
                                line_width,
                                chunk_size,
                            )

        os.replace(tmp_path, out_path)
    except Exception:
        try:
            tmp_path.unlink()
        except OSError:
            _logger.warning("could not remove the partial export %s", tmp_path, exc_info=True)
        raise

    return str(out_path)
