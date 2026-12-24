"""Database directory management functions (gdir.*)."""

from __future__ import annotations

import operator
import shutil
from pathlib import Path

from . import _shared
from ._name_validation import validate_dotted_name
from ._shared import _checkroot, _with_umask


def _resolve_within_tracks(base: Path, relpath: Path | str) -> tuple[Path, Path]:
    """The path relpath names from base, and the tracks/ of the loaded database (the working
    one, the user root or a dataset) it is in; it must be in one."""
    target = (base / relpath).resolve()
    roots = [r for r in [_shared._GROOT, _shared._UROOT, *_shared._GDATASETS] if r]
    for root in roots:
        tracks_root = (Path(root) / "tracks").resolve()
        if target == tracks_root or tracks_root in target.parents:
            return target, tracks_root
    raise ValueError(f"Path escapes tracks tree: {relpath}")


def gdir_cwd() -> str:
    """
    Return the current working directory in the genomic database.

    Returns the absolute path of the current working directory in the
    genomic database. This is not the shell's current working directory
    but the directory within the misha tracks tree used for resolving
    track and interval set names.

    Returns
    -------
    str
        Absolute path of the current working directory within the database.

    See Also
    --------
    gdir_cd : Change the current working directory.
    gdir_create : Create a new directory in the database.
    gdir_rm : Delete a directory from the database.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> pm.gdir_cwd()  # doctest: +ELLIPSIS
    '...tracks'
    """
    _checkroot()
    assert _shared._GWD is not None
    return _shared._GWD


def gdir_cd(dir: str) -> None:
    """
    Change the current working directory in the genomic database.

    Changes the directory track and interval set names are relative to. The
    list of database objects (tracks, intervals) is rescanned recursively
    under the new directory, and names are relative to it: a track named
    ``subdir.dense`` is referred to as ``dense`` once the working directory
    is set to ``subdir``, and new tracks and interval sets are created there.
    When the working directory is the ``tracks/`` directory of the working
    database or of a loaded dataset, the names of all of them are listed, as
    after :func:`gdb_init`.

    Virtual tracks belong to the working directory they were created in:
    they are hidden while another directory is the working directory and
    come back on return to it.

    Parameters
    ----------
    dir : str
        Directory path, relative to the current working directory (``".."``
        is its parent), or absolute.

    Returns
    -------
    None

    See Also
    --------
    gdir_cwd : Return the current working directory.
    gdir_create : Create a new directory in the database.
    gdir_rm : Delete a directory from the database.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> pm.gdir_cd("subdir")
    >>> pm.gtrack_ls()
    ['dense_track2']
    >>> pm.gdir_cd("..")
    """
    if dir is None:
        raise ValueError("dir argument is required")
    _checkroot()
    assert _shared._GWD is not None
    from .db import _set_gwd

    _check_not_inside_track(str(dir))
    old_gwd = _shared._GWD
    target = (Path(old_gwd) / Path(dir).expanduser()).resolve()
    if not target.is_dir():
        raise FileNotFoundError(f"Directory does not exist: {dir}")

    # the virtual tracks of a directory are kept for the return to it
    old_vtracks, old_gvtracks = _shared._VTRACKS, dict(_shared._GVTRACKS)
    # (by resolved path: gdb_init keeps the path it was given, gdir_cd resolves its target)
    _shared._GVTRACKS[str(Path(old_gwd).resolve())] = old_vtracks
    _shared._VTRACKS = _shared._GVTRACKS.pop(str(target), _shared._VtrackRegistry())
    try:
        _set_gwd(str(target))
    except BaseException:
        _shared._VTRACKS, _shared._GVTRACKS = old_vtracks, old_gvtracks
        _set_gwd(old_gwd)
        raise


def _mode_bits(mode: int | str) -> int:
    """The permission bits of a *mode* argument."""
    try:
        bits = int(mode, 8) if isinstance(mode, str) else operator.index(mode)
    except (TypeError, ValueError):
        raise ValueError(f"mode must be an integer or a string of octal digits, not {mode!r}") from None
    if not 0 <= bits <= 0o7777:
        raise ValueError(f"mode {mode!r} is not a permission mode (0 to 0o7777)")
    return bits


@_with_umask()   # database writes carry misha's permissions
def gdir_create(dir: str, show_warnings: bool = True, mode: int | str = 0o777) -> None:
    """
    Create a new directory in the genomic database.

    Creates a single directory level under the current working directory.
    Only the last element in the specified path is created; recursive
    directory creation is not supported. A new directory cannot be created
    within an existing ``.track`` directory.

    Parameters
    ----------
    dir : str
        Directory path relative to the current working directory.
    show_warnings : bool, default True
        If True, show warnings (currently unused; kept for R parity).
    mode : int or str, default 0o777
        Permissions of the new directory, as R's ``mode =``: an integer
        (``0o750``) or a string of octal digits (``"0750"``). As with
        ``os.mkdir``, the bits of the umask held around database writes
        (``CONFIG['permissions_umask']``) are cleared from it.

    Returns
    -------
    None

    Raises
    ------
    FileNotFoundError
        If the parent directory does not exist.
    FileExistsError
        If the directory exists already (R misha warns).
    ValueError
        If the target is inside a ``.track`` directory or the name ends
        with ``.track``, or *mode* is not a permission mode.

    See Also
    --------
    gdir_rm : Delete a directory from the database.
    gdir_cd : Change the current working directory.
    gdir_cwd : Return the current working directory.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> pm.gdir_create("my_subdir")  # doctest: +SKIP
    """
    _checkroot()
    _shared._check_writable("create directories")
    assert _shared._GWD is not None
    mode_bits = _mode_bits(mode)

    base = Path(_shared._GWD).resolve()
    target, tracks_root = _resolve_within_tracks(base, dir)

    # Check parent exists (no recursive creation)
    parent = target.parent
    if not parent.is_dir():
        raise FileNotFoundError(
            f"Path {parent} does not exist.\n"
            "Note: recursive directory creation is forbidden."
        )

    # Cannot create within a .track directory
    _check_not_inside_track(str(parent.relative_to(tracks_root)))

    # Cannot create .track directories
    if target.name.endswith(".track"):
        raise ValueError("gdir_create cannot create track directories")

    target.mkdir(mode=mode_bits, exist_ok=False)


def gdir_rm(dir: str, recursive: bool = False, force: bool = False) -> None:
    """
    Delete a directory from the genomic database.

    If ``recursive`` is True, the directory is deleted with all files and
    subdirectories it contains. Cannot delete ``.track`` directories
    directly; use track-removal functions instead.

    Parameters
    ----------
    dir : str
        Directory path relative to the current working directory.
    recursive : bool, default False
        If True, delete the directory and all its contents.
    force : bool, default False
        If True, suppress errors for non-existent directories.

    Returns
    -------
    None

    Raises
    ------
    FileNotFoundError
        If the directory does not exist and ``force`` is False.
    ValueError
        If the target is a ``.track`` directory.
    OSError
        If the directory is not empty and ``recursive`` is False.

    See Also
    --------
    gdir_create : Create a new directory in the database.
    gdir_cd : Change the current working directory.
    gdir_cwd : Return the current working directory.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> pm.gdir_create("temp_dir")  # doctest: +SKIP
    >>> pm.gdir_rm("temp_dir")  # doctest: +SKIP
    """
    _checkroot()
    assert _shared._GWD is not None

    base = Path(_shared._GWD).resolve()
    target, tracks_root = _resolve_within_tracks(base, dir)

    if target == tracks_root:
        raise ValueError("Cannot remove the tracks root directory")
    gwd = Path(_shared._GWD).resolve()
    if target == gwd or target in gwd.parents:
        raise ValueError(f"Cannot remove {dir}: it holds the working directory")

    if not target.exists():
        if force:
            return
        raise FileNotFoundError(f"Directory {dir} does not exist")

    if not target.is_dir():
        raise ValueError(f"{dir} is not a directory")

    # Cannot delete a .track directory via gdir_rm
    _check_not_inside_track(str(target.relative_to(tracks_root)))

    if not recursive:
        # Try to remove empty directory
        try:
            target.rmdir()
        except OSError:
            raise OSError(
                f"Directory {dir} is not empty. Use recursive=True to delete."
            ) from None
    else:
        shutil.rmtree(target)
        # A recursive delete may have swept away tracks/interval sets
        # nested under this directory; tell a sibling R session sharing
        # this database that its .db.cache is stale.
        _shared._touch_db_cache_dirty()

    # Reload the database
    from .db import gdb_reload
    gdb_reload()


@_with_umask()   # database writes carry misha's permissions
def gtrack_create_dirs(track: str, mode: int | str = "0777") -> None:
    """
    Create the directory hierarchy needed for a dotted track name.

    For example, ``gtrack_create_dirs("proj.sample.my_track")`` creates
    the directories ``proj`` and ``proj/sample`` under the current
    working directory. Use this function with caution -- a long track
    name may create a deep directory structure.

    Parameters
    ----------
    track : str
        Track name with dot-separated namespace.
    mode : int or str, default "0777"
        Permissions of the directories it creates, as in
        :func:`gdir_create`. A directory that exists keeps its own.

    Returns
    -------
    None

    See Also
    --------
    gdir_create : Create a single directory in the database.
    gdir_cwd : Return the current working directory.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> pm.gtrack_create_dirs("proj.sample.my_track")  # doctest: +SKIP
    """
    _checkroot()
    _shared._check_writable("create directories")
    assert _shared._GWD is not None
    validate_dotted_name(track, "track name")
    mode_bits = _mode_bits(mode)

    parts = track.split(".")
    if len(parts) <= 1:
        # Simple track name, no namespace dirs to create
        return

    # All parts except the last are namespace directories
    namespace_parts = parts[:-1]
    base = Path(_shared._GWD).resolve()

    current = base
    for part in namespace_parts:
        current = current / part
        _, tracks_root = _resolve_within_tracks(base, current.relative_to(base))
        _check_not_inside_track(str(current.relative_to(tracks_root)))
        if not current.exists():
            current.mkdir(mode=mode_bits)


def _check_not_inside_track(relpath: str) -> None:
    """Raise if relpath is inside a .track directory."""
    parts = Path(relpath).parts
    for part in parts:
        if part.endswith(".track"):
            raise ValueError(
                f"Cannot operate within track directory {part}"
            )
