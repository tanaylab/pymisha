"""Registry resolver for genome recipes.

Resolves a genome name (e.g. ``"hg38"``) to a recipe dict by walking a
prioritized chain of YAML registry files:

1. ``explicit`` argument (if provided; must exist)
2. ``$PYMISHA_GENOME_REGISTRY`` environment variable (if set; a file that does not exist is
   left out with a warning)
3. ``./misha.yaml`` in the current working directory (if present)
4. Bundled ``pymisha/genome/recipes.yaml`` (lowest-priority fallback)

The first layer that contains an entry for ``name`` wins.
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path

import yaml

from .._log import PymishaWarning, user_stacklevel

_BUNDLED = Path(__file__).parent / "recipes.yaml"

_VALID_SOURCES = {"ucsc", "ucsc-hub", "ncbi", "manual", "local", "s3"}


def _load_yaml(path: str | Path) -> dict:
    """Load a registry YAML file and return its ``genome`` mapping.

    Raises ``ValueError`` for unsupported schema versions.
    """
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if "version" in data and data["version"] != 1:
        raise ValueError(f"Unsupported registry schema version: {data['version']}")
    return data.get("genome", {}) or {}


def _registry_chain(explicit: str | None) -> list[Path]:
    """Build the ordered list of registry files to consult."""
    chain: list[Path] = []
    if explicit:
        p = Path(explicit).expanduser()
        if not p.exists():
            raise FileNotFoundError(f"registry path does not exist: {p}")
        chain.append(p)
    env = os.environ.get("PYMISHA_GENOME_REGISTRY")
    if env:
        p = Path(env).expanduser()
        if p.exists():
            chain.append(p)
        else:
            warnings.warn(f"PYMISHA_GENOME_REGISTRY names a file that does not exist, {p}: it is not read",
                          PymishaWarning, stacklevel=user_stacklevel())
    proj = Path.cwd() / "misha.yaml"
    if proj.exists():
        chain.append(proj)
    chain.append(_BUNDLED)
    return chain


def _resolve_genome(name: str, registry: str | None = None) -> dict:
    """Return the recipe dict for ``name`` from the first matching registry layer."""
    for layer in _registry_chain(registry):
        entries = _load_yaml(layer)
        if name in entries:
            raw = entries[name]
            return _normalize_recipe(raw, layer)
    raise KeyError(f"genome '{name}' not in any registry layer")


def _normalize_recipe(raw, layer=None) -> dict:
    """Normalize a raw recipe entry into a dict with a valid ``source`` field.

    Bare-string entries are shorthand for ``{source: local, path: <string>}``
    (tgdb/misha.yaml compatibility).
    """
    recipe = {"source": "local", "path": raw} if isinstance(raw, str) else dict(raw)
    if "source" not in recipe:
        raise ValueError(f"recipe missing 'source' field: {recipe}")
    src = recipe["source"]
    if src not in _VALID_SOURCES:
        raise ValueError(f"unknown source: {src!r}")
    if layer is not None:
        recipe["_layer"] = str(layer)
    return recipe


def _validate_recipe(recipe: dict) -> None:
    """Validate that a recipe has the per-source required fields.

    Raises ``ValueError`` listing the missing fields if any are absent.
    """
    src = recipe["source"]
    required = {
        "ucsc": {"assembly"},
        "ucsc-hub": {"accession"},
        "ncbi": {"accession"},
        "manual": {"content"},
        "local": {"path"},
        "s3": {"name"},
    }.get(src, set())
    missing = required - set(recipe)
    if missing:
        raise ValueError(f"recipe for source={src!r} missing fields: {sorted(missing)}")


def gdb_list_genomes(registry: str | None = None):
    """List genome recipes visible across the registry chain.

    R parity for ``gdb.list_genomes``. Returns a DataFrame with one row
    per genome, recording the source (ucsc, ncbi, manual, local, ...),
    a per-source detail string, and the registry layer the entry was
    resolved from. Higher-priority layers shadow lower-priority ones,
    so each name appears at most once.

    Parameters
    ----------
    registry : str, optional
        Path to an explicit YAML registry file. Prepended to the lookup
        chain (highest priority).

    Returns
    -------
    pandas.DataFrame
        Columns: ``name``, ``source``, ``detail``, ``layer``.
    """
    import pandas as _pd

    rows: list[dict] = []
    seen: set[str] = set()
    for layer in _registry_chain(registry):
        entries = _load_yaml(layer)
        for nm, raw in entries.items():
            if nm in seen:
                continue
            seen.add(nm)
            try:
                recipe = _normalize_recipe(raw, layer)
            except (ValueError, KeyError):
                continue
            fasta = recipe.get("fasta")
            detail = (
                recipe.get("assembly")
                or recipe.get("accession")
                or recipe.get("path")
                or (fasta[0] if isinstance(fasta, list) and fasta else None)
            )
            rows.append({
                "name": nm,
                "source": recipe["source"],
                "detail": detail,
                "layer": str(layer),
            })
    return _pd.DataFrame(rows, columns=["name", "source", "detail", "layer"])


def gdb_genome_info(name: str, registry: str | None = None) -> dict:
    """Return the normalized recipe dict for a registered genome.

    R parity for ``gdb.genome_info``. Walks the registry chain and
    returns the first matching recipe.
    """
    return _resolve_genome(name, registry=registry)


def _genome_paths(params_yaml: str | None = None) -> tuple[dict[str, str], str | None]:
    """Genome name -> database path, and the misha.ext configuration file used (None if none).

    The file is found as misha.ext's ``find_params_yaml`` finds it: ``params_yaml``, else
    ``./.misha.yaml``, else ``~/.misha.yaml``, else ``$MISHA_GENOMES``. Its ``genome`` entries
    come first; ``local`` entries of the pymisha registry chain fill in other names.
    """
    candidates = [params_yaml] if params_yaml else [".misha.yaml", "~/.misha.yaml", os.environ.get("MISHA_GENOMES")]
    found = next((Path(c).expanduser() for c in candidates if c and Path(c).expanduser().is_file()), None)
    if params_yaml and found is None:
        raise FileNotFoundError(f"params_yaml does not exist: {params_yaml}")
    paths: dict[str, str] = {}
    for layer in _registry_chain(None):
        for name, raw in _load_yaml(layer).items():
            path = raw if isinstance(raw, str) else raw.get("path") if raw.get("source") == "local" else None
            if path:
                paths.setdefault(str(name), str(path))
    if found is not None:
        paths.update({str(k): str(v) for k, v in _load_yaml(found).items() if isinstance(v, str)})
    return paths, None if found is None else str(found)


def gdb_init_genome(name: str, params_yaml: str | None = None) -> None:
    """Open a genome database by name, such as ``"hg38"``.

    The Python counterpart of ``gset_genome`` of the R package misha.ext, and it reads the
    same configuration: a YAML file with a ``genome`` mapping of names to database paths,

    .. code-block:: yaml

        genome:
          mm10: /data/tgdb/mm10/trackdb
          hg38: /data/tgdb/hg38/trackdb

    looked up as ``params_yaml`` if given, else ``./.misha.yaml``, else ``~/.misha.yaml``,
    else the file named by the environment variable ``MISHA_GENOMES``; the first file that
    exists is used. Names it does not have are then looked up among the ``local`` entries
    of the genome registry (see ``gdb_list_genomes``).

    Parameters
    ----------
    name : str
        Genome name.
    params_yaml : str, optional
        Configuration file to use instead of the default lookup.

    Raises
    ------
    KeyError
        If ``name`` is not a known genome; the message lists the known names.
    FileNotFoundError
        If ``params_yaml`` is given and does not exist.

    See Also
    --------
    gdb_init, gdb_list_genomes, gdb_build_genome

    Examples
    --------
    >>> import pymisha as pm
    >>> pm.gdb_init_genome("hg38")  # doctest: +SKIP
    """
    from ..db import gdb_init

    paths, found = _genome_paths(params_yaml)
    if name not in paths:
        known = ", ".join(sorted(paths)) or "none"
        where = found or "no ./.misha.yaml, ~/.misha.yaml or $MISHA_GENOMES file"
        raise KeyError(f"no genome named {name!r} ({where}); known genomes: {known}")
    gdb_init(os.path.expanduser(paths[name]))
