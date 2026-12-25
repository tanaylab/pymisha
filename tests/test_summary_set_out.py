"""gintervals_summary and gintervals_quantiles of a sparse track saved as an intervals set."""

import pandas as pd
import pytest

import pymisha as pm


@pytest.mark.parametrize("multitasking", [False, True])
@pytest.mark.parametrize("saved_scope", [False, True])
def test_the_set_holds_the_returned_values(tmp_path, monkeypatch, multitasking, saved_scope):
    """A sparse track is the iterator: each interval keeps its own values."""
    fa = tmp_path / "g.fa"
    fa.write_text(f">chr1\n{'A' * 20000}\n>chr2\n{'A' * 10000}\n")
    root = tmp_path / "db"
    pm.gdb_create(str(root), str(fa))
    pm.gdb_init(str(root))
    start = list(range(0, 20000, 10)) + list(range(0, 10000, 10))
    iv = pd.DataFrame({"chrom": ["chr1"] * 2000 + ["chr2"] * 1000, "start": start})
    pm.gtrack_create_sparse("s", "", iv.assign(end=iv["start"] + 10), [float(i) for i in range(len(iv))])
    scope = pm.gintervals(["chr1"] * 3 + ["chr2"] * 2, [0, 3000, 8000, 0, 700], [1000, 4000, 9000, 500, 900])
    for key, value in (("multitasking", multitasking), ("max_processes", 3), ("min_scope4process", 100)):
        monkeypatch.setitem(pm.CONFIG, key, value)
    calls = {"summary": lambda x, **kw: pm.gintervals_summary("s", x, **kw),
             "quantiles": lambda x, **kw: pm.gintervals_quantiles("s", [0.5, 1], x, **kw)}
    want = {name: call(scope) for name, call in calls.items()}
    assert want["summary"]["Max"].tolist() == [99, 399, 899, 2049, 2089]

    if saved_scope:
        pm.gintervals_save(scope, "scope")
    for name, call in calls.items():
        call("scope" if saved_scope else scope, intervals_set_out=name)
        pd.testing.assert_frame_equal(pm.gintervals_load(name), want[name], check_dtype=False)
        for chrom in ("chr1", "chr2"):
            part = want[name][want[name]["chrom"].astype(str) == chrom].reset_index(drop=True)
            pd.testing.assert_frame_equal(pm.gintervals_load(name, chrom=chrom).reset_index(drop=True), part,
                                          check_dtype=False)
