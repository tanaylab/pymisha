import pytest

import pymisha as pm


def test_names_and_aliases_keep_order_and_duplicates():
    assert pm.gchrom_names(["chr1", "1", "X", "chr1", 2]) == ["chr1", "chr1", "chrX", "chr1", "chr2"]
    assert pm.gchrom_names(("chr2",)) == ["chr2"]
    assert pm.gchrom_names([]) == []
    assert pm.gchrom_names([], unknown="none") == []


def test_unknown_label():
    with pytest.raises(pm.error, match='"chrM"'):
        pm.gchrom_names(["chr1", "chrM"])
    assert pm.gchrom_names(["nope", "1", "chrM", "1"], unknown="none") == [None, "chr1", None, "chr1"]


def test_bad_arguments():
    with pytest.raises(ValueError, match="unknown must be"):
        pm.gchrom_names(["chr1"], unknown="drop")
    with pytest.raises(ValueError, match="labels must be"):
        pm.gchrom_names("chr1")
    # a malformed label is an error under both policies, not an unknown one
    for unknown in ("raise", "none"):
        with pytest.raises(pm.error):
            pm.gchrom_names(["chr1", None], unknown=unknown)
        with pytest.raises(pm.error):
            pm.gchrom_names(["chr1", 1.5], unknown=unknown)
        with pytest.raises(pm.error):
            pm.gchrom_names(["chr1\x00nope"], unknown=unknown)


def test_whole_number_labels_as_gintervals_reads_them():
    assert pm.gchrom_names([1, 1.0, "1"]) == ["chr1", "chr1", "chr1"]
    assert pm.gchrom_names([999.0], unknown="none") == [None]
