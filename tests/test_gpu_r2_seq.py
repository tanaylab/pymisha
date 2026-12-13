"""Regressions from the second review: edited sequences and FASTA genomes."""
import pytest

import pymisha as pm

torch = pytest.importorskip("torch")


def test_edited_sequences_refuse_what_they_cannot_read():
    with pytest.raises(ValueError, match="ASCII"):
        pm.gseq_extract_edited(["AéCG", "TTTT"], device="cpu")
    with pytest.raises(ValueError, match="integers"):
        pm.gseq_extract_edited(torch.tensor([[0.0, 1.5, 2.7, 3.0]]), device="cpu")
    with pytest.raises(ValueError, match="seed"):
        pm.gseq_edit_shuffle(0, 0, 23, k=1, seed=-5)
