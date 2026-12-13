"""The genome on a device: errors name the user's FASTA, not the private root gsetroot made."""
import numpy as np
import pytest
from _dbpath import TESTDB_ROOT

import pymisha as pm
from pymisha import _gpu

torch = pytest.importorskip("torch")
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
SEED = 60427


def _write_fasta(path, records, width=60):
    fai, off = [], 0
    with open(path, "w") as f:
        for name, s in records:
            head = f">{name}\n"
            body = "".join(s[i:i + width] + "\n" for i in range(0, len(s), width))
            f.write(head + body)
            fai.append(f"{name}\t{len(s)}\t{off + len(head)}\t{width}\t{width + 1}\n")
            off += len(head) + len(body)
    path.with_name(path.name + ".fai").write_text("".join(fai))
    return path


@pytest.fixture
def restore_db():
    yield
    pm.gpu_clear()
    pm.gdb_init(str(TESTDB_ROOT))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("first,then", [("fasta", "db"), ("db", "fasta"), ("fasta", "fasta2")])
def test_device_data_of_another_database_names_the_fasta(tmp_path, restore_db, device, first, then):
    rng = np.random.default_rng(SEED)
    fas = {k: str(_write_fasta(tmp_path / f"{k}.fa", [("chr1", "".join(rng.choice(list("ACGT"), n)))]))
           for k, n in (("fasta", 300), ("fasta2", 200))}
    roots = {**fas, "db": str(TESTDB_ROOT)}
    pm.gsetroot(roots[first])
    r = _gpu.Resident(device=device)
    pm.gsetroot(roots[then])
    with pytest.raises(RuntimeError) as e:
        r.check_db()
    msg = str(e.value)
    assert msg.startswith(f"this torch data was made on the database {roots[first]}; the current "
                          f"database ({roots[then]}) is another one")
    assert "pymisha-fasta" not in msg
