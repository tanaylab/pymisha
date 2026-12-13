"""The "pymisha.multitasking" logger says which call ran in one process though it could have
used several, and why."""

import logging

import pytest

import pymisha as pm

LOGGER = "pymisha.multitasking"


@pytest.fixture
def several_processes():
    # the test database is below the scope a process gets by default
    with pm.gwith_config(multitasking=True, max_processes=4, min_scope4process=0):
        yield


def _records(caplog):
    return [r.getMessage() for r in caplog.records if r.name == LOGGER]


CALLS = {
    "gextract": lambda e, scale=2.0: pm.gextract(e, pm.gintervals_all(), iterator=10),
    "gsummary": lambda e, scale=2.0: pm.gsummary(e, pm.gintervals_all(), iterator=10),
    "gquantiles": lambda e, scale=2.0: pm.gquantiles(e, [0.5], pm.gintervals_all(), iterator=10),
    "gscreen": lambda e, scale=2.0: pm.gscreen(f"{e} > 0.1", pm.gintervals_all(), iterator=10),
    "gdist": lambda e, scale=2.0: pm.gdist(e, [0, 0.1, 1], intervals=pm.gintervals_all(), iterator=10),
}


@pytest.mark.parametrize("func", CALLS)
def test_python_expression_is_reported(func, several_processes, caplog):
    with caplog.at_level(logging.INFO, logger=LOGGER):
        CALLS[func]("np.log(dense_track + 1)")
    (message,) = _records(caplog)
    assert message.startswith(f"{func} ran in one process, not ")
    assert "Python evaluates the expression 'np.log(dense_track + 1)" in message


@pytest.mark.parametrize("func", CALLS)
def test_user_variable_is_reported(func, several_processes, caplog):
    with caplog.at_level(logging.INFO, logger=LOGGER):
        CALLS[func]("dense_track * scale")     # scale: a local variable of the calling frame
    (message,) = _records(caplog)
    assert message.startswith(f"{func} ran its expressions in one process: ")
    assert "variable(s) scale" in message


@pytest.mark.parametrize("func", CALLS)
def test_multitasked_call_is_silent(func, several_processes, caplog):
    with caplog.at_level(logging.INFO, logger=LOGGER):
        CALLS[func]("dense_track * 2")
    assert _records(caplog) == []


def test_silent_when_the_call_could_not_multitask(several_processes, caplog):
    scale = 2.0  # noqa: F841
    with caplog.at_level(logging.INFO, logger=LOGGER):
        with pm.gwith_config(multitasking=False):
            pm.gextract("np.log(dense_track + 1)", pm.gintervals_all(), iterator=10)
            pm.gextract("dense_track * scale", pm.gintervals_all(), iterator=10)
        with pm.gwith_config(max_processes=1):
            pm.gextract("np.log(dense_track + 1)", pm.gintervals_all(), iterator=10)
            pm.gextract("dense_track * scale", pm.gintervals_all(), iterator=10)
    assert _records(caplog) == []


def test_reads_chrom_start_end(several_processes, caplog):
    with caplog.at_level(logging.INFO, logger=LOGGER):
        pm.gextract("dense_track * (START > 100)", pm.gintervals_all(), iterator=10)
    (message,) = _records(caplog)
    assert "CHROM, START or END" in message


def test_nothing_is_printed_by_default(several_processes, capfd, recwarn):
    pm.gextract("np.log(dense_track + 1)", pm.gintervals_all(), iterator=10)
    out, err = capfd.readouterr()
    assert "one process" not in out + err
    assert not [w for w in recwarn if "one process" in str(w.message)]


def test_values_do_not_change(several_processes):
    a = pm.gextract("np.log(dense_track + 1)", pm.gintervals_all(), iterator=10)
    with pm.gwith_config(multitasking=False):
        b = pm.gextract("np.log(dense_track + 1)", pm.gintervals_all(), iterator=10)
    assert a.equals(b)
