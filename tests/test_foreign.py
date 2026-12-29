"""What the libraries print, as lines of the report (palingenesis._foreign), and how an error ends a log."""

import subprocess
import sys


def _run(code, **env):
    import os

    done = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env={**os.environ, "RANK": "0", **env},
        timeout=120,
    )
    return done.stdout, done.stderr


def test_records_warnings_and_bars_are_lines_of_the_report():
    _, err = _run(
        "import logging, sys, warnings\n"
        "from palingenesis import _foreign\n"
        "_foreign.adopt()\n"
        "logging.getLogger('transformers.x').warning('old  option')\n"
        "logging.getLogger('palingenesis.x').info('hidden')\n"
        "logging.getLogger('palingenesis.x').error('broken')\n"
        "warnings.warn('deprecated')\n"
        "sys.stderr.write('\\rA:   0%|   | 0/2'); sys.stderr.write('\\rA: 100%|###| 2/2\\n')\n"
        "print('whole line', file=sys.stderr)\n"
    )
    assert "\r" not in err and "\x1b" not in err
    assert "note (transformers): old option" in err and "hidden" not in err and "CRITICAL: broken" in err
    assert "UserWarning: deprecated" in err and "A: 100%" in err and "whole line\n" in err


def test_a_command_that_logs_its_work_shows_it():
    code = "import logging\nfrom palingenesis import _foreign\n{}_foreign.show_info()\nlogging.getLogger('palingenesis.x').info('did it')\n"
    assert "did it" in _run(code.format("_foreign.adopt()\n"))[1]
    assert "INFO: did it" in _run(code.format(""))[1]  # from Python, nothing configured
    mine = "logging.basicConfig(level=logging.ERROR, format='mine %(message)s')\n"
    assert "did it" not in _run(code.format(mine))[1]  # the caller's own logging stays as it is


def test_the_last_line_of_a_crash_names_the_command_and_the_error():
    code = "from palingenesis._entry import ending\nwith ending('pgs x', []):\n    raise RuntimeError('it\\nbroke')\n"
    err = _run(code)[1]
    assert "Traceback" in err and err.splitlines()[-1] == "pgs x: error: RuntimeError: it broke"
