"""Tests for the real-time host readiness check."""

from __future__ import annotations

import json
import sys

from aetheris_microbrains.doctor import check_realtime_readiness, main


def test_realtime_readiness_is_honest_about_platform():
    rep = check_realtime_readiness()
    assert rep["ok"] is True
    assert "checks" in rep
    if not sys.platform.startswith("linux"):
        assert rep["applicable"] is False
        assert rep["rt_ready"] is False
        assert rep["reason"] == "not_linux"
        assert main(["--rt"]) == 0
    else:
        assert rep["applicable"] is True
        assert main(["--rt"]) in (0, 1)


def test_realtime_json_output(capsys):
    rc = main(["--rt", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert "checks" in payload
    assert payload["platform"] == sys.platform
    assert rc in (0, 1)
