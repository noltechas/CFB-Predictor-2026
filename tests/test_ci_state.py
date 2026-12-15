"""CI state must never save an incomplete tree over the good state in Storage.

2026-12-12: a CDN 403 aborted a core restore halfway, the finish step saved what had
arrived (3,188 of 62,862 files, no logs/api_calls.csv) and an empty daily set, and
every later restore failed its required-files check for four days."""
from __future__ import annotations

import pytest

from cfbpred import ci_state


class _Resp:
    def __init__(self, status, ctype):
        self.status_code = status
        self.headers = {"Content-Type": ctype}


def _tree(tmp_path, monkeypatch):
    monkeypatch.setattr(ci_state, "ROOT", tmp_path)
    monkeypatch.setattr(ci_state, "LOCAL", tmp_path / ".ci_state")
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs/api_calls.csv").write_text("ts,endpoint\n")
    return {"roots": ["logs"], "required": ["logs/api_calls.csv"]}


def test_complete_tree_is_saveable(tmp_path, monkeypatch):
    spec = _tree(tmp_path, monkeypatch)
    ci_state.check_saveable("core", spec)


def test_refuses_when_a_restore_started_and_did_not_finish(tmp_path, monkeypatch):
    spec = _tree(tmp_path, monkeypatch)
    ci_state.LOCAL.mkdir()
    ci_state._restoring_marker("core").touch()
    with pytest.raises(SystemExit, match="restore did not complete"):
        ci_state.check_saveable("core", spec)


def test_refuses_when_required_files_are_missing(tmp_path, monkeypatch):
    spec = _tree(tmp_path, monkeypatch)
    (tmp_path / "logs/api_calls.csv").unlink()
    with pytest.raises(SystemExit, match="required files missing"):
        ci_state.check_saveable("core", spec)


def test_save_command_checks_every_set_before_saving_any(tmp_path, monkeypatch):
    spec = _tree(tmp_path, monkeypatch)
    sets = {"schedule": {"roots": ["logs"]}, "core": spec}
    monkeypatch.setattr(ci_state, "load_spec", lambda: sets)
    saved = []
    monkeypatch.setattr(ci_state, "save", lambda name: saved.append(name))
    (tmp_path / "logs/api_calls.csv").unlink()
    with pytest.raises(SystemExit):
        ci_state.main(["save", "schedule", "core"])
    assert saved == []


def test_cdn_403_page_is_retried_but_storage_403_is_not():
    assert ci_state._edge_block(_Resp(403, "text/html; charset=UTF-8"))
    assert not ci_state._edge_block(_Resp(403, "application/json"))
    assert not ci_state._edge_block(_Resp(404, "text/html"))
