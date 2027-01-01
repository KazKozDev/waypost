"""What an agent's runs tell it must be true: a failing test fails the run,
tests test the module they were pointed at, and a path that cannot be opened
says where the file is. Each of these kept live agents looping until the
stuck check ended them."""
import json
from pathlib import Path

import pytest

from test_coordinator import _has_sandbox
from waypost.swarm.evidence import board_attachment, file_hashes, run_passage
from waypost.swarm.tools import WorkspaceTools

sandboxed = pytest.mark.skipif(not _has_sandbox, reason="needs macOS sandbox-exec")


def _agent(root: Path, attempt: int) -> WorkspaceTools:
    tools = WorkspaceTools(root, f"artifacts/t/b/{attempt}", allow_python=True)
    tools.output.mkdir(parents=True, exist_ok=True)
    return tools


def _run(tools, **arguments):
    return json.loads(tools.execute("run_artifact", arguments, timeout=30))


@sandboxed
def test_a_failing_pytest_fails_the_run_even_when_the_file_does_not_exit(tmp_path):
    a = _agent(tmp_path, 1)
    (a.output / "test_d.py").write_text(
        "import pytest\ndef test_ok(): pass\ndef test_bad(): assert 1 == 2\n"
        "if __name__ == '__main__': pytest.main([__file__])\n")
    out = _run(a, path="artifacts/t/b/1/test_d.py")
    assert out["exit_code"] == 1 and "artifact_hashes" not in out
    assert "ARTIFACT_TESTS_FAILED" in out["output"] and "ARTIFACT_EXECUTION_OK" not in out["output"]
    assert "1 failed, 1 passed" in out["output"]
    # Its caches are not the agent's files.
    assert not list(tmp_path.rglob(".pytest_cache")) and not list(tmp_path.rglob("__pycache__"))


@sandboxed
def test_a_pytest_file_without_a_main_block_still_runs_its_tests(tmp_path):
    a = _agent(tmp_path, 1)
    (a.output / "m.py").write_text("def f(): return 2\n")
    (a.output / "test_m.py").write_text("from m import f\ndef test_f(): assert f() == 3\n")
    assert _run(a, path="artifacts/t/b/1/m.py", tests_path="artifacts/t/b/1/test_m.py")["exit_code"] == 1
    (a.output / "test_m.py").write_text("from m import f\ndef test_f(): assert f() == 2\n")
    out = _run(a, path="artifacts/t/b/1/m.py", tests_path="artifacts/t/b/1/test_m.py")
    assert out["exit_code"] == 0 and "1 passed" in out["output"] and out["artifact_hashes"]


@sandboxed
def test_a_test_script_of_plain_asserts_runs_as_a_script(tmp_path):
    a = _agent(tmp_path, 1)
    (a.output / "m.py").write_text("def f(): return 2\n")
    (a.output / "test_m.py").write_text("from m import f\nassert f() == 2\nprint('checked')\n")
    out = _run(a, path="artifacts/t/b/1/m.py", tests_path="artifacts/t/b/1/test_m.py")
    assert out["exit_code"] == 0 and "checked" in out["output"]
    (a.output / "test_m.py").write_text("from m import f\nassert f() == 3\n")
    assert _run(a, path="artifacts/t/b/1/m.py", tests_path="artifacts/t/b/1/test_m.py")["exit_code"] == 1


@sandboxed
def test_tests_beside_an_old_copy_test_the_module_they_were_given(tmp_path):
    old, new = _agent(tmp_path, 1), _agent(tmp_path, 3)
    (old.output / "durations.py").write_text("def f(): return 1\n")
    (new.output / "durations.py").write_text("def f(): return 2\n")
    (old.output / "test_d.py").write_text("from durations import f\ndef test_f(): assert f() == 2\n")
    out = _run(new, path="artifacts/t/b/3/durations.py", tests_path="artifacts/t/b/1/test_d.py")
    assert out["exit_code"] == 0, out["output"]
    assert _run(old, path="artifacts/t/b/1/durations.py", tests_path="artifacts/t/b/1/test_d.py")["exit_code"] == 1


@sandboxed
def test_a_workspace_path_that_python_cannot_open_comes_with_the_right_one(tmp_path):
    old, new = _agent(tmp_path, 1), _agent(tmp_path, 3)
    (old.output / "t.py").write_text("x = 1\n")
    target = str((old.output / "t.py").resolve())
    for path in ("artifacts/t/b/1/t.py", "/artifacts/t/b/1/t.py"):
        out = json.loads(new.execute("run_python", {"code": f"open({path!r})"}, timeout=20))
        assert out["exit_code"] == 1 and target in out["hint"]
    out = json.loads(new.execute("run_python", {"code": "import os; print(open(os.path.join("
                                                "os.environ['WORKSPACE'], 'artifacts/t/b/1/t.py')).read())"},
                                 timeout=20))
    assert out["exit_code"] == 0 and out["output"].strip() == "x = 1" and "hint" not in out
    # A file that is nowhere gets no hint: there is nothing to point to.
    out = json.loads(new.execute("run_python", {"code": "open('nope.txt')"}, timeout=20))
    assert "hint" not in out


def test_a_quote_of_several_output_lines_attaches_the_output_itself(tmp_path):
    output = "P1DT2H30M -> 95400.0 seconds\nPT45S -> 45.0 seconds\nPT1.5H -> 5400.0 seconds\nARTIFACT_EXECUTION_OK\n"
    quoted = "P1DT2H30M -> 95400.0 seconds / PT45S -> 45.0 / PT1.5H -> 5400.0"
    assert run_passage(output, quoted) == output[:output.index(" seconds\nARTIFACT")]
    assert run_passage(output, "P1DT2H30M -> 95400.0 ... PT1.5H -> 5400.0") is not None
    # Every piece must be there, in the order the output has them.
    assert run_passage(output, "PT1.5H -> 5400.0 / P1DT2H30M -> 95400.0") is None
    assert run_passage(output, "15 passed, 5 failed") is None

    (tmp_path / "m.py").write_text("x")
    hashes = file_hashes(tmp_path, ["m.py"])
    available = {"obs-3": ("run_artifact", {"exit_code": 0, "output": output, "artifact_hashes": hashes})}
    attached = board_attachment(available, {"observation_id": "obs-3", "excerpt": quoted}, tmp_path)
    assert attached["content"] in output and attached["content"].startswith("P1DT2H30M")
    with pytest.raises(ValueError):
        board_attachment(available, {"observation_id": "obs-3", "excerpt": "PT45S -> 46.0"}, tmp_path)


def test_caches_are_not_listed_as_an_agents_files(tmp_path):
    from waypost.swarm import SwarmConfig, SwarmEngine
    from test_stigmergy import Script
    engine = SwarmEngine(tmp_path, SwarmConfig(engine="swarm"), Script({}).factory)
    own = engine.store.workspace / "artifacts/t/goal/1"
    for name in (".pytest_cache/README.md", "__pycache__/m.cpython-312.pyc", "m.py", "test_m.py"):
        (own / name).parent.mkdir(parents=True, exist_ok=True)
        (own / name).write_text("x")
    assert engine._artifacts_for("t:goal:1") == ["artifacts/t/goal/1/m.py", "artifacts/t/goal/1/test_m.py"]


# ------------------------------------------- a passing run is time to deliver

def _history(*steps):
    """[(tool, observation, observation_id?)] as an agent record keeps them."""
    out = []
    for n, (tool, observation, *oid) in enumerate(steps, 1):
        out.append({"action": {"kind": "tool", "tool": tool}})
        out.append({"observation": observation, "observation_id": oid[0] if oid else f"obs-{n}"})
    return out


def test_idle_steps_after_a_passing_run_ask_for_the_result(tmp_path):
    from waypost.swarm.engine import BUILD_IDLE_STEPS, idle_after_passing_run
    (tmp_path / "m.py").write_text("x = 1\n")
    passed = json.dumps({"exit_code": 0, "output": "ok", "artifact_hashes": file_hashes(tmp_path, ["m.py"])})
    failed = json.dumps({"exit_code": 1, "output": "ARTIFACT_TESTS_FAILED"})
    read = ("read_file", '{"content": "x = 1"}')
    run = [("write_file", '{"written": "m.py"}'), ("run_artifact", passed)]

    assert BUILD_IDLE_STEPS == 3
    assert idle_after_passing_run(_history(*run, read, read), tmp_path) is None
    assert idle_after_passing_run(_history(*run, read, read, read), tmp_path) == "obs-2"
    # Changing the code, a failing run, or a checker's rejection starts over.
    assert idle_after_passing_run(_history(*run, read, ("write_file", "{}"), read, read, read), tmp_path) is None
    assert idle_after_passing_run(_history(*run, read, read, ("run_artifact", failed), read, read, read),
                                  tmp_path) is None
    repair = ("note", '{"checker_problems": ["no tests"]}', "repair-t:goal:2")
    assert idle_after_passing_run(_history(*run, read, read, read, repair, read, read), tmp_path) is None
    # A file changed since the run (by run_python, say) is not what passed.
    (tmp_path / "m.py").write_text("x = 2\n")
    assert idle_after_passing_run(_history(*run, read, read, read), tmp_path) is None


class _Systems:
    """The scripted backend of test_swarm_hardening, keeping system prompts."""
    def __init__(self, script):
        from test_swarm_hardening import Backend
        self.inner = Backend(script)
        self.systems = {}

    def factory(self, config, budget, store):
        self.inner.factory(config, budget, store)
        return self

    def ask(self, role, system, prompt, **kwargs):
        self.systems.setdefault(role, []).append(system)
        self.tools = getattr(self, "tools", {})
        self.tools.setdefault(role, []).append(
            [t["function"]["name"] for t in kwargs.get("tools") or []] or None)
        return self.inner.ask(role, system, prompt, **kwargs)


def _passing_then_reading(next_step, monkeypatch, tmp_path, **extra):
    from test_swarm_hardening import claim, final, tool
    from waypost.swarm import SwarmConfig, SwarmEngine
    monkeypatch.setattr(WorkspaceTools, "_python", lambda *args: json.dumps(
        {"exit_code": 0, "output": "42\nARTIFACT_EXECUTION_OK"}))
    path = "artifacts/t/goal/1/main.py"
    backend = _Systems({
        "t:goal:1": [tool("write_file", path="main.py", content="print(42)"),
                     tool("run_artifact", path=path),
                     tool("read_file", path=path), tool("list_files"), tool("read_file", path=path),
                     next_step],
        # A build is confirmed by the checker's own run.
        "v:goal:1": [tool("run_artifact", path=path), final("VERIFIED", checked_claims=[claim(obs="obs-1")])],
        **extra})
    engine = SwarmEngine(tmp_path, SwarmConfig(engine="swarm", memory=False), backend.factory)
    state = engine.run("Write a program that prints 42")
    events = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    return state, backend, events


def test_an_agent_whose_run_passed_is_told_to_deliver_and_does(tmp_path, monkeypatch):
    from test_swarm_hardening import claim, final
    state, backend, events = _passing_then_reading(
        final("main.py prints 42", work_kind="build", checked_claims=[claim(obs="obs-2")]), monkeypatch, tmp_path)
    systems = backend.systems["t:goal:1"]
    assert all("ran successfully" not in s for s in systems[:5])
    assert "ran successfully (obs-2)" in systems[5]
    assert [e["observation_id"] for e in events if e["event"] == "build_wrap_up"] == ["obs-2"]
    assert state["tasks"]["goal"]["status"] == "done" and state["tasks"]["goal"]["verified"]


def test_an_agent_that_keeps_looking_after_its_run_passed_is_stopped(tmp_path, monkeypatch):
    from test_swarm_hardening import final, tool
    state, _, events = _passing_then_reading(
        tool("read_file", path="artifacts/t/goal/1/main.py"), monkeypatch, tmp_path,
        **{"t:goal:1:wrap": [final("main.py prints 42; not checked")]})
    limit = [e for e in events if e["event"] == "task_time_limit"]
    assert limit and "deliverable passed" in limit[0]["why"]
    assert "not checked" in state["tasks"]["goal"]["result"]
