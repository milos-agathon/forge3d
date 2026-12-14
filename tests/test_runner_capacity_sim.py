"""P2 runner capacity simulation (no network)."""
from __future__ import annotations

from scripts import runner_capacity_sim as sim


def _job(name, ready, start, minutes, self_hosted=True, conclusion="success"):
    def iso(seconds):
        return f"2026-12-12T{int(seconds // 3600):02d}:{int(seconds % 3600 // 60):02d}:{int(seconds % 60):02d}Z"
    return {"name": name, "conclusion": conclusion, "created": iso(ready), "started": iso(start),
            "completed": iso(start + minutes * 60), "self_hosted": self_hosted, "runner": "r"}


def _serial_run():
    # Four 30-minute jobs ready together at 01:00 and run back to back on one runner.
    base = 3600
    return [_job(f"job{i}", base, base + i * 1800, 30) for i in range(4)] + [
        _job("hosted", base, base, 50, self_hosted=False),
        _job("skipped", base, base, 0, conclusion="skipped"),
    ]


def test_one_runner_replay_reproduces_the_measured_serial_span():
    jobs = sim.physical_jobs(_serial_run())
    assert [job["name"] for job in jobs] == ["job0", "job1", "job2", "job3"]
    assert sim.measured_span(jobs) == 120.0
    assert sim.simulate(jobs, 1)["span_minutes"] == 120.0


def test_two_runners_halve_independent_work_and_report_longest_job():
    jobs = sim.physical_jobs(_serial_run())
    result = sim.simulate(jobs, 2)
    assert result["span_minutes"] == 60.0
    assert result["busy_minutes"] == 120.0
    assert result["longest_job"]["minutes"] == 30.0


def test_dependency_chains_keep_their_order_with_more_runners():
    base = 3600
    jobs = sim.physical_jobs([
        _job("seed", base, base, 40),
        # The consumer became ready 30 s after the seed finished: it depends on it.
        _job("consumer", base + 40 * 60 + 30, base + 40 * 60 + 30, 20),
        _job("other", base, base + 60 * 60 + 30, 10),
    ])
    result = sim.simulate(jobs, 2)
    assert result["dependencies"] == {"consumer": "seed"}
    assert result["span_minutes"] == 60.5  # seed 40 + 0.5 delay + consumer 20


def test_signing_jobs_stay_on_the_approved_runner():
    jobs = sim.physical_jobs([_job("Certificate Refresh", 3600, 3600, 30), _job("a", 3600, 5400, 30),
                              _job("Certificate Sign Two", 3600, 7200, 30)])
    result = sim.simulate(jobs, 2, pinned=("*Certificate*",))
    assert result["assignments"]["Certificate Refresh"] == 1
    assert result["assignments"]["Certificate Sign Two"] == 1
    assert result["assignments"]["a"] == 2
    assert result["span_minutes"] == 60.0
