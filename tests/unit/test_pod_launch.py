import json
from pathlib import Path
from typing import Any

import pytest
from scripts.pod_launch import (
    DISK_GB,
    MAX_CAP_USD,
    MAX_WINDOW_MINUTES,
    Gpu,
    Job,
    Launched,
    LaunchError,
    Plan,
    PlanError,
    Pod,
    PodRun,
    choose_gpu,
    endpoint_from_logs,
    launch,
    plan,
    price_of,
    reap,
    run_batch,
    ssh_endpoint,
    start_command,
    wanted_gpus,
)

GPU = Gpu(gpu_id="NVIDIA GeForce RTX 4090", cloud="COMMUNITY", price_per_hour=0.34)
RTX_4090 = {"gpuId": "NVIDIA GeForce RTX 4090", "communityPricePerHr": 0.34, "securePricePerHr": 0.89}
L40S = {"gpuId": "NVIDIA L40S", "communityPricePerHr": 0.79, "securePricePerHr": 1.09}
WANTED = [("NVIDIA GeForce RTX 4090", "COMMUNITY"), ("NVIDIA A40", "SECURE"), ("NVIDIA L40S", "COMMUNITY")]


def _jobs(minutes: list[float]) -> list[Job]:
    return [Job(name=f"job{index}", minutes=m, priority=index) for index, m in enumerate(minutes)]


def test_a_window_is_at_most_thirty_minutes_and_a_cap_at_most_fifty_dollars() -> None:
    assert (MAX_WINDOW_MINUTES, MAX_CAP_USD) == (30, 50)


@pytest.mark.parametrize(
    ("bounds", "match"),
    [
        ({"window_minutes": 31, "setup_minutes": 5}, "30 minutes"),
        ({"setup_minutes": 5, "cap_usd": 51}, r"\$50"),
        ({"setup_minutes": 5, "cap_usd": 0.05}, "one pod"),
        ({"window_minutes": 10, "setup_minutes": 8}, "setup"),
    ],
    ids=[
        "a window over thirty minutes",
        "a cap over fifty dollars",
        "a cap below one pod",
        "setup fills the window",
    ],
)
def test_a_plan_out_of_its_bounds_is_refused(bounds: dict[str, Any], match: str) -> None:
    with pytest.raises(PlanError, match=match):
        plan(_jobs([5]), GPU, **bounds)


def test_jobs_fill_pods_up_to_what_a_window_leaves_after_setup() -> None:
    planned = plan(_jobs([10] * 6), GPU, window_minutes=30, setup_minutes=5)

    assert [len(jobs) for jobs in planned.pods] == [2, 2, 2]
    assert planned.deferred == ()
    assert planned.cost_bound == pytest.approx(3 * 0.34 * (30 + 2) / 60)


def test_the_cap_drops_the_last_jobs_by_priority_and_keeps_the_first() -> None:
    expensive = Gpu(gpu_id="NVIDIA H100 80GB HBM3", cloud="SECURE", price_per_hour=3.99)
    planned = plan(_jobs([20] * 6), expensive, window_minutes=30, setup_minutes=5, cap_usd=5)

    assert [job.name for jobs in planned.pods for job in jobs] == ["job0", "job1"]
    assert [job.name for job in planned.deferred] == ["job2", "job3", "job4", "job5"]
    assert planned.cost_bound <= 5


def test_a_job_longer_than_a_pod_can_hold_is_reported_and_not_run() -> None:
    planned = plan(_jobs([10, 40]), GPU, window_minutes=30, setup_minutes=5)

    assert [job.name for job in planned.too_long] == ["job1"]
    assert [job.name for jobs in planned.pods for job in jobs] == ["job0"]


def test_the_ssh_address_is_read_from_runpodctl_s_command() -> None:
    command = {"command": "ssh root@203.0.113.5 -p 22007 -i ~/.runpod/ssh/key"}
    assert ssh_endpoint(command) == ("203.0.113.5", 22007)
    assert ssh_endpoint({"ssh_command": "ssh -p 40111 root@198.51.100.7"}) == ("198.51.100.7", 40111)
    assert ssh_endpoint({"command": ""}) is None
    assert ssh_endpoint({}) is None


def test_the_price_is_the_live_one_for_the_cloud_asked() -> None:
    listed = [RTX_4090, {"gpuId": "NVIDIA L40S", "communityPricePerHr": None, "securePricePerHr": 1.09}]
    assert price_of(listed, "NVIDIA GeForce RTX 4090", "COMMUNITY") == 0.34
    assert price_of(listed, "NVIDIA GeForce RTX 4090", "SECURE") == 0.89
    with pytest.raises(PlanError, match="not offered"):
        price_of(listed, "NVIDIA L40S", "COMMUNITY")
    with pytest.raises(PlanError, match="not offered"):
        price_of(listed, "NVIDIA A40", "SECURE")


class FakeClock:
    def __init__(self) -> None:
        self.now = 1_000_000.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


class FakeRunpod:
    def __init__(self, clock: FakeClock, *, balance: float = 100.0, others: list[Pod] | None = None) -> None:
        self.clock = clock
        self._balance = balance
        self.live: dict[str, Pod] = {pod.pod_id: pod for pod in others or []}
        self.created: list[str] = []
        self.disks: list[int] = []
        self.deleted: list[tuple[str, float]] = []
        self.vanish_at: dict[str, float] = {}
        self.out_of_stock: set[str] = set()

    def balance(self) -> float:
        return self._balance

    def pods(self) -> list[Pod]:
        for pod_id, when in self.vanish_at.items():
            if self.clock.now >= when:
                self.live.pop(pod_id, None)
        return list(self.live.values())

    def create(self, name: str, gpu: Gpu, image: str, disk_gb: int) -> str:
        del gpu, image
        self.disks.append(disk_gb)
        if name in self.out_of_stock:
            raise LaunchError("There are no longer any instances available with the requested specifications")
        pod_id = f"id{len(self.created)}"
        self.created.append(pod_id)
        self.live[pod_id] = Pod(pod_id=pod_id, name=name, running=True)
        return pod_id

    def endpoint(self, pod_id: str) -> tuple[str, int] | None:
        return ("203.0.113.5", 22000 + int(pod_id[2:]))

    def delete(self, pod_id: str) -> None:
        self.live.pop(pod_id, None)
        self.deleted.append((pod_id, self.clock.now))


class FakeRemote:
    def __init__(self, clock: FakeClock, finish_after: float | None, *, fail_put: bool = False) -> None:
        self.clock = clock
        self.finish_after = finish_after
        self.fail_put = fail_put
        self.started: dict[int, float] = {}
        self.jobs: dict[int, list[str]] = {}

    def reachable(self, host: str, port: int) -> bool:
        del host, port
        return True

    def put(self, host: str, port: int, local: Path, remote: str) -> None:
        del host, remote
        if self.fail_put:
            raise OSError("connection reset")
        self.jobs[port] = sorted(path.stem for path in (local / "jobs").glob("*.json"))

    def start(self, host: str, port: int, command: str) -> None:
        del host, command
        self.started[port] = self.clock.now

    def pull(self, host: str, port: int, remote: str, local: Path) -> None:
        del host, remote
        local.mkdir(parents=True, exist_ok=True)
        if self.finish_after is not None and self.clock.now - self.started[port] >= self.finish_after:
            (local / "results").mkdir(exist_ok=True)
            for name in self.jobs[port]:
                (local / "results" / f"{name}.json").write_text("{}", encoding="utf-8")
            (local / "DONE").write_text("ok", encoding="utf-8")

    def run(self, host: str, port: int, command: str) -> None:
        del host, port, command


def _batch(tmp_path: Path, planned_jobs: list[Job]) -> tuple[Path, Path]:
    jobs = tmp_path / "jobs"
    jobs.mkdir(parents=True)
    for job in planned_jobs:
        (jobs / f"{job.name}.json").write_text(json.dumps({"name": job.name}), encoding="utf-8")
    payload = tmp_path / "payload"
    payload.mkdir()
    (payload / "bootstrap.sh").write_text("#!/bin/sh\n", encoding="utf-8")
    return jobs, payload


def _launch(  # noqa: PLR0913, PLR0917
    tmp_path: Path,
    clock: FakeClock,
    runpod: FakeRunpod,
    remote: FakeRemote,
    minutes: list[float],
    grace: float = 0.0,
    disk_gb: int = DISK_GB,
) -> Launched:
    planned = plan(_jobs(minutes), GPU, window_minutes=30, setup_minutes=5)
    jobs, payload = _batch(tmp_path, [job for pod in planned.pods for job in pod])
    return launch(
        planned,
        jobs_dir=jobs,
        payload=payload,
        out=tmp_path / "out",
        image="runpod/pytorch:test",
        prefix="c2m-pod-test",
        runpod=runpod,
        remote=remote,
        clock=clock,
        sleep=clock.sleep,
        spawn_reaper=lambda _prefix, _at: None,
        self_delete_grace=grace,
        disk_gb=disk_gb,
        log=lambda _: None,
    )


def test_every_pod_gets_the_disk_its_run_asks_for_and_the_default_otherwise(tmp_path: Path) -> None:
    clock = FakeClock()
    runpod = FakeRunpod(clock)
    _launch(tmp_path / "default", clock, runpod, FakeRemote(clock, finish_after=60), [10])
    _launch(tmp_path / "served", clock, runpod, FakeRemote(clock, finish_after=60), [10], disk_gb=150)
    assert runpod.disks == [DISK_GB, 150]


def test_pods_are_deleted_as_soon_as_their_jobs_are_done(tmp_path: Path) -> None:
    clock = FakeClock()
    runpod = FakeRunpod(clock)
    remote = FakeRemote(clock, finish_after=600)
    launched = _launch(tmp_path, clock, runpod, remote, [10, 10, 10])

    assert sorted(runpod.created) == ["id0", "id1"]
    assert runpod.live == {}
    assert all(when - 1_000_000.0 < 15 * 60 for _, when in runpod.deleted)
    assert sorted(launched.done) == ["job0", "job1", "job2"]
    assert launched.missing == []


def test_pods_are_deleted_at_the_deadline_with_their_jobs_unfinished(tmp_path: Path) -> None:
    clock = FakeClock()
    runpod = FakeRunpod(clock)
    remote = FakeRemote(clock, finish_after=None)
    launched = _launch(tmp_path, clock, runpod, remote, [10, 10])

    assert runpod.live == {}
    assert all(when - 1_000_000.0 <= 30 * 60 for _, when in runpod.deleted)
    assert sorted(launched.missing) == ["job0", "job1"]


def test_a_pod_that_cannot_be_started_is_deleted_and_its_jobs_are_left(tmp_path: Path) -> None:
    clock = FakeClock()
    runpod = FakeRunpod(clock)
    remote = FakeRemote(clock, finish_after=60, fail_put=True)
    launched = _launch(tmp_path, clock, runpod, remote, [10, 10, 10])

    assert runpod.created
    assert runpod.live == {}
    assert sorted(launched.missing) == ["job0", "job1", "job2"]


def test_pods_are_deleted_when_the_run_itself_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clock = FakeClock()
    runpod = FakeRunpod(clock)
    remote = FakeRemote(clock, finish_after=60)

    def broken(*_: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(remote, "pull", broken)
    with pytest.raises(KeyboardInterrupt):
        _launch(tmp_path, clock, runpod, remote, [10, 10, 10])

    assert runpod.created
    assert runpod.live == {}


def test_the_start_command_puts_only_the_bootstrap_in_the_background() -> None:
    command = start_command(1_800_000_000)
    assert (
        "{ DEADLINE=1800000000 setsid nohup bash bootstrap.sh > out/bootstrap.log 2>&1 < /dev/null & }"
        in command
    )
    assert command.endswith("&& echo started")


def test_a_run_waits_for_no_one_else_s_pods_but_refuses_to_stack_on_the_project_s(tmp_path: Path) -> None:
    clock = FakeClock()
    ours = Pod(pod_id="other", name="c2m-folds3-smoke", running=True)
    runpod = FakeRunpod(clock, others=[ours])
    with pytest.raises(LaunchError, match="c2m-folds3-smoke"):
        _launch(tmp_path, clock, runpod, FakeRemote(clock, finish_after=60), [10])
    assert runpod.created == []

    clock = FakeClock()
    theirs = Pod(pod_id="berry", name="berry-greenhouse", running=True)
    runpod = FakeRunpod(clock, others=[theirs])
    _launch(tmp_path / "second", clock, runpod, FakeRemote(clock, finish_after=60), [10])
    assert "berry" in runpod.live


def test_a_run_refuses_when_the_balance_cannot_cover_its_bound(tmp_path: Path) -> None:
    clock = FakeClock()
    runpod = FakeRunpod(clock, balance=0.10)
    with pytest.raises(LaunchError, match="balance"):
        _launch(tmp_path, clock, runpod, FakeRemote(clock, finish_after=60), [10])
    assert runpod.created == []


def test_the_reaper_deletes_this_run_s_pods_and_nothing_else() -> None:
    clock = FakeClock()
    runpod = FakeRunpod(
        clock,
        others=[
            Pod(pod_id="a", name="c2m-pod-run1-0", running=True),
            Pod(pod_id="b", name="c2m-pod-run1-1", running=True),
            Pod(pod_id="c", name="c2m-pod-run2-0", running=True),
            Pod(pod_id="d", name="berry-greenhouse", running=True),
        ],
    )
    reap(runpod, prefix="c2m-pod-run1-", at=clock.now + 120, clock=clock, sleep=clock.sleep)

    assert sorted(runpod.live) == ["c", "d"]
    assert clock.now >= 1_000_000.0 + 120


def test_a_done_pod_left_to_delete_itself_is_recorded_so(tmp_path: Path) -> None:
    clock = FakeClock()
    runpod = FakeRunpod(clock)
    runpod.vanish_at["id0"] = clock.now + 600 + 120
    launched = _launch(tmp_path, clock, runpod, FakeRemote(clock, finish_after=600), [10], grace=240)

    pod = launched.pods[0]
    assert pod.self_deleted
    assert runpod.deleted == []
    assert pod.ready_at is not None


def test_a_done_pod_that_does_not_delete_itself_is_deleted_after_the_grace(tmp_path: Path) -> None:
    clock = FakeClock()
    runpod = FakeRunpod(clock)
    launched = _launch(tmp_path, clock, runpod, FakeRemote(clock, finish_after=600), [10], grace=240)

    pod = launched.pods[0]
    assert not pod.self_deleted
    assert runpod.live == {}
    assert pod.deleted_at is not None
    assert pod.done_at is not None
    assert pod.deleted_at - pod.done_at > 240


def test_the_first_gpu_in_stock_is_taken_in_order_of_preference() -> None:
    listed = [L40S, {"gpuId": "NVIDIA A40", "communityPricePerHr": None, "securePricePerHr": 0.59}]
    assert choose_gpu(listed, WANTED) == Gpu("NVIDIA A40", "SECURE", 0.59)
    with pytest.raises(PlanError, match="in stock"):
        choose_gpu(listed, [("NVIDIA GeForce RTX 4090", "COMMUNITY")])


def test_gpu_options_name_their_cloud_or_take_the_community_one() -> None:
    assert wanted_gpus(["NVIDIA A40:SECURE", "NVIDIA GeForce RTX 4090"]) == [
        ("NVIDIA A40", "SECURE"),
        ("NVIDIA GeForce RTX 4090", "COMMUNITY"),
    ]
    assert wanted_gpus(None)[0] == ("NVIDIA GeForce RTX 4090", "COMMUNITY")


def test_a_pod_out_of_stock_leaves_its_jobs_undone_and_the_rest_runs(tmp_path: Path) -> None:
    clock = FakeClock()
    runpod = FakeRunpod(clock)
    runpod.out_of_stock.add("c2m-pod-test-1")
    launched = _launch(tmp_path, clock, runpod, FakeRemote(clock, finish_after=600), [10, 10, 10])

    assert runpod.created == ["id0"]
    assert runpod.live == {}
    assert sorted(launched.done) == ["job0", "job1"]
    assert launched.missing == ["job2"]


def test_a_batch_moves_to_the_next_gpu_when_none_of_a_gpu_s_pods_can_be_created() -> None:
    listed = [RTX_4090, L40S]
    tried: list[str] = []

    def go(planned: Plan) -> Launched:
        tried.append(planned.gpu.gpu_id)
        if planned.gpu.gpu_id == "NVIDIA GeForce RTX 4090":
            return Launched(missing=["job0"])
        return Launched(pods=[PodRun("p", "id", planned.pods[0], 0.0)], done=["job0"])

    planned, launched = run_batch(_jobs([10]), 8.0, WANTED, gpus=lambda: listed, go=go, log=lambda _: None)

    assert tried == ["NVIDIA GeForce RTX 4090", "NVIDIA L40S"]
    assert planned.gpu.gpu_id == "NVIDIA L40S"
    assert launched.done == ["job0"]


def test_a_gpu_dearer_than_the_cap_is_passed_over_for_a_cheaper_one_further_down() -> None:
    listed = [{"gpuId": "NVIDIA H100 80GB HBM3", "communityPricePerHr": 2.69, "securePricePerHr": 3.99}, L40S]
    tried: list[str] = []

    def go(planned: Plan) -> Launched:
        tried.append(planned.gpu.gpu_id)
        return Launched(pods=[PodRun("p", "id", planned.pods[0], 0.0)], done=["job0"])

    wanted = [("NVIDIA H100 80GB HBM3", "COMMUNITY"), ("NVIDIA L40S", "COMMUNITY")]
    planned, _ = run_batch(
        _jobs([10]), 8.0, wanted, gpus=lambda: listed, go=go, cap_usd=1.40, log=lambda _: None
    )
    assert tried == ["NVIDIA L40S"], "nothing was planned on the GPU the cap cannot pay for"
    assert planned.gpu.gpu_id == "NVIDIA L40S"
    with pytest.raises(PlanError, match=r"does not pay for one pod"):
        run_batch(_jobs([10]), 8.0, wanted[:1], gpus=lambda: listed, go=go, cap_usd=1.40, log=lambda _: None)


def test_a_batch_no_wanted_gpu_can_take_is_refused() -> None:
    with pytest.raises(PlanError, match="could be created"):
        run_batch(
            _jobs([10]),
            8.0,
            WANTED[:1],
            gpus=lambda: [{"gpuId": "NVIDIA GeForce RTX 4090", "communityPricePerHr": 0.34}],
            go=lambda _planned: Launched(),
            log=lambda _: None,
        )


def test_a_pod_s_address_is_read_from_what_it_printed_at_its_start() -> None:
    lines = [
        '{"source":"system","line":"pulling image","ts":"2026-11-04T18:56:01Z"}',
        '{"source":"container","line":"c2m-ssh 203.0.113.9:40123","ts":"2026-11-04T18:56:12Z"}',
        '{"source":"container","line":"Pod is ready to use.","ts":"2026-11-04T18:56:13Z"}',
    ]
    assert endpoint_from_logs(lines) == ("203.0.113.9", 40123)
    assert endpoint_from_logs(['{"source":"container","line":"c2m-ssh :"}']) is None
    assert endpoint_from_logs(["not json"]) is None
