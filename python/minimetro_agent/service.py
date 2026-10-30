"""A framed local socket service; expensive belief maintenance is asynchronous."""
from __future__ import annotations

import copy
import json
import queue
import socket
import struct
import threading
import time
from pathlib import Path

from .belief import PublicBelief
from .contracts import plan, public_observation
from .planner import PlannerConfig, SampledPlanner, continuation_value_valid
from .policies import make_policy

MAX_FRAME_BYTES = 8 * 1024 * 1024


def read_exact(stream, count):
    value = bytearray()
    while len(value) < count:
        chunk = stream.recv(count - len(value))
        if not chunk:
            raise EOFError("connection closed")
        value.extend(chunk)
    return bytes(value)


def receive_frame(stream):
    count = struct.unpack("!I", read_exact(stream, 4))[0]
    if count > MAX_FRAME_BYTES or count == 0:
        raise ValueError("invalid frame length")
    return json.loads(read_exact(stream, count))


def send_frame(stream, value):
    payload = json.dumps(value, allow_nan=False, separators=(",", ":")).encode()
    stream.sendall(struct.pack("!I", len(payload)) + payload)


class BackgroundBelief:
    """The first live proposal never waits for sixteen new simulation Apps."""
    def __init__(self):
        self.jobs = queue.Queue(maxsize=1)
        self.lock = threading.Lock()
        self.snapshot = None
        self.closed = False
        self.thread = threading.Thread(target=self._work, daemon=True, name="public-belief")
        self.thread.start()

    def submit(self, epoch, observation, previous_plan):
        if self.closed:
            return
        job = (epoch, public_observation(observation), previous_plan)
        try:
            self.jobs.put_nowait(job)
        except queue.Full:
            # Prefer a current observation. A gap resets the approximate filter
            # rather than pretending the skipped decisions were observed.
            try:
                self.jobs.get_nowait()
            except queue.Empty:
                pass
            self.jobs.put_nowait((epoch, job[1], None))

    def get(self, epoch):
        with self.lock:
            if self.snapshot and self.snapshot["epoch"] == epoch:
                return copy.deepcopy(self.snapshot)
        return None

    def close(self):
        if self.closed:
            self.thread.join()
            return
        self.closed = True
        try:
            self.jobs.put_nowait(None)
        except queue.Full:
            try:
                self.jobs.get_nowait()
            except queue.Empty:
                pass
            self.jobs.put_nowait(None)
        self.thread.join()

    def _work(self):
        epoch, belief = None, None
        try:
            while not self.closed:
                job = self.jobs.get()
                if job is None:
                    return
                current_epoch, observation, previous_plan = job
                try:
                    if current_epoch != epoch or belief is None or previous_plan is None:
                        if belief is not None:
                            belief.close()
                        belief, epoch = PublicBelief(), current_epoch
                    belief.update(observation, previous_plan)
                    snapshot = {"epoch": epoch, "tick": observation.get("tick", 0),
                                "seeds": list(belief.seeds), "weights": list(belief.weights),
                                "diagnostics": dict(belief.diagnostics)}
                except Exception as error:
                    snapshot = {"epoch": current_epoch, "tick": observation.get("tick", 0),
                                "diagnostics": {"approximate": True, "calibrated": False,
                                                "error": str(error)}}
                with self.lock:
                    self.snapshot = snapshot
        finally:
            if belief is not None:
                belief.close()


def prepare_background_belief(planner, background, epoch, observation, previous_plan):
    """Shared by socket deployment and wall-clock headless evaluation."""
    background.submit(epoch, observation, previous_plan)
    snapshot = background.get(epoch)
    if snapshot and "seeds" in snapshot:
        planner.belief.seeds = snapshot["seeds"]
        planner.belief.weights = snapshot["weights"]
        planner.belief.diagnostics = snapshot["diagnostics"]
        age = int(observation.get("tick", 0)) - int(snapshot["tick"])
        if age > 600:
            planner.belief.diagnostics = {**planner.belief.diagnostics,
                                         "calibrated": False, "stale_ticks": age}
    else:
        planner.belief.diagnostics = {"approximate": True, "calibrated": False}


def serve(*, socket_path, checkpoint=None, agent="planner", threads=1, lazy_inference=True):
    if agent in {"policy", "planner"}:
        import torch
        torch.set_num_threads(threads)
    policy = make_policy(agent, checkpoint=checkpoint)
    validated_value = False
    if checkpoint and agent in {"policy", "planner"}:
        from .model import load_policy
        policy, metadata = load_policy(checkpoint)
        validated_value = continuation_value_valid(metadata.get("value_calibration", {}))
    if hasattr(policy, "model") and hasattr(policy.model, "lazy_inference") \
            and policy.model.config.architecture_version != 6 \
            and getattr(policy.model.config, "actor_distribution", "hierarchical") == "hierarchical":
        policy.model.lazy_inference = lazy_inference
    planner = SampledPlanner(policy, config=PlannerConfig(use_value=validated_value)) if agent == "planner" else None
    background = None
    path = Path(socket_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"socket already exists: {path}")
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    bound = False
    epoch, last_tick, previous_plan = None, -1, plan()
    try:
        server.bind(str(path))
        bound = True
        server.listen(1)
        background = BackgroundBelief() if planner else None
        print(f"agent socket ready: {path}", flush=True)
        while True:
            stream, _ = server.accept()
            with stream:
                while True:
                    try:
                        request = receive_frame(stream)
                    except EOFError:
                        break
                    started = time.perf_counter()
                    response = {key: request.get(key) for key in
                                ("protocol_version", "session_epoch", "request_id", "observation_tick", "structural_revision")}
                    try:
                        if request.get("protocol_version") != 1:
                            raise ValueError("unsupported protocol_version")
                        observation = public_observation(request["observation"])
                        if request.get("session_epoch") != epoch:
                            epoch, last_tick, previous_plan = request.get("session_epoch"), -1, plan()
                            policy.reset()
                        history = request.get("history") or []
                        if hasattr(policy, "confirm_previous"):
                            policy.confirm_previous(observation, request.get("previous_plan", plan()))
                        for value in history:
                            tick = int(value.get("tick", -1))
                            if last_tick < tick < int(observation.get("tick", 0)) and hasattr(policy, "consume"):
                                policy.consume(public_observation(value))
                                last_tick = tick
                        if background:
                            # This field comes from commands the host actually
                            # accepted. A previous proposal may have expired.
                            prepare_background_belief(planner, background, epoch, observation,
                                                      request.get("previous_plan", plan()))
                            budget = max(0.0, float(request.get("budget_ms", 200)))
                            planner.budget_ms = max(0, budget - (time.perf_counter() - started) * 1000)
                            decision = planner.act(observation, deterministic=True, update_belief=False)
                        else:
                            decision = policy.act(observation, deterministic=True)
                        previous_plan = decision.plan
                        last_tick = int(observation.get("tick", 0))
                        response.update(plan=decision.plan, diagnostics={**decision.diagnostics,
                                        "response_ms": (time.perf_counter() - started) * 1000,
                                        "belief_is_approximate": True})
                    except Exception as error:
                        response.update(plan=plan(), diagnostics={"error": str(error), "fallback": "wait"})
                    send_frame(stream, response)
    finally:
        if background:
            background.close()
        if planner:
            planner.close()
        server.close()
        if bound:
            path.unlink(missing_ok=True)
