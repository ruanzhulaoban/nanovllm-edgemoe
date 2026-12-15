"""Run an approved version 4 plan with timeouts and resumable checkpoints."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    raw_plan = args.plan.read_bytes()
    plan = json.loads(raw_plan)
    names = [stage["name"] for stage in plan]
    if not names or len(set(names)) != len(names) or any(
        not re.fullmatch(r"[A-Za-z0-9_-]+", name) for name in names
    ):
        raise ValueError("plan requires unique stage names")
    for stage in plan:
        if not 0 < stage["timeout_s"] <= 86400 or not stage["args"]:
            raise ValueError(f"invalid stage: {stage['name']}")
    if args.check:
        print("\n".join(names))
        return

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "suite.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state_path = args.output / "state.json"
        identity = hashlib.sha256(raw_plan).hexdigest()
        state = json.loads(state_path.read_text()) if state_path.exists() else {
            "plan_sha256": identity, "gpu": args.gpu, "stages": {},
        }
        if state["plan_sha256"] != identity or state["gpu"] != args.gpu:
            raise ValueError("resume requires the original plan and GPU")

        def save():
            temp = state_path.with_suffix(".tmp")
            temp.write_text(json.dumps(state, indent=2))
            temp.replace(state_path)

        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu),
                   OMP_NUM_THREADS="8", MKL_NUM_THREADS="8")
        for stage in plan:
            name = stage["name"]
            if state["stages"].get(name, {}).get("status") == "ok":
                continue
            entry = {"status": "waiting_gpu", "log": str(args.output / f"{name}.log")}
            state["stages"][name] = entry
            save()
            process = None
            try:
                deadline = time.monotonic() + 900
                while True:
                    free = subprocess.check_output(
                        ["nvidia-smi", "-i", str(args.gpu), "--query-gpu=memory.free",
                         "--format=csv,noheader,nounits"], text=True, timeout=5
                    )
                    if int(free.strip()) >= 16000:
                        break
                    if time.monotonic() >= deadline:
                        raise TimeoutError("timed out waiting for GPU memory")
                    time.sleep(10)
                cmd = [sys.executable, "-u", "-m", "scripts.expert_compression_v4", *stage["args"]]
                with Path(entry["log"]).open("a") as log:
                    process = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL,
                                               stdout=log, stderr=subprocess.STDOUT,
                                               start_new_session=True)
                    entry.update(status="running", pid=process.pid)
                    save()
                    rc = process.wait(timeout=stage["timeout_s"])
                if rc:
                    raise RuntimeError(f"child exited with status {rc}")
                entry["status"] = "ok"
            except (Exception, KeyboardInterrupt) as error:
                if process is not None and process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                entry.update(status="failed", error=repr(error))
                save()
                raise
            save()
        state["complete"] = True
        save()


if __name__ == "__main__":
    main()
