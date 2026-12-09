"""Make verl's colocated weight-sync socket unique per run. Usage: python scripts/patch_verl.py

verl names the socket /tmp/rl-colocate-zmq-<ray job id>-replica-<r>-rank-<k>.sock. Every run here
starts its own local Ray cluster, and each cluster's first job id is 01000000, so concurrent runs on
one machine share the socket path. When two runs sync weights at the same moment, one vLLM receives
the other run's message (G2_s0 and G3_s0 crashed this way in the same second at step ~160).

The patch reads the id from VERL_ZMQ_TAG (set per run by run_exp.sh) and falls back to the Ray job id.
Both ends must agree: the trainer-side sender (vllm_rollout.py) and the env forwarded to the vLLM
worker (vllm_async_server.py). Idempotent; each anchor must match exactly once.
"""
import os

import verl

ROLLOUT = os.path.join(os.path.dirname(verl.__file__), "workers/rollout/vllm_rollout")
PATCHES = {
    "vllm_rollout.py": (
        "job_id = ray.get_runtime_context().get_job_id()",
        'job_id = os.environ.get("VERL_ZMQ_TAG") or ray.get_runtime_context().get_job_id()',
    ),
    "vllm_async_server.py": (
        'os.environ["VERL_RAY_JOB_ID"] = ray.get_runtime_context().get_job_id()',
        'os.environ["VERL_RAY_JOB_ID"] = os.environ.get("VERL_ZMQ_TAG") or ray.get_runtime_context().get_job_id()',
    ),
}

for name, (old, new) in PATCHES.items():
    path = os.path.join(ROLLOUT, name)
    src = open(path).read()
    if src.count(new) == 1:
        print(f"already patched: {name}")
        continue
    assert src.count(old) == 1, f"{name}: anchor found {src.count(old)} times"
    open(path, "w").write(src.replace(old, new))
    print(f"patched: {name}")
