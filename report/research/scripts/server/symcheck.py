"""math_verify equivalence in worker processes with a hard timeout (for the R1 reward).

The reward loop calls compute_score from threads, where SIGALRM cannot interrupt sympy, and a few sampled
answers (huge nested powers) make sympy run for hours. Each check therefore runs in a spawned process; on
timeout the whole pool is killed and recreated, and the answer counts as not equivalent.
Lives in the `alloc` package so that spawned children can import it by name.
"""
import concurrent.futures as cf
import multiprocessing as mp
import sys
import threading

TIMEOUT = 10.0
WORKERS = 16
MAX_LEN = 120
_pool = None
_lock = threading.Lock()
stats = {"calls": 0, "timeouts": 0, "broken": 0}


def _sym(pred, gt):
    from math_verify import parse, verify
    try:
        g = parse(f"${gt}$", parsing_timeout=None)
        p = parse(f"${pred}$", parsing_timeout=None)
        return bool(g) and bool(p) and verify(g, p, timeout_seconds=None)
    except Exception:
        return False


def _get():
    global _pool
    with _lock:
        if _pool is None:
            _pool = cf.ProcessPoolExecutor(max_workers=WORKERS, mp_context=mp.get_context("spawn"))
        return _pool


def _reset(p):
    global _pool
    with _lock:
        if _pool is p:
            for proc in list(p._processes.values()):
                proc.kill()
            p.shutdown(wait=False, cancel_futures=True)
            _pool = None


def equal(pred, gt):
    if len(pred) > MAX_LEN or len(gt) > MAX_LEN:
        return False
    stats["calls"] += 1
    if stats["calls"] % 20000 == 0:
        print(f"[symcheck] {stats}", file=sys.stderr, flush=True)
    for attempt in range(2):
        p = _get()
        try:
            return p.submit(_sym, pred, gt).result(timeout=TIMEOUT)
        except cf.TimeoutError:
            stats["timeouts"] += 1
            _reset(p)
            return False
        except Exception:  # BrokenProcessPool after another thread's reset: retry once
            stats["broken"] += 1
            _reset(p)
    return False
