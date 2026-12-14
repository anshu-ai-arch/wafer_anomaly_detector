"""Run jobs over several model copies, one worker thread per GPU."""
import queue, threading
import torch


def warm_up(models, system="You are a helpful assistant."):
    """torch.linalg initialises lazily and not thread-safely: touch it once per
    device in the main thread before worker threads start."""
    for m in models:
        torch.linalg.solve_triangular(torch.eye(2, device=m.device), torch.ones(2, 1, device=m.device), upper=False)
        m.choose(system, ["warm-up. Answer A."], 2)


def run_jobs(models, jobs, fn, every=200):
    q, out, errs = queue.Queue(), [], []
    for j in jobs:
        q.put(j)

    def work(m):
        while not errs:
            try:
                j = q.get_nowait()
            except queue.Empty:
                return
            try:
                out.append(fn(m, j))
            except Exception as e:
                errs.append(e)
                return
            if len(out) % every == 0:
                print(f"  {len(out)}/{len(jobs)}", flush=True)

    ts = [threading.Thread(target=work, args=(m,)) for m in models]
    [t.start() for t in ts]
    [t.join() for t in ts]
    if errs:
        raise errs[0]
    return out
