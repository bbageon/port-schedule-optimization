"""Finish an already registered, sampled weekly pilot with a live GPU fit and adaptive CPU evaluations."""
import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from contextlib import contextmanager
import ctypes
from ctypes import wintypes
import os
from pathlib import Path
import sys
import time

import group_dispatch_week_parallel as parallel
from group_dispatch_week_parallel import week


@contextmanager
def existing_child(pid):
    """Hold a process handle across the coordinator handoff, including a possible PID reuse."""
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.OpenProcess(0x100000 | 0x1000, False, pid)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    def finish():
        if kernel.WaitForSingleObject(handle, 0xffffffff) != 0:
            raise ctypes.WinError(ctypes.get_last_error())
        code = wintypes.DWORD()
        if not kernel.GetExitCodeProcess(handle, ctypes.byref(code)):
            raise ctypes.WinError(ctypes.get_last_error())
        if code.value:
            raise RuntimeError(f"Existing GPU fit exited with code {code.value}")
    try:
        yield finish
    finally:
        kernel.CloseHandle(handle)


def es_training_released():
    # The ES pool has completed all its perturbation runs and its final two validation jobs.
    ct = week.campaign.CT
    if not (ct / "generations/g15.json").exists():
        return False
    return all((ct / "runs" / f"{s}-final-16.json").exists() for s in week.read(ct / "inputs.json")["validation"])


def run(updater, adopted=None, finish=None, child_pid=None):
    c = week.campaign
    status, logs = week.ROOT / "queue.json", week.ROOT / "logs"
    plan = week.read(week.REG)
    if (week.sha(c.REG) != plan["original_registration"] or
            any(week.sha(week.SELF.with_name(name)) != digest for name, digest in plan["sources"].items())):
        raise ValueError("Weekly registration or replay implementation changed")
    for arm in ("start", "es1"):
        week.model(arm, plan)
    last = None
    def stage(value, **detail):
        nonlocal last
        if (value, detail) != last:
            week.save(status, dict(stage=value, pid=os.getpid(), mode="adaptive", at=time.strftime("%Y-%m-%d %H:%M:%S"), **detail))
            last = value, detail
    def command(verb, arm, python):
        week.launch([python, "-X", "utf8", str(week.SELF), verb, arm], logs / f"{'fit' if verb=='fit' else 'week'}-{arm}.log")
    if adopted:
        week.save(week.ROOT / "handoff.json", dict(pid=os.getpid(), arm=adopted, child_pid=child_pid))
    with (c.lock(week.ROOT / "queue.lock", wait=True), c.lock(c.ROOT / "grpo/queue.lock", wait=True),
          c.lock(c.ROOT / "training.lock", wait=True)):
        try:
            completed = set()
            running = {}
            early = False
            with ThreadPoolExecutor(max_workers=6) as executor:
                for arm in c.ARMS:
                    if (week.OUT / f"fit-{arm}.json").exists():
                        week.model(arm, plan)
                        completed.add(("fit", arm))
                if adopted:
                    running[executor.submit(finish)] = ("fit", adopted)
                while len([k for k in completed if k[0] == "evaluate"]) < len(week.ARMS):
                    released = es_training_released()
                    limit = 6 if released else 4
                    busy = set(running.values())
                    for arm in c.ARMS:
                        tag = ("fit", arm)
                        if tag not in completed and not any(k[0] == "fit" for k in busy):
                            running[executor.submit(command, "fit", arm, updater)] = tag
                            busy.add(tag)
                    for arm in week.ARMS:
                        tag = ("evaluate", arm)
                        if len(running) >= limit or tag in completed or tag in busy:
                            continue
                        if arm in c.ARMS and ("fit", arm) not in completed:
                            continue
                        if arm == "es16" and (not released or not parallel.final_es_ready()):
                            continue
                        running[executor.submit(command, "evaluate", arm, sys.executable)] = tag
                        busy.add(tag)
                    stage("training_and_evaluation" if running else "waiting_for_es16",
                          workers=limit, active=sorted(busy), completed=sorted(completed))
                    if running:
                        done, _ = wait(running, timeout=30, return_when=FIRST_COMPLETED)
                        for future in done:
                            future.result()
                            tag = running.pop(future)
                            if tag[0] == "fit":
                                week.model(tag[1], plan)
                            completed.add(tag)
                    else:
                        time.sleep(30)
                    if not early and all(("evaluate", a) in completed for a in parallel.EARLY_ARMS):
                        parallel.early_report(plan)
                        early = True
            week.summarize(plan)
            stage("complete")
        except Exception as exc:
            stage("failed", reason=str(exc))
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--update-python", required=True, type=Path)
    parser.add_argument("--adopt", choices=week.campaign.ARMS)
    parser.add_argument("--child-pid", type=int)
    args = parser.parse_args()
    if bool(args.adopt) != bool(args.child_pid) or not args.update_python.is_file():
        parser.error("Provide the GPU interpreter and both handoff options together")
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[variable] = "1"
    week.gt.torch.set_num_threads(1)
    if args.adopt:
        with existing_child(args.child_pid) as finish:
            run(str(args.update_python.resolve()), args.adopt, finish, args.child_pid)
    else:
        run(str(args.update_python.resolve()))
