"""Reject insufficient Windows commit capacity before starting a long PC run."""

import ctypes
import os


def memory_snapshot():
    class Performance(ctypes.Structure):
        _fields_=[("cb",ctypes.c_ulong)]+[(name,ctypes.c_size_t) for name in (
            "CommitTotal","CommitLimit","CommitPeak","PhysicalTotal","PhysicalAvailable",
            "SystemCache","KernelTotal","KernelPaged","KernelNonpaged","PageSize"
        )]+[(name,ctypes.c_ulong) for name in ("HandleCount","ProcessCount","ThreadCount")]
    state=Performance();state.cb=ctypes.sizeof(state)
    if not ctypes.windll.psapi.GetPerformanceInfo(ctypes.byref(state),state.cb):raise ctypes.WinError()
    page=state.PageSize/2**30
    return {"physical_gib":state.PhysicalTotal*page,"available_gib":state.PhysicalAvailable*page,
            "commit_limit_gib":state.CommitLimit*page,"commit_used_gib":state.CommitTotal*page}


def check(snapshot=None):
    if snapshot is None:
        if os.name!="nt":return {"status":"not_applicable","platform":os.name}
        snapshot=memory_snapshot()
    if snapshot["commit_limit_gib"]<48:
        raise RuntimeError(
            f"Windows commit limit is only {snapshot['commit_limit_gib']:.2f} GiB. "
            "This PC training run requires at least 48 GiB total commit capacity. "
            "Run scripts/setup_training_pagefile.ps1 -Apply and approve Windows UAC; "
            "then verify its status is active before Run All. No training has started.")
    if snapshot["available_gib"]<6 or snapshot["commit_used_gib"]/snapshot["commit_limit_gib"]>=.80:
        raise RuntimeError("Insufficient host memory headroom before training; close other heavy workloads and retry Run All.")
    result={"status":"passed",**snapshot,"physical_ram_guard_gib":4,"commit_guard_fraction":.90}
    print("TRAINING_MEMORY_PREFLIGHT",result,flush=True)
    return result


def configure_training_cpu():
    if os.name!="nt":return {"status":"not_applicable","platform":os.name}
    import psutil
    from ocr.cpu_protocol import topology
    from ocr.config import ROOT,save_json
    cores=topology();highest=max(core["efficiency"] for core in cores)
    selected=sorted(cpu for core in cores if core["efficiency"]==highest for cpu in core["logical"])
    process=psutil.Process();previous=process.cpu_affinity()
    process.cpu_affinity(selected)
    result={"status":"configured","pid":process.pid,"previous_affinity":previous,
        "training_logical_cpus":selected,"topology":cores,"inherited_by_training_children":True,
        "benchmark_affinity":"configured separately by ocr.cpu_protocol.apply"}
    save_json(ROOT/"runs/ocr_vnlp/audits/training_cpu_affinity.json",result)
    print("TRAINING_CPU_AFFINITY",selected,flush=True)
    return result


if __name__=="__main__":check()
