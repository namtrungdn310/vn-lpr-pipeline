"""Run pinned PaddleOCR with resource limits and a complete resume step counter."""

import ctypes
import json
import os
from pathlib import Path
import pickle
import random
import runpy
import sys
import threading
import time

FLAGS = {
    "FLAGS_allocator_strategy": "auto_growth",
    "FLAGS_gpu_memory_limit_mb": "9000",
    "FLAGS_conv_workspace_size_limit": "128",
    "FLAGS_initial_cpu_memory_in_mb": "64",
    "FLAGS_fraction_of_cuda_pinned_memory_to_use": "0.0625",
}


def memory_status():
    class Performance(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong)] + [(k, ctypes.c_size_t) for k in (
            "CommitTotal", "CommitLimit", "CommitPeak", "PhysicalTotal", "PhysicalAvailable",
            "SystemCache", "KernelTotal", "KernelPaged", "KernelNonpaged", "PageSize"
        )] + [(k, ctypes.c_ulong) for k in ("HandleCount", "ProcessCount", "ThreadCount")]
    p = Performance()
    p.cb = ctypes.sizeof(p)
    if not ctypes.windll.psapi.GetPerformanceInfo(ctypes.byref(p), p.cb):
        raise ctypes.WinError()
    return {"available_gib": p.PhysicalAvailable*p.PageSize/2**30,
            "commit_fraction": p.CommitTotal/p.CommitLimit}


def restore_step(metadata, checkpoint):
    path = Path(str(checkpoint) + ".states") if checkpoint else None
    if path is not None and path.is_file():
        # Only the project's own trusted Paddle checkpoint is loaded.
        with path.open("rb") as stream:
            state = pickle.load(stream)
        # Native load_model resets REC acc to zero on every resume. Restore
        # saved best metrics while keeping the newly computed start epoch.
        metadata.update({key:value for key,value in state.get("best_model_dict",{}).items()
                         if key not in ("start_epoch","global_step")})
        if "global_step" in state:
            metadata["global_step"] = int(state["global_step"])
    return metadata


def unsafe_memory(state):
    return state["available_gib"] < 4 or state["commit_fraction"] >= 0.90


def snapshot_random(paddle,sampler=None):
    import numpy as np
    return {"python":random.getstate(),"numpy":np.random.get_state(),
            "cpu":paddle.get_rng_state("cpu"),"cuda":paddle.get_cuda_rng_state(),
            "sampler":{k:getattr(sampler,k) for k in (
                "epoch","_epoch","batchs_in_one_epoch_id","batchs_in_one_epoch",
                "img_indices","img_batch_pairs","batch_list") if hasattr(sampler,k)}}


def restore_random(paddle,state,sampler=None):
    import numpy as np
    random.setstate(state["python"]);np.random.set_state(state["numpy"])
    device=paddle.device.get_device()
    paddle.set_device("cpu");paddle.set_rng_state(state["cpu"])
    paddle.set_device(device);paddle.set_cuda_rng_state(state["cuda"])
    if sampler is not None:
        for key,value in state.get("sampler",{}).items():setattr(sampler,key,value)


def main():
    if sys.argv[1] != "--upstream":
        raise ValueError("Expected --upstream followed by the pinned tools/train.py")
    upstream = Path(sys.argv[2]).resolve()
    root = Path(__file__).resolve().parents[1]
    if upstream != (root / "third_party/PaddleOCR_training/tools/train.py").resolve():
        raise ValueError("Unexpected upstream training script")
    for key, value in FLAGS.items():
        os.environ[key] = value
    temp_dir = Path("D:/training/vn-lpr-pipeline/temp")
    temp_dir.mkdir(parents=True, exist_ok=True)
    os.environ.update(TEMP=str(temp_dir), TMP=str(temp_dir))
    os.environ["PYTHONIOENCODING"] = "utf-8"
    sys.argv = [str(upstream), *sys.argv[3:]]
    sys.path.insert(0, str(upstream.parent))
    sys.path.insert(0, str(upstream.parent.parent))
    import yaml
    config = yaml.safe_load(Path(sys.argv[sys.argv.index("-c")+1]).read_text(encoding="utf-8"))
    folder = Path(config["Global"]["save_model_dir"])
    folder.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()

    def guard():
        strikes = 0
        while not stop.wait(5):
            try:
                state = memory_status()
            except Exception as exc:
                print(f"Host memory guard failed: {exc!r}; stopping rather than training without a guard", flush=True)
                os._exit(87)
            strikes = strikes+1 if unsafe_memory(state) else 0
            state.update(utc_seconds=time.time(), consecutive_unsafe_samples=strikes)
            target = folder / "memory_guard_live.json"
            temp = target.with_suffix(".tmp")
            temp.write_text(json.dumps(state), encoding="utf-8")
            try:
                temp.replace(target)
            except PermissionError:
                pass  # A scanner may hold the report; safety sampling still runs.
            if strikes >= 3:
                (folder / "memory_guard_stopped.json").write_text(json.dumps(state), encoding="utf-8")
                print("out of memory: proactive host memory guard; preserving latest epoch checkpoint for resource retry", flush=True)
                os._exit(86)

    if os.name == "nt":
        threading.Thread(target=guard, daemon=True).start()
    from ppocr.utils import save_load
    original = save_load.load_model

    def load_model(cfg, *args, **kwargs):
        result = original(cfg, *args, **kwargs)
        result = restore_step(result, cfg["Global"].get("checkpoints"))
        print("RESUME_METADATA", json.dumps(result, default=str), flush=True)
        return result

    save_load.load_model = load_model
    import paddle
    import tools.program as program
    original_train=program.train
    original_save=program.save_model
    active={"sampler":None}
    starting_epoch=0
    for i,argument in enumerate(sys.argv):
        if argument.startswith("Global.checkpoints="):
            checkpoint=argument.split("=",1)[1]
            state_path=Path(checkpoint+".states")
            if state_path.is_file():starting_epoch=pickle.loads(state_path.read_bytes())["epoch"]
            active["resume_rng"]=Path(checkpoint+".rng")

    def train(*args,**kwargs):
        loader=args[1] if len(args)>1 else kwargs["train_dataloader"]
        active["sampler"]=loader.batch_sampler
        rng=active.get("resume_rng")
        if rng is not None and rng.is_file():
            state=pickle.loads(rng.read_bytes())
            if state["epoch"]!=starting_epoch:raise ValueError("RNG/checkpoint epoch mismatch")
            carry=folder/"checkpoint_carry.json"
            if carry.is_file():
                inherited=json.loads(carry.read_text(encoding="utf-8"))
                if inherited["epoch"]==starting_epoch and inherited["old_batch"]!=inherited["new_batch"]:
                    # Keep numerical RNG states, rebuild batches at the new size.
                    state["sampler"]={}
            restore_random(paddle,state,active["sampler"])
            print(f"RNG_RESTORED epoch={starting_epoch}",flush=True)
        return original_train(*args,**kwargs)

    def save_model(*args,**kwargs):
        result=original_save(*args,**kwargs)
        prefix=kwargs.get("prefix","ppocr")
        if prefix=="latest":
            epoch=kwargs["epoch"]
            state={"epoch":epoch,**snapshot_random(paddle,active["sampler"])}
            temporary=folder/"latest.rng.pending"
            temporary.write_bytes(pickle.dumps(state,protocol=4))
            temporary.replace(folder/"latest.rng")
            if epoch<config["Global"]["epoch_num"]:
                print(f"EPOCH_CHECKPOINT_COMPLETE epoch={epoch}; recycle worker to release allocator caches",flush=True)
                raise SystemExit(88)
        return result

    program.train=train
    program.save_model=save_model
    (folder / "execution.json").write_text(json.dumps({
        "flags": FLAGS, "amp": config["Global"].get("use_amp", False),
        "min_available_gib": 4, "max_commit_fraction": 0.90,
        "guard_interval_seconds": 5, "unsafe_samples_before_stop": 3,
        "recycle_after_epoch":True,"restore_rng":True,
        "upstream": str(upstream), "started": time.time(),
    }, indent=2)+"\n", encoding="utf-8")
    try:
        runpy.run_path(str(upstream), run_name="__main__")
    finally:
        stop.set()


if __name__ == "__main__":
    main()
