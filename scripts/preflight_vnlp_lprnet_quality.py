"""Check the LPRNet recipe on real train/val images without using the GPU/test."""

import copy
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ.update(CUDA_VISIBLE_DEVICES="-1",OMP_NUM_THREADS="2",MKL_NUM_THREADS="2")
os.environ["VN_LPR_OCR_CONFIG"]=str(ROOT/"configs/ocr/vnlp_training.json")


def main():
    import cv2
    import numpy as np
    import onnxruntime as ort
    import psutil
    import torch
    from ocr.config import save_json
    from ocr.adaptation.common import settings
    from ocr.adaptation.data import rows
    from ocr.adaptation.search import profile
    from ocr.adaptation.lprnet import source_model,model_input
    from ocr.data import image
    from ocr.public_vn_export import explicit_pools

    psutil.Process().cpu_affinity([8,10])
    torch.set_num_threads(2);cv2.setNumThreads(1);torch.manual_seed(67)
    root=ROOT/"runs/ocr_vnlp/tuning/quality_preflight/LPRNet_VN"
    root.mkdir(parents=True,exist_ok=True)
    cfg=copy.deepcopy(settings())
    cfg["run_dir"]=root.relative_to(ROOT).as_posix()
    cfg["trial_context"]={"model":"LPRNet_VN","trial":"quality_preflight","attempt":0,"smoke":True}
    config=root/"profile.json";save_json(config,cfg)
    with profile(config):
        model,variant=source_model()
        train,val=rows("train"),rows("val")
        lookup={c:i for i,c in enumerate(variant["chars"][:-1])}
        assert all(not (set(r["text"])-lookup.keys()) for r in train+val)
        selected=train[:8]
        data=np.concatenate([model_input(image(r["path"]),variant) for r in selected])
        model.train()
        logits=model(torch.from_numpy(data))
        assert torch.isfinite(logits).all()
        steps=logits.shape[-1]
        assert all(len(r["text"])+sum(a==b for a,b in zip(r["text"],r["text"][1:]))<=steps for r in train+val)
        targets=torch.tensor([lookup[c] for r in selected for c in r["text"]],dtype=torch.long)
        lengths=torch.tensor([len(r["text"]) for r in selected],dtype=torch.long)
        loss=torch.nn.CTCLoss(blank=len(variant["chars"])-1,zero_infinity=False)(
            logits.log_softmax(1).permute(2,0,1),targets,torch.full((len(selected),),steps),lengths)
        assert torch.isfinite(loss)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True)
        torch.optim.AdamW(model.parameters(),lr=.0005).step()
        model.eval();native=copy.deepcopy(model);explicit_pools(model)
        sample=torch.from_numpy(model_input(image(val[0]["path"]),variant))
        with torch.inference_mode():torch.testing.assert_close(native(sample),model(sample))
        graph=root/"random_one_step_smoke.onnx"
        torch.onnx.export(model,sample,str(graph),input_names=["input"],output_names=["logits"],opset_version=17,dynamo=False)
        options=ort.SessionOptions();options.intra_op_num_threads=2;options.inter_op_num_threads=1
        engine=ort.InferenceSession(str(graph),options,providers=["CPUExecutionProvider"])
        checks=[]
        for row in val[:3]:
            x=model_input(image(row["path"]),variant)
            with torch.inference_mode():reference=model(torch.from_numpy(x)).numpy()
            actual=engine.run(None,{"input":x})[0]
            assert np.isfinite(reference).all() and np.isfinite(actual).all()
            np.testing.assert_allclose(actual,reference,rtol=1e-3,atol=1e-4)
            checks.append({"image":row["relative"],"max_abs":float(np.max(np.abs(actual-reference)))})
        report={"status":"passed","selection_split":"train/val","test_used":False,
            "training_for_quality_selection":False,"smoke_only":True,"device":"cpu",
            "preprocessing":variant["preprocessing"],"train_samples":len(train),"val_samples":len(val),
            "ctc_all_labels_feasible":True,"timesteps":steps,"loss":float(loss.detach()),
            "gradient_norm":float(norm),"finite_logits_and_gradients":True,"conversion_checks":checks}
        save_json(root/"result.json",report)
        print(report,flush=True)


if __name__=="__main__":main()
