import copy
import itertools
import random
from pathlib import Path
import tempfile
import types
import unittest

import numpy as np
import torch
from torch.utils.data import DataLoader,Dataset

from scripts.vietlpr_research_runtime import ordered_quad,GeometryLPR
from scripts.vietlpr_research_train import research_loop
from third_party.VietLPR_v2.inference import LPR


class AugmentedDataset(Dataset):
    def __len__(self):return 8
    def __getitem__(self,index):
        return torch.tensor([index/8+random.random()+np.random.random()+torch.rand(()).item()])


class EMA:
    def __init__(self,model,decay):self.ema=copy.deepcopy(model);self.n=0
    def update(self,model):
        self.n+=1
        with torch.no_grad():
            for a,b in zip(self.ema.parameters(),model.parameters()):a.mul_(.9).add_(b,alpha=.1)


class ResearchTests(unittest.TestCase):
    def test_group_bootstrap_and_paired_direction(self):
        from scripts.vietlpr_paper_benchmark import clustered_interval,paired_interval
        a=[{'image':str(i),'GT':'ABC','prediction':'ABC'} for i in range(3)]
        b=[{**r,'prediction':'ABD'} for r in a]
        groups=['a','a','b']
        perfect=clustered_interval(a,groups,draws=50)
        self.assertEqual(perfect['ACC_95CI'],[100.,100.])
        self.assertEqual(perfect['CER_95CI'],[0.,0.])
        forward=paired_interval(a,b,groups,draws=50);reverse=paired_interval(b,a,groups,draws=50)
        self.assertEqual(forward['ACC_difference_pp_95CI'],[100.,100.])
        self.assertEqual(reverse['ACC_difference_pp_95CI'],[-100.,-100.])
        np.testing.assert_allclose(forward['CER_difference_pp_95CI'],[-100/3]*2)

    def test_all_corner_permutations_have_same_physical_reading_direction(self):
        q=np.float32([[10,20],[180,10],[190,50],[20,60]])
        for order in itertools.permutations(range(4)):
            np.testing.assert_array_equal(ordered_quad(q[list(order)]),q)

    def test_real_ninety_degree_crop_regression(self):
        # Right-top/right-bottom/left-bottom/left-top from DET square resize.
        q=np.float32([[118,1],[118,31],[1,31],[1,1]])
        im=np.zeros((32,120,3),np.uint8);im[:,10:20]=255
        native=object.__new__(LPR);native.cfg={'rec_resize':'stretch'};native.rh=32;native.rw=128
        corrected=object.__new__(GeometryLPR);corrected.cfg=native.cfg;corrected.rh=32;corrected.rw=128
        before=native.crop(im,q);after=corrected.crop(im,q)
        # Vertical stroke must remain vertical rather than become a horizontal band.
        self.assertGreater(after.mean(axis=(0,2)).std(),after.mean(axis=(1,2)).std()*5)
        self.assertGreater(before.mean(axis=(1,2)).std(),before.mean(axis=(0,2)).std()*5)

    def test_epoch_resume_restores_optimizer_ema_sampler_and_all_rng(self):
        torch.set_num_threads(1)
        def seed():random.seed(9);np.random.seed(9);torch.manual_seed(9)
        def execute(folder,interrupt=False):
            cfg={'run_dir':str(folder)}
            source=types.SimpleNamespace(OUT_DIR=str(folder),WEIGHT_DECAY=.001,WARMUP_EPOCHS=1,
                AMP=False,DEVICE=torch.device('cpu'),ModelEMA=EMA,
                param_groups=lambda m,wd:[{'params':list(m.parameters()),'weight_decay':wd}])
            model=torch.nn.Linear(1,1);loader=DataLoader(AugmentedDataset(),batch_size=4,shuffle=True)
            calls=[0]
            def val(model):
                calls[0]+=1
                # A crash during the next epoch must resume from the last committed epoch.
                if interrupt and calls[0]==2:raise RuntimeError('simulated interruption')
                return {'score':0.0}
            loop=research_loop(source,cfg,1,lambda task,m:{'CER':1.,'ACC':99.})
            loop('det',model,{},loader,lambda m,x:m(x).square().mean(),val,3,.01)
            return torch.load(folder/'det_last.pth',weights_only=False,map_location='cpu')
        with tempfile.TemporaryDirectory() as tmp:
            a=Path(tmp)/'uninterrupted';b=Path(tmp)/'resumed';a.mkdir();b.mkdir()
            seed();expected=execute(a)
            seed()
            with self.assertRaisesRegex(RuntimeError,'simulated'):execute(b,interrupt=True)
            # A best-file rename can finish before the enclosing last checkpoint commit.
            torch.save({'uncommitted':'future best'},b/'det_best.pth')
            # A fresh process would consume arbitrary RNG during model/data initialization.
            random.seed(888);np.random.seed(888);torch.manual_seed(888)
            actual=execute(b)
            for field in ['model','ema']:
                for name,value in expected[field].items():torch.testing.assert_close(value,actual[field][name],rtol=0,atol=0)
            self.assertEqual(expected['hist'],actual['hist'])
            self.assertEqual(expected['sched'],actual['sched'])
            self.assertEqual(expected['ema_n'],actual['ema_n'])
            self.assertIn('model',torch.load(b/'det_best.pth',weights_only=False))
            torch.testing.assert_close(expected['rng']['cpu'],actual['rng']['cpu'],rtol=0,atol=0)


if __name__=='__main__':unittest.main()
