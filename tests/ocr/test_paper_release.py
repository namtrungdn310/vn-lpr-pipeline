import math
import unittest
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np

from scripts.paper_release.statistics import all_success_lower,holm
from scripts.paper_release.data_audit import pixel_hash
from scripts.paper_release.candidates import ordered,improves,evaluate,key
from scripts.paper_release.common import save,read,snapshot
from scripts.paper_release.measurement import measure_progress


class PaperReleaseTests(unittest.TestCase):
    def test_zero_failure_confidence_is_not_degenerate(self):
        value=all_success_lower(1886)
        self.assertAlmostEqual(value,99.80459839796092)
        self.assertLess(value,100)
        with self.assertRaises(ValueError):all_success_lower(0)

    def test_holm_corrects_entire_comparison_family(self):
        adjusted=holm({'a':.01,'b':.04,'c':.2})
        self.assertAlmostEqual(adjusted['a'],.03)
        self.assertAlmostEqual(adjusted['b'],.08)
        self.assertAlmostEqual(adjusted['c'],.2)

    def test_decoded_pixel_identity_includes_shape(self):
        pixels=np.arange(36,dtype=np.uint8).reshape(3,4,3)
        self.assertEqual(pixel_hash(pixels),pixel_hash(pixels.copy()))
        self.assertNotEqual(pixel_hash(pixels),pixel_hash(pixels.reshape(4,3,3)))

    def test_near_accuracy_prefers_lower_cer_not_shortest_latency(self):
        a={'scores':{'correct':100,'ACC':100,'CER':.3},'mean_ms':1}
        b={'scores':{'correct':99,'ACC':99,'CER':.1},'mean_ms':10}
        c={'scores':{'correct':95,'ACC':95,'CER':0},'mean_ms':.1}
        self.assertEqual(ordered([a,b,c]),[b,a,c])

    def test_accuracy_priority_outside_one_plate_tie_window(self):
        baseline={'scores':{'correct':95,'ACC':95,'CER':.1},'mean_ms':1}
        high_accuracy={'scores':{'correct':100,'ACC':100,'CER':.2},'mean_ms':2}
        self.assertTrue(improves(high_accuracy,baseline))

    def test_equal_cer_prefers_higher_accuracy_inside_tie_window(self):
        baseline={'scores':{'correct':99,'ACC':99,'CER':.1},'mean_ms':1}
        candidate={'scores':{'correct':100,'ACC':100,'CER':.1},'mean_ms':2}
        self.assertTrue(improves(candidate,baseline))

    def test_screening_reuses_only_identical_fresh_baseline(self):
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory);spec={'directory':'immutable-model','adapter':'canonical'}
            rows=[{'relative':str(i),'text':'ABC'} for i in range(4)]
            ledger={'spec':spec,'val_signature':'fixed','rows':{str(i):{'relative':str(i),'reference':'ABC','prediction':'ABC','time_ms':i+1} for i in range(4)}}
            save(folder/'selection'/'M'/f'baseline_{key(spec)}.json',ledger)
            with patch('ocr.data.split_signature',return_value='fixed'),patch('scripts.paper_release.candidates.pipeline',side_effect=AssertionError('Baseline was repeated')):
                result=evaluate(folder,'M',spec,rows,[1,3],'pilot')
            self.assertEqual(result['scores']['ACC'],100.)
            self.assertEqual(result['mean_ms'],3.)
            self.assertTrue(read(result['ledger'])['baseline_reuse']['same_spec_and_validation'])

    def test_resume_preserves_original_freeze_and_rejects_source_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            base=Path(directory);save(base/'base/manifest.json',{'models':{}});folder=base/'release';folder.mkdir()
            with patch('scripts.paper_release.common.ROOT',base),patch('scripts.paper_release.common.config',return_value={'base_benchmark':'base'}),patch('scripts.paper_release.common.sources',return_value={'source':'a'}):
                snapshot(folder);original=(folder/'execution_manifest.json').read_bytes();snapshot(folder)
                self.assertEqual((folder/'execution_manifest.json').read_bytes(),original)
                with patch('scripts.paper_release.common.sources',return_value={'source':'changed'}):
                    with self.assertRaisesRegex(ValueError,'immutable snapshot'):snapshot(folder)

    def test_progress_preserves_original_timing_order_and_stops_clock_first(self):
        from ocr.adaptation.measurement import measure_pass
        rows=list(range(33));parameters={'warmup':3};observations=[]
        def execute(function,with_progress=False):
            calls=[]
            def infer(value):calls.append(value);return {'text':str(value)}
            with patch('time.perf_counter_ns',side_effect=range(0,660,10)) as clock:
                def progress(done,total):observations.append((done,total,clock.call_count))
                extra={'progress':progress} if with_progress else {}
                result=function(infer,rows,-1,parameters,42,lambda:'context',**extra)
            return result,calls
        self.assertEqual(execute(measure_pass),execute(measure_progress,True))
        self.assertEqual(observations,[(16,33,32),(32,33,64),(33,33,66)])


if __name__=='__main__':unittest.main()
