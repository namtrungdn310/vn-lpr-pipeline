import itertools
import unittest
import numpy as np

from scripts.pp6_research_runtime import ctc_prefix_beam,ctc_alignment_confidence
from scripts.pp6_inference_research import unique_recipes,recipe_id


def brute_ctc(probabilities):
    totals={}
    for path in itertools.product(range(probabilities.shape[1]),repeat=len(probabilities)):
        prefix=[];last=None
        for label in path:
            if label and label!=last:prefix.append(label)
            last=label
        key=tuple(prefix);totals[key]=totals.get(key,0.)+float(np.prod([probabilities[t,c] for t,c in enumerate(path)]))
    return max(totals,key=totals.get)


class ResearchTests(unittest.TestCase):
    def test_beam_sums_paths_instead_of_repeating_frame_argmax(self):
        p=np.float32([[.4,.35,.25],[.4,.35,.25]])
        self.assertEqual(tuple(p.argmax(1)),(0,0))
        self.assertEqual(ctc_prefix_beam(p,beam_width=100,top_symbols=3),(1,))

    def test_beam_matches_exhaustive_ctc_for_small_inputs_including_repeats(self):
        rng=np.random.default_rng(42)
        for _ in range(12):
            p=rng.uniform(.01,1.,size=(4,3));p=(p/p.sum(1,keepdims=True)).astype(np.float32)
            self.assertEqual(ctc_prefix_beam(p,beam_width=1000,top_symbols=3),brute_ctc(p))

    def test_alignment_handles_blank_separated_repeated_characters(self):
        p=np.float32([[.1,.8,.1],[.8,.1,.1],[.1,.8,.1]])
        self.assertAlmostEqual(ctc_alignment_confidence(p,(1,1)),.8,places=6)
        self.assertEqual(ctc_alignment_confidence(p,()),0.)
        self.assertEqual(ctc_alignment_confidence(p[:1],(1,1)),0.)

    def test_invalid_probability_output_is_rejected(self):
        with self.assertRaisesRegex(ValueError,'normalized'):
            ctc_prefix_beam(np.float32([[2.,-1.,0.]]))
        with self.assertRaisesRegex(ValueError,'normalized'):
            ctc_prefix_beam(np.float32([[.1,.1,.1]]))

    def test_identical_weights_under_different_checkpoint_names_are_not_retested(self):
        models={'baseline':{'det_sha256':'d','rec_sha256':'r'},'initial_1':{'det_sha256':'d','rec_sha256':'r'}}
        base={'det':'baseline','rec':'baseline','resize':{'resize_long':960},'decoder':'greedy'}
        alias={**base,'det':'initial_1','rec':'initial_1','order':99,'id':'old'}
        self.assertEqual(recipe_id(base,models),recipe_id(alias,models))
        self.assertEqual(len(unique_recipes([base,alias],models)),1)
        self.assertEqual(len(unique_recipes([base,{**base,'decoder':'prefix_beam5'}],models)),2)


if __name__=='__main__':unittest.main()
