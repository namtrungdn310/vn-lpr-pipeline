"""Chặn tự sửa GT, bỏ qua bằng chứng và chia tập theo kết quả OCR."""
import unittest
from unittest.mock import patch
import numpy as np

from dataset_preparation import vnlp_curation as cur,vnlp_selection as selection
from dataset_preparation import vnlp


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.settings=cur.policy()
        self.row={'sample_id':'a','image_sha256':'source','text':'36A12345'}
        self.objects=[{'transcription':'36A12345','points':[[1,1],[99,1],[99,29],[1,29]]}]
        self.check={'sample_id':'a','proposal_signature':'geometry','objects':self.objects,
                    'status':'strict_corroboration','quality':[{'problems':[]}],
                    'readings':[{'raw':'36A-123.45','text':'36A12345','mean':.99,'minimum':.99}]*2,
                    'reason':'source_label_matches_two_views'}

    def test_prediction_cannot_replace_source_text(self):
        self.check['objects']=[{**self.objects[0],'transcription':'36A12346'}]
        self.check['readings']=[{'raw':'36A12346','text':'36A12346','mean':.99,'minimum':.99}]*2
        with self.assertRaisesRegex(ValueError,'GT'):
            selection.decide(self.row,self.check,{},self.settings)

    def test_uncertain_sample_is_excluded_and_keeps_original_label(self):
        check={**self.check,'status':'unresolved','reason':'source_label_needs_additional_evidence'}
        result=selection.decide(self.row,check,{},self.settings)
        self.assertEqual(result['action'],'exclude')
        self.assertEqual(result['objects'],[])
        self.assertEqual(self.row['text'],'36A12345')

    def test_single_family_candidate_is_not_approved(self):
        self.check['status']='family_corroboration_candidate'
        one=selection.decide(self.row,self.check,{'36A12345':['a']},self.settings)
        two=selection.decide(self.row,self.check,{'36A12345':['a','b']},self.settings)
        self.assertEqual(one['action'],'exclude')
        self.assertEqual(two['action'],'approve')
        self.assertEqual(two['review_kind'],'automatic_source_corroboration')

    def test_classification_does_not_read_split(self):
        before=selection.decide({**self.row,'split':'train'},self.check,{},self.settings)
        after=selection.decide({**self.row,'split':'test'},self.check,{},self.settings)
        self.assertEqual({k:v for k,v in before.items() if k!='reviewed_utc'},
                         {k:v for k,v in after.items() if k!='reviewed_utc'})

    def test_duplicate_photo_is_not_two_independent_anchors(self):
        rows={'a':{'image_pixel_sha256':'same','full_phash':100,'full_dhash':100},
              'b':{'image_pixel_sha256':'same','full_phash':100,'full_dhash':100},
              'c':{'image_pixel_sha256':'other','full_phash':654321,'full_dhash':123456}}
        self.assertEqual(selection.distinct_photo_anchors(['a','b','c'],rows),['a','c'])

    def test_final_split_counts_retained_groups_not_discarded_images(self):
        rows=[{'sample_id':str(i),'subset':'one_row'} for i in range(100)]
        groups=[{'group_id':str(i),'sample_ids':[str(i)],'stratum':'one_row'} for i in range(100)]
        decisions={str(i):{'action':'approve' if i<40 else 'exclude'} for i in range(100)}
        result=vnlp.assign_selected_splits(groups,rows,decisions,{'train':.7,'val':.15,'test':.15},42)
        self.assertEqual(len(result),40)
        self.assertEqual(list(result.values()).count('train'),28)
        self.assertEqual(list(result.values()).count('val'),6)
        self.assertEqual(list(result.values()).count('test'),6)

    def test_minimum_holdout_moves_whole_groups_without_weakening_data_selection(self):
        rows=[{'sample_id':str(i),'subset':'one_row'} for i in range(40)]
        groups=[{'group_id':str(i),'sample_ids':[str(i)],'stratum':'one_row'} for i in range(40)]
        decisions={str(i):{'action':'approve'} for i in range(40)}
        result=vnlp.assign_selected_splits(groups,rows,decisions,{'train':.7,'val':.15,'test':.15},42,
                                            {'train':10,'val':5,'test':10})
        self.assertEqual(len(result),40)
        self.assertEqual(list(result.values()).count('test'),10)
        self.assertEqual(list(result.values()).count('train'),24)

    def test_non_ascii_prediction_is_not_silently_stripped_to_match_gt(self):
        self.assertEqual(cur.normalized_reading('36A-123.45'),'36A12345')
        self.assertIsNone(cur.normalized_reading('赣36A-123.45'))
        self.assertNotEqual(cur.normalized_reading('36A-I23.45'),'36A12345')

    def test_short_row_is_not_rejected_for_having_fewer_characters(self):
        import cv2
        image=np.full((26,32,3),220,np.uint8)
        cv2.putText(image,'36A',(0,21),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,0,0),1)
        result=cur.crop_quality(image,self.settings,3)
        self.assertNotIn('insufficient_native_resolution',result['problems'])

    def test_status_alone_cannot_approve_unconfirmed_label(self):
        self.check['readings'][0]={'raw':'36A12346','text':'36A12346','mean':.99,'minimum':.99}
        decision=selection.decide(self.row,self.check,{},self.settings)
        self.assertEqual(decision['action'],'exclude')

    def test_expanded_view_cannot_copy_neighbor_into_target_row(self):
        rgb=np.full((60,80,3),220,np.uint8);rgb[10:25,25:28]=0;rgb[38:50,30:55]=0
        original=rgb.copy()
        objects=[{'points':[[20,8],[40,8],[40,28],[20,28]]},
                 {'points':[[25,35],[60,35],[60,53],[25,53]]}]
        isolated=cur.isolate_line(rgb,objects,1)
        self.assertTrue(np.array_equal(rgb,original))
        self.assertTrue(np.all(isolated[10:25,25:28]>100))
        self.assertTrue(np.array_equal(isolated[38:50,30:55],original[38:50,30:55]))

    def test_foreign_vertical_frame_after_word_is_rejected(self):
        import cv2
        image=np.full((30,85,3),230,np.uint8)
        cv2.putText(image,'36A',(1,25),cv2.FONT_HERSHEY_SIMPLEX,.95,(0,0,0),1)
        cv2.line(image,(83,0),(83,23),(0,0,0),1)
        self.assertTrue(selection.foreign_boundary_stroke(image,'36A'))
        self.assertFalse(selection.foreign_boundary_stroke(image,'36A1'))

    def test_replay_keeps_later_visual_reviews_out_of_initial_assessment(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as folder,patch.object(vnlp,'ROOT',Path(folder)):
            cfg={'source_reviews':'metadata/vnlp/source_reviews.json','work_dir':'runs/vnlp',
                 'source_sha256':'source-zip'}
            root=Path(folder);work=vnlp.work(cfg);work.mkdir(parents=True)
            vnlp.save_json(root/'metadata/vnlp/review_inputs.json',{
                'source_sha256':'source-zip','assessment_inputs':{'a':{'action':'approve','image_sha256':'a-sha','objects':[]}},
                'visual_reviews':{'b':{'action':'exclude','reason':'later review'}}})
            vnlp.save_json(work/'latest_proposals.json',{'ledger':'runs/vnlp/proposals.jsonl'})
            (work/'proposals.jsonl').write_text('{"sample_id":"a","image_sha256":"a-sha","proposal_signature":"p"}\n')
            selection.restore_review_inputs(cfg)
            self.assertEqual(set(vnlp.read_decisions(cfg)),{'a'})
            self.assertEqual(set(vnlp.read_json(work/'visual_reviews.json')),{'b'})
            # Khôi phục lần hai không ghi đè các quyết định phát sinh sau đó.
            vnlp.save_json(work/'decisions.json',{'later':{'action':'exclude'}})
            selection.restore_review_inputs(cfg)
            self.assertEqual(set(vnlp.read_decisions(cfg)),{'later'})


if __name__=='__main__':unittest.main()
