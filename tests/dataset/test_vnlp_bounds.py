"""Chặn crop giả, thiếu ký tự và giao dòng; không cần model OCR train."""
import unittest
from unittest.mock import patch
import cv2
import numpy as np

from dataset_preparation import vnlp_bounds as bounds
from dataset_preparation.geometry import intersection_area
from pathlib import Path
import zipfile


class RowBoundsTests(unittest.TestCase):
    def setUp(self):
        self.rgb=np.full((150,240,3),220,np.uint8)
        cv2.putText(self.rgb,"88L1",(40,56),cv2.FONT_HERSHEY_SIMPLEX,1.5,(15,15,15),3)
        cv2.putText(self.rgb,"38994",(22,127),cv2.FONT_HERSHEY_SIMPLEX,1.5,(15,15,15),3)

    def test_missing_text_does_not_create_fixed_half_plate_crops(self):
        with patch.object(bounds,'line_candidates',return_value=([],"no_text_lines")):
            result=bounds.locate_rows(self.rgb,["88L1","38994"])
        self.assertEqual(result['objects'],[])
        self.assertFalse(result['all_native_supported'])

    def test_tiny_corner_object_is_not_accepted_as_a_text_line(self):
        class FakeDetector:
            def __call__(self,image):
                return np.float32([[[24,24],[40,24],[40,46],[24,46]]]),0
        with patch.object(bounds,'detector',return_value=FakeDetector()):
            points,reason=bounds.line_candidates(self.rgb,1)
        self.assertEqual(points,[])
        self.assertEqual(reason,'text_line_count_mismatch')

    def test_located_rows_are_separate_and_cover_all_glyphs(self):
        seeds=[np.float32([[35,18],[166,18],[166,61],[35,61]]),
               np.float32([[17,89],[175,89],[175,132],[17,132]])]
        with patch.object(bounds,'analysis_plate',return_value=(self.rgb,np.eye(3),
                   np.float32([[0,0],[239,0],[239,149],[0,149]]),False)), \
                patch.object(bounds,'line_candidates',return_value=(seeds,'located')):
            result=bounds.locate_rows(self.rgb,['88L1','38994'])
        self.assertTrue(result['all_native_supported'],result)
        self.assertEqual([o['transcription'] for o in result['objects']],['88L1','38994'])
        a,b=[o['points'] for o in result['objects']]
        self.assertLessEqual(intersection_area(a,b),.1)
        # Những nét tối thực nằm trong quad với lề nội suy nhỏ.
        for top,bottom,obj in [(10,70,result['objects'][0]),(75,145,result['objects'][1])]:
            yy,xx=np.where(np.all(self.rgb[top:bottom]<80,axis=2));yy+=top
            outside=sum(cv2.pointPolygonTest(np.float32(obj['points']),(float(x),float(y)),False)<0
                        for x,y in zip(xx,yy))
            self.assertEqual(outside,0)

    def test_missing_character_abstains_instead_of_shrinking_to_remaining_text(self):
        image=np.full((80,220,3),230,np.uint8)
        cv2.putText(image,'123',(25,58),cv2.FONT_HERSHEY_SIMPLEX,1.6,(0,0,0),3)
        seed=np.float32([[15,17],[160,17],[160,65],[15,65]])
        points,detail=bounds.tight_line(image,seed,'1234')
        self.assertIsNone(points)
        self.assertEqual(detail['reason'],'glyph_count_mismatch')


@unittest.skipUnless(all((Path(__file__).resolve().parents[2]/p).is_file() for p in
                     ('data/raw/vnlp/VNLP_detection.zip','runs/vnlp_preparation/split_plan.json')),
                     'Chưa có ZIP/kiểm kê VNLP nguồn trên máy này')
class SourceRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from dataset_preparation import vnlp
        cls.prep=vnlp
        cls.rows={r['sample_id']:r for r in vnlp.read_json(vnlp.work()/'split_plan.json')['images']}
        cls.archive=zipfile.ZipFile(vnlp.ROOT/vnlp.config()['source_zip'])

    @classmethod
    def tearDownClass(cls):
        cls.archive.close()

    def locate(self,sid):
        row=self.rows[sid]
        return bounds.locate_rows(self.prep.read_plate(row,self.archive),
                                  self.prep.row_texts(row['text'],row['subset']))

    def test_reported_slanted_motorcycle_rows_are_separate(self):
        for sid in ('38d582f5e624678f832c6b80','77ffd2477a0a19f7d63b56c7'):
            with self.subTest(sid=sid):
                result=self.locate(sid)
                self.assertTrue(result['all_native_supported'],result.get('error'))
                self.assertEqual(len(result['objects']),2)
                self.assertLessEqual(intersection_area(*[o['points'] for o in result['objects']]),.1)

    def test_faded_plate_never_crops_the_motorcycle_part_at_corner(self):
        result=self.locate('979a78dac6d0ce9cf1ba3de8')
        self.assertEqual(result['objects'],[])
        self.assertFalse(result['all_native_supported'])

    def test_slanted_line_at_source_border_is_kept_when_all_ink_fits(self):
        result=self.locate('5977d298c852405de4096919')
        self.assertTrue(result['all_native_supported'],result.get('error'))
        self.assertEqual(result['objects'][0]['transcription'],'36A05213')

    def test_missing_end_character_cannot_pass_through_bright_frame_fallback(self):
        result=self.locate('49f400452e0c64aaf5deb642')
        if result['objects']:
            bottom=np.float32(result['objects'][1]['points'])
            self.assertGreaterEqual(cv2.pointPolygonTest(bottom,(137.,82.),False),0)
        else:
            self.assertFalse(result['all_native_supported'])

    def test_ocr_readable_but_clipped_last_digit_is_rejected_by_independent_native_check(self):
        from dataset_preparation import vnlp_selection as selection
        row=self.rows['898e561239d718a5e3bfeb9a']
        record={'objects':[
            {'transcription':'36A','points':[[22.079936981201172,4.773823261260986],[55.097965240478516,11.42397403717041],
                [49.94822311401367,37.652347564697266],[16.93019676208496,31.002197265625]]},
            {'transcription':'21224','points':[[6.673727512359619,30.139930725097656],[65.60284423828125,44.74344253540039],
                [58.96664810180664,71.15886688232422],[.03753211721777916,56.555355072021484]]}]}
        with patch.object(selection,'_ZIP',self.archive):
            result=selection._guard_worker((row,record))
        self.assertFalse(result[1])


if __name__=='__main__':unittest.main()
