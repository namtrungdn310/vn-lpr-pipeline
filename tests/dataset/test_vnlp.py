"""Kiểm split theo nhóm, cổng duyệt và tính tái tạo của VNLP."""

import hashlib
import io
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from PIL import Image, ImageDraw

from dataset_preparation import vnlp, vnlp_preview
from dataset_preparation.dataset import Dataset, SPLITS
from dataset_preparation.io import checked_path


class LabelTests(unittest.TestCase):
    def test_rejects_unsafe_image_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            for path in ("../a.jpg", "C:/outside.jpg", "/outside.jpg", "images/../a.jpg"):
                with self.subTest(path=path), self.assertRaises(ValueError):
                    checked_path(Path(directory), path)

    def test_reader_checks_both_label_types_and_repeated_images(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for split in SPLITS:
                for branch in ("det", "rec"):
                    folder = root / split / branch
                    (folder / "images").mkdir(parents=True)
                    (folder / f"{branch}_labels.txt").touch()
                    (folder / "images/a.jpg").touch()
            det = root / "train/det/det_labels.txt"
            rec = root / "train/rec/rec_labels.txt"
            line = "images/a.jpg\t001A\n"
            det.write_text('images/a.jpg\t[{"transcription":"001A","points":[]}]\n', encoding="utf-8")
            rec.write_text(line, encoding="utf-8")
            self.assertEqual(Dataset.read(root).rec["train/rec/images/a.jpg"], "001A")
            for bad in (line * 2, line.replace("001A", "A-1"), "../det/images/a.jpg\t001A\n"):
                rec.write_text(bad, encoding="utf-8")
                with self.subTest(label=bad), self.assertRaises(ValueError):
                    Dataset.read(root)
            rec.write_text(line, encoding="utf-8")
            det.write_text('images/a.jpg\t[{"transcription":123,"points":[]}]\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                Dataset.read(root)


class GroupTests(unittest.TestCase):
    def row(self, text, number, photo=None):
        return {"sample_id":str(number),"source":str(number),"text":text,"subset":"one_row",
                "image_sha256":photo or str(number),"image_pixel_sha256":photo or str(number),
                "crop_pixel_sha256":"crop"+str(number)}

    def test_transitive_alias_and_scene_grouping(self):
        rows=[self.row("36A10001",1,"same"),self.row("36A10002",2,"same"),self.row("36B10002",3)]
        groups=vnlp.identity_groups(rows,[{"labels":["36A10002","36B10002"]}])
        self.assertEqual(len(groups),1)
        self.assertEqual(set(groups[0]["sample_ids"]),{"1","2","3"})

    def test_shared_plate_prefix_does_not_merge_different_vehicles(self):
        groups=vnlp.identity_groups([self.row("36A10001",1),self.row("36A10002",2)])
        self.assertEqual(len(groups),2)

    def test_reviewed_text_change_does_not_break_original_family_anchor(self):
        a,b=self.row("36A10001",1),self.row("36A10002",2)
        a["source_text"]=b["source_text"]="36A1000O"
        self.assertEqual(len(vnlp.identity_groups([a,b])),1)

    def test_deterministic_group_split_independent_of_input_order(self):
        rows=[self.row(f"36A{i:05d}",i) for i in range(100)]
        groups=vnlp.identity_groups(rows)
        ratios={"train":.7,"val":.15,"test":.15}
        before=vnlp.assign_splits(groups,ratios,42)
        random.Random(7).shuffle(groups)
        self.assertEqual(before,vnlp.assign_splits(groups,ratios,42))
        self.assertEqual(list(before.values()).count("test"),15)

    def test_scene_crossing_split_is_rejected_even_with_different_text(self):
        a,b=self.row("36A10001",1,"same"),self.row("36A10002",2,"same")
        a.update(group_id="a",split="train");b.update(group_id="b",split="test")
        with self.assertRaisesRegex(ValueError,"image_sha256"):
            vnlp.assert_no_leak([a,b])

    def test_ten_character_plate_and_leading_zero_are_preserved(self):
        row=vnlp.parse_name("detection/two_rows_label_xe_may/1_2_0_29MD101686_0_0_120_60.jpg")
        self.assertEqual(row["text"],"29MD101686")
        self.assertEqual(vnlp.row_texts(row["text"],row["subset"]),["29MD1","01686"])
        self.assertEqual(vnlp.row_texts("29636NN479","two_rows_label_xe_may"),["29636","NN479"])


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.root=Path(self.temp.name)
        self.root_patch=patch.object(vnlp,"ROOT",self.root)
        self.root_patch.start()
        self.cfg={"schema":1,"dataset_name":"fixture","source_zip":"raw.zip","source_images":3,
                  "source_reviews":"reviews.json","work_dir":"runs/work","destination":"data/prepared/fixture",
                  "seed":42,"split_ratios":{"train":1/3,"val":1/3,"test":1/3},
                  "minimum_export_groups":{"train":1,"val":1,"test":1},
                  "proposals":{"workers":1,"method":"native"},"review_required":True}
        with zipfile.ZipFile(self.root/"raw.zip","w") as archive:
            for i in range(3):
                image=Image.new("RGB",(120,60),(210+i*15,220-i*20,200+i*10))
                ImageDraw.Draw(image).text((10,18),f"36C0010{i}",fill="black")
                stream=io.BytesIO();image.save(stream,format="JPEG",quality=95)
                archive.writestr(f"detection/one_row/1_{i}_1_36C0010{i}_0_0_120_60.jpg",stream.getvalue())
        self.cfg["source_sha256"]=hashlib.sha256((self.root/"raw.zip").read_bytes()).hexdigest()
        vnlp.save_json(self.root/"reviews.json",{"source_sha256":self.cfg["source_sha256"],
                                               "corrections":[],"review_flags":[],"identity_aliases":[]})
        self.data=vnlp.inventory(self.cfg)
        self.planned=vnlp.plan(self.cfg)
        self.proposals=vnlp.propose_all(self.planned,self.cfg)

    def tearDown(self):
        self.root_patch.stop()
        self.temp.cleanup()

    def approve_fixture(self):
        for row in self.planned["images"]:
            obj={"transcription":row["text"],"points":[[2,2],[118,2],[118,58],[2,58]]}
            vnlp.record_decision(row["sample_id"],"approve","Ảnh fixture đã biết GT","test",[obj],self.cfg)
        near=vnlp.near_duplicates(self.planned,self.cfg)
        for pair in near["pairs"]:
            vnlp.record_near_review(pair["pair_id"],"different_families","Ba ảnh fixture khác nhau","test",self.cfg)

    def test_pending_review_cannot_export_or_create_final_dataset(self):
        with self.assertRaisesRegex(ValueError,"chưa có quyết định"):
            vnlp.export_dataset(self.cfg)
        self.assertFalse((self.root/self.cfg["destination"]).exists())

    def test_auto_supported_proposal_is_not_an_approval(self):
        status=vnlp.review_status(self.planned,self.cfg)
        self.assertEqual(status["approved"],0)
        self.assertEqual(status["pending"],3)
        self.assertFalse(status["ready_for_training"])

    def test_notebook_preview_uses_current_proposals_and_approved_crops(self):
        self.approve_fixture()
        source = vnlp_preview.source_grid(self.planned, self.cfg, count=1)
        crops = vnlp_preview.proposal_grid(self.planned, self.proposals, self.cfg, count=1)
        for grid in (source, crops):
            with Image.open(io.BytesIO(vnlp_preview.jpeg_bytes(grid))) as image:
                image.verify()
        proposal = self.proposals["images"][0]
        decision = vnlp.read_decisions(self.cfg)[proposal["sample_id"]]
        label, _, objects = vnlp_preview._review_summary(proposal, decision)
        self.assertEqual(label, "ĐÃ DUYỆT")
        self.assertEqual(objects, decision["objects"])
        for signature in ("changed", None):
            changed = dict(proposal, proposal_signature=signature)
            label, _, objects = vnlp_preview._review_summary(changed, decision)
            self.assertEqual(label, "ĐỀ XUẤT")
            self.assertEqual(objects, proposal["objects"])

    def test_only_incomplete_final_checkpoint_record_is_recovered(self):
        ledger=self.root/"partial_rows.jsonl"
        ledger.write_bytes(b'{"sample_id":"complete"}\n{"sample_id":"unfinished')
        records=vnlp.read_proposal_ledger(ledger)
        self.assertEqual(set(records),{"complete"})
        self.assertTrue(ledger.with_suffix('.incomplete_tail.bak').exists())
        self.assertEqual(ledger.read_bytes(),b'{"sample_id":"complete"}\n')
        ledger.write_bytes(b'{"sample_id":"ok"}\nBROKEN\n{"sample_id":"later"}\n')
        with self.assertRaisesRegex(ValueError,"giữa file"):
            vnlp.read_proposal_ledger(ledger)

    def test_complete_last_checkpoint_record_without_newline_is_preserved(self):
        ledger=self.root/"no_newline.jsonl"
        ledger.write_bytes(b'{"sample_id":"complete"}')
        self.assertEqual(set(vnlp.read_proposal_ledger(ledger)),{"complete"})
        self.assertTrue(ledger.read_bytes().endswith(b'\n'))

    def test_self_intersecting_manual_box_rejected(self):
        row=self.planned["images"][0]
        obj={"transcription":row["text"],"points":[[2,2],[118,58],[118,2],[2,58]]}
        with self.assertRaises(ValueError):
            vnlp.record_decision(row["sample_id"],"approve","fixture","test",[obj],self.cfg)
        self.assertEqual(vnlp.read_decisions(self.cfg),{})

    def test_manual_box_must_fit_plate_crop_not_full_scene(self):
        data={**self.data,'images':[dict(r) for r in self.data['images']]}
        row=data['images'][0];row['bbox']=[10,10,50,40]
        obj={'transcription':row['text'],'points':[[2,2],[100,2],[100,50],[2,50]]}
        with patch.object(vnlp,'inventory',return_value=data):
            with self.assertRaisesRegex(ValueError,'vượt biên'):
                vnlp.record_decision(row['sample_id'],'approve','fixture','test',[obj],self.cfg)
        self.assertEqual(vnlp.read_decisions(self.cfg),{})

    def test_review_binds_latest_refined_proposal_not_old_journal_entry(self):
        proposal=dict(self.proposals['images'][0])
        proposal['objects']=[{'transcription':proposal['text'],'points':[[4,4],[116,4],[116,56],[4,56]]}]
        proposal['proposal_signature']=vnlp.signature({k:proposal[k] for k in ('sample_id','image_sha256','text','objects')})
        ledger=self.root/self.proposals['ledger']
        with ledger.open('a',encoding='utf-8') as stream:
            stream.write(json.dumps(proposal)+'\n')
        decision=vnlp.record_decision(proposal['sample_id'],'approve','Đã xem bản refine','test',cfg=self.cfg)
        self.assertEqual(decision['objects'],proposal['objects'])
        self.assertEqual(decision['proposal_signature'],proposal['proposal_signature'])

    def test_export_reproduces_rec_and_preserves_original_source(self):
        source=(self.root/"raw.zip").read_bytes()
        self.approve_fixture()
        output=vnlp.export_dataset(self.cfg)
        result=vnlp.validate_prepared(output,self.cfg,verify_rec=True)
        self.assertTrue(result["technical_ready"])
        self.assertEqual(result["det_images"],3)
        self.assertEqual(result["rec_images"],3)
        self.assertEqual((self.root/"raw.zip").read_bytes(),source)
        manifest=vnlp.read_json(output/"manifest.json")
        self.assertEqual(manifest["split_summary"]["test"]["groups"],1)

    def test_changed_proposal_invalidates_previous_approval(self):
        self.approve_fixture()
        info=vnlp.read_json(vnlp.work(self.cfg)/"latest_proposals.json")
        ledger=self.root/info["ledger"]
        items=[json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines()]
        items[0]["proposal_signature"]="changed_after_review"
        ledger.write_text("\n".join(json.dumps(r) for r in items)+"\n",encoding="utf-8")
        self.assertFalse(vnlp.export_gate(cfg=self.cfg)['ready_for_export'])
        with self.assertRaisesRegex(ValueError,"Proposal đã thay đổi"):
            vnlp.export_dataset(self.cfg)

    def test_refinement_does_not_replace_approved_geometry(self):
        self.approve_fixture()
        with patch.object(vnlp, "proposal_one", side_effect=AssertionError("Box đã duyệt bị tính lại")):
            refined=vnlp.refine_db([r['sample_id'] for r in self.planned['images']],self.planned,self.cfg)
        self.assertTrue(all(r['status']=='approved_unchanged' for r in refined['refinement']))

    def test_final_dataset_tampering_is_rejected(self):
        self.approve_fixture();output=vnlp.export_dataset(self.cfg)
        label=output/"test/rec/rec_labels.txt"
        label.write_text(label.read_text(encoding="utf-8").replace("36C","36B"),encoding="utf-8")
        with self.assertRaisesRegex(ValueError,"File dataset thay đổi"):
            vnlp.validate_prepared(output,self.cfg)

    def test_package_matches_dataset_and_rejects_extra_zip_entries(self):
        self.approve_fixture();vnlp.export_dataset(self.cfg)
        first=vnlp.package(self.cfg)
        self.assertEqual(first,vnlp.package(self.cfg))
        with zipfile.ZipFile(first["zip"],"a") as archive:
            archive.writestr("unexpected.txt","not part of frozen dataset")
        with self.assertRaisesRegex(ValueError,"ZIP khác danh sách"):
            vnlp.validate_package(first["zip"],self.cfg)

    def test_existing_v2_is_protected_as_export_target(self):
        self.approve_fixture()
        old=self.root/"vn-plate-dataset_v2"
        old.mkdir();sentinel=old/"keep.txt";sentinel.write_text("original",encoding="utf-8")
        changed={**self.cfg,"destination":"vn-plate-dataset_v2"}
        with self.assertRaisesRegex(ValueError,"không ghi đè v2"):
            vnlp.export_dataset(changed)
        self.assertEqual(sentinel.read_text(encoding="utf-8"),"original")

    def automatic_fixture(self):
        """Bằng chứng giả lập chỉ dùng kiểm tính nhất quán của bộ xuất."""
        from dataset_preparation import vnlp_curation as cur,vnlp_selection as selection
        self.approve_fixture()
        decisions=vnlp.read_decisions(self.cfg);checks={}
        for sid,d in decisions.items():
            row=next(r for r in self.planned['images'] if r['sample_id']==sid)
            checks[sid]={'sample_id':sid,'image_sha256':row['image_sha256'],'text':row['text'],
                         'objects':d['objects'],'quality':[{'problems':[]}],
                         'readings':[{'raw':row['text'],'text':row['text'],'mean':1.,'minimum':1.}]*2,
                         'status':'strict_corroboration','proposal_signature':d['proposal_signature']}
            d.update(review_kind='automatic_source_corroboration',evidence_kind='two_crop_views',
                     curation_signature='synthetic-test-only',evidence_sha256=vnlp.signature(checks[sid]))
        folder=vnlp.work(self.cfg);journal=folder/'synthetic_checks.jsonl'
        journal.write_text('\n'.join(json.dumps(r) for r in checks.values())+'\n',encoding='utf-8')
        vnlp.save_json(folder/'latest_curation.json',{'source_sha256':self.cfg['source_sha256'],
            'signature':'synthetic-test-only','journal':str(journal.relative_to(self.root)),
            'policy':cur.policy(),'images':3})
        vnlp.save_json(folder/'decisions.json',decisions)
        vnlp.save_json(folder/'repair_guard.json',{'curation_signature':'synthetic-test-only','samples':{sid:True for sid in checks}})
        vnlp.save_json(folder/'family_anchors.json',{'curation_signature':'synthetic-test-only','anchors':{}})
        vnlp.save_json(folder/'selection_summary.json',{'retained':3,'excluded':0,'review_methods':{'automatic_source_corroboration':3}})
        selection.pixel_links(self.cfg)
        return checks

    def test_automatic_snapshot_and_portable_handoff_are_consistent(self):
        from dataset_preparation.verify_handoff import verify
        self.automatic_fixture()
        root=vnlp.export_dataset(self.cfg)
        result=verify(root)
        self.assertTrue(result['integrity_verified'])
        self.assertEqual(result['det_images'],3)
        self.assertTrue((root/'curation_evidence.jsonl').is_file())
        self.assertTrue((root/'verify_handoff.py').is_file())

    def test_conflicting_automatic_reading_blocks_export_even_with_rehashed_record(self):
        checks=self.automatic_fixture();sid=next(iter(checks))
        checks[sid]['readings'][0]={'raw':'WRONG123','text':'WRONG123','mean':1.,'minimum':1.}
        folder=vnlp.work(self.cfg)
        (folder/'synthetic_checks.jsonl').write_text('\n'.join(json.dumps(r) for r in checks.values())+'\n',encoding='utf-8')
        decisions=vnlp.read_decisions(self.cfg)
        decisions[sid]['evidence_sha256']=vnlp.signature(checks[sid])
        vnlp.save_json(folder/'decisions.json',decisions)
        self.assertFalse(vnlp.export_gate(cfg=self.cfg)['ready_for_export'])
        self.assertFalse((self.root/self.cfg['destination']).exists())

    def test_missing_native_guard_evidence_cannot_approve_an_image(self):
        checks=self.automatic_fixture();sid=next(iter(checks))
        path=vnlp.work(self.cfg)/'repair_guard.json';guard=vnlp.read_json(path)
        guard['samples'].pop(sid);vnlp.save_json(path,guard)
        self.assertFalse(vnlp.export_gate(cfg=self.cfg)['ready_for_export'])

    def test_reused_pixel_cache_still_requires_exact_source_reconstruction(self):
        self.approve_fixture();cache=vnlp.export_dataset(self.cfg)
        det=next(cache.glob('train/det/images/*.jpg'))
        with Image.open(det) as image:size=image.size
        Image.new('RGB',size,'red').save(det)
        cfg={**self.cfg,'destination':'data/prepared/rebuilt'}
        with self.assertRaisesRegex(ValueError,'Không tái tạo đúng DET'):
            vnlp.export_dataset(cfg,pixel_cache=cache)


if __name__=="__main__":
    unittest.main()
