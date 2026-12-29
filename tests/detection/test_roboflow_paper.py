from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.roboflow_paper import common, quantization


class RoboflowPaperTests(unittest.TestCase):
    def test_json_write_retries_windows_sharing_denial(self):
        original = Path.replace; attempts = []
        def transient(source, target):
            attempts.append(1)
            if len(attempts) < 3:
                raise PermissionError('simulated Windows scanner lock')
            return original(source, target)
        with tempfile.TemporaryDirectory() as directory, patch.object(Path, 'replace', transient), patch.object(common.time, 'sleep'):
            target = Path(directory) / 'state.json'; common.save(target, {'completed': 123})
            self.assertEqual(common.read(target), {'completed': 123})
            self.assertEqual(len(attempts), 3)

    def test_concurrent_progress_writes_remain_complete_json(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / 'state.json'
            def writer(index):
                common.save(target, {'index': index, 'payload': [index] * 50})
            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(writer, range(20)))
            result = common.read(target)
            self.assertEqual(result['payload'], [result['index']] * 50)
            self.assertFalse(list(Path(directory).glob('*.pending')))

    def test_calibration_cannot_read_validation_or_test(self):
        with tempfile.TemporaryDirectory() as directory:
            dest = Path(directory)
            data = {'rows': [{'id': str(i), 'split': split} for split in ['train', 'val', 'test'] for i in range(8)]}
            common.save(dest / 'dataset.json', data)
            with patch.object(quantization, 'folder', return_value=dest), patch.object(quantization, 'config', return_value={'seed': 42, 'calibration_images': 4}):
                selected = quantization.calibration()
                self.assertEqual(len(selected), 4)
                self.assertTrue(all(r['split'] == 'train' for r in selected))

    def test_quality_gate_checks_localization_and_fixed_threshold_recall(self):
        base = {'AP': {'AP50_95': 85.}, 'operating': {'Recall': 98.}}
        valid = {'AP': {'AP50_95': 84.5}, 'operating': {'Recall': 97.5}}
        poor_boxes = {'AP': {'AP50_95': 80.}, 'operating': {'Recall': 98.}}
        poor_recall = {'AP': {'AP50_95': 85.}, 'operating': {'Recall': 90.}}
        self.assertTrue(quantization.qualified(valid, base))
        self.assertFalse(quantization.qualified(poor_boxes, base))
        self.assertFalse(quantization.qualified(poor_recall, base))


if __name__ == '__main__':
    unittest.main()
