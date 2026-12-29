import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from scripts import yolo_windows_io as adapter


class WindowsFileRetryTests(unittest.TestCase):
    def test_transient_denial_retries_in_study_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            with patch.object(adapter, 'BASE', base), patch.object(adapter, 'ORIGINAL_REPLACE',
                    side_effect=[PermissionError('sharing conflict'), PermissionError('scanner'), None]) as replace, \
                    patch.object(adapter.time, 'sleep') as sleep:
                adapter.atomic_replace(base / 'state.pending', base / 'state.json')
                self.assertEqual(replace.call_count, 3)
                self.assertEqual(sleep.call_count, 2)

    def test_other_directories_preserve_original_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            with patch.object(adapter, 'BASE', base / 'study'), patch.object(adapter, 'ORIGINAL_REPLACE',
                    side_effect=PermissionError('other application')) as replace, patch.object(adapter.time, 'sleep') as sleep:
                with self.assertRaises(PermissionError):
                    adapter.atomic_replace(base / 'other.pending', base / 'other.json')
                self.assertEqual(replace.call_count, 1)
                sleep.assert_not_called()

    def test_permanent_denial_remains_an_error_after_bounded_retries(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            with patch.object(adapter, 'BASE', base), patch.object(adapter, 'ATTEMPTS', 4), \
                    patch.object(adapter, 'ORIGINAL_REPLACE', side_effect=PermissionError('read only')) as replace, \
                    patch.object(adapter.time, 'sleep') as sleep:
                with self.assertRaises(PermissionError):
                    adapter.atomic_replace(base / 'state.pending', base / 'state.json')
                self.assertEqual(replace.call_count, 4)
                self.assertEqual(sleep.call_count, 3)


if __name__ == '__main__':
    unittest.main()
