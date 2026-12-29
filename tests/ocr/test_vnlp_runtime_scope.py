import unittest
from scripts.vnlp_runtime_module import paddle_export_requested


class RuntimeScopeTests(unittest.TestCase):
    def test_only_paddle_export_and_baseline_load_paddle_adapters(self):
        for model in ['PP-OCRv4_mobile','PP-OCRv5_mobile','PP-OCRv6_small','PP-OCRv6_tiny']:
            self.assertTrue(paddle_export_requested('ocr.adaptation.suite',['export','--model',model]))
            self.assertTrue(paddle_export_requested('ocr.adaptation.suite',['baseline','--model',model]))
            self.assertFalse(paddle_export_requested('ocr.adaptation.suite',['train','--model',model]))

    def test_torch_exports_and_other_modules_do_not_require_paddle(self):
        for model in ['CCT_S_VN','VietLPR_v1','LPRNet_VN']:
            self.assertFalse(paddle_export_requested('ocr.adaptation.suite',['export','--model',model]))
        self.assertFalse(paddle_export_requested('ocr.adaptation.trial',['export','--model','PP-OCRv5_mobile']))
        self.assertFalse(paddle_export_requested('ocr.adaptation.suite',['export','--model']))


if __name__=='__main__':unittest.main()
