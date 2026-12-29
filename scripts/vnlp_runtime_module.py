"""Hidden module entry point with the disclosed Paddle export compatibility adapter."""
import os
from pathlib import Path
import runpy
import subprocess
import sys


def paddle_export_requested(module,arguments):
    if module!='ocr.adaptation.suite' or not arguments or arguments[0] not in ('export','baseline') or '--model' not in arguments:return False
    at=arguments.index('--model')
    return at+1<len(arguments) and arguments[at+1] in ('PP-OCRv4_mobile','PP-OCRv5_mobile','PP-OCRv6_small','PP-OCRv6_tiny')


def main():
    shim=Path(__file__).resolve();sys.path.insert(0,str(shim.parents[1]))
    original=subprocess.Popen
    class HiddenProcess(original):
        def __init__(self,args,*positional,**kwargs):
            if os.name=='nt':
                kwargs['creationflags']=kwargs.get('creationflags',0)|subprocess.CREATE_NO_WINDOW
                if isinstance(args,(list,tuple)) and Path(str(args[0])).name.lower() in ('python.exe','pythonw.exe') and '-m' in args:
                    args=list(args);at=args.index('-m');args=args[:at]+[str(shim)]+args[at+1:]
            super().__init__(args,*positional,**kwargs)
    subprocess.Popen=HiddenProcess
    module=sys.argv[1];sys.argv=sys.argv[1:]
    arguments=sys.argv[1:]
    from scripts.vnlp_budget_gate import enforce
    enforce(module,arguments)
    if module in ('ocr.adaptation.benchmark','ocr.adaptation.trial','ocr.adaptation.quantize'):
        from scripts.pp6_research_runtime import install as install_reviewed
        install_reviewed()
    if paddle_export_requested(module,arguments):
        from scripts.paddle_export_compat import install
        install()
        from scripts.pp5_export_compat import install as install_pp5
        install_pp5()
    runpy.run_module(module,run_name='__main__',alter_sys=True)
    if module=='ocr.adaptation.quality':
        from scripts.review_paddle_inference import review
        from scripts.review_paddle_confidence_guard import review as guard_review
        from scripts.study_paddle_native_rows import review as row_review
        request=Path(arguments[arguments.index('--request')+1])
        review(request)
        guard_review(request)
        row_review(request)


if __name__=='__main__':main()
