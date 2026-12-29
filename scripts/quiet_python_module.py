"""Run existing module entry points with hidden Windows subprocess consoles."""
import os
from pathlib import Path
import runpy
import subprocess
import sys


def main():
    shim=Path(__file__).resolve()
    sys.path.insert(0,str(shim.parents[1]))
    original=subprocess.Popen
    class QuietProcess(original):
        def __init__(self,args,*positional,**kwargs):
            if os.name=='nt':
                kwargs['creationflags']=kwargs.get('creationflags',0)|subprocess.CREATE_NO_WINDOW
                # Python descendants running another -m entry point inherit this
                # adapter too, without changing repository module source files.
                if isinstance(args,(list,tuple)) and Path(str(args[0])).name.lower() in ('python.exe','pythonw.exe') and '-m' in args:
                    args=list(args);at=args.index('-m')
                    args=args[:at]+[str(shim)]+args[at+1:]
            super().__init__(args,*positional,**kwargs)
    subprocess.Popen=QuietProcess
    module=sys.argv[1];sys.argv=sys.argv[1:]
    runpy.run_module(module,run_name='__main__',alter_sys=True)


if __name__=='__main__':main()
