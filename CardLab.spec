# Build with the project virtualenv. Do not collect local captures, credentials or weights.
from PyInstaller.utils.hooks import copy_metadata
from pathlib import Path
import sys

datas = [('src/theme.qss','src')]
for name in [s.split('==')[0] for s in Path('requirements-windows.lock').read_text().splitlines() if '==' in s]:
    datas.extend(copy_metadata(name))
datas.append((str(Path(sys.base_prefix)/'LICENSE.txt'),'notices/python'))
for path in Path('src').glob('*.py'):
    datas.append((str(path),'source/src'))
for path in ['CardLab.spec','requirements-windows.lock','README.md']:
    datas.append((path,'source'))
vision = Path(sys.prefix)/'Lib/site-packages/torchvision'
binaries = [(str(p),'torchvision') for p in vision.iterdir() if p.suffix in ('.dll','.pyd')]
a = Analysis(['src/tester_launch.py'], pathex=['src'], binaries=binaries, datas=datas,
    hiddenimports=['torchvision','matplotlib.backends.backend_agg','ultralytics.models.yolo.detect.predict'],
    hookspath=[], hooksconfig={'matplotlib':{'backends':['Agg']}}, runtime_hooks=[],
    excludes=['openvino','openvino_telemetry','accelerate640','tkinter','IPython','pytest','PySide6.QtQml','PySide6.QtQuick'], noarchive=False)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, a.binaries, a.datas, [], name='CardLab', debug=False,
          strip=False, upx=False, console=False, disable_windowed_traceback=False)
