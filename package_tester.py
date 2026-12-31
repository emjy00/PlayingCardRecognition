"""Assemble a release from an explicit allowlist, excluding all local data and weights."""
import hashlib
import sys
import zipfile
from importlib import metadata
from pathlib import Path

folder = Path(sys.argv[1]) if len(sys.argv) == 2 else Path('dist/Windows')
exe = folder/'CardLab.exe'
release = folder/'CardLab-Tester.zip'
sources = ('CardLab.spec','requirements-windows.lock','requirements.txt','Setup.cmd','CardLab.cmd',
           'README.md','TESTER-GUIDE.md','src/theme.qss','package_tester.py','Build.cmd','build_release.py')
packages = [s.split('==')[0] for s in Path('requirements-windows.lock').read_text().splitlines() if s.strip()]
packages.append('PyInstaller')
with zipfile.ZipFile(release,'w',zipfile.ZIP_DEFLATED) as archive:
    archive.write(exe,'CardLab.exe',compress_type=zipfile.ZIP_STORED)
    archive.write('TESTER-GUIDE.md','START HERE.txt')
    guide = folder/'CardLab-Tester-Guide.pdf'
    if guide.is_file():
        archive.write(guide,guide.name)
    for file in [*map(Path,sources),*Path('src').glob('*.py'),*Path('tests').glob('*.py')]:
        archive.write(file,'Support/Source/'+file.as_posix())
    archive.write(Path(sys.base_prefix)/'LICENSE.txt','Support/Notices/Python.txt')
    index = []
    for name in packages:
        dist = metadata.distribution(name)
        index.append(f"{name} {dist.version}   https://pypi.org/project/{name}/{dist.version}/")
        for file in dist.files or []:
            if '..' in file.parts or not file.name.lower().startswith(('license','licence','copying','notice')):
                continue
            path = file.locate()
            if path.is_file() and path.suffix.lower() in ('','.txt','.md','.rst','.html'):
                archive.write(path,'Support/Notices/'+file.as_posix())
    archive.writestr('Support/Notices/Packages.txt','\n'.join(index))
    archive.writestr('Support/Source/BUILD.txt','Use Windows x64, Python 3.12 and uv. Run Setup.cmd, then Build.cmd. The upstream checkpoint is excluded.')
with zipfile.ZipFile(release) as archive:
    assert archive.testzip() is None
    assert not any(p.lower().endswith(('.pt','.env','.png','.jpg','.csv','.log')) for p in archive.namelist())
    print(len(archive.namelist()),'entries checked')
with (folder/'SHA256.txt').open('w') as output:
    for file in [exe,release]:
        with file.open('rb') as stream:
            digest = hashlib.file_digest(stream,'sha256').hexdigest()
        print(digest,file.name,file=output)
        print(file.name,file.stat().st_size,digest)

