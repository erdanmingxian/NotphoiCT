"""Create a local virtual environment; use bundled Windows CPython 3.12 wheels."""
from pathlib import Path
import platform
import subprocess
import sys
import venv

ROOT=Path(__file__).resolve().parent

def main():
    if sys.version_info[:2]<(3,11):
        raise SystemExit('Can Python >= 3.11; khuyen dung Python 3.12 64-bit tren Windows.')
    environment=ROOT/'.venv'
    python=environment/('Scripts/python.exe' if sys.platform=='win32' else 'bin/python')
    if not python.is_file():
        print('Creating .venv ...',flush=True)
        venv.EnvBuilder(with_pip=True).create(environment)
    wheelhouse=ROOT/'wheelhouse'
    args=[str(python),'-m','pip','install','--disable-pip-version-check','--no-cache-dir']
    if sys.platform=='win32' and sys.version_info[:2]==(3,12) and platform.machine().lower() in {'amd64','x86_64'} and any(wheelhouse.glob('*.whl')):
        args+=['--no-index','--find-links',str(wheelhouse)]
        print('Installing offline Windows Python 3.12 wheels ...',flush=True)
    else:
        print('Downloading pinned packages for this Python/platform ...',flush=True)
    args+=['-r',str(ROOT/'requirements-lock.txt')]
    subprocess.run(args,check=True,cwd=ROOT)
    subprocess.run([str(python),'-c','from predict import load_bundle; b=load_bundle(); print("Model ready:", b["selected_model"])'],check=True,cwd=ROOT)
    print('Setup complete. Run DEMO_WINDOWS.bat or .venv/Scripts/python.exe demo_server.py',flush=True)

if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        print(f'Setup error: {exc}',file=sys.stderr)
        raise SystemExit(1)
