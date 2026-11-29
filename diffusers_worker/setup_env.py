"""
Creates the isolated Python environment used by Fooocus' diffusers backend.

The new image models (Flux / Krea, Z-Image, Qwen-Image, MiniMax-H3, SD3.5, HiDream, ...)
need much newer libraries (torch, diffusers, transformers) than the classic Fooocus SDXL
engine. Installing those into `python_embeded` would break Fooocus, so they live in a
separate portable Python next to it:

    Fooocus_win64/
        python_embeded/     <- untouched, runs Fooocus + SDXL exactly as before
        python_diffusers/   <- created by this script, runs diffusers_worker/worker.py

Usage (from the Fooocus_win64 folder):
    python_embeded\\python.exe -s Fooocus\\diffusers_worker\\setup_env.py [--upgrade]
Linux / Google Colab (creates a venv; Python >= 3.10):
    python Fooocus/diffusers_worker/setup_env.py --target /content/python_diffusers
    then point Fooocus at it: env var or config.txt  diffusers_python=/content/python_diffusers/bin/python

Only uses the Python standard library, so any Python >= 3.8 can run it.
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile

PYTHON_VERSION = '3.12.10'
PYTHON_ZIP_URL = f'https://www.python.org/ftp/python/{PYTHON_VERSION}/python-{PYTHON_VERSION}-embed-amd64.zip'
GET_PIP_URL = 'https://bootstrap.pypa.io/get-pip.py'
TORCH_INDEX_URL = 'https://download.pytorch.org/whl/cu128'

HERE = os.path.dirname(os.path.abspath(__file__))
FOOOCUS_ROOT = os.path.dirname(HERE)
DEFAULT_TARGET = os.path.join(os.path.dirname(FOOOCUS_ROOT), 'python_diffusers')


def download(url, dst):
    print(f'Downloading {url}')
    with urllib.request.urlopen(url) as r, open(dst, 'wb') as f:
        shutil.copyfileobj(r, f)


def run(cmd):
    print('>', ' '.join(cmd), flush=True)
    subprocess.check_call(cmd)


def read_requirements(name):
    path = os.path.join(HERE, name)
    with open(path, encoding='utf8') as f:
        return [l.strip() for l in f if l.strip() and not l.strip().startswith('#')]


def ensure_python(target):
    python = os.path.join(target, 'python.exe')
    if os.path.exists(python):
        return python

    os.makedirs(target, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        zip_path = os.path.join(tmp, 'python.zip')
        download(PYTHON_ZIP_URL, zip_path)
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(target)

        # Embedded Python ignores site-packages unless `import site` is enabled in the ._pth file.
        tag = ''.join(PYTHON_VERSION.split('.')[:2])
        pth = os.path.join(target, f'python{tag}._pth')
        with open(pth, 'w', encoding='utf8') as f:
            f.write(f'python{tag}.zip\n.\nLib\\site-packages\nimport site\n')

        get_pip = os.path.join(tmp, 'get-pip.py')
        download(GET_PIP_URL, get_pip)
        run([python, get_pip, '--no-warn-script-location'])

    return python


def ensure_venv(target):
    """Linux / macOS / Google Colab: a normal virtual environment (needs Python >= 3.10)."""
    python = os.path.join(target, 'bin', 'python')
    if os.path.exists(python):
        return python
    if sys.version_info < (3, 10):
        raise SystemExit('Python >= 3.10 is required to create the diffusers environment.')
    try:
        run([sys.executable, '-m', 'venv', target])
    except subprocess.CalledProcessError:
        # some images (e.g. Colab, Debian) ship python without ensurepip -> use virtualenv instead
        shutil.rmtree(target, ignore_errors=True)
        run([sys.executable, '-m', 'pip', 'install', '-q', 'virtualenv'])
        run([sys.executable, '-m', 'virtualenv', target])
    run([python, '-m', 'pip', 'install', '-q', '--upgrade', 'pip'])
    return python


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--target', default=DEFAULT_TARGET)
    parser.add_argument('--upgrade', action='store_true', help='reinstall the pinned packages')
    args = parser.parse_args()

    target = os.path.abspath(args.target)
    marker = os.path.join(target, '.fooocus_diffusers_ready')
    if os.path.exists(marker) and not args.upgrade:
        print(f'Diffusers environment already installed at {target} (use --upgrade to reinstall).')
        return

    python = ensure_python(target) if sys.platform == 'win32' else ensure_venv(target)
    pip = [python, '-m', 'pip', 'install', '--no-warn-script-location']

    # torch must come from the CUDA index; installing it in its own step avoids pip picking the CPU wheel from PyPI.
    run(pip + ['--index-url', TORCH_INDEX_URL] + read_requirements('requirements_torch.txt'))
    # keep exactly the CUDA torch build from above (other packages must not pull a different torch from PyPI)
    run(pip + ['-r', os.path.join(HERE, 'requirements.txt'), '-c', os.path.join(HERE, 'requirements_torch.txt')])
    run([python, '-c', 'import torch, diffusers, transformers; '
                       'print("torch", torch.__version__, "cuda", torch.cuda.is_available()); '
                       'print("diffusers", diffusers.__version__, "transformers", transformers.__version__)'])

    with open(marker, 'w') as f:
        f.write('ok\n')
    print(f'\nDone. Diffusers environment ready at {target}')


if __name__ == '__main__':
    main()
