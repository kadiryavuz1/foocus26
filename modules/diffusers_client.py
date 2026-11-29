"""
Fooocus side of the diffusers backend.

Non-SDXL models (Flux / Krea, Z-Image, Qwen-Image, MiniMax-H3, SD3.5, HiDream, ...) run in a separate
process (diffusers_worker/worker.py) inside its own Python environment (`python_diffusers`), so the newer
libraries they need never affect the classic SDXL engine. This module discovers those models, starts the
worker on demand and talks to it over JSON lines.
"""

import json
import os
import queue
import subprocess
import sys
import threading

PREFIX = '[Diffusers] '

FOOOCUS_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKER_SCRIPT = os.path.join(FOOOCUS_ROOT, 'diffusers_worker', 'worker.py')
DEFAULT_PYTHON = os.path.abspath(os.path.join(
    FOOOCUS_ROOT, '..', 'python_diffusers', *(['python.exe'] if sys.platform == 'win32' else ['bin', 'python'])))


def is_diffusers_name(name):
    return isinstance(name, str) and name.startswith(PREFIX)


def list_models(folders):
    """Diffusers folders (with model_index.json) and GGUF transformer files, up to one folder deep."""
    names = []
    for folder in folders:
        if not os.path.isdir(folder):
            continue
        for entry in sorted(os.listdir(folder), key=str.casefold):
            path = os.path.join(folder, entry)
            if entry.startswith('.'):
                continue  # .hf_cache etc.
            if os.path.isfile(os.path.join(path, 'model_index.json')):
                names.append(PREFIX + entry)
            elif os.path.isfile(path) and entry.lower().endswith('.gguf'):
                names.append(PREFIX + entry)
            elif os.path.isdir(path):
                for f in sorted(os.listdir(path), key=str.casefold):
                    if f.lower().endswith('.gguf') and os.path.isfile(os.path.join(path, f)):
                        names.append(PREFIX + entry + '/' + f)
    return names


def resolve_model_path(name, folders):
    entry = name[len(PREFIX):] if is_diffusers_name(name) else name
    for folder in folders:
        path = os.path.join(folder, *entry.split('/'))
        if os.path.isfile(os.path.join(path, 'model_index.json')):
            return path
        if os.path.isfile(path) and path.lower().endswith('.gguf'):
            return path
    raise FileNotFoundError(f'Diffusers model "{entry}" not found in {folders}')


def python_path():
    import modules.config
    return modules.config.diffusers_python or DEFAULT_PYTHON


def is_installed():
    return os.path.isfile(python_path())


def install_hint():
    return ('The diffusers backend is not installed. Close Fooocus and run "install_diffusers_backend.bat" in the '
            'Fooocus_win64 folder (or: python_embeded\\python.exe -s Fooocus\\diffusers_worker\\setup_env.py).')


def worker_env():
    import modules.config
    env = os.environ.copy()
    env['PYTHONUNBUFFERED'] = '1'
    env['PYTHONIOENCODING'] = 'utf-8'
    # Keep components that model_index.json pulls from other repos (e.g. MiniMax text encoder) next to the models.
    env['HF_HUB_CACHE'] = os.path.join(modules.config.paths_diffusers[0], '.hf_cache')
    env['HF_HUB_DISABLE_TELEMETRY'] = '1'
    env['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'  # Windows without developer mode: cache copies instead of links
    # Reduces VRAM fragmentation on long runs with offloading.
    env.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    if modules.config.hf_token:
        env['HF_TOKEN'] = modules.config.hf_token
    for k in ('PYTHONPATH', 'PYTHONHOME'):
        env.pop(k, None)
    return env


class WorkerProcess:
    def __init__(self):
        self.proc = None
        self.events = queue.Queue()
        self.lock = threading.Lock()

    def alive(self):
        return self.proc is not None and self.proc.poll() is None

    def start(self):
        if self.alive():
            return
        if not is_installed():
            raise RuntimeError(install_hint())
        print('[Diffusers] Starting worker process ...')
        self.events = queue.Queue()
        # stderr is inherited so the worker's logs/progress bars appear in the Fooocus console window.
        self.proc = subprocess.Popen([python_path(), '-s', '-u', WORKER_SCRIPT], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=None, env=worker_env(), cwd=FOOOCUS_ROOT,
                                     text=True, encoding='utf-8', bufsize=1)

        def pump(proc, events):
            for line in proc.stdout:
                try:
                    events.put(json.loads(line))
                except Exception:
                    print(line, end='')
            events.put({'event': 'exit', 'code': proc.wait()})

        threading.Thread(target=pump, args=(self.proc, self.events), daemon=True).start()
        # No timeout: the very first start after installing can take minutes (Windows Defender scans the
        # freshly installed torch DLLs); afterwards it takes ~10 s. A crash is still detected via the 'exit' event.
        msg = self.wait_for(('ready',))
        print(f'[Diffusers] Worker ready (torch {msg.get("torch")}).')

    def send(self, **msg):
        self.proc.stdin.write(json.dumps(msg) + '\n')
        self.proc.stdin.flush()

    def wait_for(self, names, timeout=None, on_event=None, should_stop=None):
        interrupted = False
        waited = 0.0
        while True:
            try:
                msg = self.events.get(timeout=0.1)
            except queue.Empty:
                waited += 0.1
                if should_stop is not None and not interrupted and should_stop():
                    interrupted = True
                    self.send(cmd='interrupt')
                if timeout is not None and waited > timeout:
                    raise TimeoutError('Diffusers worker did not answer in time.')
                continue
            ev = msg.get('event')
            if ev == 'exit':
                self.proc = None
                raise RuntimeError(f'Diffusers worker exited (code {msg.get("code")}). See the console log above.')
            if ev == 'error':
                raise RuntimeError(msg.get('message', 'unknown error in diffusers worker'))
            if ev in names:
                return msg
            if on_event is not None:
                on_event(msg)

    def generate(self, on_event=None, should_stop=None, **request):
        with self.lock:
            self.start()
            self.send(cmd='generate', **request)
            return self.wait_for(('result', 'interrupted'), on_event=on_event, should_stop=should_stop)

    def stop(self):
        """Terminates the worker. Killing the process is the only way to return *all* its RAM/VRAM to the OS."""
        with self.lock:
            if self.alive():
                print('[Diffusers] Stopping worker to free memory for SDXL.')
                try:
                    self.proc.stdin.close()
                    self.proc.wait(timeout=10)
                except Exception:
                    self.proc.kill()
            self.proc = None


worker = WorkerProcess()


def download_command(repo_id, token=None):
    import modules.config
    cmd = [python_path(), '-s', '-u', WORKER_SCRIPT, '--download', repo_id, modules.config.paths_diffusers[0]]
    if token:
        cmd += ['--token', token]
    return cmd


def download(repo_id, token=None):
    """Generator yielding the downloader's log lines (for the Gradio UI)."""
    if not is_installed():
        yield install_hint()
        return
    if not repo_id or not repo_id.strip():
        yield 'Enter a Hugging Face repo id, e.g. Tongyi-MAI/Z-Image-Turbo'
        return
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == 'win32' else 0
    proc = subprocess.Popen(download_command(repo_id.strip(), token or None), stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, env=worker_env(), cwd=FOOOCUS_ROOT, text=True,
                            encoding='utf-8', errors='replace', bufsize=1, creationflags=flags)
    for line in proc.stdout:
        line = line.rstrip()
        if line:
            yield line
    proc.wait()
