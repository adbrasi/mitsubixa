#!/usr/bin/env python3
# musubi_install.py
# Instala o Musubi Tuner do jeito do README: pip install -e .

import json
import os
import subprocess
import sys
import shutil
from pathlib import Path

REPO_URL = "https://github.com/kohya-ss/musubi-tuner.git"
REPO_DIR = Path(os.environ.get("MUSUBI_DIR", "/workspace/musubi-tuner")).resolve()

def log(msg): print(f"[musubi] {msg}", flush=True)

def run(cmd, check=True, capture=False, cwd=None):
    log("$ " + " ".join(cmd))
    return subprocess.run(cmd, check=check, text=True, capture_output=capture, cwd=cwd)

def detect_cuda():
    # só para log
    env_ver = os.environ.get("CUDA_VERSION", "").strip()
    if env_ver:
        return env_ver
    vjson = Path("/usr/local/cuda/version.json")
    if vjson.exists():
        try:
            data = json.loads(vjson.read_text())
            return str(data.get("cuda", data.get("version", "")))
        except Exception:
            pass
    if shutil.which("nvcc"):
        try:
            out = run(["nvcc", "--version"], capture=True).stdout
            for line in out.splitlines():
                if "release" in line:
                    return line.split("release")[-1].split(",")[0].strip()
        except Exception:
            pass
    return "unknown"

def ensure_repo():
    if REPO_DIR.joinpath(".git").exists():
        log(f"repo existe em {REPO_DIR}. atualizando")
        run(["git", "-C", str(REPO_DIR), "fetch", "--all", "--prune"])
        run(["git", "-C", str(REPO_DIR), "pull", "--rebase"])
    elif REPO_DIR.exists() and not REPO_DIR.joinpath(".git").exists():
        log(f"{REPO_DIR} existe mas não é repo git. vou instalar mesmo assim.")
    else:
        log(f"clonando {REPO_URL} em {REPO_DIR}")
        run(["git", "clone", "--depth", "1", REPO_URL, str(REPO_DIR)])

def pip_editable_install():
    # exatamente como no README
    run([sys.executable, "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"])
    run([sys.executable, "-m", "pip", "install", "-e", "."], cwd=str(REPO_DIR))

def verify_import_new_process():
    code = "import musubi_tuner, sys; print(musubi_tuner.__file__)"
    res = run([sys.executable, "-c", code], check=False, capture=True)
    return res.returncode == 0, (res.stdout or res.stderr or "").strip()

def write_pth_fallback():
    # Se o pip editable não refletiu, cria um .pth para apontar REPO_DIR/src
    import site
    src = REPO_DIR / "src"
    if not src.exists():
        return False, "src/ não encontrado"
    # escolhe primeiro site-packages de usuário/global
    candidates = [Path(p) for p in site.getsitepackages()] + [Path(site.getusersitepackages())]
    candidates = [p for p in candidates if p.exists()]
    if not candidates:
        return False, "site-packages não encontrado"
    target_dir = candidates[0]
    pth = target_dir / "musubi_tuner_src.pth"
    pth.write_text(str(src) + "\n", encoding="utf-8")
    return True, f".pth criado em {pth}"

def main():
    cuda = detect_cuda()
    hint = "cu128" if cuda.startswith("12.8") else ("cu124" if cuda.startswith("12.4") else "desconhecido")
    log(f"CUDA detectada: {cuda}  (hint índice PyTorch: {hint})")

    ensure_repo()
    pip_editable_install()

    ok, out = verify_import_new_process()
    if ok:
        log(f"import OK: {out}")
        log("pronto.")
        return

    log(f"import falhou, tentando fallback .pth -> {out}")
    created, msg = write_pth_fallback()
    log(msg)
    ok2, out2 = verify_import_new_process()
    if ok2:
        log(f"import OK após .pth: {out2}")
        log("pronto.")
    else:
        log(f"ainda falhou após .pth: {out2}")
        sys.exit(1)

if __name__ == "__main__":
    main()
