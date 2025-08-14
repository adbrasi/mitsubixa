#!/usr/bin/env python3
import sys
import os
import tempfile
import subprocess
from pathlib import Path
from datetime import datetime

DEST_DIR = "/workspace/models"

URLS = [
    "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/diffusion_models/wan2.2_i2v_low_noise_14B_fp16.safetensors?download=true",
    "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/diffusion_models/wan2.2_i2v_high_noise_14B_fp16.safetensors?download=true",
    "https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/vae/wan_2.1_vae.safetensors?download=true",
    "https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-720P/resolve/main/models_t5_umt5-xxl-enc-bf16.pth?download=true",
]

def call_downloader(batch_path, extra_args):
    cmd = [
        sys.executable, "downloader.py",
        "--batch-file", batch_path,
        "--batch-sep", " - ",
        "--download-dir", DEST_DIR,
        "--timeout", "60",
        "--retries", "8",
        "--backoff", "0.8",
    ] + extra_args
    # stream stdout/stderr em tempo real
    return subprocess.call(cmd)

def main():
    print(f"[batch] iniciando em {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    if not Path("downloader.py").exists():
        print("[batch] erro: downloader.py não encontrado na pasta atual")
        sys.exit(2)

    Path(DEST_DIR).mkdir(parents=True, exist_ok=True)

    # cria arquivo de batch: linhas "URL - /pasta/de/saida"
    with tempfile.NamedTemporaryFile("w", delete=False, prefix="dl_list_", suffix=".txt") as tf:
        for url in URLS:
            tf.write(f"{url} - {DEST_DIR}\n")
        batch_path = tf.name

    rc = 1
    try:
        print("\n[batch] etapa 1: hf-hub")
        rc = call_downloader(batch_path, ["--use-hf-hub"])

        if rc != 0:
            print("\n[batch] etapa 2: hf-hub + hf-transfer")
            # só tenta hf-transfer se hf-hub falhar
            rc = call_downloader(batch_path, ["--use-hf-hub", "--hf-transfer"])

        if rc != 0:
            print("\n[batch] etapa 3: HTTP direto")
            rc = call_downloader(batch_path, [])

        if rc == 0:
            print("\n[batch] finalizado com sucesso")
        else:
            print("\n[batch] finalizado com erros")
        sys.exit(rc)
    finally:
        try:
            os.unlink(batch_path)
        except Exception:
            pass

if __name__ == "__main__":
    main()
