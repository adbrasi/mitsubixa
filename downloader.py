"""
Profissional: Baixa ZIP do Hugging Face (ou HTTP), com token, reintentos,
download com retomada, extração segura e diretório de saída customizável.

Exemplos:
  python 1_download_and_extract_zip.py \
    https://huggingface.co/datasets/user/data/resolve/main/archive.zip \
    --ox /path/para/extrair --download-dir ./downloads --keep-zip
#output is like:"0_20250602_224958.zip: 100% 1.15G/1.15G [00:21<00:00, 58.5MB/s]'
Tokens suportados:
  - --hf-token
  - variáveis de ambiente: HF_TOKEN, HUGGINGFACEHUB_API_TOKEN, HUGGING_FACE_HUB_TOKEN
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, List

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from tqdm import tqdm
import shutil
import subprocess
import re
from urllib.parse import urlparse, unquote

# ------------------------- HuggingFace token (hardcoded opt-in) -------------------------
# Set your token here if you want the script to use it by default.
# Precedence: --hf-token CLI > HF_TOKEN_HARDCODED (if non-empty) > env vars.
HF_TOKEN_HARDCODED = "xx"  # e.g., "hf_xxx..."


# ------------------------- Config & Logging -------------------------


@dataclass
class DownloadConfig:
    url: str
    download_dir: Path
    extract_dir: Path
    keep_zip: bool = False
    extract: bool = False
    filename: Optional[str] = None
    hf_token: Optional[str] = None
    timeout: int = 30
    retries: int = 5
    backoff: float = 0.5
    chunk_size: int = 4 * 1024 * 1024  # 4 MiB para melhor throughput
    verify_ssl: bool = True
    use_aria2: bool = False
    use_hf_hub: bool = False
    enable_hf_transfer: bool = False
    show_progress: bool = True


def setup_logging(verbose: bool) -> None:
    level = logging.INFO if verbose else logging.WARNING
    logging.basicConfig(
        level=level,
        format="[%(levelname)s] %(message)s",
        stream=sys.stdout,
    )


# ------------------------- Helpers -------------------------


def _env_token() -> Optional[str]:
    for key in ("HF_TOKEN", "HUGGINGFACEHUB_API_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        val = os.environ.get(key)
        if val:
            return val.strip()
    return None


def _requests_session(retries: int, backoff: float) -> requests.Session:
    retry = Retry(
        total=retries,
        read=retries,
        connect=retries,
        status=retries,
        backoff_factor=backoff,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("HEAD", "GET", "OPTIONS"),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=16, pool_maxsize=32)
    session = requests.Session()
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    return session


def _build_headers(token: Optional[str]) -> Dict[str, str]:
    headers = {"User-Agent": "wan-lora-trainer/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _safe_join(base: Path, *paths: str) -> Path:
    # Evita Zip Slip; garante que o caminho final esteja dentro de base
    final_path = base.joinpath(*paths).resolve()
    base_resolved = base.resolve()
    if not str(final_path).startswith(str(base_resolved)):
        raise ValueError(f"Entrada ZIP inválida fora de destino: {final_path}")
    return final_path


def _basename_from_url(url: str) -> str:
    parsed = urlparse(url)
    name = os.path.basename(parsed.path)
    name = unquote(name)
    return name or "download"


_INVALID_CHARS = set('<>:"\\/|?*')


def _sanitize_filename(name: str) -> str:
    name = os.path.basename(name)
    sanitized = "".join(c if c not in _INVALID_CHARS and ord(c) >= 32 else "_" for c in name)
    if sanitized in ("", ".", ".."):
        sanitized = "download"
    return sanitized


def _filename_from_content_disposition(cd: Optional[str]) -> Optional[str]:
    if not cd:
        return None
    m = re.search(r"filename\*=(?:utf-8''|UTF-8'')?([^;]+)", cd)
    if m:
        try:
            return unquote(m.group(1).strip('"'))
        except Exception:
            pass
    m = re.search(r"filename=\"?([^;\"]+)\"?", cd)
    if m:
        return m.group(1)
    return None


# ------------------------- Core Ops -------------------------


def _download_via_aria2(cfg: DownloadConfig, dest: Path) -> Path:
    logging.info("Usando aria2c para download acelerado…")
    dest.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "aria2c",
        "-c",  # continuar
        "-x16",  # conexões por servidor
        "-s16",  # segmentos
        "-k1M",  # tamanho do segmento
        "--max-connection-per-server=16",
        "--summary-interval=0",
        "--console-log-level=warn",
        "--download-result=hide",
        "-d",
        str(dest.parent),
        "-o",
        dest.name,
    ]
    if not cfg.verify_ssl:
        cmd.append("--check-certificate=false")
    if cfg.hf_token:
        cmd += ["--header", f"Authorization: Bearer {cfg.hf_token}"]
    cmd.append(cfg.url)

    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"aria2c falhou (code {proc.returncode}):\n{proc.stdout}")
    logging.info(f"Download concluído (aria2c): {dest}")
    return dest


# Suporta URLs do Hugging Face em formatos comuns:
#  - /{namespace}/{repo}/resolve/{rev}/{path}
#  - /{namespace}/{repo}/blob/{rev}/{path}
#  - /models|datasets|spaces/{namespace}/{repo}/resolve|blob/{rev}/{path}
#  - Com ou sem prefixo /api/
HF_URL_RE = re.compile(
    r"^/(?:api/)?(?:(models|datasets|spaces)/)?"  # tipo opcional
    r"([^/]+)/([^/]+)/"                            # namespace/repo
    r"(?:resolve|blob)/"                           # modo
    r"([^/]+)/"                                    # revisão
    r"(.*)$"                                       # caminho do arquivo
)


def _is_hf_url(url: str) -> bool:
    p = urlparse(url)
    if p.netloc != "huggingface.co":
        return False
    return HF_URL_RE.match(p.path) is not None


def _parse_hf_url(url: str):
    p = urlparse(url)
    m = HF_URL_RE.match(p.path)
    if not m:
        raise ValueError(
            "URL do Hugging Face inválida para --use-hf-hub. "
            "Use links do tipo: https://huggingface.co/<namespace>/<repo>/resolve/<rev>/<arquivo>"
        )
    repo_type_raw, namespace, repo, revision, file_path = m.groups()
    type_map = {"models": "model", "datasets": "dataset", "spaces": "space"}
    repo_type = type_map.get(repo_type_raw, "model")
    return repo_type, f"{namespace}/{repo}", revision, file_path


def _download_via_hf_hub(cfg: DownloadConfig, dest: Path) -> Path:
    logging.info("Usando huggingface_hub (com hf_transfer opcional)…")
    try:
        from huggingface_hub import hf_hub_download
    except Exception as e:
        raise RuntimeError("'huggingface_hub' não está instalado. 'pip install huggingface_hub'.") from e

    # Ativa aceleração se solicitado ou se o pacote hf_transfer estiver instalado
    if cfg.enable_hf_transfer:
        os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    else:
        try:
            import importlib
            if importlib.util.find_spec("hf_transfer") is not None:
                os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
        except Exception:
            pass

    repo_type, repo_id, revision, file_path = _parse_hf_url(cfg.url)

    downloaded = hf_hub_download(
        repo_id=repo_id,
        filename=file_path,
        repo_type=repo_type,
        revision=revision,
        token=cfg.hf_token,
        local_files_only=False,
        force_download=False,
        resume_download=True,
    )

    # Copia para destino solicitado (preserva cache do hub)
    if Path(downloaded) != dest:
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(downloaded, dest)
    logging.info(f"Download concluído (hf_hub): {dest}")
    return dest


def download_file(cfg: DownloadConfig) -> Path:
    """Baixa um arquivo com suporte a token e retomada.

    Retorna o caminho do arquivo ZIP.
    """
    cfg.download_dir.mkdir(parents=True, exist_ok=True)

    # Nome do arquivo
    if cfg.filename:
        filename = cfg.filename
    else:
        filename = _basename_from_url(cfg.url)
    filename = _sanitize_filename(filename)

    dest = cfg.download_dir / filename
    part = dest.with_suffix(dest.suffix + ".part")

    # Aceleradores/roteamento inteligente para Hugging Face
    # Se a URL é do HF, preferimos huggingface_hub com aceleração quando possível.
    if _is_hf_url(cfg.url) or cfg.use_hf_hub:
        try:
            return _download_via_hf_hub(cfg, dest)
        except Exception as e:
            logging.warning(f"Falha no backend huggingface_hub, usando HTTP: {e}")

    if cfg.use_aria2 and shutil.which("aria2c"):
        try:
            return _download_via_aria2(cfg, dest)
        except Exception as e:
            logging.warning(f"Falha no aria2c, usando HTTP: {e}")

    session = _requests_session(cfg.retries, cfg.backoff)
    headers = _build_headers(cfg.hf_token)

    # Retomada
    resume_pos = part.stat().st_size if part.exists() else 0
    if resume_pos > 0:
        headers["Range"] = f"bytes={resume_pos}-"
        logging.info(f"Retomando em {resume_pos} bytes…")

    with session.get(
        cfg.url,
        headers=headers,
        stream=True,
        timeout=cfg.timeout,
        verify=cfg.verify_ssl,
        allow_redirects=True,
    ) as r:
        if r.status_code >= 400 and r.status_code not in (206,):
            raise requests.HTTPError(f"HTTP {r.status_code}: falha ao baixar {cfg.url}")
        # Ajustar nome a partir de Content-Disposition quando sem retomada e sem --filename
        if resume_pos == 0 and not cfg.filename:
            cd_name = _filename_from_content_disposition(r.headers.get("Content-Disposition"))
            if cd_name:
                new_name = _sanitize_filename(cd_name)
                if new_name and new_name != dest.name:
                    dest = cfg.download_dir / new_name
                    part = dest.with_suffix(dest.suffix + ".part")
        # Se pedimos Range mas recebemos 200, o servidor não suporta retomada
        if resume_pos and r.status_code == 200:
            logging.info("Servidor não suporta Range; recomeçando do zero…")
            try:
                part.unlink(missing_ok=True)
            except Exception:
                pass
            resume_pos = 0

        total_from_server = r.headers.get("Content-Length")
        try:
            if resume_pos and r.status_code == 206 and total_from_server is not None:
                total = resume_pos + int(total_from_server)
            else:
                total = int(total_from_server or 0)
        except ValueError:
            total = 0

        mode = "ab" if resume_pos and r.status_code == 206 else "wb"
        desc = dest.name
        logging.info(f"Baixando: {cfg.url}")

        with open(part, mode) as f, tqdm(
            desc=desc,
            total=total if total > 0 else None,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            initial=resume_pos,
            disable=not cfg.show_progress,
        ) as bar:
            for chunk in r.iter_content(chunk_size=cfg.chunk_size):
                if not chunk:
                    continue
                f.write(chunk)
                bar.update(len(chunk))

    # Renomeia .part -> final
    part.replace(dest)
    logging.info(f"Download concluído: {dest}")
    return dest


def extract_zip(zip_path: Path, extract_to_dir: Path) -> None:
    """Extrai ZIP com validação de caminhos (anti Zip Slip)."""
    logging.info(f"Extraindo para: {extract_to_dir}")
    extract_to_dir.mkdir(parents=True, exist_ok=True)

    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.infolist():
                member_path = Path(member.filename)
                if member_path.is_absolute():
                    raise ValueError(f"Entrada ZIP absoluta não permitida: {member.filename}")

                # Resolve caminho alvo com segurança
                target_path = _safe_join(extract_to_dir, member.filename)

                if member.is_dir():
                    target_path.mkdir(parents=True, exist_ok=True)
                else:
                    target_path.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(member, "r") as src, open(target_path, "wb") as dst:
                        while True:
                            buf = src.read(1024 * 1024)
                            if not buf:
                                break
                            dst.write(buf)
        logging.info("Extração concluída.")
    except zipfile.BadZipFile as e:
        raise RuntimeError(f"Arquivo ZIP inválido: {zip_path}") from e


def place_non_zip(file_path: Path, target_dir: Path) -> Path:
    """Move o arquivo não-zip para o diretório de saída."""
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / file_path.name
    if file_path.resolve() == target_path.resolve():
        logging.info(f"Arquivo já no destino: {target_path}")
        return target_path
    # move (rename) para evitar cópia desnecessária
    if target_path.exists():
        target_path.unlink()
    file_path.replace(target_path)
    logging.info(f"Arquivo movido para: {target_path}")
    return target_path


# ------------------------- CLI -------------------------


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Baixa e extrai um arquivo .zip do Hugging Face (ou HTTP).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("zip_url", type=str, nargs="?", help="URL completa do arquivo .zip")
    parser.add_argument("--ox", "--output-extract", dest="output_extract", type=str, required=False, help="Diretório para extrair o conteúdo")
    parser.add_argument("--download-dir", type=str, default="./downloads", help="Diretório para salvar o .zip")
    parser.add_argument("--filename", type=str, default=None, help="Nome do arquivo .zip final")
    parser.add_argument("--keep-zip", action="store_true", help="Não remover o .zip após extrair")
    parser.add_argument("--extract", action="store_true", help="Extrair se o arquivo for ZIP (padrão: não extrai)")

    # Token & rede
    parser.add_argument("--hf-token", type=str, default=None, help="Token HF (senão usa env)")
    parser.add_argument("--timeout", type=int, default=30, help="Timeout por requisição (s)")
    parser.add_argument("--retries", type=int, default=5, help="Número de reintentos")
    parser.add_argument("--backoff", type=float, default=0.5, help="Backoff entre reintentos")
    parser.add_argument("--chunk-size", type=int, default=4 * 1024 * 1024, help="Tamanho do chunk de download em bytes")
    parser.add_argument("--no-verify-ssl", action="store_true", help="Desabilitar verificação SSL")
    # Aceleradores
    parser.add_argument("--use-aria2", action="store_true", help="Tentar usar aria2c para acelerar")
    parser.add_argument("--use-hf-hub", action="store_true", help="Usar huggingface_hub para baixar (requer URL HF)")
    parser.add_argument("--hf-transfer", action="store_true", help="Ativa hf_transfer (se instalado) no huggingface_hub")
    # Progresso / UI
    parser.add_argument("--no-progress", action="store_true", help="Desabilitar barra de progresso do download (tqdm)")
    # Batch mode
    parser.add_argument("--batch-file", type=str, default=None, help="Arquivo texto com linhas 'URL - /caminho/de/saida' (ox)")
    parser.add_argument("--batch-sep", type=str, default=" - ", help="Separador entre URL e saída nas linhas do batch")
    parser.add_argument("--batch-skip-errors", action="store_true", help="Continuar processando o batch mesmo após erros")
    parser.add_argument("-v", "--verbose", action="store_true", help="Logs informativos")

    return parser.parse_args(argv)


def _emit_progress(event: str, **fields) -> None:
    parts = [f"{k}={fields[k]}" for k in fields]
    logging.info(f"PROGRESS {event} | " + " ".join(parts))


def _run_single(cfg: DownloadConfig) -> Dict[str, str]:
    result: Dict[str, str] = {
        "url": cfg.url,
        "download_dir": str(cfg.download_dir.resolve()),
        "output_dir": str(cfg.extract_dir.resolve()),
        "zip_path": "",
        "final_path": "",
        "status": "",
    }
    _emit_progress("START", url=cfg.url, output_dir=result["output_dir"], download_dir=result["download_dir"])
    downloaded_path = download_file(cfg)
    result["zip_path"] = str(downloaded_path.resolve())
    _emit_progress("DOWNLOADED", path=result["zip_path"], size=getattr(downloaded_path.stat(), "st_size", 0))

    if zipfile.is_zipfile(downloaded_path) and cfg.extract:
        _emit_progress("EXTRACT_START", zip=result["zip_path"], to=result["output_dir"])
        extract_zip(downloaded_path, cfg.extract_dir)
        if not cfg.keep_zip:
            try:
                downloaded_path.unlink(missing_ok=True)
                logging.info("Limpeza: .zip removido.")
            except OSError as e:
                logging.warning(f"Falha ao remover .zip: {e}")
        _emit_progress("EXTRACT_DONE", to=result["output_dir"]) 
        result["final_path"] = result["output_dir"]
        result["status"] = "ok"
    else:
        target_path = place_non_zip(downloaded_path, cfg.extract_dir)
        result["final_path"] = str(target_path.resolve())
        _emit_progress("MOVED", to=result["final_path"])
        result["status"] = "ok"

    _emit_progress("DONE", url=cfg.url, output_dir=result["output_dir"], final_path=result["final_path"])    
    return result


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    setup_logging(args.verbose)

    # Resolve token conforme precedência: CLI > hardcoded > env
    token = args.hf_token or (HF_TOKEN_HARDCODED.strip() or None) or _env_token()
    if token:
        logging.info("Token HF detectado (via arg/env).")
    # Removed dependency on external config_manager; rely on CLI/env only.

    # Valida modo de execução
    if args.batch_file:
        # Batch mode
        batch_path = Path(args.batch_file)
        if not batch_path.exists():
            logging.error(f"Arquivo de batch não encontrado: {batch_path}")
            return 1

        lines = batch_path.read_text(encoding="utf-8").splitlines()
        total = len([ln for ln in lines if ln.strip() and not ln.strip().startswith('#')])
        ok = 0
        fail = 0
        idx = 0
        for raw in lines:
            line = raw.strip()
            if not line or line.startswith('#'):
                continue
            idx += 1
            try:
                if args.batch_sep in line:
                    url_part, out_part = line.split(args.batch_sep, 1)
                else:
                    # fallback: split by whitespace
                    parts = line.split()
                    if len(parts) < 2:
                        raise ValueError("Linha inválida; esperado 'URL - /saida'")
                    url_part, out_part = parts[0], " ".join(parts[1:])
                url = url_part.strip()
                out_dir = out_part.strip()
                _emit_progress("BATCH_ITEM_START", index=idx, total=total, url=url, output_dir=out_dir)
                cfg = DownloadConfig(
                    url=url,
                    download_dir=Path(args.download_dir),
                    extract_dir=Path(out_dir),
                    keep_zip=args.keep_zip,
                    extract=args.extract,
                    filename=args.filename,
                    hf_token=token,
                    timeout=args.timeout,
                    retries=args.retries,
                    backoff=args.backoff,
                    chunk_size=args.chunk_size,
                    verify_ssl=not args.no_verify_ssl,
                    use_aria2=args.use_aria2,
                    use_hf_hub=args.use_hf_hub,
                    enable_hf_transfer=args.hf_transfer,
                    show_progress=not args.no_progress,
                )
                _run_single(cfg)
                ok += 1
                _emit_progress("BATCH_ITEM_DONE", index=idx, total=total, status="ok")
            except Exception as e:
                fail += 1
                logging.error(f"Falha (linha {idx}/{total}): {e}")
                _emit_progress("BATCH_ITEM_ERROR", index=idx, total=total, error=str(e))
                if not args.batch_skip_errors:
                    _emit_progress("BATCH_ABORT", processed=idx, total=total)
                    return 1
        _emit_progress("BATCH_SUMMARY", total=total, ok=ok, fail=fail)
        return 0 if fail == 0 else 2
    else:
        # Single item mode
        if not args.zip_url or not args.output_extract:
            logging.error("Para modo único, informe 'zip_url' e '--ox'. Ou use '--batch-file'.")
            return 1

        cfg = DownloadConfig(
            url=args.zip_url,
            download_dir=Path(args.download_dir),
            extract_dir=Path(args.output_extract),
            keep_zip=args.keep_zip,
            extract=args.extract,
            filename=args.filename,
            hf_token=token,
            timeout=args.timeout,
            retries=args.retries,
            backoff=args.backoff,
            chunk_size=args.chunk_size,
            verify_ssl=not args.no_verify_ssl,
            use_aria2=args.use_aria2,
            use_hf_hub=args.use_hf_hub,
            enable_hf_transfer=args.hf_transfer,
            show_progress=not args.no_progress,
        )

        try:
            _run_single(cfg)
            return 0
        except Exception as e:
            logging.error(f"Falha: {e}")
            _emit_progress("ERROR", url=cfg.url, error=str(e))
            return 1


if __name__ == "__main__":
    raise SystemExit(main())
