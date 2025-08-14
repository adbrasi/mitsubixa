#!/usr/bin/env python3
"""
Cria um arquivo dataset.toml no diretório especificado, usando o nome do projeto.
Não cria subpastas de dataset, cache ou vídeos.
"""

from pathlib import Path
import argparse
from typing import List

def parse_frames(value: str) -> List[int]:
    parts = [p.strip() for p in value.replace(",", " ").split()]
    if not parts:
        return []
    try:
        return [int(p) for p in parts]
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"target_frames inválido: {value}") from e

def bool_flag(v: str) -> bool:
    s = v.strip().lower()
    if s in {"1", "true", "t", "yes", "y"}:
        return True
    if s in {"0", "false", "f", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"valor booleano inválido: {v}")

def build_toml(
    resolution_w: int,
    resolution_h: int,
    caption_extension: str,
    batch_size: int,
    enable_bucket: bool,
    bucket_no_upscale: bool,
    project_name: str,
    target_frames: List[int],
    frame_extraction: str,
    source_fps: float,
) -> str:
    frames_str = ", ".join(str(i) for i in target_frames)
    return f"""[general]
resolution = [{resolution_w}, {resolution_h}]
caption_extension = "{caption_extension}"
batch_size = {batch_size}
enable_bucket = {"true" if enable_bucket else "false"}
bucket_no_upscale = {"true" if bucket_no_upscale else "false"}

[[datasets]]
video_directory = "/workspace/{project_name}/dataset/videos"
cache_directory = "/workspace/{project_name}/dataset/cache"
target_frames = [{frames_str}]
frame_extraction = "{frame_extraction}"
source_fps = {source_fps}
"""

def main():
    p = argparse.ArgumentParser(description="Criar dataset.toml")
    p.add_argument("--save-dir", required=True, help="pasta onde salvar o dataset.toml")
    p.add_argument("--project", required=True, help="nome do projeto")
    p.add_argument("--resolution-w", type=int, default=1024)
    p.add_argument("--resolution-h", type=int, default=1024)
    p.add_argument("--caption-extension", default=".txt")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--enable-bucket", type=bool_flag, default=True)
    p.add_argument("--bucket-no-upscale", type=bool_flag, default=False)
    p.add_argument("--target-frames", type=parse_frames, default=[1, 25, 45])
    p.add_argument("--frame-extraction", default="head", choices=["head", "uniform", "tail", "random"])
    p.add_argument("--source-fps", type=float, default=30.0)
    p.add_argument("--filename", default="dataset.toml")

    args = p.parse_args()

    save_dir = Path(args.save_dir).expanduser().resolve()
    output_path = save_dir / args.filename

    # cria apenas a pasta do arquivo, se não existir
    output_path.parent.mkdir(parents=True, exist_ok=True)

    toml_text = build_toml(
        resolution_w=args.resolution_w,
        resolution_h=args.resolution_h,
        caption_extension=args.caption_extension,
        batch_size=args.batch_size,
        enable_bucket=args.enable_bucket,
        bucket_no_upscale=args.bucket_no_upscale,
        project_name=args.project,
        target_frames=args.target_frames,
        frame_extraction=args.frame_extraction,
        source_fps=args.source_fps,
    )

    output_path.write_text(toml_text, encoding="utf-8")
    print(f"Arquivo criado em: {output_path.as_posix()}")

if __name__ == "__main__":
    main()
