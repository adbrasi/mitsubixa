#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path
import re

TOML_TEMPLATE = """[general]
resolution = [1024, 1024]
caption_extension = ".txt"
batch_size = 1
enable_bucket = true
bucket_no_upscale = false

[[datasets]]
video_directory = "/workspace/projects/{project}/videos"
cache_directory = "/workspace/projects/{project}/cache"
target_frames = [1, 25, 45]
frame_extraction = "head"
source_fps = 30.0
"""

BASE_DIR = Path("/workspace")
PROJECTS_DIR = BASE_DIR / "projects"
MODELS_DIR = BASE_DIR / "models"

def validate_project_name(name: str) -> str:
    """
    Permite letras, números, underscore e hífen. Bloqueia outros chars.
    """
    if not re.fullmatch(r"[A-Za-z0-9_\-]+", name):
        raise ValueError("project_name inválido. Use apenas letras, números, _ e -")
    return name

def ensure_dirs(project: str) -> dict[str, Path]:
    """
    Cria a estrutura das pastas. Ignora as que já existem.
    """
    paths = {
        "projects_root": PROJECTS_DIR,
        "project_root": PROJECTS_DIR / project,
        "videos": PROJECTS_DIR / project / "videos",
        "cache": PROJECTS_DIR / project / "cache",
        "output": PROJECTS_DIR / project / "output",
        "files": PROJECTS_DIR / project / "files",
        "models": MODELS_DIR,
    }
    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)
    return paths

def write_dataset_toml(project: str, project_root: Path) -> Path:
    """
    Gera o arquivo dataset.toml dentro do projeto.
    Se existir, sobrescreve.
    """
    toml_path = project_root / "dataset.toml"
    toml_content = TOML_TEMPLATE.format(project=project)
    toml_path.write_text(toml_content, encoding="utf-8")
    return toml_path

def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Inicializa estrutura de projeto e cria dataset.toml"
    )
    parser.add_argument("project_name", help="Nome do projeto, ex: myproject")
    args = parser.parse_args(argv)

    try:
        project = validate_project_name(args.project_name)
    except ValueError as e:
        print(f"Erro: {e}")
        sys.exit(1)

    paths = ensure_dirs(project)
    toml_path = write_dataset_toml(project, paths["project_root"])

    # Output only the full path to the project's videos folder
    print(paths["videos"]) 

if __name__ == "__main__":
    main()
