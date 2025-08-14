"""
HuggingFace Model Uploader for WAN LoRA Training Pipeline
Sobe só o que interessa e limpa lixo remoto no mesmo commit.

Requisitos:
  pip install huggingface_hub
"""

import sys
import json
import logging
from pathlib import Path
from datetime import datetime
import argparse
from typing import List, Optional

# ======== CONFIG ========
HF_TOKEN = "xx"   # token com write
DEFAULT_PROJECTS_ROOT = Path("/workspace/projects")
# ========================


def human_mb(p: Path) -> float:
    try:
        return p.stat().st_size / (1024 * 1024)
    except Exception:
        return 0.0


def has_safetensor_in_output(project_dir: Path) -> bool:
    out = project_dir / "output"
    if not out.exists():
        return False
    for pat in ("*.safetensor", "*.safetensors"):
        if any(out.rglob(pat)):
            return True
    return False


class HuggingFaceUploader:
    def __init__(self, hf_token: str, verbose: bool = False):
        self.hf_token = (hf_token or "").strip()
        self.logger = logging.getLogger("hf_uploader")
        level = logging.INFO if verbose else logging.WARNING
        logging.basicConfig(level=level, format="[%(levelname)s] %(message)s")

    def _require_token(self) -> bool:
        if not self.hf_token or not self.hf_token.startswith("hf_"):
            self.logger.error("HF token inválido. Edite a constante HF_TOKEN.")
            return False
        return True

    def get_username(self) -> Optional[str]:
        try:
            from huggingface_hub import whoami
            info = whoami(self.hf_token)
            return info.get("name")
        except Exception as e:
            self.logger.error(f"Falha ao obter usuário da HF: {e}")
            return None

    def create_repo(self, repo_id: str, private: bool = True) -> bool:
        try:
            from huggingface_hub import create_repo
            self.logger.info(f"Criando ou validando repo: {repo_id}")
            create_repo(
                repo_id=repo_id,
                token=self.hf_token,
                private=private,
                exist_ok=True,
                repo_type="model",
            )
            return True
        except Exception as e:
            self.logger.error(f"Falha ao criar repo: {e}")
            return False

    def build_readme(self, project_name: str, project_dir: Path) -> str:
        models: List[Path] = []
        out = project_dir / "output"
        for pat in ("*.safetensor", "*.safetensors", "*.ckpt", "*.pt", "*.pth"):
            models += list(out.glob(pat))

        header = [
            "---",
            "license: other",  # aceito pelo Hub
            'base_model: "wan-research/WAN2.1"',
            "pipeline_tag: text-to-video",
            "tags:",
            "  - lora",
            "  - video-generation",
            "  - wan",
            f"  - {project_name}",
            "---",
            "",
        ]

        body = [
            f"# {project_name} · LoRA",
            "",
            "> License: “Fvck licenses!” no texto. No metadata vai `other` para ficar válido.",
            "",
            "Treinado no meu pipeline de LoRA para WAN.",
            "",
            "## Detalhes",
            f"- **Projeto**: {project_name}",
            f"- **Data**: {datetime.now().strftime('%Y-%m-%d')}",
            "- **Base**: WAN 2.1",
            "- **Método**: LoRA",
            "",
        ]

        if models:
            body.append("## Arquivos de modelo")
            for m in models:
                body.append(f"- `{m.name}` ({human_mb(m):.1f} MB)")
            body.append("")

        body += [
            "## Uso",
            "```python",
            "# Exemplo fictício",
            "# pipe.load_lora('usuario/repo', 'output/seu_modelo.safetensors')",
            "```",
            "",
            "## Notas",
            "- Dataset processado e legendado automaticamente",
            "- Latents precacheados quando possível",
            "- Treino em precisão mista",
            "",
            "_Gerado com meu pipeline WAN LoRA_",
        ]
        return "\n".join(header + body)

    def upload_project(
        self,
        project_dir: Path,
        repo_name: Optional[str] = None,
        private: bool = True,
    ) -> bool:
        if not self._require_token():
            return False

        if not project_dir.exists():
            self.logger.error(f"Pasta do projeto não encontrada: {project_dir}")
            return False

        # Gate: exige safetensor em output/
        if not has_safetensor_in_output(project_dir):
            self.logger.error("Nenhum .safetensor(s) encontrado em output/. Abortado.")
            return False

        # Identidade e destino
        username = self.get_username()
        if not username:
            return False

        if not repo_name:
            repo_name = f"{project_dir.name}_lora_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        repo_id = f"{username}/{repo_name}"

        if not self.create_repo(repo_id, private=private):
            return False

        from huggingface_hub import upload_folder, upload_file

        # 1) README na pasta do projeto
        readme_path = project_dir / "README.md"
        readme_path.write_text(self.build_readme(project_dir.name, project_dir), encoding="utf-8")

        # 2) Upload apenas do que interessa com allow_patterns
        #    e remove lixo remoto no mesmo commit com delete_patterns
        allow_patterns = [
            "README.md",
            "upload_info.json",
            "output/**",
            "*.toml",
            "*.json",
            "*.md",
            "*.txt",
            "scripts/**",
        ]
        delete_patterns = [
            "cache/**",
            "videos/**",
            ".ipynb_checkpoints/**",
        ]

        try:
            upload_folder(
                folder_path=str(project_dir),
                repo_id=repo_id,
                token=self.hf_token,
                path_in_repo="",  # raiz do repo
                allow_patterns=allow_patterns,
                delete_patterns=delete_patterns,
            )
            self.logger.info("Upload concluído com filtros de allow/delete.")
        except Exception as e:
            self.logger.error(f"Falha ao subir pasta do projeto: {e}")
            return False

        # 3) upload_info.json na raiz
        info = {
            "repo_id": repo_id,
            "repo_url": f"https://huggingface.co/{repo_id}",
            "uploaded_at": datetime.now().isoformat(),
            "project_dir": str(project_dir),
        }
        info_path = project_dir / "upload_info.json"
        info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
        try:
            upload_file(
                path_or_fileobj=str(info_path),
                path_in_repo="upload_info.json",
                repo_id=repo_id,
                token=self.hf_token,
            )
        except Exception as e:
            self.logger.error(f"Falha ao subir upload_info.json: {e}")

        self.logger.info("=== UPLOAD FINALIZADO COM SUCESSO ===")
        self.logger.info(f"Repo: https://huggingface.co/{repo_id}")
        return True


# ---- CLI ----

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Sobe um projeto de LoRA WAN para a Hugging Face",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemplos:
  python hf_uploader.py projectLux
  python hf_uploader.py meuLora --repo-name meu_repo_privado
  python hf_uploader.py meuLora --public
        """,
    )
    p.add_argument("project_name", help="Nome da pasta do projeto em /workspace/projects")
    p.add_argument("--projects-root", default=str(DEFAULT_PROJECTS_ROOT), help="Raiz dos projetos")
    p.add_argument("--repo-name", help="Nome custom do repositório")
    p.add_argument("--public", action="store_true", help="Repo público em vez de privado")
    p.add_argument("-v", "--verbose", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    uploader = HuggingFaceUploader(HF_TOKEN, verbose=args.verbose)

    projects_root = Path(args.projects_root)
    project_dir = projects_root / args.project_name

    ok = uploader.upload_project(
        project_dir=project_dir,
        repo_name=args.repo_name,
        private=not args.public,
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
