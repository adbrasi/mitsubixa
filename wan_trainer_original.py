#!/usr/bin/env python3
"""
Wan Trainer - Sistema Simples para Treinar LoRA do Wan
"""

import os
import sys
import argparse
import subprocess
import toml
from pathlib import Path

class WanTrainer:
    def __init__(self, config_path="wan_config.toml"):
        self.config_path = Path(config_path)
        self.models_dir = Path("models")
        self.musubi_dir = Path("musubi-tuner")
        
        if not self.models_dir.exists():
            print(f"❌ Pasta models/ não encontrada!")
            sys.exit(1)
        if not self.musubi_dir.exists():
            print(f"❌ Pasta musubi-tuner/ não encontrada!")
            sys.exit(1)

    def find_model(self, name):
        """Procura modelo na pasta models/"""
        for ext in [".safetensors", ".pth"]:
            # Busca exata
            exact = self.models_dir / f"{name}{ext}"
            if exact.exists():
                return exact
            
            # Busca com padrão
            matches = list(self.models_dir.glob(f"*{name}*{ext}"))
            if matches:
                return matches[0]
        
        raise FileNotFoundError(f"Modelo '{name}' não encontrado em models/")

    def run_cmd(self, cmd, desc):
        """Executa comando mostrando output em tempo real"""
        print(f"\n🚀 {desc}")
        print(f"Comando: {' '.join(cmd)}")
        print("-" * 60)
        
        result = subprocess.run(cmd, check=False)
        if result.returncode != 0:
            print(f"❌ Erro em: {desc}")
            sys.exit(1)
        print(f"✅ {desc} - OK!")

    def cache_latents(self, preset, dataset):
        """Cache de latents"""
        if not preset.get("cache_latents", True):
            print("⏭️ Cache latents desabilitado")
            return
        
        if "vae" not in preset or not preset["vae"]:
            print("❌ VAE não definido no preset!")
            sys.exit(1)
        
        vae = self.find_model(preset["vae"])
        
        cmd = [
            "python", str(self.musubi_dir / "wan_cache_latents.py"),
            "--dataset_config", dataset,
            "--vae", str(vae)
        ]
        
        if preset.get("mode") == "i2v":
            cmd.append("--i2v")
        
        if preset.get("wan_version") == "2.1" and "clip" in preset and preset["clip"]:
            clip = self.find_model(preset["clip"])
            cmd.extend(["--clip", str(clip)])
        
        if preset.get("vae_cache_cpu", False):
            cmd.append("--vae-cache-cpu")
        
        self.run_cmd(cmd, "Cache Latents")

    def cache_text(self, preset, dataset):
        """Cache do text encoder"""
        if not preset.get("cache_text", True):
            print("⏭️ Cache text desabilitado")
            return
        
        if "t5" not in preset or not preset["t5"]:
            print("❌ T5 não definido no preset!")
            sys.exit(1)
        
        t5 = self.find_model(preset["t5"])
        
        cmd = [
            "python", str(self.musubi_dir / "wan_cache_text_encoder_outputs.py"),
            "--dataset_config", dataset,
            "--t5", str(t5),
            "--batch_size", str(preset.get("text_batch_size", 16))
        ]
        
        if preset.get("fp8_t5", False):
            cmd.append("--fp8-t5")
        
        self.run_cmd(cmd, "Cache Text Encoder")

    def train(self, preset, dataset, output_dir, output_name, extra_args):
        """Treinamento"""
        cmd = [
            "accelerate", "launch",
            "--num_cpu_threads_per_process", "1",
            "--mixed_precision", preset.get("precision", "bf16"),
            str(self.musubi_dir / "wan_train_network.py"),
            "--mixed_precision",preset.get("precision", "bf16"),
            "--task", preset["task"],
            "--dataset_config", dataset,
            "--output_dir", output_dir,
            "--output_name", output_name
        ]
        
        # Adicionar modelo(s) DiT
        if preset.get("dual_dit", False):
            # Wan 2.2 - dois modelos
            if "dit_low" in preset and preset["dit_low"]:
                dit_low = self.find_model(preset["dit_low"])
                cmd.extend(["--dit", str(dit_low)])
            if "dit_high" in preset and preset["dit_high"]:
                dit_high = self.find_model(preset["dit_high"])
                cmd.extend(["--dit_high_noise", str(dit_high)])
        else:
            # Modelo único
            if "dit" in preset and preset["dit"]:
                dit = self.find_model(preset["dit"])
                cmd.extend(["--dit", str(dit)])
            else:
                print("❌ Nenhum modelo DiT definido!")
                sys.exit(1)
        
        # Argumentos fixos básicos
        base_args = [
            "--sdpa",
            "--network_module", "networks.lora_wan",
            "--network_dim", str(preset.get("lora_dim", 32)),
            "--learning_rate", preset.get("lr", "2e-4"),
            "--max_train_epochs", str(preset.get("epochs", 16)),
            "--save_every_n_epochs", str(preset.get("save_every", 1)),
            "--optimizer_type", preset.get("optimizer", "adamw8bit"),
            "--timestep_sampling", preset.get("timestep_sampling", "shift"),
            "--discrete_flow_shift", str(preset.get("flow_shift", 3.0)),
            "--seed", "42"
        ]
        cmd.extend(base_args)
        
        # Flags opcionais
        if preset.get("fp8", False):
            cmd.append("--fp8_base")
        if preset.get("grad_checkpoint", True):
            cmd.append("--gradient_checkpointing")
        
        # Argumentos extras do usuário
        if extra_args:
            cmd.extend(extra_args)
        
        self.run_cmd(cmd, "Treinamento")

    def run(self, preset_name, dataset, output_dir, output_name, extra_args, only_cache_latents=False, only_cache_text=False, only_train=False):
        """Executa pipeline completo ou partes específicas"""
        if not self.config_path.exists():
            print(f"❌ Config não encontrado: {self.config_path}")
            sys.exit(1)
        
        config = toml.load(self.config_path)
        
        if preset_name not in config:
            print(f"❌ Preset '{preset_name}' não encontrado!")
            print(f"Presets disponíveis: {list(config.keys())}")
            sys.exit(1)
        
        preset = config[preset_name]
        
        print(f"🎯 Preset: {preset_name}")
        print(f"📁 Dataset: {dataset}")
        print(f"📤 Output: {output_dir}/{output_name}")
        
        # Executar apenas partes específicas se solicitado
        if only_cache_latents:
            print("🔥 Executando apenas: Cache Latents")
            self.cache_latents(preset, dataset)
            print(f"\n✅ Cache Latents completo!")
            return
        
        if only_cache_text:
            print("🔥 Executando apenas: Cache Text Encoder")
            self.cache_text(preset, dataset)
            print(f"\n✅ Cache Text Encoder completo!")
            return
        
        if only_train:
            print("🔥 Executando apenas: Treinamento")
            self.train(preset, dataset, output_dir, output_name, extra_args)
            print(f"\n✅ Treinamento completo!")
            return
        
        # Pipeline completo (padrão)
        print("🔥 Executando pipeline completo")
        self.cache_latents(preset, dataset)
        self.cache_text(preset, dataset)
        self.train(preset, dataset, output_dir, output_name, extra_args)
        
        print(f"\n🎉 Pipeline completo!")

def main():
    parser = argparse.ArgumentParser(description="Wan Trainer Simples")
    parser.add_argument("preset", help="Nome do preset")
    parser.add_argument("dataset", help="Arquivo dataset.toml")
    parser.add_argument("--output-dir", default="output", help="Pasta de output")
    parser.add_argument("--output-name", default="lora", help="Nome do LoRA")
    parser.add_argument("--config", default="wan_config.toml", help="Arquivo de config")
    
    # Flags para executar apenas partes específicas
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--only-cache-latents", action="store_true", help="Executar apenas cache de latents")
    group.add_argument("--only-cache-text", action="store_true", help="Executar apenas cache de text encoder")
    group.add_argument("--only-train", action="store_true", help="Executar apenas treinamento")
    
    # Argumentos extras são passados direto pro comando
    args, extra_args = parser.parse_known_args()
    
    trainer = WanTrainer(args.config)
    trainer.run(
        args.preset, 
        args.dataset, 
        args.output_dir, 
        args.output_name, 
        extra_args,
        args.only_cache_latents,
        args.only_cache_text,
        args.only_train
    )

if __name__ == "__main__":
    main()