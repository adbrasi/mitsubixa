project.py cria a estrutura de pastas necessária e a pasta do projeto. o output é o caminho para a pasta video atual. Essa mesma pasta videos será usada como input para o downloader.py

downloader.py é usado para fazer o download do dataset e dos modelos. os datasets ele faz download dentro da pasta de input, que no caso é a pasta videos do projeto atual, vemos no output do project.py (usar --use-hf-hub)

process_videos.py é usado para criar as captions dos videos, ele usa este mesmo input também!

models_download.py baixa os modelos pra gente, ele deve ser colocado no inicio, depois do project.py ou antes na verdade.

musubi_install.py : instalar depois de fazer os captions e tal

create_dataset_toml.py: cria o arquivo dataset.toml


-------------------------------------------------------------------------------------


root@dad997788b71:/workspace# python project.py meuLora1
/workspace/projects/meuLora1/videos

root@dad997788b71:/workspace# python models_download.py 
[batch] 2025-08-13 20:40:21 início. destino=/workspace/models urls=6
[batch] 2025-08-13 20:40:21 etapa: hf-hub. faltando=6/6
[batch] 2025-08-13 20:40:21 rodando: /usr/bin/python downloader.py --batch-file /tmp/dl_list_ecc7eyp0.txt --batch-sep  -  --download-dir /workspace/models --timeout 60 --retries 8 --backoff 0.8 --use-hf-hub
/usr/local/lib/python3.11/dist-packages/huggingface_hub/file_download.py:945: FutureWarning: `resume_download` is deprecated and will be removed in version 1.0.0. Downloads always resume when possible. If you want to force a new download, use `force_download=True`.
  warnings.warn(
split_files/diffusion_models/wan2.2_i2v_(…): 100%......."

root@dad997788b71:/workspace# python downloader.py https://huggingface.co/adbrasi/wanlotest/resolve/main/videos.zip?download=true --ox /workspace/projects/meuLora1/videos --extract
/usr/local/lib/python3.11/dist-packages/huggingface_hub/file_download.py:945: FutureWarning: `resume_download` is deprecated and will be removed in version 1.0.0. Downloads always resume when possible. If you want to force a new download, use `force_download=True`.
  warnings.warn(
videos.zip: 100%

root@dad997788b71:/workspace# python process_videos.py /workspace/projects/meuLora1/videos
[step] Renaming videos in: /workspace/projects/meuLora1/videos
[step] Extracting first frames as jpeg...
[error] Failed to extract frames: OpenCV not available and ffmpeg not found.


root@dad997788b71:/workspace# apt-get update && apt-get install -y ffmpeg

root@dad997788b71:/workspace# python process_videos.py /workspace/projects/meuLora1/videos
root@dad997788b71:/workspace# python process_videos.py /workspace/projects/meuLora1/videos
[step] Renaming videos in: /workspace/projects/meuLora1/videos
[step] Extracting first frames as jpeg...
[step] Running captioning script...
Target image directory: /workspace/projects/meuLora1/videos
--- First-time setup: Marker file not found. Installing dependencies globally... ---
Cloning repository from https://github.com/fireicewolf/wd-llm-caption-cli...
Cloning into 'wd-llm-caption-cli'...
Installing dependencies...
....Processing with Joy model...: 100%| 2/2 [01:02<00:00, 31.18s/it]
--- Captioning process finished successfully. ---
[done] Captioning script completed successfully.
[step] Cleaning up images and .wdcaption files...

root@dad997788b71:/workspace# python musubi_install.py 
[musubi] CUDA detectada: 12.8.1  (hint índice PyTorch: cu128)
[musubi] clonando https://github.com/kohya-ss/musubi-tuner.git em /workspace/musubi-tuner
Successfully installed accelerate-1.6.0 av-14.0.1 bitsandbytes-0.45.4 diffusers-0.32.1 easydict-1.13 einops-0.7.0 ftfy-6.3.1 huggingface-hub-0.34.3 musubi-tuner-0.1.0 opencv-python-4.10.0.84 safetensors-0.4.5 tokenizers-0.21.4 toml-0.10.2 tqdm-4.67.1 transformers-4.54.1 voluptuous-0.15.2
WARNING: Running pip as the 'root' user can result in broken permissions and conflicting behaviour with the system package manager, possibly rendering your system unusable. It is recommended to use a virtual environment instead: https://pip.pypa.io/warnings/venv. Use the --root-user-action option if you know what you are doing and want to suppress this warning.
[musubi] $ /usr/bin/python -c import musubi_tuner, sys; print(musubi_tuner.__file__)
[musubi] import OK: /workspace/musubi-tuner/src/musubi_tuner/__init__.py
[musubi] pronto.

INFO:musubi_tuner.dataset.image_video_dataset:epoch is incremented. current_epoch: 0, epoch: 15
steps:  94%|█████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████▋        | 150/160 [12:19<00:49,  4.93s/it, avr_loss=0.0703]
saving checkpoint: output/lora-000015.safetensors

epoch 16/16
INFO:musubi_tuner.dataset.image_video_dataset:epoch is incremented. current_epoch: 0, epoch: 16
INFO:musubi_tuner.dataset.image_video_dataset:epoch is incremented. current_epoch: 0, epoch: 16
INFO:musubi_tuner.dataset.image_video_dataset:epoch is incremented. current_epoch: 0, epoch: 16
INFO:musubi_tuner.dataset.image_video_dataset:epoch is incremented. current_epoch: 0, epoch: 16
INFO:musubi_tuner.dataset.image_video_dataset:epoch is incremented. current_epoch: 0, epoch: 16
INFO:musubi_tuner.dataset.image_video_dataset:epoch is incremented. current_epoch: 0, epoch: 16
INFO:musubi_tuner.dataset.image_video_dataset:epoch is incremented. current_epoch: 0, epoch: 16
INFO:musubi_tuner.dataset.image_video_dataset:epoch is incremented. current_epoch: 0, epoch: 16
steps: 100%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 160/160 [13:08<00:00,  4.93s/it, avr_loss=0.0723]
saving checkpoint: output/lora.safetensors
INFO:musubi_tuner.hv_train_network:model saved.
steps: 100%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 160/160 [13:08<00:00,  4.93s/it, avr_loss=0.0723]
✅ Treinamento - OK!

✅ Treinamento completo!


Eu fiz outro treinamento porém testando treinamento de uma coisa especifica:
root@dad997788b71:/workspace# python wan_trainer.py wan21_1b /workspace/projects/meuLora1/dataset.toml --only-train --output-dir /workspace/projects/meuLora1/output
🎯 Preset: wan21_1b
📁 Dataset: /workspace/projects/meuLora1/dataset.toml
📤 Output: /workspace/projects/meuLora1/output/lora
🔥 Executando apenas: Treinamento

🚀 Treinamento
Comando: accelerate launch --num_cpu_threads_per_process 1 --mixed_precision fp16 musubi-tuner/wan_train_network.py --mixed_precision fp16 --task t2v-1.3B --dataset_config /workspace/projects/meuLora1/dataset.toml --output_dir /workspace/projects/meuLora1/output --output_name lora --dit models/wan2.1_t2v_1.3B_bf16.safetensors --sdpa --network_module networks.lora_wan --network_dim 32 --learning_rate 2e-4 --max_train_epochs 16 --save_every_n_epochs 1 --optimizer_type adamw8bit --timestep_sampling shift --discrete_flow_shift 3.0 --seed 42


e fiz o upload no huggingface:
root@dad997788b71:/workspace# python hf_uploader.py meuLora3
lora-000002.safetensors: 100%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 87.6M/87.6M [00:02<00:00, 34.7MB/s]
root@dad997788b71:/workspace# 


Finalizado, pronto, perfeito!

-------------------------------------------------------------------------------------