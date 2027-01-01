"""Gabungkan LoRA ke Qwen2.5-1.5B dan ekspor ke GGUF di laptop tanpa GPU NVIDIA.

Jalankan dari folder ini: python ekspor_gguf_cpu.py
Lalu: cd qwen25_1.5b_shopassist_gguf && ollama create shopassist-v1:1.5b -f Modelfile

Dipakai karena Unsloth di CPU tidak bisa menggabungkan LoRA ke model 4-bit, dan Ollama
tidak lagi mendukung ADAPTER. LoRA digabung ke bobot asli 16-bit, sedikit demi sedikit
agar hemat RAM.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file

SINI = Path(__file__).resolve().parent
LORA = SINI / "qwen25_1.5b_lora"
HASIL = SINI / "qwen25_1.5b_shopassist_gguf"
GABUNG = HASIL / "merged_16bit"   # sementara, dihapus setelah selesai
KONVERTER = HASIL / "llama.cpp"
GGUF = HASIL / "shopassist-1.5b-q8_0.gguf"
BATAS = 500_000_000               # ukuran per potongan file (byte)

MODELFILE = '''FROM ./%s
TEMPLATE """{{- if .System }}<|im_start|>system
{{ .System }}<|im_end|>
{{ end }}{{- range .Messages }}{{- if ne .Role "system" }}<|im_start|>{{ .Role }}
{{ .Content }}<|im_end|>
{{ end }}{{- end }}<|im_start|>assistant
"""
SYSTEM You are Qwen, created by Alibaba Cloud. You are a helpful assistant.
PARAMETER temperature 0.2
PARAMETER stop <|im_end|>
''' % GGUF.name


def gabung():
    cfg = json.loads((LORA / "adapter_config.json").read_text(encoding="utf-8"))
    if cfg.get("use_dora") or cfg.get("use_rslora") or cfg.get("rank_pattern") or cfg.get("alpha_pattern"):
        raise SystemExit("Skrip ini hanya untuk LoRA biasa.")
    skala = cfg["lora_alpha"] / cfg["r"]
    base = Path(snapshot_download(cfg["base_model_name_or_path"], allow_patterns=["*.json", "*.txt", "*.safetensors"]))
    shutil.rmtree(GABUNG, ignore_errors=True)
    GABUNG.mkdir(parents=True)
    for f in base.iterdir():
        if f.suffix in (".json", ".txt") and "safetensors" not in f.name:
            shutil.copyfile(f, GABUNG / f.name)

    peta, isi, ukuran, no, terpakai = {}, {}, 0, 0, 0

    def tulis():
        nonlocal isi, ukuran, no
        no += 1
        nama = f"model-{no:05d}.safetensors"
        save_file(isi, GABUNG / nama, metadata={"format": "pt"})
        peta.update({k: nama for k in isi})
        isi, ukuran = {}, 0

    with safe_open(LORA / "adapter_model.safetensors", "pt") as lora:
        kunci = set(lora.keys())
        for file in sorted(base.glob("*.safetensors")):
            with safe_open(file, "pt") as bobot:
                for k in bobot.keys():
                    w = bobot.get_tensor(k)
                    awal = "base_model.model." + k.removesuffix(".weight")
                    if awal + ".lora_A.weight" in kunci:
                        a = lora.get_tensor(awal + ".lora_A.weight").float()
                        b = lora.get_tensor(awal + ".lora_B.weight").float()
                        w = (w.float() + skala * (b @ a)).to(torch.bfloat16)
                        terpakai += 2
                    isi[k] = w
                    ukuran += w.numel() * w.element_size()
                    if ukuran >= BATAS:
                        tulis()
    if isi:
        tulis()
    if terpakai != len(kunci):
        raise SystemExit(f"Hanya {terpakai} dari {len(kunci)} tensor LoRA yang cocok dengan base model.")
    (GABUNG / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": peta}))
    print(f"LoRA tergabung: {terpakai // 2} lapisan")


def konversi():
    if not (KONVERTER / "convert_hf_to_gguf.py").exists():
        subprocess.run(["git", "clone", "-q", "--depth", "1", "--filter=blob:none", "--sparse",
                        "https://github.com/ggml-org/llama.cpp", str(KONVERTER)], check=True)
    subprocess.run(["git", "-C", str(KONVERTER), "sparse-checkout", "set", "gguf-py", "conversion"], check=True)
    subprocess.run([sys.executable, "-X", "utf8", str(KONVERTER / "convert_hf_to_gguf.py"), str(GABUNG),
                    "--outfile", str(GGUF), "--outtype", "q8_0"], check=True)
    (HASIL / "Modelfile").write_text(MODELFILE, encoding="utf-8")
    shutil.rmtree(GABUNG)


if __name__ == "__main__":
    gabung()
    konversi()
    print(f"Selesai: {GGUF} ({GGUF.stat().st_size / 1e9:.2f} GB)")
