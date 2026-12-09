"""Fetch pinned public model data and benchmark; nothing else."""
from pathlib import Path
from urllib.request import urlopen
from huggingface_hub import snapshot_download
import os
p=Path(__file__).resolve().parent
os.environ.update(HF_HUB_DISABLE_TELEMETRY="1",HF_HUB_DISABLE_IMPLICIT_TOKEN="1")
spec=[('sender','HuggingFaceTB/SmolLM2-360M-Instruct','a10cc1512eabd3dde888204e902eca88bddb4951'),('receiver','Qwen/Qwen2.5-1.5B-Instruct','989aa7980e4cf806f80c7fef2b1adb7bc71aa306')]
allowed=['model.safetensors','config.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json','merges.txt','vocab.json','generation_config.json','LICENSE']
for tag,model,rev in spec:
    snapshot_download(model,revision=rev,local_dir=p/'models'/tag,allow_patterns=allowed,token=False,max_workers=3)
r=(p/'mbpp.revision').read_text().strip();assert len(r)==40 and all(c in 'abcdef0123456789' for c in r)
target=p/'mbpp.json'
if not target.exists():
    with urlopen(f'https://raw.githubusercontent.com/google-research/google-research/{r}/mbpp/sanitized-mbpp.json',timeout=30) as response:
        data=response.read(1_000_001)
    assert len(data)<1_000_000
    target.write_bytes(data)
