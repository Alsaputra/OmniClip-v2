import sys
from pathlib import Path

sys.path.insert(0, "/opt/omniclip")
from omniclip.config import settings as s

rows = [
    ("tokenrouter", s.tokenrouter_base_url, s.tokenrouter_model),
    ("ariaseta", s.ariaseta_base_url, s.ariaseta_model),
    ("openrouter", s.openrouter_base_url, s.openrouter_model),
    ("xxnxrouter", s.xxnx_base_url, s.xxnx_model),
    ("n8n", s.n8n_base_url, ""),
    ("gemini", s.gemini_model, ""),
]
for name, base, model in rows:
    print(f"{name:12} {base}  model={model}")
