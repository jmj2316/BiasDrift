"""Download the matched post-training checkpoints used in Study 2 (run on kucee00)."""
from huggingface_hub import snapshot_download

MODELS = [
    # repo, file patterns to skip (keep one weight format)
    ("allenai/OLMo-2-1124-7B-SFT", []),                 # weights only as .bin
    ("allenai/OLMo-2-1124-7B-DPO", []),
    ("allenai/OLMo-2-1124-7B-Instruct", ["*.bin"]),
    ("HuggingFaceH4/mistral-7b-sft-beta", ["*.bin"]),   # Zephyr-7B-beta before dDPO
]
for repo, skip in MODELS:
    path = snapshot_download(repo_id=repo, ignore_patterns=skip + ["runs/*"])
    print("done", repo, path, flush=True)
