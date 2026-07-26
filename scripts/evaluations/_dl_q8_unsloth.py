from huggingface_hub import hf_hub_download
p = hf_hub_download(
    repo_id="unsloth/Qwen3.6-27B-GGUF",
    filename="Qwen3.6-27B-Q8_0.gguf",
    revision="82d411acf4a06cfb8d9b073a5211bf410bfc29bf",
    local_dir="models/qwen36-27b-gguf-q8-0",
)
print("downloaded to", p)
