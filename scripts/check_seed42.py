"""Verify the team's local DeBERTa export and run one offline CPU prediction."""
import hashlib
from pathlib import Path

MODEL = Path(__file__).resolve().parents[1] / "checkpoints/deberta-v3-base/seed-42/final_model"
EXPECTED = "194f32f521f5caa2c2dc27f2668b5fd3346f53de767f60639064e3e3dc3e26a0"


def main():
    for name in ("model.safetensors", "config.json", "tokenizer.json",
                 "tokenizer_config.json", "special_tokens_map.json", "spm.model",
                 "added_tokens.json"):
        if not (MODEL / name).is_file():
            raise SystemExit(f"Missing {MODEL / name}. See docs/team-setup.md for the Drive download.")
    with (MODEL / "model.safetensors").open("rb") as weights:
        if hashlib.file_digest(weights, "sha256").hexdigest() != EXPECTED:
            raise SystemExit("Weights differ from Prazwal's seed-42 export. Check the copy.")
    print("Seed-42 weights verified.")
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(MODEL), local_files_only=True, use_safetensors=True
    ).eval()
    if model.config.id2label != {0: "BENIGN", 1: "MALICIOUS"}:
        raise SystemExit("Unexpected label mapping.")
    inputs = tokenizer("The library closes at six.", return_tensors="pt",
                       max_length=256, truncation=True)
    with torch.inference_mode():
        scores = model(**inputs).logits.softmax(dim=-1)
    if tuple(scores.shape) != (1, 2) or not torch.isfinite(scores).all():
        raise SystemExit("Invalid classifier output.")
    print(f"CPU inference OK. Sample malicious probability = {scores[0, 1].item():.6f}")


if __name__ == "__main__":
    main()
