"""
Upload KazEmbed-V5 to HuggingFace Hub
"""

from sentence_transformers import SentenceTransformer
import os

# === CONFIG ===
MODEL_PATH = "./kazakh-e5-v5/final"
REPO_NAME = "kazembed-v5"  # Change to your preferred name

# === LOAD MODEL ===
print("Loading model...")
model = SentenceTransformer(MODEL_PATH)

# === UPLOAD ===
print(f"\nUploading to HuggingFace Hub as '{REPO_NAME}'...")
print("You will be prompted to login if not already authenticated.\n")

# This will prompt for HF token if not logged in
try:
    model.push_to_hub(
        repo_id=REPO_NAME,
        private=False,  # Set True if you want private repo
        commit_message="Upload KazEmbed-V5: Best BASE-size Kazakh embedding model"
    )
    print(f"\n✅ Success! Model uploaded to: https://huggingface.co/YOUR_USERNAME/{REPO_NAME}")
except Exception as e:
    print(f"\n❌ Error: {e}")
    print("\nTo fix, run:")
    print("  huggingface-cli login")
    print("  # Enter your HuggingFace token from https://huggingface.co/settings/tokens")
