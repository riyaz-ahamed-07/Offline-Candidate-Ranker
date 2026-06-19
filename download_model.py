import os
import argparse
from sentence_transformers import SentenceTransformer

def download_and_save(model_name, save_dir):
    print(f"Downloading model '{model_name}' from Hugging Face Hub...")
    model = SentenceTransformer(model_name)
    
    print(f"Saving model to local directory: {save_dir} ...")
    os.makedirs(save_dir, exist_ok=True)
    model.save(save_dir)
    print("Model downloaded and saved successfully!")

def main():
    parser = argparse.ArgumentParser(description="Download and save Hugging Face models locally for offline use.")
    parser.add_argument(
        "--model",
        type=str,
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="Name of the model on Hugging Face Hub"
    )
    parser.add_argument(
        "--out",
        type=str,
        default="./models/all-MiniLM-L6-v2",
        help="Local directory path to save the model weights"
    )
    args = parser.parse_args()
    
    download_and_save(args.model, args.out)

if __name__ == "__main__":
    main()
