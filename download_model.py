import os
import sys

def download_model():
    print("Initializing sentence-transformers download...")
    model_name = 'all-MiniLM-L6-v2'
    target_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models', model_name)
    
    # Check if model already exists locally
    if os.path.exists(target_dir) and any(f for f in os.listdir(target_dir) if f.endswith(('.bin', '.safetensors', '.json'))):
        print(f"Model '{model_name}' is already downloaded and present at: {target_dir}")
        print("No download required.")
        return

    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        print("Error: sentence-transformers is not installed. Please run 'pip install -r requirements.txt' first.")
        sys.exit(1)
        
    print(f"Downloading model '{model_name}' and saving directly to: {target_dir}...")
    os.makedirs(os.path.dirname(target_dir), exist_ok=True)
    
    # Download from HuggingFace and save locally
    model = SentenceTransformer(model_name)
    model.save(target_dir)
    print("Model downloaded and packaged successfully offline.")

if __name__ == "__main__":
    download_model()
