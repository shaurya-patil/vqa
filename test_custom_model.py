import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import pickle
import sys

# Import models
from custom_model import VQAModelCustom, Vocabulary

# Configuration
MODEL_PATH = "custom_vqa_model.pth"
VOCAB_PATH = "vocab.pkl"
EMBED_SIZE = 256
HIDDEN_SIZE = 256
NUM_LAYERS = 1
MAX_SEQ_LEN = 15
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def load_vocab():
    try:
        with open(VOCAB_PATH, "rb") as f:
            data = pickle.load(f)
        return data['question_vocab'], data['answer_vocab']
    except FileNotFoundError:
        print(f"Error: {VOCAB_PATH} not found. Please run train_with_blip.py first.")
        sys.exit(1)

def process_image(image_path):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), 
                             (0.229, 0.224, 0.225))
    ])
    try:
        image = Image.open(image_path).convert('RGB')
        return transform(image).unsqueeze(0).to(DEVICE)
    except Exception as e:
        print(f"Error loading image {image_path}: {e}")
        sys.exit(1)

def process_question(question, vocab):
    tokens = question.lower().replace('?', '').split()
    q_indices = [vocab("<SOS>")] + [vocab(token) for token in tokens] + [vocab("<EOS>")]
    
    if len(q_indices) < MAX_SEQ_LEN:
        q_indices += [vocab("<PAD>")] * (MAX_SEQ_LEN - len(q_indices))
    else:
        q_indices = q_indices[:MAX_SEQ_LEN]
        
    return torch.tensor(q_indices).unsqueeze(0).to(DEVICE)

def main():
    if len(sys.argv) < 2:
        print("Usage: python test_custom_model.py <image_path> [question] [expected_answer]")
        image_path = "test.png" # Default
        question = "What is in the image?"
        expected_answer = None
    else:
        image_path = sys.argv[1]
        question = sys.argv[2] if len(sys.argv) > 2 else "What is in the image?"
        expected_answer = sys.argv[3] if len(sys.argv) > 3 else None

    print(f"Image: {image_path}")
    print(f"Question: {question}")
    if expected_answer:
        print(f"Expected Answer: {expected_answer}")

    # Load Vocab
    q_vocab, a_vocab = load_vocab()
    
    # Load Model
    model = VQAModelCustom(
        vocab_size=len(q_vocab),
        embed_size=EMBED_SIZE,
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        num_classes=len(a_vocab)
    ).to(DEVICE)
    
    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
        model.eval()
    except FileNotFoundError:
        print(f"Error: {MODEL_PATH} not found. Please run train_with_blip.py first.")
        sys.exit(1)
    except RuntimeError as e:
        print(f"Error loading model weights: {e}")
        print("This usually happens if the vocabulary size changed. Please retrain the model.")
        sys.exit(1)

    # Inference
    image_tensor = process_image(image_path)
    question_tensor = process_question(question, q_vocab)
    
    with torch.no_grad():
        output = model(image_tensor, question_tensor)
        
        # Probabilities
        probs = F.softmax(output, dim=1)
        confidence, predicted_idx = torch.max(probs, 1)
        confidence = confidence.item()
        predicted_idx = predicted_idx.item()
        
    # Decode Answer
    idx2ans = {v: k for k, v in a_vocab.items()}
    answer = idx2ans.get(predicted_idx, "<UNK>")
    
    print("-" * 30)
    print(f"Predicted Answer: {answer}")
    print(f"Confidence: {confidence * 100:.2f}%")
    
    # Metrics if expected answer is provided
    if expected_answer:
        target_idx = a_vocab.get(expected_answer)
        if target_idx is not None:
            target_tensor = torch.tensor([target_idx]).to(DEVICE)
            loss = F.cross_entropy(output, target_tensor)
            accuracy = 100.0 if predicted_idx == target_idx else 0.0
            
            print(f"Loss: {loss.item():.4f}")
            print(f"Accuracy: {accuracy:.0f}%")
        else:
            print(f"Warning: Expected answer '{expected_answer}' not in vocabulary. Cannot compute loss/accuracy.")
    print("-" * 30)

if __name__ == "__main__":
    main()
