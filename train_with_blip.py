import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from tqdm import tqdm
import collections
import random
import pickle

# Import models
from model import VQAModel # BLIP
from custom_model import VQAModelCustom, Vocabulary # Custom

# Configuration
DATA_DIR = "data"
GENERIC_QUESTIONS = [
    "What is in the image?",
    "What is the main object?",
    "What color is the object?",
    "Is this indoors or outdoors?",
    "Describe the scene."
]
NUM_EPOCHS = 5
BATCH_SIZE = 8
LEARNING_RATE = 0.001
EMBED_SIZE = 256
HIDDEN_SIZE = 256
NUM_LAYERS = 1
MAX_SEQ_LEN = 15
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

class VQADataset(Dataset):
    def __init__(self, data, vocab, answer_vocab, transform=None):
        self.data = data
        self.vocab = vocab
        self.answer_vocab = answer_vocab
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        image = Image.open(item['image_path']).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
            
        # Process question
        tokens = item['question'].lower().replace('?', '').split()
        q_indices = [self.vocab("<SOS>")] + [self.vocab(token) for token in tokens] + [self.vocab("<EOS>")]
        
        # Pad question
        if len(q_indices) < MAX_SEQ_LEN:
            q_indices += [self.vocab("<PAD>")] * (MAX_SEQ_LEN - len(q_indices))
        else:
            q_indices = q_indices[:MAX_SEQ_LEN]
            
        # Process answer
        ans_idx = self.answer_vocab.get(item['answer'], self.answer_vocab.get("<UNK>", 0))
        
        return image, torch.tensor(q_indices), torch.tensor(ans_idx)

def build_vocabs(data):
    question_vocab = Vocabulary()
    answer_counter = collections.Counter()
    
    for item in data:
        tokens = item['question'].lower().replace('?', '').split()
        for token in tokens:
            question_vocab.add_word(token)
        answer_counter[item['answer']] += 1
        
    # Create answer vocab (top 1000 answers or all)
    answer_vocab = {ans: i for i, (ans, _) in enumerate(answer_counter.most_common())}
    # Ensure we handle unknown answers if any (though here we train on what we generated)
    
    return question_vocab, answer_vocab

def main():
    # 1. Generate or Load Data
    DATASET_FILE = "dataset.pkl"
    
    if os.path.exists(DATASET_FILE):
        print(f"--- Loading Data from {DATASET_FILE} ---")
        with open(DATASET_FILE, "rb") as f:
            data = pickle.load(f)
        train_entries = data['train']
        val_entries = data['val']
        print(f"Loaded {len(train_entries)} Training Q&A pairs.")
        print(f"Loaded {len(val_entries)} Validation Q&A pairs.")
    else:
        print("--- Step 1: Generating Data with BLIP ---")
        blip = VQAModel()
        
        all_image_paths = []
        for root, dirs, files in os.walk(DATA_DIR):
            for file in files:
                if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                    all_image_paths.append(os.path.join(root, file))
        
        # Shuffle and Split 80/20
        random.shuffle(all_image_paths)
        split_idx = int(0.8 * len(all_image_paths))
        train_paths = all_image_paths[:split_idx]
        val_paths = all_image_paths[split_idx:]
        
        print(f"Total images: {len(all_image_paths)}")
        print(f"Training on 80% ({len(train_paths)} images)")
        print(f"Validation on 20% ({len(val_paths)} images)")

        # Helper to generate data
        def generate_data(paths, desc="Generating"):
            entries = []
            
            # Folder to label mapping
            label_map = {
                "bike": "bike",
                "cars": "car",
                "cats": "cat",
                "dogs": "dog",
                "flowers": "flower",
                "horses": "horse",
                "human": "person"
            }
            
            for img_path in tqdm(paths, desc=desc):
                try:
                    image = Image.open(img_path).convert('RGB')
                    
                    # Extract folder name
                    folder_name = os.path.basename(os.path.dirname(img_path))
                    ground_truth_label = label_map.get(folder_name, folder_name)
                    
                    for q in GENERIC_QUESTIONS:
                        if q in ["What is in the image?", "What is the main object?"]:
                            ans = ground_truth_label
                        else:
                            ans = blip.answer_question(image, q)
                            
                        entries.append({
                            "image_path": img_path,
                            "question": q,
                            "answer": ans
                        })
                except Exception as e:
                    print(f"Error processing {img_path}: {e}")
            return entries

        print("Generating Training Data...")
        train_entries = generate_data(train_paths, desc="Train Data")
        
        print("Generating Validation Data...")
        val_entries = generate_data(val_paths, desc="Val Data")
                
        # Free up memory
        del blip
        torch.cuda.empty_cache()
        print(f"Generated {len(train_entries)} Training Q&A pairs.")
        print(f"Generated {len(val_entries)} Validation Q&A pairs.")
        
        # Save dataset
        print(f"--- Saving Data to {DATASET_FILE} ---")
        with open(DATASET_FILE, "wb") as f:
            pickle.dump({'train': train_entries, 'val': val_entries}, f)
        print("Dataset saved.")
    
    # 2. Prepare for Training
    print("--- Step 2: Preparing Training Data ---")
    # Build vocab on training data only to avoid leakage
    q_vocab, a_vocab = build_vocabs(train_entries)
    print(f"Question Vocab Size: {len(q_vocab)}")
    print(f"Answer Vocab Size: {len(a_vocab)}")
    
    # Save vocabularies
    with open("vocab.pkl", "wb") as f:
        pickle.dump({'question_vocab': q_vocab, 'answer_vocab': a_vocab}, f)
    print("Vocabularies saved to vocab.pkl")
    
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), 
                             (0.229, 0.224, 0.225))
    ])
    
    train_dataset = VQADataset(train_entries, q_vocab, a_vocab, transform)
    val_dataset = VQADataset(val_entries, q_vocab, a_vocab, transform)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    # 3. Train Custom Model
    print("--- Step 3: Training Custom Model ---")
    model = VQAModelCustom(
        vocab_size=len(q_vocab),
        embed_size=EMBED_SIZE,
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        num_classes=len(a_vocab)
    ).to(DEVICE)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    for epoch in range(NUM_EPOCHS):
        # Training Phase
        model.train()
        train_loss = 0
        for images, questions, answers in tqdm(train_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS} [Train]"):
            images = images.to(DEVICE)
            questions = questions.to(DEVICE)
            answers = answers.to(DEVICE)
            
            outputs = model(images, questions)
            loss = criterion(outputs, answers)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        avg_train_loss = train_loss / len(train_loader)
        
        # Validation Phase
        model.eval()
        val_loss = 0
        correct = 0
        total = 0
        with torch.no_grad():
            for images, questions, answers in tqdm(val_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS} [Val]"):
                images = images.to(DEVICE)
                questions = questions.to(DEVICE)
                answers = answers.to(DEVICE)
                
                outputs = model(images, questions)
                loss = criterion(outputs, answers)
                val_loss += loss.item()
                
                _, predicted = torch.max(outputs.data, 1)
                total += answers.size(0)
                correct += (predicted == answers).sum().item()
        
        avg_val_loss = val_loss / len(val_loader)
        accuracy = 100 * correct / total
        
        print(f"Epoch [{epoch+1}/{NUM_EPOCHS}] | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Val Acc: {accuracy:.2f}%")
        
    print("Training complete.")
    
    # Save model
    torch.save(model.state_dict(), "custom_vqa_model.pth")
    print("Model saved to custom_vqa_model.pth")

if __name__ == "__main__":
    main()
