import torch
import torch.nn as nn
import torch.optim as optim
from custom_model import VQAModelCustom

# Hyperparameters
VOCAB_SIZE = 1000
EMBED_SIZE = 256
HIDDEN_SIZE = 256
NUM_LAYERS = 1
NUM_CLASSES = 100 # Number of possible answers
LEARNING_RATE = 0.001
BATCH_SIZE = 4
NUM_EPOCHS = 2

def train():
    # Initialize model
    model = VQAModelCustom(VOCAB_SIZE, EMBED_SIZE, HIDDEN_SIZE, NUM_LAYERS, NUM_CLASSES)
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # Dummy data
    # Images: Batch x Channels x Height x Width
    dummy_images = torch.randn(BATCH_SIZE, 3, 224, 224)
    # Questions: Batch x Sequence Length (indices)
    dummy_questions = torch.randint(0, VOCAB_SIZE, (BATCH_SIZE, 10))
    # Answers: Batch (indices)
    dummy_answers = torch.randint(0, NUM_CLASSES, (BATCH_SIZE,))
    
    print("Starting dummy training...")
    model.train()
    
    for epoch in range(NUM_EPOCHS):
        # Forward pass
        outputs = model(dummy_images, dummy_questions)
        loss = criterion(outputs, dummy_answers)
        
        # Backward and optimize
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        print(f"Epoch [{epoch+1}/{NUM_EPOCHS}], Loss: {loss.item():.4f}")
        
    print("Training complete (Dummy run).")

if __name__ == "__main__":
    train()
