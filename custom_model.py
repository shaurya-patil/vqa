import torch
import torch.nn as nn
import torchvision.models as models

class Vocabulary:
    def __init__(self):
        self.word2idx = {"<PAD>": 0, "<SOS>": 1, "<EOS>": 2, "<UNK>": 3}
        self.idx2word = {0: "<PAD>", 1: "<SOS>", 2: "<EOS>", 3: "<UNK>"}
        self.idx = 4

    def add_word(self, word):
        if word not in self.word2idx:
            self.word2idx[word] = self.idx
            self.idx2word[self.idx] = word
            self.idx += 1

    def __call__(self, word):
        return self.word2idx.get(word, self.word2idx["<UNK>"])

    def __len__(self):
        return len(self.word2idx)

class ImageEncoder(nn.Module):
    def __init__(self, embed_size):
        super(ImageEncoder, self).__init__()
        # Load pretrained ResNet50
        resnet = models.resnet50(pretrained=True)
        # Remove the last fully connected layer
        modules = list(resnet.children())[:-1]
        self.resnet = nn.Sequential(*modules)
        self.linear = nn.Linear(resnet.fc.in_features, embed_size)
        self.bn = nn.BatchNorm1d(embed_size, momentum=0.01)

    def forward(self, images):
        # Extract features
        with torch.no_grad():
            features = self.resnet(images)
        features = features.reshape(features.size(0), -1)
        features = self.bn(self.linear(features))
        return features

class TextEncoder(nn.Module):
    def __init__(self, vocab_size, embed_size, hidden_size, num_layers):
        super(TextEncoder, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.lstm = nn.LSTM(embed_size, hidden_size, num_layers, batch_first=True)
    
    def forward(self, text):
        embeddings = self.embedding(text)
        _, (hidden, _) = self.lstm(embeddings)
        # Use the hidden state of the last layer
        return hidden[-1]

class VQAModelCustom(nn.Module):
    def __init__(self, vocab_size, embed_size, hidden_size, num_layers, num_classes):
        super(VQAModelCustom, self).__init__()
        self.image_encoder = ImageEncoder(embed_size)
        self.text_encoder = TextEncoder(vocab_size, embed_size, hidden_size, num_layers)
        
        # Fusion and Classifier
        self.classifier = nn.Sequential(
            nn.Linear(embed_size + hidden_size, 1024),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(1024, num_classes)
        )

    def forward(self, images, questions):
        image_features = self.image_encoder(images)
        text_features = self.text_encoder(questions)
        
        # Concatenate features
        combined_features = torch.cat((image_features, text_features), dim=1)
        output = self.classifier(combined_features)
        return output

    def answer_question(self, image, question, q_vocab, a_vocab, device):
        self.eval()
        # Process image
        from torchvision import transforms
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), 
                                 (0.229, 0.224, 0.225))
        ])
        image_tensor = transform(image).unsqueeze(0).to(device)
        
        # Process question
        tokens = question.lower().replace('?', '').split()
        q_indices = [q_vocab("<SOS>")] + [q_vocab(token) for token in tokens] + [q_vocab("<EOS>")]
        
        # Pad
        max_seq_len = 15
        if len(q_indices) < max_seq_len:
            q_indices += [q_vocab("<PAD>")] * (max_seq_len - len(q_indices))
        else:
            q_indices = q_indices[:max_seq_len]
            
        question_tensor = torch.tensor(q_indices).unsqueeze(0).to(device)
        
        with torch.no_grad():
            output = self(image_tensor, question_tensor)
            _, predicted_idx = torch.max(output, 1)
            predicted_idx = predicted_idx.item()
            
        # Decode
        idx2ans = {v: k for k, v in a_vocab.items()}
        return idx2ans.get(predicted_idx, "<UNK>")
