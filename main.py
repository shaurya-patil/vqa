from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from model import VQAModel
from custom_model import VQAModelCustom
from PIL import Image
import io
import os

app = FastAPI()

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize model
import pickle
import torch
from custom_model import VQAModelCustom

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

if os.path.exists("custom_vqa_model.pth") and os.path.exists("vocab.pkl"):
    print("Loading Custom VQA Model...")
    with open("vocab.pkl", "rb") as f:
        vocab_data = pickle.load(f)
    q_vocab = vocab_data['question_vocab']
    a_vocab = vocab_data['answer_vocab']
    
    model_custom = VQAModelCustom(
        vocab_size=len(q_vocab),
        embed_size=256,
        hidden_size=256,
        num_layers=1,
        num_classes=len(a_vocab)
    ).to(DEVICE)
    model_custom.load_state_dict(torch.load("custom_vqa_model.pth", map_location=DEVICE))
    
    # Wrapper to match the interface
    class CustomWrapper:
        def __init__(self, model, q_vocab, a_vocab, device):
            self.model = model
            self.q_vocab = q_vocab
            self.a_vocab = a_vocab
            self.device = device
            
        def answer_question(self, image, question):
            return self.model.answer_question(image, question, self.q_vocab, self.a_vocab, self.device)
            
    vqa_model = CustomWrapper(model_custom, q_vocab, a_vocab, DEVICE)
else:
    print("Loading BLIP Model...")
    vqa_model = VQAModel()

@app.get("/")
async def root():
    return {"message": "VQA API is running"}

@app.post("/ask")
async def ask_question(image: UploadFile = File(...), question: str = Form(...)):
    try:
        contents = await image.read()
        img = Image.open(io.BytesIO(contents)).convert("RGB")
        answer = vqa_model.answer_question(img, question)
        return {"answer": answer}
    except Exception as e:
        return {"error": str(e)}
