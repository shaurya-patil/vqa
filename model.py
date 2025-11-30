from transformers import BlipProcessor, BlipForQuestionAnswering
from PIL import Image
import torch

class VQAModel:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading model on {self.device}...")
        self.processor = BlipProcessor.from_pretrained("Salesforce/blip-vqa-base")
        self.model = BlipForQuestionAnswering.from_pretrained("Salesforce/blip-vqa-base").to(self.device)
        print("Model loaded successfully.")

    def answer_question(self, image: Image.Image, question: str):
        inputs = self.processor(image, question, return_tensors="pt").to(self.device)
        out = self.model.generate(**inputs)
        answer = self.processor.decode(out[0], skip_special_tokens=True)
        return answer
if __name__ == "__main__":
    model = VQAModel()
    image = Image.open("test.png")
    question = "What is in the image?"
    answer = model.answer_question(image, question)
    print(answer)