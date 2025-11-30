# Visual Question Answering (VQA) Project

A powerful multimodal AI application that answers natural language questions about images. Built with **FastAPI** and **Hugging Face Transformers** (BLIP model).

## 🚀 Features
- **State-of-the-Art VQA**: Uses the Salesforce BLIP model for high-accuracy image understanding.
- **Modern UI**: Clean, dark-themed interface with drag-and-drop support.
- **Real-time Inference**: Fast processing on CPU/GPU.
- **REST API**: Fully functional FastAPI backend.

## 🛠️ Installation

1. **Clone the repository** (or navigate to the project folder):
   ```bash
   cd c:/Users/shaur/OneDrive/Desktop/DL_Projects/vqa
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
   *Note: This requires PyTorch. If you have a GPU, ensure you install the CUDA version of PyTorch.*

## 🏃‍♂️ Usage

### 1. Start the Backend Server
Run the FastAPI server using uvicorn:
```bash
uvicorn main:app --reload
```
*The first run will download the model weights (~1GB). Wait for the "Application startup complete" message.*

### 2. Launch the Frontend
Simply open the `index.html` file in your web browser:
- Double-click `index.html` in File Explorer.
- OR serve it locally if preferred.

### 3. Ask Questions!
1. Drag & drop an image onto the upload area.
2. Type a question (e.g., "What is the person holding?").
3. Click **Ask Question** to get the AI's response.

## 🧪 Testing
You can run the standalone model test script:
```bash
python model.py
```
Or test the API endpoint programmatically:
```bash
python test_api.py
```

## 🧠 Custom Model (ResNet50 + LSTM)
I have also implemented a custom VQA model from scratch for educational purposes and specific domain adaptation.

### Architecture
- **Image Encoder**: ResNet50 (pretrained on ImageNet) to extract visual features.
- **Text Encoder**: LSTM (Long Short-Term Memory) to process question sequences.
- **Fusion**: Concatenation of image and text features followed by fully connected layers.

### 🏋️‍♂️ Training with BLIP-Generated Data
You can train this custom model using your own images! The system uses the pre-trained BLIP model as a "teacher" to generate ground truth answers for your local dataset.

1. **Prepare Data**: Place your images in the `data/` folder (organized by category subfolders like `cars/`, `dogs/`, etc.).
2. **Run Training Script**:
   ```bash
   python train_with_blip.py
   ```
   - This script generates Q&A pairs (using folder names as labels for "What is in the image?").
   - It saves the dataset to `dataset.pkl` and vocabularies to `vocab.pkl`.
   - It trains the custom model and saves weights to `custom_vqa_model.pth`.

### 🧪 Testing Custom Model
To test the custom model and view metrics (Confidence, Loss, Accuracy):

```bash
python test_custom_model.py <image_path> "<question>" "<expected_answer>"
```

**Example:**
```bash
python test_custom_model.py test.png "What is in the image?" "car"
```

**Output:**
```
Predicted Answer: car
Confidence: 81.70%
Loss: 0.2022
Accuracy: 100%
```

## 🏗️ Tech Stack
- **Backend**: Python, FastAPI, Uvicorn
- **AI Models**: 
    - **BLIP**: `Salesforce/blip-vqa-base` (Hugging Face)
    - **Custom**: ResNet50 + LSTM (PyTorch)
- **Frontend**: HTML5, CSS3, Vanilla JavaScript

