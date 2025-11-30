const dropZone = document.getElementById('drop-zone');
const fileInput = document.getElementById('file-input');
const preview = document.getElementById('preview');
const uploadPlaceholder = document.getElementById('upload-placeholder');
const askBtn = document.getElementById('ask-btn');
const questionInput = document.getElementById('question-input');
const resultArea = document.getElementById('result-area');
const answerText = document.getElementById('answer-text');
const loadingIndicator = document.getElementById('loading-indicator');

let selectedFile = null;

// Drag & Drop handlers
dropZone.addEventListener('click', () => fileInput.click());

dropZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropZone.classList.add('dragover');
});

dropZone.addEventListener('dragleave', () => {
    dropZone.classList.remove('dragover');
});

dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropZone.classList.remove('dragover');
    if (e.dataTransfer.files.length) {
        handleFile(e.dataTransfer.files[0]);
    }
});

fileInput.addEventListener('change', (e) => {
    if (e.target.files.length) {
        handleFile(e.target.files[0]);
    }
});

function handleFile(file) {
    if (!file.type.startsWith('image/')) {
        alert('Please upload an image file.');
        return;
    }
    selectedFile = file;
    const reader = new FileReader();
    reader.onload = (e) => {
        preview.src = e.target.result;
        preview.style.display = 'block';
        uploadPlaceholder.style.display = 'none';
    };
    reader.readAsDataURL(file);
    resultArea.style.display = 'none';
}

askBtn.addEventListener('click', async () => {
    const question = questionInput.value.trim();
    
    if (!selectedFile) {
        alert('Please upload an image first.');
        return;
    }
    if (!question) {
        alert('Please enter a question.');
        return;
    }

    // UI Loading State
    askBtn.disabled = true;
    loadingIndicator.style.display = 'block';
    resultArea.style.display = 'none';

    const formData = new FormData();
    formData.append('image', selectedFile);
    formData.append('question', question);

    try {
        const response = await fetch('http://127.0.0.1:8000/ask', {
            method: 'POST',
            body: formData
        });

        const data = await response.json();

        if (data.error) {
            throw new Error(data.error);
        }

        answerText.textContent = data.answer;
        resultArea.style.display = 'block';
    } catch (error) {
        console.error('Error:', error);
        alert('Failed to get an answer. Please try again.');
    } finally {
        askBtn.disabled = false;
        loadingIndicator.style.display = 'none';
    }
});
