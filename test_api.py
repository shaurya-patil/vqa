import requests
from PIL import Image
import io

# Create a dummy image
img = Image.new('RGB', (100, 100), color = 'red')
img_byte_arr = io.BytesIO()
img.save(img_byte_arr, format='PNG')
img_byte_arr = img_byte_arr.getvalue()

url = "http://127.0.0.1:8000/ask"
files = {'image': ('test.png', img_byte_arr, 'image/png')}
data = {'question': 'What color is the image?'}

try:
    response = requests.post(url, files=files, data=data)
    if response.status_code == 200:
        print("Success:", response.json())
    else:
        print("Failed:", response.status_code, response.text)
except Exception as e:
    print("Error:", e)
