# Computer Vision API — YOLOv10 + GPT-4o Vision

> Production-ready computer vision REST API: object detection, image classification, OCR, and visual Q&A.

![Python](https://img.shields.io/badge/Python-3.11-blue) ![YOLO](https://img.shields.io/badge/YOLOv10-detection-green) ![GPT-4o](https://img.shields.io/badge/GPT--4o-Vision-orange) ![FastAPI](https://img.shields.io/badge/FastAPI-0.111-red)

## Features

- Object detection with YOLOv10 (80+ classes, < 20ms)
- Image classification with EfficientNet-B7 (1000 classes)
- OCR text extraction (Tesseract + PaddleOCR)
- Visual question answering with GPT-4o Vision
- Face detection and anonymization (GDPR-ready)
- Batch image processing with async queue

## Core Implementation

```python
# vision_api.py
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import StreamingResponse
import cv2
import numpy as np
from ultralytics import YOLO
from openai import AsyncOpenAI
from PIL import Image
import base64, io, json

app = FastAPI(title='Computer Vision API', version='2.0.0')
client = AsyncOpenAI()

# Load models at startup
yolo_model = YOLO('yolov10x.pt')  # Auto-download

def image_to_base64(img: np.ndarray) -> str:
    _, buffer = cv2.imencode('.jpg', img)
    return base64.b64encode(buffer).decode()

async def read_image(file: UploadFile) -> np.ndarray:
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    return cv2.imdecode(nparr, cv2.IMREAD_COLOR)

@app.post('/detect')
async def detect_objects(
    file: UploadFile = File(...),
    confidence: float = 0.5,
    draw_boxes: bool = True
):
    img = await read_image(file)
    results = yolo_model(img, conf=confidence)[0]
    detections = []
    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0])
        cls = int(box.cls[0])
        label = results.names[cls]
        detections.append({
            'class': label,
            'confidence': round(conf, 4),
            'bbox': {'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2},
            'area': (x2 - x1) * (y2 - y1)
        })
        if draw_boxes:
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(img, f'{label} {conf:.2f}', (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    response_data = {
        'detections': detections,
        'count': len(detections),
        'image_shape': list(img.shape[:2])
    }
    if draw_boxes:
        _, buffer = cv2.imencode('.jpg', img)
        response_data['annotated_image'] = base64.b64encode(buffer).decode()
    return response_data

@app.post('/visual-qa')
async def visual_question_answering(file: UploadFile = File(...), question: str = ''):
    contents = await file.read()
    b64_image = base64.b64encode(contents).decode()
    response = await client.chat.completions.create(
        model='gpt-4o',
        messages=[{
            'role': 'user',
            'content': [
                {'type': 'image_url', 'image_url': {'url': f'data:image/jpeg;base64,{b64_image}', 'detail': 'high'}},
                {'type': 'text', 'text': question or 'Describe this image in detail.'}
            ]
        }],
        max_tokens=500
    )
    return {'answer': response.choices[0].message.content, 'question': question}

@app.post('/anonymize')
async def anonymize_faces(file: UploadFile = File(...)):
    img = await read_image(file)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)
    for (x, y, w, h) in faces:
        roi = img[y:y+h, x:x+w]
        roi = cv2.GaussianBlur(roi, (99, 99), 30)
        img[y:y+h, x:x+w] = roi
    _, buffer = cv2.imencode('.jpg', img)
    return StreamingResponse(io.BytesIO(buffer), media_type='image/jpeg',
                             headers={'X-Faces-Found': str(len(faces))})
```

## Quick Start

```bash
pip install fastapi uvicorn ultralytics opencv-python openai pillow

export OPENAI_API_KEY='sk-...'
uvicorn vision_api:app --reload --port 8000

# Detect objects
curl -X POST http://localhost:8000/detect -F 'file=@photo.jpg'

# Ask a question about an image
curl -X POST 'http://localhost:8000/visual-qa?question=Count+the+people' -F 'file=@crowd.jpg'
```

## Performance

| Model | Latency | mAP |
|-------|---------|-----|
| YOLOv10-X | ~18ms | 54.4% |
| GPT-4o Vision | ~1.2s | N/A |

---

*Built by [David Ben Adiba](https://www.freelance.de) — Computer Vision Engineer | Available immediately*
