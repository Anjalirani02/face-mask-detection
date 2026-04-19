# Face Mask Detection Project

A real-time face mask detection system using Python, OpenCV, and Deep Learning.

## 📋 Description
This project detects whether people are wearing face masks or not in real-time using computer vision and neural networks.

## 🚀 Features
- Real-time face detection
- Face mask classification (With Mask / Without Mask)
- High accuracy detection
- Works with webcam or image input

## 📁 Project Structure
```
face-mask-detection/
│
├── dataset/
│   ├── with_mask/
│   └── without_mask/
│
├── face_detector
│
├── detect_mask_image.py
├── detect_mask_video.py
├── train_mask_detector.py
├── requirements.txt
└── README.md
```

## 💻 Technologies Used
- Python 3.x
- OpenCV
- TensorFlow/Keras
- NumPy

## 🔧 Installation

### Prerequisites
- Python 3.7 or higher
- pip (Python package manager)

### Steps
1. Clone the repository:
```bash
git clone https://github.com/anjaliranipath02/face-mask-detection.git
cd face-mask-detection
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## 📊 Usage

### For Image:
```bash
python detect_mask_image.py --image path/to/image.jpg
```

### For Video/Webcam:
```bash
python detect_mask_video.py
```

## 📈 Model Accuracy
- Training Accuracy: 98%+
- Testing Accuracy: 95%+

## 📝 Dataset
- With Mask: 1,155 images
- Without Mask: 1,140 images

## 🎯 Results
The model successfully detects face masks in:
- ✅ Real-time video
- ✅ Static images
- ✅ Multiple faces simultaneously

##  Acknowledgments
- OpenCV community
- TensorFlow/Keras documentation
- Dataset sources

** `requirements.txt`
opencv-python==4.5.3.56
tensorflow==2.6.0
keras==2.4.3
numpy==1.19.3
imutils==0.5.4
scikit-learn==0.24.2
matplotlib==3.3.4