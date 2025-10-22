# 🧠 Elite Digit Recognizer - CNN Model

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.20.0-orange)
![Kaggle](https://img.shields.io/badge/Kaggle-Top_64-20BEFF)
![Accuracy](https://img.shields.io/badge/Accuracy-99.74%25-brightgreen)

Advanced Convolutional Neural Network for handwritten digit recognition achieving **99.74% validation accuracy** on MNIST dataset. Ranked **Top 64** in Kaggle Digit Recognizer competition.

## 🏆 Features

- **99.74% Validation Accuracy**
- Advanced Data Augmentation
- Residual-inspired CNN Architecture  
- Batch Normalization & Dropout
- Test Time Augmentation (TTA)
- Real-time Digit Testing
- Kaggle Competition Ready

## 📊 Model Performance

| Metric | Score |
|--------|-------|
| Validation Accuracy | 99.74% |
| Kaggle Leaderboard | Top 64 (Top 1%) |
| Model Size | 2.36 MB |
| Training Time | ~30 minutes |

## 🛠️ Installation

```bash
# Clone repository
git clone https://github.com/emresulutas/Digit-Recognizer-Elite.git
cd Digit-Recognizer-Elite

# Install dependencies
pip install -r requirements.txt
```

## 🚀 Quick Start

```python
import tensorflow as tf
from PIL import Image
import numpy as np

# Load trained model
model = tf.keras.models.load_model('elite_digit_model.h5')

# Test on custom image
def predict_digit(image_path):
    img = Image.open(image_path).convert('L').resize((28, 28))
    img_array = np.array(img) / 255.0
    img_array = 1.0 - img_array  # Invert for white background
    prediction = model.predict(img_array.reshape(1, 28, 28, 1))
    return np.argmax(prediction), np.max(prediction)

digit, confidence = predict_digit('your_digit.png')
print(f"Predicted: {digit} with {confidence:.2%} confidence")
```

## 📁 Project Structure

```
Digit-Recognizer-Elite/
├── 📁 models/
│   └── elite_digit_model.h5          # Trained CNN model
├── 📁 data/
│   ├── train.csv                     # Training dataset
│   └── test.csv                      # Test dataset
├── 📁 notebooks/
│   ├── elite_training.py             # Model training script
│   └── digit_testing.py              # Testing utilities
├── 📊 ELITE_ANALYSIS.png             # Training analysis
├── 📈 training_history.png           # Accuracy/Loss graphs
├── 📄 requirements.txt               # Dependencies
└── 📄 README.md                      # This file
```

## 🏗️ Model Architecture

```
Model: "sequential"
┌─────────────────────────────────┬────────────────────────┬───────────────┐
│ Layer (type)                    │ Output Shape           │       Param # │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ conv2d (Conv2D)                 │ (None, 28, 28, 32)     │           320 │
│ batch_normalization             │ (None, 28, 28, 32)     │           128 │
│ conv2d_1 (Conv2D)               │ (None, 28, 28, 32)     │         9,248 │
│ max_pooling2d (MaxPooling2D)    │ (None, 14, 14, 32)     │             0 │
│ ...                             │ ...                    │          ...  │
└─────────────────────────────────┴────────────────────────┴───────────────┘
Total params: 619,114 (2.36 MB)
Trainable params: 617,450 (2.36 MB)
```

## 📈 Training Details

- **Optimizer**: Adam (lr=0.001)
- **Loss Function**: Sparse Categorical Crossentropy
- **Batch Size**: 64
- **Epochs**: 50 (Early Stopping)
- **Data Augmentation**: Rotation, Zoom, Shift, Shear
- **Validation Split**: 10%

## 🎯 Usage Examples

### Training New Model
```python
python elite_training.py
```

### Testing on Custom Images
```python
python digit_testing.py --image your_digit.png
```

### Kaggle Submission
```python
python generate_submission.py
```

## 🤝 Contributing

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 👨‍💻 Author

**Emre Sulutas** - [GitHub](https://github.com/emresulutas) - [Kaggle](https://www.kaggle.com/emresulutas)

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Kaggle for the Digit Recognizer competition
- TensorFlow team for the excellent deep learning framework
- MNIST dataset creators
