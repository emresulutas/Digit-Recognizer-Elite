import numpy as np
import tensorflow as tf
from tensorflow import keras
from PIL import Image
import matplotlib.pyplot as plt
import cv2

print("🚀 OPTIMAL RAKAM TESPİTİ")
print(f"TensorFlow: {tf.__version__}")

def load_model():
    return keras.models.load_model('C:/Users/ASUS/Desktop/digit-recognizer/elite_digit_model.h5')

def detect_digits(image_path):
    # Görseli yükle
    img = np.array(Image.open(image_path).convert('L'))
    
    # Threshold
    _, thresh = cv2.threshold(img, 128, 255, cv2.THRESH_BINARY_INV)
    
    # Konturları bul
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Rakamları filtrele ve sırala
    digits = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)
        
        # Gerçek rakamları seç (gürültüyü ele)
        if area > 500 and w > 20 and h > 30:
            # Rakamı işle
            digit_img = img[y:y+h, x:x+w]
            digit_img = cv2.resize(digit_img, (20, 20))
            
            # 28x28 canvas
            canvas = np.ones((28, 28), dtype=np.uint8) * 255
            canvas[4:24, 4:24] = digit_img
            canvas = 255 - canvas  # Beyaz zemin, siyah rakam
            
            digits.append({
                'image': canvas,
                'bbox': (x, y, w, h),
                'pos_x': x
            })
    
    # Soldan sağa sırala
    digits.sort(key=lambda x: x['pos_x'])
    return digits, img

def predict_digits(model, digits):
    predictions = []
    for i, digit in enumerate(digits):
        img_norm = digit['image'].astype('float32') / 255.0
        pred = model.predict(img_norm.reshape(1, 28, 28, 1), verbose=0)
        digit_num = np.argmax(pred)
        confidence = np.max(pred)
        
        predictions.append({
            'digit': digit_num,
            'confidence': confidence,
            'image': digit['image'],
            'bbox': digit['bbox']
        })
        
        print(f"🔢 Rakam {i+1}: {digit_num} (%{confidence*100:.1f})")
    
    return predictions

def show_results(original_img, predictions):
    plt.figure(figsize=(15, 5))
    
    # Orijinal görsel
    plt.subplot(1, 2, 1)
    result_img = cv2.cvtColor(original_img, cv2.COLOR_GRAY2BGR)
    
    for i, pred in enumerate(predictions):
        x, y, w, h = pred['bbox']
        cv2.rectangle(result_img, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(result_img, f'{pred["digit"]}', (x, y-10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    
    plt.imshow(result_img)
    plt.title('Tespit Edilen Rakamlar')
    plt.axis('off')
    
    # Rakamlar
    plt.subplot(1, 2, 2)
    for i, pred in enumerate(predictions):
        plt.subplot(2, len(predictions), i + 1)
        plt.imshow(pred['image'], cmap='gray')
        plt.title(f'{pred["digit"]} (%{pred["confidence"]*100:.1f})')
        plt.axis('off')
    
    plt.tight_layout()
    plt.show()

# ANA KOD
model = load_model()
print("✅ Model yüklendi")

digits, original_img = detect_digits('C:/Users/ASUS/Desktop/digit-recognizer/Ekran görüntüsü 2025-10-21 231014.png')
print(f"🎯 {len(digits)} rakam bulundu")

predictions = predict_digits(model, digits)

# SONUÇ
detected = ''.join([str(p['digit']) for p in predictions])
print(f"\n🏆 SONUÇ: {detected}")

show_results(original_img, predictions)