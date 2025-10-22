import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

print("🚀 Digit Recognizer - CNN Modeli Başlıyor!")
print(f"TensorFlow: {tf.__version__}")

# Data'yı yükle
train_data = pd.read_csv('C:/Users/ASUS/Desktop/digit-recognizer/train.csv')
test_data = pd.read_csv('C:/Users/ASUS/Desktop/digit-recognizer/test.csv')

print(f"Train shape: {train_data.shape}")
print(f"Test shape: {test_data.shape}")

# Data'yı ayır
X = train_data.iloc[:, 1:].values  # Pixel değerleri (784 features)
y = train_data.iloc[:, 0].values   # Label'lar (0-9)

# Normalizasyon (0-255 -> 0-1)
X = X.astype('float32') / 255.0
test_data = test_data.values.astype('float32') / 255.0

# Reshape for CNN (28x28x1)
X = X.reshape(-1, 28, 28, 1)
test_data = test_data.reshape(-1, 28, 28, 1)

print(f"X shape after reshape: {X.shape}")
print(f"Test shape after reshape: {test_data.shape}")

# Train/validation split
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"X_train shape: {X_train.shape}")
print(f"X_val shape: {X_val.shape}")

# CNN Modeli - Dental projenden bildiğin gibi
model = keras.Sequential([
    # İlk Conv Layer
    keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
    keras.layers.MaxPooling2D((2, 2)),
    
    # İkinci Conv Layer  
    keras.layers.Conv2D(64, (3, 3), activation='relu'),
    keras.layers.MaxPooling2D((2, 2)),
    
    # Üçüncü Conv Layer
    keras.layers.Conv2D(64, (3, 3), activation='relu'),
    
    # Dense Layers
    keras.layers.Flatten(),
    keras.layers.Dense(64, activation='relu'),
    keras.layers.Dropout(0.5),
    keras.layers.Dense(10, activation='softmax')
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

model.summary()

# Modeli eğit
print("🎯 Model eğitimi başlıyor...")
history = model.fit(X_train, y_train,
                    epochs=10,
                    batch_size=32,
                    validation_data=(X_val, y_val),
                    verbose=1)

# Validation accuracy
val_loss, val_accuracy = model.evaluate(X_val, y_val, verbose=0)
print(f"✅ Validation Accuracy: {val_accuracy:.4f}")

# Test tahminleri
test_predictions = model.predict(test_data)
test_labels = np.argmax(test_predictions, axis=1)

# Submission dosyası oluştur
submission = pd.DataFrame({
    'ImageId': range(1, len(test_labels) + 1),
    'Label': test_labels
})

submission.to_csv('C:/Users/ASUS/Desktop/digit-recognizer/cnn_submission.csv', index=False)
print("✅ CNN Submission dosyası oluşturuldu: cnn_submission.csv")

# Accuracy grafiği
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.tight_layout()
plt.savefig('C:/Users/ASUS/Desktop/digit-recognizer/training_history.png')
plt.show()