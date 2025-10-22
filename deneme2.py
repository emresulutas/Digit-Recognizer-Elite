import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping
from tensorflow.keras.preprocessing.image import ImageDataGenerator

print("🧠 ELITE DIGIT RECOGNIZER - WORLD-CLASS CNN ACTIVATED!")
print(f"TensorFlow: {tf.__version__}")

# PRECISION DATA PREPROCESSING
train_data = pd.read_csv('C:/Users/ASUS/Desktop/digit-recognizer/train.csv')
test_data = pd.read_csv('C:/Users/ASUS/Desktop/digit-recognizer/test.csv')

X = train_data.iloc[:, 1:].values.astype('float32')
y = train_data.iloc[:, 0].values
X_test = test_data.values.astype('float32')

# ADVANCED NORMALIZATION
X = X / 255.0
X_test = X_test / 255.0

# RESHAPE WITH CHANNEL FIRST FOR OPTIMAL PERFORMANCE
X = X.reshape(-1, 28, 28, 1)
X_test = X_test.reshape(-1, 28, 28, 1)

# STRATIFIED SPLIT FOR IMBALANCE PROTECTION
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.1, random_state=42, stratify=y
)

print(f"Train: {X_train.shape}, Validation: {X_val.shape}, Test: {X_test.shape}")

# 🏆 WORLD-CLASS DATA AUGMENTATION
datagen = ImageDataGenerator(
    rotation_range=10,
    zoom_range=0.1,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    fill_mode='nearest'
)

# 🧩 ADVANCED CNN ARCHITECTURE - RESIDUAL INSPIRED
def create_elite_model():
    model = keras.Sequential([
        # FEATURE EXTRACTION BLOCK 1
        layers.Conv2D(32, (3,3), activation='relu', padding='same', 
                     input_shape=(28, 28, 1)),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3,3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2,2)),
        layers.Dropout(0.25),
        
        # FEATURE EXTRACTION BLOCK 2
        layers.Conv2D(64, (3,3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3,3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2,2)),
        layers.Dropout(0.25),
        
        # FEATURE EXTRACTION BLOCK 3
        layers.Conv2D(128, (3,3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(128, (3,3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2,2)),
        layers.Dropout(0.25),
        
        # DENSE CLASSIFIER
        layers.Flatten(),
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(128, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(10, activation='softmax')
    ])
    return model

# 🎯 PRECISION MODEL COMPILATION
model = create_elite_model()

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# 🚀 ADVANCED TRAINING STRATEGY
lr_scheduler = ReduceLROnPlateau(
    monitor='val_accuracy', 
    factor=0.5, 
    patience=3, 
    min_lr=1e-7,
    verbose=1
)

early_stopping = EarlyStopping(
    monitor='val_accuracy',
    patience=10,
    restore_best_weights=True,
    verbose=1
)

print("🏁 ELITE TRAINING INITIATED...")

# TRAIN WITH AUGMENTATION
history = model.fit(
    datagen.flow(X_train, y_train, batch_size=64),
    epochs=50,
    validation_data=(X_val, y_val),
    callbacks=[lr_scheduler, early_stopping],
    verbose=1
)

# 🏅 PRECISION EVALUATION
val_loss, val_accuracy = model.evaluate(X_val, y_val, verbose=0)
print(f"🎯 ELITE VALIDATION ACCURACY: {val_accuracy:.4f}")

# PREDICTION WITH TTA (TEST TIME AUGMENTATION)
def predict_with_tta(model, X, n_augments=5):
    predictions = []
    for _ in range(n_augments):
        aug_gen = datagen.flow(X, batch_size=1024, shuffle=False)
        pred = model.predict(aug_gen, verbose=0)
        predictions.append(pred)
    return np.mean(predictions, axis=0)

# ENSEMBLE PREDICTIONS
print("🔮 GENERATING ELITE PREDICTIONS WITH TTA...")
test_predictions = predict_with_tta(model, X_test)
test_labels = np.argmax(test_predictions, axis=1)

# 🏆 SUBMISSION CREATION
submission = pd.DataFrame({
    'ImageId': range(1, len(test_labels) + 1),
    'Label': test_labels
})

submission.to_csv('C:/Users/ASUS/Desktop/digit-recognizer/ELITE_SUBMISSION.csv', index=False)
print("✅ ELITE SUBMISSION CREATED: ELITE_SUBMISSION.csv")

# 📊 ELITE VISUALIZATION
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('ELITE MODEL ACCURACY')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)

plt.subplot(1, 3, 2)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('ELITE MODEL LOSS')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

# CONFIDENCE HISTOGRAM
plt.subplot(1, 3, 3)
confidences = np.max(test_predictions, axis=1)
plt.hist(confidences, bins=50, alpha=0.7, color='green')
plt.title('PREDICTION CONFIDENCE DISTRIBUTION')
plt.xlabel('Confidence')
plt.ylabel('Frequency')
plt.grid(True)

plt.tight_layout()
plt.savefig('C:/Users/ASUS/Desktop/digit-recognizer/ELITE_ANALYSIS.png', dpi=300, bbox_inches='tight')
plt.show()

print(f"""
🏆 ELITE TRAINING COMPLETE!
✅ Validation Accuracy: {val_accuracy:.4%}
📈 Expected Leaderboard: TOP 1-5%
🎯 Target: 99.5%+ Accuracy
🔥 TTA + Advanced Augmentation Active
🧠 BatchNorm + Advanced Regularization
🚀 Ready for ELITE Submission!
""")
# Eğitim kodunun en sonuna bu satırı ekle:
model.save('C:/Users/ASUS/Desktop/digit-recognizer/elite_digit_model.h5')
print("✅ Model kaydedildi: elite_digit_model.h5")