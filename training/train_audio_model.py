import os
import numpy as np
import cv2
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split

IMG_SIZE = 128

# ================= LOAD DATA =================
def load_data(folder):
    data = []
    labels = []

    for label, category in enumerate(["real", "fake"]):
        path = os.path.join(folder, category)

        if not os.path.exists(path):
            print(f"❌ Missing folder: {path}")
            continue

        for file in os.listdir(path):
            img_path = os.path.join(path, file)
            img = cv2.imread(img_path)

            if img is None:
                continue

            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            data.append(img)
            labels.append(label)

    if len(data) == 0:
        raise ValueError("❌ No data found! Add spectrogram images first.")

    return np.array(data)/255.0, to_categorical(labels, 2)


# ================= LOAD =================
print("📂 Loading dataset...")
X, y = load_data("dataset/audio")

print(f"✅ Loaded {len(X)} samples")

# ================= SPLIT =================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ================= MODEL =================
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(128,128,3)),
    MaxPooling2D(2,2),

    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Flatten(),
    Dense(128, activation='relu'),
    Dense(2, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# ================= TRAIN =================
print("🚀 Training started...")
model.fit(
    X_train, y_train,
    epochs=10,
    batch_size=16,
    validation_data=(X_test, y_test)
)

# ================= SAVE =================
os.makedirs("models", exist_ok=True)
model.save("models/audio_model.h5")

print("✅ Model saved at models/audio_model.h5")