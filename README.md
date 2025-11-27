import tensorflow as tf
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv2D, Flatten, MaxPooling2D
import matplotlib.pyplot as plt

# ----------------------------
# 1. Load Dataset
# ----------------------------
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# Reshape for CNN
x_train = x_train.reshape(-1, 28, 28, 1) / 255.0
x_test = x_test.reshape(-1, 28, 28, 1) / 255.0

# ----------------------------
# 2. Build CNN Model
# ----------------------------
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(28, 28, 1)),
    MaxPooling2D((2,2)),
    
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D((2,2)),
    
    Flatten(),
    Dense(128, activation='relu'),
    Dense(10, activation='softmax')
])

model.compile(optimizer="adam",
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])

model.summary()

# ----------------------------
# 3. Train
# ----------------------------
model.fit(x_train, y_train, epochs=5, validation_split=0.1)

# ----------------------------
# 4. Evaluate
# ----------------------------
model.evaluate(x_test, y_test)

# ----------------------------
# 5. Predict single digit
# ----------------------------
import numpy as np

def predict_digit(img):
    img = img.reshape(1, 28, 28, 1)
    img = img / 255.0
    pred = model.predict(img)
    return np.argmax(pred)

# ----------------------------
# 6. Show prediction example
# ----------------------------
plt.imshow(x_test[0].reshape(28,28), cmap='gray')
plt.title("Predicted Digit: " + str(predict_digit(x_test[0])))
plt.show()
