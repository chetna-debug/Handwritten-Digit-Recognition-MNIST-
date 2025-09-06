import os
import numpy as np
import cv2
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, Flatten

# ---------------------------
# A) Train (or load) MNIST model
# ---------------------------

MODEL_PATH = "mnist_ffnn.h5"

def get_or_train_model():
    if os.path.exists(MODEL_PATH):
        print(f"Loading existing model from {MODEL_PATH} ...")
        return load_model(MODEL_PATH)

    print("Training new model...")
    (x_train, y_train), (x_test, y_test) = mnist.load_data()
    x_train = x_train.astype("float32") / 255.0
    x_test  = x_test.astype("float32") / 255.0

    model = Sequential([
        Flatten(input_shape=(28, 28)),
        Dense(128, activation='relu'),
        Dense(10, activation='softmax')
    ])

    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

    model.fit(x_train, y_train, epochs=5, batch_size=32, verbose=2)
    model.save(MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")
    return model

model = get_or_train_model()

# ---------------------------
# B) Robust MNIST-style preprocessing for custom image
# ---------------------------

def preprocess_to_mnist(img_path, debug=False):
    """
    Reads an image from img_path and returns a (28,28) float32 array in [0,1]
    with a white digit on black background, centered and padded like MNIST.
    """
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(f"Could not load image: {img_path}")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Reduce noise, then two Otsu thresholds: normal and inverted
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, bin_norm = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, bin_inv  = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Choose the polarity where the white area is smaller (digit should be smaller than background)
    white_norm = np.count_nonzero(bin_norm == 255)
    white_inv  = np.count_nonzero(bin_inv == 255)
    bin_img = bin_norm if white_norm < white_inv else bin_inv  # ensure white digit on black

    # Find largest contour (assume it's the digit)
    contours, _ = cv2.findContours(bin_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        # Fallback: just resize the thresholded image
        digit = cv2.resize(bin_img, (28, 28), interpolation=cv2.INTER_AREA)
        pre28 = digit.astype("float32") / 255.0
        return pre28

    cnt = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(cnt)
    digit = bin_img[y:y+h, x:x+w]

    # Keep aspect ratio: resize longest side to 20
    H, W = digit.shape
    if H > W:
        new_h = 20
        new_w = max(1, int(round(W * (20.0 / H))))
    else:
        new_w = 20
        new_h = max(1, int(round(H * (20.0 / W))))
    digit = cv2.resize(digit, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # Pad to 28x28
    pad_top    = (28 - new_h) // 2
    pad_bottom = 28 - new_h - pad_top
    pad_left   = (28 - new_w) // 2
    pad_right  = 28 - new_w - pad_left
    canvas = cv2.copyMakeBorder(digit, pad_top, pad_bottom, pad_left, pad_right,
                                borderType=cv2.BORDER_CONSTANT, value=0)

    # Center by centroid (center of mass of white pixels) to (14,14)
    ys, xs = np.nonzero(canvas)  # white pixels (255)
    if xs.size > 0 and ys.size > 0:
        cx = xs.mean()
        cy = ys.mean()
        shift_x = 14 - cx
        shift_y = 14 - cy
        M = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
        canvas = cv2.warpAffine(canvas, M, (28, 28),
                                flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    # Normalize to 0-1 float32 (white digit on black)
    pre28 = canvas.astype("float32") / 255.0

    if debug:
        plt.figure(figsize=(9, 3))
        plt.subplot(1, 3, 1); plt.imshow(gray, cmap='gray');   plt.title("Grayscale"); plt.axis('off')
        plt.subplot(1, 3, 2); plt.imshow(bin_img, cmap='gray'); plt.title("Binary (digit white)"); plt.axis('off')
        plt.subplot(1, 3, 3); plt.imshow(pre28, cmap='gray');   plt.title("Final 28×28"); plt.axis('off')
        plt.show()

    return pre28

# ---------------------------
# C) Predict on your image
# ---------------------------

# Change this to your file path
IMAGE_PATH = "/content/unnamed (3).jpg"

try:
    img28 = preprocess_to_mnist(IMAGE_PATH, debug=True)  # set debug=False to skip plots
    # Shape: (1, 28, 28) to match model input
    sample = img28.reshape(1, 28, 28)
    probs = model.predict(sample, verbose=0)
    pred  = int(np.argmax(probs, axis=1)[0])

    print(f"Predicted Digit: {pred}")
    # Optional: visualize final input the model actually sees
    plt.imshow(sample.reshape(28, 28), cmap='gray')
    plt.title(f"Predicted: {pred}")
    plt.axis('off')
    plt.show()
except FileNotFoundError as e:
    print(e)
