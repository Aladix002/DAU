# Task 3 — Classification: MNIST (Keras)
# A) MNIST — 0) Setup
import tensorflow as tf                 # TensorFlow/Keras
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import matplotlib.pyplot as plt            # plot training curves
tf.random.set_seed(42)                     # reproducible splits/initialization

# A) MNIST — 1) Load & preprocess
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data() # 28x28 images
x_train = (x_train.astype("float32") / 255.0).reshape(-1, 784)  # scale to [0,1] then flatten -> (N,784)
x_test  = (x_test.astype("float32")  / 255.0).reshape(-1, 784)  # same preprocessing for test set
print(x_train.shape, y_train.shape, x_test.shape, y_test.shape) # sanity-check shapes/labels

# A) MNIST — 2) Define model
mnist_model = keras.Sequential([
    layers.Input(shape=(784,)),               # flattened 28x28 image
    layers.Dense(128, activation="relu"),     # hidden layer for representation
    layers.Dropout(0.2),                      # regularize to reduce overfitting
    layers.Dense(10, activation="softmax")    # 10 classes (digits 0..9)
])

# A) MNIST — 3) Compile
mnist_model.compile(
    optimizer="adam",                         # Adam works well out of the box
    loss="sparse_categorical_crossentropy",   # integer digit labels
    metrics=["accuracy"]                      # track accuracy
)

# A) MNIST — 4) Train
history_mnist = mnist_model.fit(
    x_train, y_train,
    epochs=5,                                 # quick training for demo
    batch_size=128,                           # larger batch speeds up on GPU/TPU
    validation_split=0.1,                     # 10% of train data for validation
    verbose=1                                 # show progress
)

# A) MNIST — 5) Evaluate + Plot
test_loss, test_acc = mnist_model.evaluate(x_test, y_test, verbose=0)  # final test metrics
print(f"MNIST — test loss: {test_loss:.4f} | test acc: {test_acc:.4f}")                # report metrics

# Plot loss over epochs to diagnose under/overfitting
plt.figure()
plt.plot(history_mnist.history["loss"], label="train loss")      # training loss curve
plt.plot(history_mnist.history["val_loss"], label="val loss")    # validation loss curve
plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.legend(); plt.title("MNIST Loss")
plt.show()

# Plot accuracy to see learning progress
plt.figure()
plt.plot(history_mnist.history["accuracy"], label="train acc")        # training accuracy
plt.plot(history_mnist.history["val_accuracy"], label="val acc")      # validation accuracy
plt.xlabel("Epoch"); plt.ylabel("Accuracy"); plt.legend(); plt.title("MNIST Accuracy")
plt.show()

# A) Try with your own letters
# Testing the system in Lab 1 for your own data
from tensorflow.keras.preprocessing import image

def predict_digit_from_file(path):
    img = image.load_img(path, color_mode="grayscale", target_size=(28, 28))
    arr = image.img_to_array(img)               # (28,28,1), values 0..255
    arr = arr.squeeze().astype("float32") / 255.0  # (28,28), 0..1

    # Often MNIST is white digit on black background; many images are opposite.
    # If your digit is black on white, invert:
    if arr.mean() > 0.5:
        arr = 1.0 - arr

    x = arr.reshape(1, 784)
    probs = mnist_model.predict(x, verbose=0)[0]
    return int(np.argmax(probs)), float(np.max(probs)), probs

# my own handwritten digits: numbers/0.png ... numbers/9.png (file name = the true digit)
for d in range(10):
    digit, conf, probs = predict_digit_from_file(f"numbers/{d}.png")
    print(f"{d}.png -> Predicted my digit:", digit, "confidence:", round(conf, 2))
