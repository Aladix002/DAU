# Task 2 — Neural Network Foundations (Keras)
# Setup
import tensorflow as tf                 # deep learning backend
from tensorflow import keras              # Keras high-level API
from tensorflow.keras import layers       # common layers: Dense, Dropout, etc.
tf.random.set_seed(42)                    # reproducibility for weights/init

# 1) Define a simple model
# 2-layer MLP mapping 20-D inputs -> 3 classes
model = keras.Sequential([
    layers.Input(shape=(20,)),           # placeholder for feature vector length 20
    layers.Dense(16, activation="relu"), # hidden layer with ReLU nonlinearity
    layers.Dense(3, activation="softmax")# 3-way classification -> probabilities sum to 1
])

# 2) Compile the model
model.compile(
    optimizer=keras.optimizers.Adam(1e-3),      # adaptive optimizer with lr=0.001
    loss="sparse_categorical_crossentropy",     # integer labels (0..2) -> sparse variant
    metrics=["accuracy"]                         # track accuracy during training/eval
)

# 3) Print model summary
model.summary()                         # print param counts and layer shapes

# 4) Test on random data
import numpy as np                        # create synthetic data to sanity-check pipeline
X = np.random.randn(256, 20).astype("float32")  # 256 samples, each 20-D features
y = np.random.randint(0, 3, size=(256,))        # random integer class labels in [0,3)
history = model.fit(                            # quick overfit/shape sanity-check
    X, y,
    epochs=3,                                   # few epochs just to see training loop
    batch_size=32,                              # typical small batch
    validation_split=0.2                        # hold out 20% for validation
)
