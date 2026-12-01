# Task 3 — Classification: IMDb (Keras)
# B) IMDb — 1) Load & preprocess
from tensorflow.keras.preprocessing.sequence import pad_sequences  # sequence padding util
from tensorflow import keras
num_words = 10_000                      # limit vocabulary to most frequent 10k words
maxlen = 200                            # fixed-length sequences for batching
(X_train, y_train), (X_test, y_test) = keras.datasets.imdb.load_data(num_words=num_words)  # load tokenized reviews
X_train = pad_sequences(X_train, maxlen=maxlen, truncating="post", padding="post")  # pad/cut to maxlen
X_test  = pad_sequences(X_test,  maxlen=maxlen, truncating="post", padding="post")  # same for test
print(X_train.shape, X_test.shape)      # both -> (25000, 200)

# B) IMDb — 2) Define model
imdb_model = keras.Sequential([
    keras.layers.Embedding(input_dim=num_words, output_dim=64, input_length=maxlen),  # word embeddings
    keras.layers.GlobalAveragePooling1D(),                                            # average embeddings across tokens
    keras.layers.Dense(64, activation="relu"),                                        # hidden layer
    keras.layers.Dropout(0.2),                                                        # regularization
    keras.layers.Dense(1, activation="sigmoid")                                       # binary sentiment -> probability
])

# B) IMDb — 3) Compile
imdb_model.compile(
    optimizer="adam",                    # default Adam
    loss="binary_crossentropy",          # binary labels (0/1)
    metrics=["accuracy"]                 # accuracy for readability
)

# B) IMDb — 4) Train
history_imdb = imdb_model.fit(
    X_train, y_train,
    epochs=6,                           # a few epochs for demo
    batch_size=512,                     # bigger batch for speed on accelerators
    validation_split=0.2,               # hold-out validation
    verbose=1                           # progress bar
)

# B) IMDb — 5) Evaluate + Plot
loss, acc = imdb_model.evaluate(X_test, y_test, verbose=0) # test set metrics
print(f"IMDb — test loss: {loss:.4f} | test acc: {acc:.4f}")                # report

# Plot loss curves to inspect bias/variance
import matplotlib.pyplot as plt
plt.figure()
plt.plot(history_imdb.history["loss"], label="train loss")
plt.plot(history_imdb.history["val_loss"], label="val loss")
plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.legend(); plt.title("IMDb Loss")
plt.show()

# Plot accuracy curves to see performance trend
plt.figure()
plt.plot(history_imdb.history["accuracy"], label="train acc")
plt.plot(history_imdb.history["val_accuracy"], label="val acc")
plt.xlabel("Epoch"); plt.ylabel("Accuracy"); plt.legend(); plt.title("IMDb Accuracy")
plt.show()

# B) Try with your own reviews
# Testing the system in Lab 1 for your own data
import re
from tensorflow import keras
from tensorflow.keras.preprocessing.sequence import pad_sequences
import numpy as np

word_index = keras.datasets.imdb.get_word_index()
# Keras reserves indices: 0 (pad), 1 (start), 2 (oov/unknown). Actual words are offset by 3.
INDEX_FROM = 3

def encode_review(text, num_words=10_000, maxlen=200):
    tokens = re.findall(r"[a-z']+", text.lower())
    seq = [1]  # start token
    for w in tokens:
        idx = word_index.get(w, 2) + INDEX_FROM if w in word_index else 2
        if idx >= num_words:
            idx = 2
        seq.append(idx)
    return pad_sequences([seq], maxlen=maxlen, truncating="post", padding="post")

def predict_sentiment(text):
    x = encode_review(text, num_words=num_words, maxlen=maxlen)
    p = float(imdb_model.predict(x, verbose=0)[0,0])
    label = "positive" if p >= 0.5 else "negative"
    return label, p

print("Prediction 1: ")
print(predict_sentiment("Bad movie."))
print("Prediction 2: ")
print(predict_sentiment("Boring, predictable, and way too long."))
print("Prediction 3: ")
print(predict_sentiment("I loved this film, the acting was brilliant and the story was beautiful."))
print("Prediction 4: ")
print(predict_sentiment("The worst movie I have ever seen, terrible acting and an awful script."))
