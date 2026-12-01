# test_ml.py — print versions
import sys
import numpy as np
import matplotlib
import sklearn
import tensorflow as tf
import torch

print("Python:", sys.version)
print("NumPy:", np.__version__)
print("Matplotlib:", matplotlib.__version__)
print("scikit-learn:", sklearn.__version__)
print("TensorFlow:", tf.__version__)
print("PyTorch:", torch.__version__)

# GPU check (from the Colab test)
print("TF GPUs:", tf.config.list_physical_devices('GPU'))
print("Torch CUDA:", torch.cuda.is_available())
