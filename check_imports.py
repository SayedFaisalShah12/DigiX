
try:
    import pandas as pd
    import numpy as np
    import tensorflow as tf
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.model_selection import train_test_split
    print("All imports successful!")
    print(f"TensorFlow version: {tf.__version__}")
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        print(f"GPUs found: {gpus}")
    else:
        print("No GPU found, using CPU.")
except Exception as e:
    print(f"Import error: {e}")
