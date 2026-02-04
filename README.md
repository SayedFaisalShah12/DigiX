# 🏮 VisionNet: Chinese Digit Recognition

VisionNet is a high-performance deep learning system designed to recognize handwritten Chinese digits using a Convolutional Neural Network (CNN). This project includes a complete pipeline from training to an interactive web interface.

## 🚀 Features
- **CNN Architecture**: Built with TensorFlow/Keras featuring Batch Normalization and Dropout for robust learning.
- **Data Augmentation**: Integrated `ImageDataGenerator` to improve model generalization.
- **Interactive App**: A premium Streamlit-based web application with:
  - **Drawing Canvas**: Draw Chinese digits directly and get instant predictions.
  - **File Upload**: Test with your own images of Chinese characters.
  - **Confidence Visualization**: Real-time probability chart for all 15 classes.

## 📊 Dataset
The model is trained on the **Chinese MNIST** dataset, which consists of 15,000 images representing 15 distinct characters:
- Digits: 0 (零) to 9 (九)
- Multipliers: 10 (十), 100 (百), 1000 (千), 10000 (万), 100,000,000 (亿)

## 🛠️ Installation

1. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Run the interactive application:
   ```bash
   streamlit run app.py
   ```

## 🏗️ Project Structure
- `app.py`: The Streamlit web application.
- `Chinese_digit_Rcognizer.py`: The main training and evaluation script.
- `best_model.keras`: Saved weights of the best performing model.
- `chineseMNIST.csv`: The raw dataset.
- `training.log`: Logs from the training process.

## 📈 Model Performance
The current model utilizes:
- 3 Convolutional blocks (32, 64, 128 filters)
- Flattening and Dense layers (256 neurons)
- Adam Optimizer with a learning rate of 1e-4

---
*Created as part of the VisionNet project.*
