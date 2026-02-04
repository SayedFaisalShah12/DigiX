import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from streamlit_drawable_canvas import st_canvas
import cv2

# Set page configuration
st.set_page_config(
    page_title="VisionNet: Chinese Digit Recognizer",
    page_icon="🏮",
    layout="wide"
)

# Custom CSS for Premium Look
st.markdown("""
    <style>
    .main {
        background-color: #0e1117;
        color: #ffffff;
    }
    .stButton>button {
        width: 100%;
        border-radius: 10px;
        height: 3em;
        background-color: #ff4b4b;
        color: white;
        font-weight: bold;
        transition: 0.3s;
    }
    .stButton>button:hover {
        background-color: #ff3333;
        box-shadow: 0 4px 15px rgba(255, 75, 75, 0.4);
    }
    .prediction-box {
        padding: 20px;
        border-radius: 15px;
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        text-align: center;
        margin-top: 20px;
    }
    .char-display {
        font-size: 80px;
        color: #ff4b4b;
        margin: 10px 0;
    }
    .custom-header {
        text-align: center;
        padding: 30px;
        background: linear-gradient(90deg, #ff4b4b 0%, #4b4bff 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-family: 'Outfit', sans-serif;
    }
    </style>
    """, unsafe_allow_html=True)

# Cache model loading
@st.cache_resource
def load_model():
    try:
        model = tf.keras.models.load_model('best_model.keras')
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

model = load_model()

# Mapping for 15 classes
CLASS_MAPPING = {
    0: {"val": 0, "char": "零"},
    1: {"val": 1, "char": "一"},
    2: {"val": 2, "char": "二"},
    3: {"val": 3, "char": "三"},
    4: {"val": 4, "char": "四"},
    5: {"val": 5, "char": "五"},
    6: {"val": 6, "char": "六"},
    7: {"val": 7, "char": "七"},
    8: {"val": 8, "char": "八"},
    9: {"val": 9, "char": "九"},
    10: {"val": 10, "char": "十"},
    11: {"val": 100, "char": "百"},
    12: {"val": 1000, "char": "千"},
    13: {"val": 10000, "char": "万"},
    14: {"val": 100000000, "char": "亿"}
}

def preprocess_image(img):
    # Convert to grayscale if it's RGB
    if img.mode == 'RGBA':
        # Create a white background
        background = Image.new('RGB', img.size, (255, 255, 255))
        background.paste(img, mask=img.split()[3])
        img = background.convert('L')
    elif img.mode == 'RGB':
        img = img.convert('L')
    
    # Resize to 64x64
    img = img.resize((64, 64))
    
    # Convert to numpy and normalize
    # The dataset images are white characters on black background or vice versa?
    # Usually MNIST is white on black. Let's assume white on black.
    # If user draws black on white, we might need to invert.
    img_array = np.array(img)
    
    # Check if we need to invert (if more than 50% pixels are bright, it's likely black on white)
    if np.mean(img_array) > 127:
        img_array = 255 - img_array
        
    img_array = img_array.astype('float32') / 255.0
    img_array = img_array.reshape(1, 64, 64, 1)
    
    # Repeat for 3 channels as per model requirement
    img_array = np.repeat(img_array, 3, axis=-1)
    
    return img_array

st.markdown("<h1 class='custom-header'>VisionNet: Chinese Digit Recognition</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #888;'>Harnessing Deep Learning to understand traditional Chinese numerics</p>", unsafe_allow_html=True)

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("🖋️ Draw Digit")
    canvas_result = st_canvas(
        fill_color="rgba(255, 165, 0, 0.3)",
        stroke_width=15,
        stroke_color="#FFFFFF",
        background_color="#000000",
        height=300,
        width=300,
        drawing_mode="freedraw",
        key="canvas",
    )
    
    st.subheader("📂 Or Upload Image")
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

with col2:
    st.subheader("🔮 AI Prediction")
    
    input_data = None
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", width=200)
        input_data = preprocess_image(image)
    elif canvas_result.image_data is not None:
        # Check if anything was drawn (by checking if any pixel is non-zero)
        if np.any(canvas_result.image_data[:, :, 3] > 0):
            image = Image.fromarray(canvas_result.image_data.astype('uint8'))
            input_data = preprocess_image(image)
    
    if input_data is not None and model is not None:
        try:
            preds = model.predict(input_data, verbose=0)
            class_idx = np.argmax(preds[0])
            confidence = preds[0][class_idx]
            
            result = CLASS_MAPPING[class_idx]
            
            st.markdown(f"""
                <div class='prediction-box'>
                    <h3>Predicted Character</h3>
                    <div class='char-display'>{result['char']}</div>
                    <div style='font-size: 24px; color: #ff4b4b;'>Value: {result['val']}</div>
                    <div style='margin-top: 10px; color: #888;'>Confidence: {confidence:.2%}</div>
                </div>
            """, unsafe_allow_html=True)
            
            # Show probabilities bar chart
            st.write("---")
            st.write("Confidence per class:")
            chart_data = {CLASS_MAPPING[i]['char']: float(preds[0][i]) for i in range(15)}
            st.bar_chart(chart_data)
            
        except Exception as e:
            st.error(f"Prediction error: {e}")
    else:
        st.info("Draw a Chinese digit on the left or upload an image to see the prediction.")

st.sidebar.markdown("""
# About
This application uses a Convolutional Neural Network (CNN) trained on the **Chinese MNIST** dataset.

### Class Values:
- 0 to 9: Single digits
- 10: 十 (Ten)
- 100: 百 (Hundred)
- 1000: 千 (Thousand)
- 10000: 万 (Ten Thousand)
- 100,000,000: 亿 (Hundred Million)
""")
