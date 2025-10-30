import streamlit as st
from ultralytics import YOLO
from PIL import Image
import io

# Set the title of the Streamlit app
st.title("🌱 Weed or Crop Classifier")
st.write("Upload an image, and the AI will classify it as a weed or a crop.")

# Load your custom-trained YOLOv8 classification model
try:
    model = YOLO('best.pt')
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

# Create a file uploader widget
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Read the file as bytes
    image_data = uploaded_file.getvalue()
    
    # Open the image using PIL
    try:
        image = Image.open(io.BytesIO(image_data))
        
        # Display the original uploaded image
        st.image(image, caption="Uploaded Image", use_column_width=True)
        
        st.write("")
        st.write("Classifying...")
        
        # Run the YOLO model on the image
        # This will return a list of results
        results = model(image)
        
        # Get the first result (since we're processing one image)
        result = results[0]
        
        # Get the index of the top prediction
        top1_index = result.probs.top1
        
        # Get the name of the top prediction (e.g., "weed" or "crop")
        prediction_name = result.names[top1_index]
        
        # Get the confidence score of the top prediction
        confidence_score = result.probs.top1conf
        
        # Display the result
        st.success(f"**Prediction: {prediction_name.title()}**")
        st.info(f"**Confidence:** {confidence_score:.2f} (or {confidence_score*100:.0f}%)")

    except Exception as e:
        st.error(f"Error processing image: {e}")