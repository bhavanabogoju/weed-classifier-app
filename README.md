# 🌾 Weed-Crop Classifier (Deployed on Render)

## 🎯 Project Overview

This is an end-to-end Machine Learning project designed to classify agricultural images as either a **Crop** or a **Weed**.

The project uses a **Deep Learning** pipeline implemented in **Python** for image classification.

* **Model:** YOLOv8n-cls (Classification)
* **Framework:** Ultralytics (for training) and Streamlit (for the web interface)
* **Deployment Platform:** Render

---

## 🛠️ Execution Pipeline

1.  **Data Acquisition:** A public dataset of agricultural crop and weed images was sourced and structured for classification.
2.  **Model Training (Google Colab):** A pre-trained YOLOv8n-cls model was fine-tuned on the custom dataset for 200 epochs using a free GPU instance.
3.  **Application Build (Streamlit):** A user-friendly web interface (`app.py`) was developed to allow users to upload images and receive real-time classification predictions.
4.  **Deployment (Render):** The final application is hosted publicly on Render, pulling files directly from this GitHub repository.

---

## 🛑 Critical Known Issue: Overfitting/Misclassification

**The deployed model currently misclassifies most weed images as "Crop" with 100% confidence.**

This is a common issue known as **Catastrophic Overfitting** due to limitations in the small, original dataset. The model failed to learn the difference between the classes and instead learned a superficial feature (e.g., the dominant green background color) and mapped it exclusively to the "Crop" class.

### Future Work to Fix the Model

1.  **Data Augmentation:** Introduce aggressive random transformations during training (rotation, color shift, blur) to force the model to focus on the plant itself, not the background.
2.  **Dataset Expansion:** Source or generate a larger, more diverse collection of labeled weed and crop images.
3.  **Model Selection:** Test larger model architectures (e.g., YOLOv8m-cls) for increased learning capacity.

---

## 💻 Setup and Run Locally

To run this application locally on your machine:

1.  Clone this repository: `git clone YOUR_GITHUB_REPO_URL`
2.  Navigate to the directory: `cd weed-classifier-app`
3.  Install dependencies: `pip install -r requirements.txt`
4.  Run the application: `streamlit run app.py`