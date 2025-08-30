# 🩺 Pneumonia Detection using Deep Learning

This project applies **Deep Learning (Transfer Learning with VGG19)** to detect **Pneumonia** from **Chest X-ray images**.  
It demonstrates how AI can assist in healthcare by automating radiology image analysis.

---

## ✨ Features
- Used **VGG19 pretrained model** (ImageNet) as a feature extractor with custom Dense layers.
- Handled **class imbalance** (~3900 Pneumonia vs ~1400 Normal images) using **class weights** and **data augmentation**.
- Applied regularization techniques: **Dropout (0.2)**, **EarlyStopping**, **ModelCheckpoint**, and **ReduceLROnPlateau**.
- Preprocessed images with **OpenCV** and **Pillow (PIL)** → resized to `128x128`, normalized, grayscale/RGB support.
- Achieved **~75% Validation Accuracy** and **~69% Test Accuracy**.
- Includes a **Flask web app** to upload X-ray images and predict Pneumonia vs Normal.

---

## 📂 Project Structure
pneumoniadetection/
│── Flask Application/ # Flask app for deployment
│── model_weights/ # Saved model files (.keras)
│── Pneumonia detection using deeplearning.ipynb # Main training notebook
│── chestxrays.ipynb # Data exploration & visualization
│── README.md # Project documentation
│── requirements.txt # Dependencies



---

## ⚙️ How to Run

### 1. Clone the repository
git clone https://github.com/sahilurr/pneumoniadetection.git
cd pneumoniadetection
### 2. Install dependencies
pip install -r requirements.txt

### 3. Run Jupyter Notebook
jupyter notebook
Open Pneumonia detection using deeplearning.ipynb and execute cells.
### 4. (Optional) Run Flask Web App
cd Flask\ Application
python app.py


### 📊 Results

| Dataset    | Accuracy | Loss |
| ---------- | -------- | ---- |
| Training   | \~84%    | 0.63 |
| Validation | \~75%    | 0.63 |
| Test       | \~69%    | 0.64 |



### 🛠 Tech Stack
Python
TensorFlow/Keras – Model building & training
OpenCV & Pillow – Image preprocessing
Matplotlib & Seaborn – Visualization
Flask – Model deployment

### 📸 Sample Visualization
<img width="1470" height="956" alt="Screenshot 2025-08-30 at 20 06 51" src="https://github.com/user-attachments/assets/51497fb8-98ea-4ad5-923a-017bb38b288c" />
<img width="1470" height="956" alt="Screenshot 2025-08-30 at 20 07 06" src="https://github.com/user-attachments/assets/56359590-00b9-432d-871e-0516aa4cc38d" />


Pneumonia vs Normal distribution

### 🚀 Future Work
Improve performance using ResNet50 or EfficientNet.
Hyperparameter tuning with Keras Tuner.
Deploy model on Streamlit or HuggingFace Spaces for live demo.

### 📌 Author
👨‍💻 Sahil Rehman
GitHub: sahilurr
