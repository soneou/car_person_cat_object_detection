# 🚗👤🐱 PCC Object Detection (Person, Car, Cat)

This project implements an object detection system using **YOLOv8** to detect:

- 👤 Person
- 🚗 Car
- 🐱 Cat

It includes:

- Model training pipeline (Jupyter Notebook)
- Streamlit web app for inference
- Dataset configuration

---

## 📂 Project Structure

```
.
├── app.py                 # Streamlit app
├── train.ipynb           # Training pipeline (YOLOv8)
├── dataset.yaml          # Dataset configuration
├── requirements.txt      # Dependencies
└── README.md
```

---

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/soneou/car_person_cat_object_detection.git
cd pcc-object-detection
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## 🧠 Training the Model

Open the notebook and run all cells:

```bash
jupyter notebook train.ipynb
```

After training, the model will be saved (typically inside a `runs/` or `models/` directory depending on your YOLO setup).

---

## 🚀 Run the Streamlit App

Start the web app:

```bash
streamlit run app.py
```

Then open your browser at:

```
http://localhost:8501
```

---

## 📊 Features

- Real-time object detection
- Upload images for prediction
- Clean UI using Streamlit
- YOLOv8-based detection pipeline

---

## 🛠️ Tech Stack

- Python
- YOLOv8 (Ultralytics)
- OpenCV
- Streamlit
- PyTorch

---

## 📌 Notes

- Make sure your trained model path is correctly set inside `app.py`
- GPU is recommended for faster training and inference

---

## 📄 License

This project is open-source and available under the MIT License.
