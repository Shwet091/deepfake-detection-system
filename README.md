# 🧠 Deepfake Detection System

### 🎯 AI-Powered Media Authenticity Checker

This project detects **real vs. fake (deepfake)** images using advanced deep learning models — **ResNet-50**, **Vision Transformer (ViT)**, and a custom **Ensemble model** combining both for improved accuracy.

> ⚙️ This is **Part 1** of the project focused on *image-based deepfake detection*. The *video detection* module will be added in the next phase.

---

## 🚀 Features

* ✅ Upload face images to verify authenticity (Real or Fake)
* 🧩 Supports individual model predictions (**ResNet-50** / **ViT**)
* ⚡ Combines model strengths via **Ensemble mode** with adjustable weights
* 🧠 Face detection and auto-cropping (MTCNN based)
* 💬 Integrated **Chatbot Assistant** with pre-defined FAQs
* 🎞️ Smooth **Lottie animations** on both sides and chatbot section
* 🎨 Modern, clean, responsive frontend built with **React.js**
* 🎥 Includes **Extraction_code** folder for converting videos into image frames for dataset preparation

---

## 🧩 Tech Stack

### 🔹 Frontend

* React.js (Vite setup)
* Tailwind CSS
* Lottie Animations
* Custom Components & Hooks

### 🔹 Backend

* FastAPI (Python)
* PyTorch for Deep Learning models
* MTCNN for face extraction
* NumPy, OpenCV, PIL for preprocessing

### 🔹 Models Used

* **ResNet-50** → CNN-based model for local feature extraction
* **Vision Transformer (ViT)** → Transformer-based image model
* **Ensemble** → Weighted combination of ResNet-50 & ViT predictions

---

## ⚙️ Setup & Installation

### 🔧 Clone the Repository

```bash
git clone https://github.com/your-username/deepfake-detection.git
cd deepfake-detection
```

---

### 🖥️ Backend Setup

1. Navigate to the backend folder:

   ```bash
   cd backend
   ```
2. Create a virtual environment:

   ```bash
   python -m venv venv
   venv\Scripts\activate    # For Windows
   source venv/bin/activate  # For Mac/Linux
   ```
3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```
4. Run the FastAPI backend:

   ```bash
   uvicorn app1:app --reload
   ```

   Backend will start at **[http://127.0.0.1:8000](http://127.0.0.1:8000)**

---

### 🌐 Frontend Setup

1. Navigate to your frontend folder:

   ```bash
   cd frontend
   ```
2. Install dependencies:

   ```bash
   npm install
   ```
3. Run the frontend:

   ```bash
   npm run dev
   ```

   Frontend will start at **[http://localhost:5173](http://localhost:5173)**

---

## 🧠 Chatbot Functionality

The chatbot answers beginner-friendly questions about the models, weights, and working of the deepfake detection system.

It uses predefined FAQs served through the backend FastAPI endpoints:

```
/chatbot/faqs
/chatbot/ask
```

---

## 📂 Folder Structure

```
Deepfake-Detection-System/
│
├── backend/
│   ├── app1.py              # FastAPI backend
│   ├── models/              # Saved model weights (.pth, .keras)
│
├── image_models/            # Jupyter notebooks for model training
│
├── Extraction_code/         # Frame extraction scripts
│
├── frontend/                # React app
│   ├── src/
│   │   ├── App.jsx
│   │   ├── Chatbot.jsx
│   │   ├── App.css
│   │   └── index.jsx
│   └── public/
│       └── animations/
│
├── requirements.txt         # Python dependencies
└── README.md                # Documentation
```

---

## 📚 Dataset Used

The dataset used for this project is the **[Deep Fake Detection (DFD) Entire Original Dataset](https://www.kaggle.com/datasets/sanikatiwarekar/deep-fake-detection-dfd-entire-original-dataset)** available on Kaggle.

---

## 👨‍💻 Contributors

* **Shwet Bhagat**
* **Piyush Balode**
* **Rohan Chavan**

---

## 🧾 License

This project is for **academic and research purposes** only.

---

### 🌟 Developed with ❤️ by Team Deepfake Detection
