# 🔐 Forensic Image Steganography & Advanced Analysis Dashboard

A forensic image steganography and advanced analysis dashboard built with **Python** and **Streamlit** to hide, extract, and analyze secret messages embedded inside PNG images using **LSB (Least Significant Bit) steganography**.

## 📌 Project Overview

This project provides a complete digital forensic environment for:

- **Encoding** hidden messages into PNG images
- **Decoding** and extracting concealed data
- Performing **advanced forensic image analysis**
- Measuring **image quality degradation**
- Visualizing hidden data patterns using multiple analytical tools

It is designed for **cybersecurity, digital forensics, steganography learning, and academic research**.

---

## ✨ Features

### 🔐 Steganography Functions
- Hide secret text messages inside PNG images
- Extract hidden messages from stego-images
- Uses **LSB (Least Significant Bit) encoding**
- Lossless image preservation using PNG format

### 🕵️ Forensic Analysis
- Payload size calculation
- Capacity usage analysis
- Hidden bit localization map
- LSB bit-plane visualization
- FFT frequency spectrum comparison

### 📊 Advanced Image Analysis
- **MSE (Mean Squared Error)**
- **PSNR (Peak Signal-to-Noise Ratio)**
- Histogram comparison (Original vs Stego)
- RGB channel intensity analysis
- Amplified difference map
- Per-channel quality metrics

### 🔬 Research-Grade Tools
- **Cross-Image Detection Matrix**
- **BER (Bit Error Rate) analysis**
- **Keypoint Distribution Heatmaps**
- ORB / SIFT feature detection (if OpenCV is installed)
- Harris Corner fallback (without OpenCV)

---

## 🛠️ Technologies Used

- Python
- Streamlit
- NumPy
- Matplotlib
- Pillow (PIL)
- OpenCV (optional)
- SciPy

---

## ▶️ How to Run

### 1. Clone the repository
```bash
git clone https://github.com/ArhamShah063/Forensic-Image-Steganography-Dashboard.git
cd Forensic-Image-Steganography-Dashboard