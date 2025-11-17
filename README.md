Image Captioning using Deep Learning

This project implements an Image Captioning model using a CNN encoder and an LSTM/Transformer decoder. The model takes an image as input and generates a meaningful textual caption describing the image content.

🚀 Features

CNN-based encoder for image feature extraction

LSTM/Transformer decoder for caption generation

Preprocessing pipeline for images and captions

Training and inference scripts

Support for custom datasets (Flickr8k/Flickr30k/MS-COCO)

📂 Project Structure
Image-Captioning/
│── encoder.py
│── decoder.py
│── train.py
│── inference.py
│── utils.py
│── model.pth        # (optional)
│── dataset/         # images + captions (optional)
│── requirements.txt
│── README.md

🛠️ How to Run
1. Install dependencies
pip install -r requirements.txt

2. Train the model
python train.py

3. Generate caption for an image
python inference.py --image sample.jpg

📘 Dataset

You can train using:

Flickr8k

Flickr30k

MS COCO

Place dataset inside the dataset/ folder.

🧠 Model Overview

Encoder: Pretrained CNN (ResNet/VGG/Inception) extracts visual features

Decoder: LSTM/Transformer generates captions word-by-word

Uses attention for better caption quality
