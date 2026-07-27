<h1 align="center">👥 News Face Detection and Clustering</h1>

<p align="center">
  An end-to-end computer vision pipeline for collecting news images,
  detecting faces, extracting embeddings, and clustering visually similar faces.
</p>

---

## 🌟 About the Project

This project collects images from news articles, detects visible faces, extracts facial embeddings, and groups visually similar faces using unsupervised clustering.

It was developed as a university final assignment in computer vision.

The default configuration targets the Balıkesir University news website. The source URLs and target period can be changed in `config.py`. The scraper may require adaptation for websites with a different HTML structure.

---

## 🚀 Features

- News article link collection
- Image downloading
- Duplicate image detection
- Face detection with RetinaFace
- Face cropping and preprocessing
- FaceNet embedding extraction with DeepFace
- DBSCAN clustering
- Cosine and Euclidean distance comparison
- CSV-based output reports
- Cluster frequency analysis

---

## 🧠 Pipeline

```text
News Website
     │
     ▼
Article Scraping
     │
     ▼
Image Downloading
     │
     ▼
Face Detection
     │
     ▼
FaceNet Embeddings
     │
     ▼
DBSCAN Clustering
     │
     ▼
CSV Reports
```
---
## 📁 Project Structure
```
News-Face-Detection-and-Clustering/
│
├── main.py
├── config.py
├── scraper.py
├── downloader.py
├── face_detector.py
├── embedding_extractor.py
├── cluster_report.py
├── requirements.txt
├── .gitignore
└── README.md
```
The following folders are generated automatically:
```
images/
faces/
outputs/
```
They are excluded from the repository.


---
## ⚙️ Installation
```
git clone https://github.com/betulkizilkaya/News-Face-Detection-and-Clustering.git
cd News-Face-Detection-and-Clustering
```

Create a virtual environment:
```
python -m venv venv
```
Activate it on Windows:
```
venv\Scripts\activate
```
Install the dependencies:
```
pip install -r requirements.txt
```

---
## ▶️ Usage

Run the complete pipeline:
```
python main.py
```
The pipeline executes:
```
scraper.py
downloader.py
face_detector.py
embedding_extractor.py
cluster_report.py
```
---

## ⚙️ Configuration

The source website and target period can be configured in config.py:
```
BASE_URL = "https://balikesir.edu.tr"
NEWS_URL = "https://balikesir.edu.tr/haberler"
TARGET_YEAR_MONTH = "202605"
```
```TARGET_YEAR_MONTH``` uses the ```YYYYMM``` format.

The scraper currently expects URL structures containing /haberler/. Adaptation may be required for other websites.

---
## 📊 Generated Outputs

The outputs/ directory may contain:
```
news_links.csv
image_paths.csv
face_records.csv
valid_records.csv
embeddings.npy
metric_karsilastirma.csv
tum_yuzler.csv
ilk_10_kisi.csv
```
---
## ⚠️ Limitations
- The scraper depends on the target website's HTML and URL structure.
- Face clustering results depend on image quality, pose, lighting, and resolution. 
- The same person may appear in more than one cluster.
- Similar-looking individuals may occasionally be grouped together.
- Processing may take a long time without GPU acceleration.
- The current implementation disables SSL verification for some requests.
---
## 🔐 Privacy and Responsible Use

The repository contains source code only.

Downloaded news images, cropped faces, facial embeddings, and generated previews are excluded because they may contain identifiable individuals.

This project is intended solely for educational and research purposes. It must not be used for surveillance, identity verification, or decisions affecting individuals.

Users are responsible for complying with privacy laws, copyright rules, website terms, and applicable data protection requirements.

---
## 👩‍💻 Developer

Betül Kızılkaya

---
## 📜 License

This project is intended for educational and academic use.

---

