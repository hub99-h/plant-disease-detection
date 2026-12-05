# Plant Disease Detection with Deep Learning

Academic project (2025–2026): a web app that identifies 38 plant diseases from a leaf photo and gives the cause, treatment and prevention advice, deployed on Google Cloud Run.

**Stack:** Python 3.10 · PyTorch 2.2 · ResNet-18 (transfer learning) · Flask · HTML/CSS/JS · Docker · Google Cloud Run

![Result](screenshots/11-result-diseased.png)

## Model

- **Data:** PlantVillage, 54,309 images, 38 classes, 14 species; split 70 / 15 / 15 (train / validation / test).
- **Augmentation:** flips, rotation up to 30°, color jitter, random grayscale, random crop to 224×224.
- **Transfer learning:** ResNet-18 pre-trained on ImageNet; layers 1–3 frozen, layer 4 fine-tuned, new 512 → 38 output layer.
- **Results:** over 90% accuracy, precision, recall and F1 on the test set; validation accuracy around 99% after 20 epochs. Most confusion is between two corn diseases with similar gray lesions.

| Training curves | Confusion matrix (first 10 classes) |
|---|---|
| ![](screenshots/04-training-curves.png) | ![](screenshots/05-confusion-matrix.png) |

## Application

- Upload a leaf by drag-and-drop; the `/predict` API returns the disease, a confidence score, and the cause, symptoms, treatment and prevention.
- Containerized with Docker using CPU-only PyTorch (about 200 MB instead of 2.5 GB), and deployed serverless on Cloud Run (europe-west1, 2 GiB).

## Limits and next steps

Accuracy is lower on real field photos than on PlantVillage's plain-background images. Next: train on field photos and try mobile models (MobileNet, EfficientNet).
