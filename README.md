# CIFAR-10 Image Classification API

This project deploys a Convolutional Neural Network (CNN) trained on the CIFAR-10 dataset as a web service using Flask.

Image classification for 10 categories: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck.

## Environment

Python 3.11.5

## requirements.txt

```txt
Flask==2.2.2
tensorflow==2.16.2
numpy==1.24.3
scikit-learn==1.3.0
matplotlib==3.7.2
pillow==10.4.0
gunicorn==21.2.0
Werkzeug==2.2.3
```

## Install all dependencies

```bash
pip install -r requirements.txt
```

## Install TensorFlow library

### Check if Python version is 3.8–3.11

```bash
python3 --version
```

### Requires the latest pip

```bash
pip install --upgrade pip
```

### Current stable release for CPU and GPU

```bash
pip install tensorflow
```

## Install Flask framework

```bash
pip install Flask
```

## Run the Flask App

```bash
python main.py
```

## Deployment on Render

### Gunicorn Configuration

```config
gunicorn --workers=2 --timeout=120 --bind 0.0.0.0:5000 main:app
```

## Test via curl

### Local Testing

```bash
curl -X POST -F "file=@test_image.jpg" http://localhost:5000/predict
```

### Production Testing

```bash
curl -X POST -F "file=@test_image.jpg" https://cuiwen-image-classification-api.onrender.com/predict | python -m json.tool
```

## Expected Output

```json
{
    "all_predictions": {
        "airplane": 0.0013236822560429573,
        "automobile": 0.005817998666316271,
        "bird": 1.3936841241957154e-05,
        "cat": 1.3914568341988343e-07,
        "deer": 2.3601786836024985e-07,
        "dog": 2.439350055283285e-07,
        "frog": 3.489081336738309e-06,
        "horse": 1.6426795923507598e-07,
        "ship": 0.9927594661712646,
        "truck": 8.05968520580791e-05
    },
    "class": "ship",
    "confidence": 0.9927594661712646
}
```
