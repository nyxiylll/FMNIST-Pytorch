# Fashion-MNIST CNN (PyTorch)

A Convolutional Neural Network (CNN) implemented in PyTorch for classifying the Fashion-MNIST dataset.

## 📊 Results

- **Test Accuracy:** ~97%
- Dataset: Fashion-MNIST (28x28 grayscale images, 10 classes)

---

## 🧠 Model Architecture

The network consists of:

### Convolutional Feature Extractor
- Block 1: Conv(1→32) → ReLU → Conv(32→32) → ReLU → MaxPool
- Block 2: Conv(32→64) → ReLU → Conv(64→64) → ReLU → MaxPool
- Block 3: Conv(64→128) → ReLU → Conv(128→128) → ReLU → MaxPool

### Classifier
- Flatten
- Linear (128×3×3 → 512)
- ReLU
- Dropout (0.5)
- Linear (512 → 10)

Loss Function:
- CrossEntropyLoss

Optimizer:
- Adam (lr=0.001)

---

## 📂 Project Structure
```
├── 📁 FMNIST
│   ├── 📁 Model
│   │   └── 📄 model.pth
│   ├── 📁 data
│   │   ├── 📁 test
│   │   │   └── 📄 fashion-mnist_test.csv
│   │   └── 📁 train
│   │       └── 📄 fashion-mnist_train.csv
│   ├── 📁 notebook
│   │   └── 📄 Untitled-1.ipynb
│   ├── 📁 src
│   │   ├── 🐍 __init__.py
│   │   ├── 🐍 dataset.py
│   │   ├── 🐍 evaluate.py
│   │   ├── 🐍 model.py
│   │   ├── 🐍 test_eval.py
│   │   └── 🐍 train.py
│   ├── ⚙️ .gitignore
│   ├── 📝 README.md
│   ├── 🐍 config.py
│   ├── 📄 requirements.txt
│   └── 🐍 run.py


Note:
- Dataset files and trained model weights are excluded from Git.

---

## 🚀 How to Run

### 1️⃣ Install dependencies
pip install -r requirements.txt


### 2️⃣ Train the model
python run.py



### 3️⃣ Evaluate
python src/evaluate.py


---

## 📦 Requirements

- Python 3.9+
- PyTorch
- torchvision
- pandas
- numpy
- tqdm
- matplotlib

(See requirements.txt)

---

## 📈 Future Improvements

- Add Batch Normalization
- Data augmentation
- Learning rate scheduler
- Confusion matrix visualization
- Model checkpointing

---

## 📌 Dataset

Fashion-MNIST dataset:
- 60,000 training samples
- 10,000 test samples
- 10 clothing categories

Original source:
https://github.com/zalandoresearch/fashion-mnist

---

## 🏷️ License

For educational and research purposes.