# Group 5: CSC3109 Brain MRI Classification

An end-to-end machine learning pipeline to classify four categories of brain MRI using both conventional and deep-learning approaches.

## 📋 Group Information

- **Group Number:** 5  
- **Team Members & Roles**  
     - **Jiang Weimin** – ResNet Transfer Learning (Deep Learning)  
     - **Darren Ho** – DenseNet121 K-Fold CV (Deep Learning)
     - **Mario Lim Tow Ann** – EfficientNet-B0 Experiments (Deep Learning)
     - **Leo** – Random Forest & SVM (Conventional ML)  

## 📁 Repository Structure

```
├── data/
│   ├── raw/
│   │   └── train/ # Original dataset_5
│   │   └── test/ # (gitignored) raw MRI images
│   ├── processed/     # (gitignored) resized & normalized images 
├── docs/
│   └── Group_Project_202425.pdf # Project specification
├── models/            # Saved sklearn models & probability arrays
├── notebooks/         # All Jupyter notebooks (.ipynb)
│   ├── main notebook: shows our pipeline from start to end
│   ├── result visualization notebooks: visualize results from /src/train scripts
│   ├── evaluate_resnet_hpo.ipynb         # Main ResNet34 notebook
│   ├── evaluate_densenet121.ipynb        # Main DenseNet121 notebook
│   ├── efficientnet_b0_experiments.ipynb # Main EfficientNet-B0 notebook
│   ├── conventional_baseline.ipynb       # Main SVM/Random Forest notebook
│   ├── ensemble.ipynb                    # Done By Jiang Weimin & Darren
│   └── ... (other trial/experiment notebooks) # Done By Jiang Weimin 2957883J 
├── checkpoints/       # All model checkpoints
├── src/               # Scripts for preprocessing, training, and app
│   ├── preprocess_dedupe.py      # For deduplication (preprocessing)
│   ├── app.py                    # Streamlit app for demo (by Jiang Weimin & Darren Ho)
│   ├── train_cnn.py
│   ├── train_resnet_finetune.py
│   ├── train_autoencoder.py
│   ├── generate_test_codes.py
│   ├── train_ae_classifier.py
│   └── ... (other train scripts, mainly for testing/experiments)
├── requirements.txt   # Python dependencies
├── .gitignore         # Git ignore patterns
└── README.md          # This file
```

## ⚙️ Setup & Installation

1. **Clone the repo**  
      ```bash
      git clone https://github.com/your-org/CSC3109-BrainMRI.git
      cd CSC3109-BrainMRI
      ```

2. **Create & activate a virtual environment**
      ```bash
      python -m venv .venv
      source .venv/bin/activate     # macOS/Linux
      .\.venv\Scripts\activate      # Windows PowerShell
      ```

3. **Install dependencies**
      ```bash
      pip install -r requirements.txt
      ```

## 🛠️ Usage

### 0. Preprocessing & Deduplication

1. **Delete any folders that are not called "raw" in the data folder** to ensure a clean start.
2. **Run the deduplication script** to preprocess images and remove duplicates:
   ```bash
   python src/preprocess_dedupe.py \
        --raw_dir   data/raw/dataset_5 \
        --proc_dir  data/processed \
        --width     224 \
        --height    224
   ```

### 1. Explore & Train Models in Notebooks

- Go to the individual folders in `/notebooks/` to experiment with different models.
- Our main model training, hyperparameter tuning, and result visualizations are all done in the Jupyter notebooks.
- Key notebooks:
  - `evaluate_resnet_hpo.ipynb` (ResNet34)
  - `evaluate_densenet121.ipynb` (DenseNet121)
  - `efficientnet_b0_experiments.ipynb` (EfficientNet-B0)
  - `conventional_baseline.ipynb` (SVM/Random Forest)
- The rest of the notebooks and models are experiments and trials leading up to our final four models.

### 2. (Optional) Run Training Scripts

- The scripts in `/src/train_*` are provided for quick testing of different architectures and hyperparameters.
- These are "plug and play" scripts to check the accuracy of various settings, but **our main model development and tuning is in the notebooks**.
- At the end of each `/src` file, you can find a sample run command for convenience.

### 3. App & Demo

- `app.py` is a Streamlit app for demo purposes, developed by Jiang Weimin and Darren Ho.
- You can launch it to interactively test the trained models.
- to run the app, use:
  ```bash
  streamlit run src/app.py --server.fileWatcherType none
  ```

---

> **Note:**  
> The main configurations, results, and model selection are all documented and reproducible in the Jupyter notebooks. The scripts are for supplementary experimentation and quick tests.

## 📊 Results & Insights

- All results, metrics, and visualizations are available in the main notebooks.
- We focus on four main models: **ResNet34**, **DenseNet121**, **EfficientNet-B0**, and **SVM**.
- Other models and scripts in `/src` were for testing and experimentation; our main configurations and results are in the notebooks above.
- `preprocess_dedupe.py` is for deduplication during preprocessing.
- The Streamlit app (`app.py`) was developed by Jiang Weimin and Darren Ho.
