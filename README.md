# Eigenfaces: PCA from Scratch, Face Reconstruction and Classification

## Project Overview

This project presents a comprehensive implementation and experimental analysis of **Principal Component Analysis (PCA)** for dimensionality reduction, facial image reconstruction, and face recognition using the Eigenfaces approach.

The project implements PCA from first principles using NumPy and validates its numerical accuracy against Scikit-learn. It further investigates the relationship between dimensionality reduction, information retention, reconstruction quality, classification performance, computational efficiency, and PCA whitening.

The experiments are conducted using the **LFWcrop Grey**, **Fashion-MNIST**, and **MNIST** datasets.

Developed as part of the CS-871 Machine Learning course, MS Artificial Intelligence, NUST College of Electrical and Mechanical Engineering (CEME).

## Project Objectives

- Implement PCA from scratch using three mathematical approaches.
- Validate custom PCA implementations against Scikit-learn.
- Compare computational complexity and execution time.
- Visualize high-dimensional data in two and three dimensions.
- Generate mean faces and Eigenfaces.
- Investigate image reconstruction under dimensionality reduction.
- Evaluate reconstruction quality using MSE and PSNR.
- Analyze out-of-distribution image reconstruction.
- Compare multiple machine learning classifiers.
- Investigate the effect of retained variance on classification accuracy.
- Estimate statistical uncertainty using bootstrap confidence intervals.
- Evaluate the impact of PCA whitening.
- Discuss ethical considerations and limitations of facial recognition.

## Technologies and Libraries

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| NumPy | Matrix operations and PCA implementation |
| Pandas | Data analysis and experimental results |
| Matplotlib | Visualization and performance graphs |
| Scikit-learn | Classification, validation and model evaluation |
| TensorFlow / Keras | Fashion-MNIST and MNIST datasets |
| Pillow (PIL) | Image loading and preprocessing |
| Threadpoolctl | Computational thread management |
| Google Colab | Development and execution environment |
| Jupyter Notebook | Interactive experimentation |

## Datasets

### 1. LFWcrop Grey

The cropped grayscale version of the Labeled Faces in the Wild dataset is used for PCA, Eigenface analysis, image reconstruction, and facial identity classification.

| Property | Value |
|---|---:|
| Total available images | 13,233 |
| Image resolution | 64 × 64 |
| Image format | PGM |
| Color mode | Grayscale |
| Features per image | 4,096 |
| Normalized pixel range | 0–1 |
| Part A and B sample size | 1,000 |
| Unique identities in sampled data | 780 |
| Classification dataset size | 4,324 |
| Classification identities | 158 |

For classification, only identities with at least 10 images are selected.

### 2. Fashion-MNIST

Fashion-MNIST is used to investigate the ability of PCA to represent high-dimensional image data in two-dimensional and three-dimensional spaces.

- Sample size: 3,000 training images
- Image resolution: 28 × 28
- Original feature dimension: 784
- Number of classes: 10

The dataset includes T-shirts, trousers, pullovers, dresses, coats, sandals, shirts, sneakers, bags, and ankle boots.

### 3. MNIST and Non-Facial Images

An MNIST handwritten digit, a cat image, and a car image are used to evaluate the reconstruction behavior of a PCA model trained exclusively on facial images.

## Project Workflow

```text
Dataset Collection
        |
Image Preprocessing
        |
Grayscale Conversion and Normalization
        |
Feature Vector Generation
        |
Principal Component Analysis
        |
        +-- PCA Implementation and Validation
        |
        +-- Computational Benchmarking
        |
        +-- 2D and 3D Visualization
        |
        +-- Eigenface Generation
        |
        +-- Image Reconstruction
        |
        +-- Facial Identity Classification
        |
        +-- PCA Whitening
        |
Performance Evaluation and Critical Reflection
```

## Part A: PCA from First Principles

Three PCA algorithms are implemented independently using NumPy.

### A1. PCA Implementation

#### Method 1: Covariance Matrix Eigendecomposition

This method calculates the covariance matrix of mean-centered data and obtains principal components through eigendecomposition.

```text
Xc = X - mean(X)

S = (Xc.T @ Xc) / (N - 1)
```

The eigenvectors represent principal directions, while the eigenvalues represent the variance captured by those directions.

Eigenvalues are sorted in descending order to prioritize the most informative components.

#### Method 2: Singular Value Decomposition (SVD)

SVD directly decomposes the centered data matrix without explicitly constructing its covariance matrix.

```text
Xc = U @ Sigma @ V.T

Eigenvalues = Sigma² / (N - 1)
```

The right singular vectors are used as principal components.

#### Method 3: Gram Matrix Trick

The Gram matrix approach reduces the dimensionality of the eigendecomposition problem when the number of samples is smaller than the number of features.

```text
G = (Xc @ Xc.T) / (N - 1)

v_i = Xc.T @ u_i / sqrt((N - 1) * lambda_i)
```

This approach is particularly useful for high-dimensional image datasets.

### Verification Against Scikit-learn

The three custom implementations are validated against Scikit-learn PCA using the first 20 principal components of a smaller verification dataset.

| PCA Method | Maximum Eigenvalue Error | Mean Absolute Cosine Similarity | Eigenvalues Match |
|---|---:|---:|---|
| Covariance | 6.22 × 10⁻¹⁵ | 1.000 | True |
| SVD | 0.00 | 1.000 | True |
| Gram Matrix | 4.88 × 10⁻¹⁵ | 1.000 | True |

All three implementations demonstrate numerical agreement with Scikit-learn PCA.

Absolute cosine similarity is used because eigenvector signs are arbitrary.

### A2. Computational Performance Analysis

The execution time of each PCA implementation is measured while keeping the feature dimension fixed at 4,096.

#### Runtime Comparison

| Number of Images | Covariance (s) | SVD (s) | Gram Matrix (s) |
|---:|---:|---:|---:|
| 100 | 32.3822 | 0.1925 | 0.0496 |
| 200 | 31.8076 | 0.2094 | 0.0673 |
| 500 | 32.4181 | 1.0968 | 0.3045 |
| 1,000 | 32.5566 | 4.3824 | 0.9250 |

#### Time Complexity

| Method | Time Complexity |
|---|---|
| Covariance Eigendecomposition | O(Nd² + d³) |
| Thin SVD, N < d | O(N²d) |
| Gram Matrix, N < d | O(N²d + N³) |

Where:

- N represents the number of samples.
- d represents the number of features.

The Gram matrix approach achieves the lowest execution time across all tested dataset sizes.

For 1,000 images, it completes PCA in approximately 0.925 seconds, compared with 32.557 seconds for covariance eigendecomposition.

### A3. Fashion-MNIST Visualization

The custom SVD-based PCA implementation is applied to Fashion-MNIST to reduce the original 784-dimensional feature space.

The following visualizations are generated:

- Two-dimensional PCA scatter plot.
- Three-dimensional PCA scatter plot.
- Explained variance comparison.
- Color-coded class distributions.

| Principal Components | Retained Variance |
|---:|---:|
| 2 | 46.73% |
| 3 | 52.66% |

The experiment demonstrates that PCA can preserve substantial information in a low-dimensional representation. However, PCA maximizes variance rather than class separability, meaning that different classes may overlap in the projected feature space.

## Part B: Eigenface Analysis

Eigenfaces are principal components obtained by applying PCA to facial image data. They capture dominant patterns of variation across facial images.

### B1. Mean Face and Eigenface Visualization

The 1,000 sampled facial images are divided into:

| Dataset | Images |
|---|---:|
| Training | 800 |
| Testing | 200 |

PCA is fitted exclusively on training images using the Gram matrix implementation.

The model produces 799 nonzero principal components.

The visualizations include:

- Mean face.
- First 16 Eigenfaces.
- Eigenface 100.
- Eigenface 200.

Early Eigenfaces represent dominant patterns of facial variation, while later components generally capture finer, lower-variance information.

### B2. Eigenvalue Spectrum and Explained Variance

The eigenvalue spectrum and cumulative explained variance are analyzed to determine the number of principal components required to preserve different levels of information.

| Target Variance | Required Components |
|---:|---:|
| 80% | 29 |
| 90% | 71 |
| 95% | 133 |
| 97% | 190 |
| 99% | 334 |

The results demonstrate that facial images can be represented using significantly fewer components than their original 4,096-dimensional feature space.

### B3. Facial Image Reconstruction

Facial images are projected into the PCA feature space and reconstructed using different numbers of principal components.

```text
Projection:

Z = (X - mean) @ V_k

Reconstruction:

X_reconstructed = Z @ V_k.T + mean
```

Reconstruction quality is evaluated using:

- Mean Squared Error (MSE).
- Peak Signal-to-Noise Ratio (PSNR).
- Theoretical reconstruction error.
- Visual comparison of original and reconstructed images.

#### Reconstruction Results

| Components | Training MSE | Testing MSE | Mean Test PSNR (dB) |
|---:|---:|---:|---:|
| 5 | 0.011315 | 0.010915 | 20.11 |
| 20 | 0.006461 | 0.006761 | 22.18 |
| 50 | 0.003549 | 0.004269 | 24.19 |
| 100 | 0.001841 | 0.002672 | 26.23 |
| 200 | 0.000728 | 0.001543 | 28.69 |

As the number of principal components increases:

- Reconstruction error decreases.
- Image quality improves.
- More facial details are recovered.
- PSNR increases.

The theoretical and empirical training reconstruction errors also demonstrate numerical agreement, with a maximum difference of approximately 2.26 × 10⁻¹⁷.

### B4. Out-of-Distribution Reconstruction

The Eigenface model is evaluated on images outside its facial training distribution.

The experiment uses 100 principal components to reconstruct:

- A cat image.
- A car image.
- An MNIST handwritten digit.

| Image Category | Mean Reconstruction MSE |
|---|---:|
| Test facial images | 0.002672 |
| Non-facial images | 0.013883 |

The non-facial images exhibit higher average reconstruction error than facial images.

This experiment illustrates how PCA reconstruction error may provide useful information about whether an image resembles the training distribution. However, the limited non-face sample is insufficient to establish a reliable out-of-distribution detection system.

## Part C: Classification Under Dimensionality Reduction

This section investigates the relationship between PCA dimensionality reduction and facial identity classification.

### Dataset Preparation

Only identities containing at least 10 facial images are included.

| Property | Value |
|---|---:|
| Total selected images | 4,324 |
| Number of identities | 158 |
| Training images | 3,459 |
| Testing images | 865 |
| Training proportion | 80% |
| Testing proportion | 20% |
| Original feature dimension | 4,096 |

A stratified train-test split is used to preserve class representation.

### Classification Algorithms

Three supervised machine learning algorithms are evaluated.

#### Logistic Regression

A linear classification algorithm used to predict facial identities from PCA-transformed feature vectors.

#### K-Nearest Neighbors (KNN)

A distance-based classification algorithm that predicts identity using neighboring training samples.

#### Support Vector Machine (RBF-SVM)

A nonlinear classification algorithm using the Radial Basis Function kernel to learn complex decision boundaries.

### C1. Hyperparameter Optimization

GridSearchCV with three-fold stratified cross-validation is used for hyperparameter optimization at 95% retained PCA variance.

All model tuning is performed using training data only.

| Classifier | Selected Hyperparameters | CV Accuracy |
|---|---|---:|
| Logistic Regression | C = 1.0 | 40.56% |
| KNN | n_neighbors = 7 | 16.91% |
| RBF-SVM | C = 10, gamma = 0.01 | 33.85% |

### C2. Raw Pixel Baseline

Each classifier is evaluated using the original 4,096-dimensional pixel representation without PCA.

The baseline provides a reference for evaluating the effect of dimensionality reduction on classification performance and training cost.

### C3. Classification at 95% and 97% Retained Variance

| Classifier | Accuracy at 95% | Accuracy at 97% |
|---|---:|---:|
| Logistic Regression | 43.82% | 44.39% |
| KNN | 19.77% | 21.27% |
| RBF-SVM | 41.16% | 40.35% |

The number of retained components is:

- 95% variance: 178 components.
- 97% variance: 267 components.

### C4. Retained Variance Sweep

Eight PCA variance thresholds are evaluated across all three classifiers.

| Retained Variance | Components | Logistic Regression | KNN | RBF-SVM |
|---:|---:|---:|---:|---:|
| 50% | 4 | 12.37% | 6.71% | 13.18% |
| 60% | 8 | 14.10% | 11.10% | 15.72% |
| 70% | 16 | 23.70% | 13.53% | 24.97% |
| 80% | 35 | 33.99% | 18.73% | 34.57% |
| 90% | 89 | 41.62% | 20.12% | 40.58% |
| 95% | 178 | 43.82% | 19.77% | 41.16% |
| 97% | 267 | 44.39% | 21.27% | 40.35% |
| 99% | 527 | 44.62% | 20.92% | 40.81% |

The results show that retaining more variance does not necessarily guarantee improved classification performance for every classifier.

### C5. Model Evaluation and Statistical Analysis

The final model is selected according to training-only cross-validation performance at 95% retained PCA variance rather than test accuracy.

#### Selected Model

| Metric | Result |
|---|---|
| Classifier | Logistic Regression |
| Retained variance | 95% |
| Original features | 4,096 |
| Reduced features | 178 |
| Feature dimension reduction | 95.65% |
| Cross-validation accuracy | 40.56% |
| Test accuracy | 43.82% |
| Macro F1-score | 0.2917 |
| Number of classes | 158 |

Additional evaluation includes:

- Confusion matrix.
- Identification of frequently confused identity pairs.
- Bootstrap mean accuracy.
- Bootstrap standard deviation.
- 95% bootstrap confidence intervals.
- 1,000 bootstrap resampling iterations.

Although Logistic Regression achieves higher observed test accuracy at 99% retained variance, the final model is selected using training cross-validation to avoid selecting a model based on test-set performance.

### C6. Computational Cost Analysis

The project evaluates the trade-off between dimensionality reduction and computational cost using:

- Model training time.
- End-to-end inference time per image.
- Number of retained principal components.
- Classification accuracy.

Training time includes PCA fitting where dimensionality reduction is enabled.

The resulting graphs illustrate the relationship between feature dimensionality and computational requirements.

## Part D: PCA Whitening

PCA whitening is investigated as an extension of the standard PCA implementation.

Whitening rescales principal components so that transformed features have approximately unit variance.

```text
Z_whitened = Z / sqrt(eigenvalues)
```

The objective is to investigate whether equalizing component variances improves the classification performance of distance-sensitive algorithms.

### Experimental Configuration

- K-Nearest Neighbors.
- RBF Support Vector Machine.
- Eight retained variance thresholds.
- PCA with whitening.
- PCA without whitening.
- Cross-validation and hyperparameter optimization.
- Independent test-set evaluation.

A total of 32 classifier, variance, and whitening configurations are evaluated.

### Whitening Performance

| Classifier | Retained Variance | Without Whitening | With Whitening |
|---|---:|---:|---:|
| KNN | 80% | 18.73% | 26.13% |
| KNN | 90% | 20.12% | 28.44% |
| KNN | 95% | 19.77% | 23.01% |
| KNN | 99% | 20.92% | 12.60% |
| RBF-SVM | 80% | 34.57% | 36.42% |
| RBF-SVM | 90% | 40.58% | 43.35% |
| RBF-SVM | 95% | 41.16% | 35.61% |
| RBF-SVM | 99% | 40.92% | 22.43% |

### Key Findings

- Whitening improves KNN accuracy at six out of eight variance thresholds.
- Whitening improves RBF-SVM accuracy at five out of eight variance thresholds.
- At 90% retained variance, whitening improves KNN accuracy by approximately 8.32 percentage points.
- At higher variance thresholds, whitening can reduce classification accuracy.
- Whitening is not universally beneficial and should be evaluated according to the classifier and retained dimensionality.

## Part E: Critical Reflection

### Dataset Bias and Generalization

The LFW dataset contains facial photographs collected primarily from web and media sources. Its demographic distribution is not balanced.

Therefore, experimental performance on this dataset cannot establish equal performance across demographic groups or reliability in real-world environments.

### Privacy and Consent

Facial images constitute sensitive biometric information.

Responsible facial recognition development requires consideration of:

- Informed consent.
- Data protection.
- Restricted access.
- Data retention policies.
- Transparency.
- Demographic fairness.

Public availability of facial images does not necessarily imply consent for biometric processing.

### Closed-Set vs. Open-Set Recognition

The classification experiments use a closed-set identification protocol involving 158 known identities.

Every test image is assigned to one of the enrolled identities, even when the prediction is uncertain.

A practical open-set recognition system would require:

- Unknown identity rejection.
- Calibrated similarity thresholds.
- False acceptance rate evaluation.
- False rejection rate evaluation.
- Representative real-world validation.

This project is intended for educational and research purposes rather than production biometric authentication or surveillance.

## Key Results

| Experiment | Result |
|---|---|
| Custom PCA validation | All three implementations matched Scikit-learn |
| Eigenvector similarity | 1.000 |
| Fastest tested PCA approach | Gram Matrix |
| Gram PCA runtime for 1,000 images | 0.925 seconds |
| Fashion-MNIST variance with 3 PCs | 52.66% |
| Eigenface components for 95% variance | 133 |
| Reconstruction PSNR with 200 PCs | 28.69 dB |
| Classification identities | 158 |
| Selected classifier | Logistic Regression |
| Selected model accuracy | 43.82% |
| Selected model feature reduction | 95.65% |
| KNN accuracy with whitening at 90% variance | 28.44% |

## Installation and Setup

### Prerequisites

- Python 3
- Google Colab or a compatible Python notebook environment
- Internet access for dataset downloads
- LFWcrop Grey dataset archive
- Two non-facial images for reconstruction experiments

### Install Dependencies

```bash
pip install numpy pandas matplotlib scikit-learn tensorflow pillow threadpoolctl
```

### Dataset Preparation

Download the LFWcrop Grey dataset:

https://conradsanderson.id.au/lfwcrop/

The notebook expects the following archive:

```text
lfwcrop_grey.zip
```

Expected extracted dataset structure:

```text
lfwcrop_grey/
├── faces/
│   ├── image_0001.pgm
│   └── ...
└── lists/
    └── ...
```

Fashion-MNIST and MNIST are downloaded automatically through TensorFlow/Keras.

## How to Run the Project

1. Clone or download this GitHub repository.
2. Open `ML871_Assignment_3(2).ipynb` in Google Colab.
3. Connect to a Python runtime.
4. Run the notebook sequentially from Part A.
5. Upload `lfwcrop_grey.zip` when prompted.
6. Execute Part B to generate Eigenfaces and reconstructed images.
7. Upload a cat image and a car image when prompted.
8. Execute Part C to train and evaluate the classifiers.
9. Execute Part D to compare whitening configurations.
10. Review Part E for the critical reflection.

A CPU runtime is sufficient, although the full set of experiments may require considerable execution time.

The notebook currently uses Google Colab-specific upload functions and `/content/` directory paths. Running it locally requires adapting these sections.

## Repository Structure

```text
Eigenfaces-PCA-Face-Recognition/
│
├── ML871_Assignment_3(2).ipynb
└── README.md
```

The notebook generates the following result directories during execution:

```text
/content/
├── Part_A_Results/
├── Part_B_Results/
├── Part_C_Results/
└── Part_D_Results/
```

## Generated Results and Visualizations

### Part A

- PCA verification results.
- Runtime comparison.
- Cumulative explained variance.
- Fashion-MNIST 2D and 3D projections.

### Part B

- Mean face visualization.
- Top 16 Eigenfaces.
- Later Eigenfaces.
- Eigenvalue spectrum.
-
