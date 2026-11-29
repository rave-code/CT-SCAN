# CT-SCAN
# Brain Tumor MRI Classification (HOG + LBP + SVM/KNN)

Binary classification (tumor / no tumor) of brain MRI images using
hand-crafted features and classical machine learning.

## Dataset
Brain Tumor MRI Dataset (Kaggle, CC BY 4.0): glioma, meningioma and
pituitary images are merged into `tumor`; `notumor` is `no_tumor`.
The dataset is not included in this repository.

## How to run
1. Download the dataset and unzip it into `brain_tumor_mri/`
2. `pip install opencv-python scikit-image scikit-learn joblib numpy`
3. `python src/prepare.py`   (builds `dataset/tumor` and `dataset/no_tumor`)
4. `python src/train.py`     (trains 5 models, saves them in `models/`)
5. `python src/predict.py path/to/image.jpg`

## Methods
- Images: grayscale, resized to 128x128
- Features: HOG (shape), LBP histogram (texture), HOG+LBP
- Models: RBF SVM, KNN (k=5), SVM tuned with GridSearchCV
- Split: 80/20 stratified

## Results
HOG + SVM | accuracy=0.9750 | precision=0.9842 | recall=0.9824 | f1=0.9833
LBP + SVM | accuracy=0.9215 | precision=0.9782 | recall=0.9157 | f1=0.9460
HOG + LBP + SVM | accuracy=0.9750 | precision=0.9842 | recall=0.9824 | f1=0.9833
HOG + LBP + KNN | accuracy=0.9618 | precision=0.9794 | recall=0.9694 | f1=0.9744
HOG + LBP + SVM tuned | accuracy=0.9778 | precision=0.9843 | recall=0.9861 | f1=0.9852

## Limitations
- No patient IDs, so the image-level split may leak near-identical
  slices into both train and test sets and inflate scores.
- All no-tumor images come from one source dataset, so a model may
  partly learn image style instead of tumors.
- Educational project, not a medical tool.