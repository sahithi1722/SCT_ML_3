# Cat and Dog Image Classification using SVM

## SkillCraft Technology - Task 3

### Project Overview
This project implements a Support Vector Machine (SVM) classifier to distinguish between cat and dog images.

### Dataset
Cats and Dogs Filtered Dataset.

The dataset contains training images of cats and dogs.

### Technologies
- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Scikit-image
- Pillow

### Methodology
1. Load cat and dog images.
2. Resize images to 64 x 64 pixels.
3. Extract Histogram of Oriented Gradients (HOG) features.
4. Split data into training and testing sets.
5. Train a Linear Support Vector Machine.
6. Evaluate using accuracy, precision, recall and F1-score.
7. Generate a confusion matrix and accuracy graph.

### Algorithm
Support Vector Machine (SVM).

### Outputs
- Trained SVM model
- Confusion matrix
- Accuracy graph
- Model evaluation metrics

### How to Run
Install requirements:

```bash
pip install -r requirements.txt
```

Run:

```bash
python svm_classifier.py
```

### Dataset Setup
Download the Cats and Dogs Filtered dataset and extract it into `dataset/downloaded`. Place the training images in `dataset/train` using `cat.N.jpg` and `dog.N.jpg` filenames.

### Conclusion
The project uses image feature extraction and Support Vector Machine classification to distinguish between cats and dogs.
