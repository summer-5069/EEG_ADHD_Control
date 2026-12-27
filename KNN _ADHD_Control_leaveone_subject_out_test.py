import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt
import cv2
from sklearn.metrics import accuracy_score
import warnings

warnings.filterwarnings('ignore', category=UserWarning)

img_dir ='C:/Users/XIA/Desktop/ADHD_Control'
images = []
labels = []

for fname in sorted(os.listdir(img_dir)):
    if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
        continue
    img_path = os.path.join(img_dir, fname)
    img = cv2.imread(img_path)
    if img is None:
        continue

    img_resized = cv2.resize(img, (656, 875))
    gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)

    vec = gray.flatten().astype(float)
    vec = vec / 255.0 

    label = fname.split("_")[0]
    images.append(vec)
    labels.append(label)

n_samples = len(images)
total_acc = 0
num_classes =len(labels)
images = np.array(images)

#metric='euclidean'
#metric='minkowski'
#metric='cosine'
metric='hamming'
for i in range(n_samples):
     val_set = images[i:i+1]
     val_labels = np.array(labels[i:i+1])
     train_images = np.delete(images, i, axis=0)
     train_labels = np.delete(labels, i, axis=0)
     knn = KNeighborsClassifier(n_neighbors=1, metric='hamming')
     knn.fit(train_images, train_labels)
     pred = knn.predict(val_set)
     print("Number of run:", i)
     print("Accuracy:", accuracy_score( val_labels, pred))
     total_acc +=accuracy_score(val_labels, pred)
print("The average accuracy is: ", total_acc/n_samples)

'''
‌Euclidean distance: KNeighborsClassifier (metric='Eeuclidean '),
most commonly used for continuous features and consistent dimensions.

Manhattan distance: KNeighborsClassifier (metric='Manhattan'),
high-dimensional sparse data, text counting features are more stable.

Minkowski distance: KNeighborsClassifier (metric='minkowski ', p=3),
where p=1 is Manhattan and p=2 is Euclidean.

Chebyshev distance: KNeighborsClassifier (metric='chebyshev '),
suitable for chessboard like equidistant moving scenes.

Cosine distance: KNeighborsClassifier (metric='ccosine '),
directional features such as text vectors and user interest vectors.

Hamming distance: KNeighborsClassifier(), discrete or binary feature. ‌‌。‌‌
'''
