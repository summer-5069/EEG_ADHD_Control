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

X = np.array(images)
y = np.array(labels)
#print(labels)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.32, random_state=42)

knn = KNeighborsClassifier(n_neighbors=5,metric='hamming')
knn.fit(X_train, y_train)
pred = knn.predict(X_test)
print("Accuracy:", accuracy_score(y_test, pred))

