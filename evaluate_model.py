from keras.models import load_model
from PIL import Image
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import pandas as pd
import os

model = load_model('model.keras')

width, height = 64, 64

# Load true labels
df = pd.read_csv('labels.csv')  # columns = ['image', 'label']

y_true = df['label'].tolist()
y_pred = []

for img_name in df['image']:
    img_path = os.path.join('test', img_name)
    image = Image.open(img_path)
    image = image.resize((width, height))
    image_array = np.asarray(image)/255.0
    image_array = image_array.reshape(1, width, height, 3)

    prediction = model.predict(image_array)

    if prediction[0][0] >= 0.5:
        y_pred.append(1)
    else:
        y_pred.append(0)

print("Accuracy:", accuracy_score(y_true, y_pred))
print("Precision:", precision_score(y_true, y_pred))
print("Recall:", recall_score(y_true, y_pred))
print("F1 Score:", f1_score(y_true, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_true, y_pred))
