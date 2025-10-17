Part 1

Q1

 Core Differences Between TensorFlow and PyTorch
 
Feature	TensorFlow	PyTorch
Execution Mode	Static graph (with eager support)	Dynamic graph (eager execution by default)
Ease of Use	Steeper learning curve, more verbose	More Pythonic and intuitive
Debugging	Harder to debug due to static graph (unless using eager mode or tf.function)	Easier debugging with Python tools (e.g. pdb, print)
Model Deployment	TensorFlow Serving, TensorFlow Lite, TensorFlow.js	TorchServe, ONNX export (but less mature than TF’s ecosystem)
Mobile & Embedded Support	TensorFlow Lite is mature and widely adopted	PyTorch Mobile is improving but newer
Visualization	TensorBoard is native and fully featured	Supports TensorBoard, but not as seamlessly
Community & Ecosystem	Strong in production, Google-backed	Strong in academia, Facebook-backed
APIs & Language Support	Multiple language APIs (Python, JavaScript, Java, C++)	Primarily Python, some support for C++
High-Level APIs	tf.keras is the official high-level API	torch.nn and torchvision (more flexible, less abstracted)
l choose PyTorch


Q2

Use Case	Description

Model Prototyping	Interactive development, testing, and visualization of AI models
Collaborative Reporting	Combines code, visuals, and narrative for sharing and reproducibility


Q3

Comparison: spaCy vs. Basic Python String Operations

Feature	Basic Python String Operations	spaCy
Tokenization	Manual splitting using .split() or regex	Advanced, language-specific tokenizer (handles punctuation, contractions, etc.)
Part-of-Speech Tagging	Not supported	Built-in with linguistic context
Named Entity Recognition (NER)	Not supported	Identifies names, places, dates, etc., with context
Lemmatization	Requires external tools or custom rules	Built-in, accurate lemmatization
Dependency Parsing	Not possible	Identifies syntactic relationships between words
Sentence Segmentation	Requires custom rules	Built-in, accurate sentence boundary detection
Word Vectors & Similarity	Not available	Supports word vectors for semantic similarity
Language Support	Minimal	Supports multiple languages with models tailored for each
Speed & Efficiency	Fast but limited	Optimized for performance with Cython backend


Part 2

Task 1

1.The original Iris dataset has no missing values, but this code is ready to handle them if added.

We can use SimpleImputer from sklearn instead of dropna() if you want to fill missing values (e.g., with mean/median).


2.import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report

# 1. Load the Iris dataset
iris = load_iris(as_frame=True)
df = iris.frame

# 2. Features and target
X = df.drop(columns='target')  # features
y = df['target']               # target (0=setosa, 1=versicolor, 2=virginica)

# 3. Train-test split (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Create and train the Decision Tree model
clf = DecisionTreeClassifier(random_state=42)
clf.fit(X_train, y_train)

# 5. Predict on the test set
y_pred = clf.predict(X_test)

# 6. Evaluate the model
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=iris.target_names))


3.import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, classification_report

# 1. Load the dataset
iris = load_iris(as_frame=True)
df = iris.frame

# 2. Split features and labels
X = df.drop(columns='target')
y = df['target']  # target labels (0, 1, 2 for species)

# 3. Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Train the Decision Tree classifier
clf = DecisionTreeClassifier(random_state=42)
clf.fit(X_train, y_train)

# 5. Make predictions
y_pred = clf.predict(X_test)

# 6. Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='macro')  # use 'macro' for multiclass
recall = recall_score(y_test, y_pred, average='macro')

print(f"Accuracy : {accuracy:.2f}")
print(f"Precision: {precision:.2f}")
print(f"Recall   : {recall:.2f}")

# Optional: Full classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=iris.target_names))


Task 2

1.import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical

# 1. Load the MNIST dataset
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# 2. Preprocess the data
# Reshape to (num_samples, height, width, channels)
x_train = x_train.reshape(-1, 28, 28, 1).astype('float32') / 255.0
x_test = x_test.reshape(-1, 28, 28, 1).astype('float32') / 255.0

# One-hot encode labels
y_train = to_categorical(y_train, 10)
y_test = to_categorical(y_test, 10)

# 3. Build the CNN model
model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),

    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(10, activation='softmax')  # 10 classes for digits 0–9
])

# 4. Compile the model
model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# 5. Train the model
model.fit(x_train, y_train, epochs=5, batch_size=64, validation_split=0.1)

# 6. Evaluate on test data
test_loss, test_acc = model.evaluate(x_test, y_test)
print(f'\nTest Accuracy: {test_acc:.4f}')


2.import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical

# 1. Load the MNIST dataset
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# 2. Preprocess the data
x_train = x_train.reshape(-1, 28, 28, 1).astype('float32') / 255.0
x_test = x_test.reshape(-1, 28, 28, 1).astype('float32') / 255.0

y_train = to_categorical(y_train, 10)
y_test = to_categorical(y_test, 10)

# 3. Build a CNN model
model = models.Sequential([
    layers.Conv2D(32, kernel_size=(3, 3), activation='relu', input_shape=(28, 28, 1)),
    layers.Conv2D(64, kernel_size=(3, 3), activation='relu'),
    layers.MaxPooling2D(pool_size=(2, 2)),
    layers.Dropout(0.25),  # regularization

    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),   # regularization
    layers.Dense(10, activation='softmax')  # output layer
])

# 4. Compile the model
model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# 5. Train the model
history = model.fit(x_train, y_train,
                    batch_size=128,
                    epochs=10,
                    validation_split=0.1,
                    verbose=2)

# 6. Evaluate the model
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
print(f"\n Test Accuracy: {test_acc:.4f}")


3.import matplotlib.pyplot as plt
import numpy as np

# 1. Make predictions on test data
predictions = model.predict(x_test)  # shape: (10000, 10)
predicted_classes = np.argmax(predictions, axis=1)
true_classes = np.argmax(y_test, axis=1)

# 2. Visualize first 5 test images with predictions
plt.figure(figsize=(12, 4))
for i in range(5):
    plt.subplot(1, 5, i+1)
    plt.imshow(x_test[i].reshape(28, 28), cmap='gray')
    plt.title(f"Pred: {predicted_classes[i]}\nTrue: {true_classes[i]}")
    plt.axis('off')
plt.tight_layout()
plt.show()


Task 3

1.pip install spacy
python -m spacy download en_core_web_sm

Apple -> ORG
iPhone 15 Pro -> PRODUCT
Samsung -> ORG
Galaxy S23 Ultra -> PRODUCT
Nike -> ORG
Air Max -> PRODUCT
Google -> ORG
Pixel 8 -> PRODUCT
October -> DATE

2.pip install textblob
python -m textblob.download_corpora


Part 3

1.Tool	How It Helps Mitigate Bias

TensorFlow Fairness Indicators	Measures model fairness across defined groups (e.g., writer styles, if available)
spaCy Rule-Based Systems	Useful for detecting/correcting bias in NLP-style labeling or output post-processing

2. Buggy TensorFlow Script 

import tensorflow as tf
from tensorflow.keras.datasets import mnist

# Load data
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# Normalize
x_train = x_train / 255.0
x_test = x_test / 255.0

# Build model
model = tf.keras.Sequential([
    tf.keras.layers.Flatten(input_shape=(28, 28)),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(10, activation='relu')  #  Wrong activation for classification
])

# Compile with sparse categorical loss
model.compile(optimizer='adam',
              loss='categorical_crossentropy',  #  Wrong loss for sparse labels
              metrics=['accuracy'])

# Train
model.fit(x_train, y_train, epochs=5)

# Evaluate
model.evaluate(x_test, y_test)


 Fixed and Working TensorFlow Script
 
import tensorflow as tf
from tensorflow.keras.datasets import mnist

# Load and normalize data
(x_train, y_train), (x_test, y_test) = mnist.load_data()
x_train = x_train / 255.0
x_test = x_test / 255.0

# Build corrected model
model = tf.keras.Sequential([
    tf.keras.layers.Flatten(input_shape=(28, 28)),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(10, activation='softmax')  #  softmax for multiclass classification
])

# Compile with correct loss for sparse labels
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',  #  correct for integer labels
              metrics=['accuracy'])

# Train the model
model.fit(x_train, y_train, epochs=5)

# Evaluate
model.evaluate(x_test, y_test)












