import tensorflow as tf
from tensorflow.keras import layers, models
import os
import pickle
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder
import numpy as np

# Configuration
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
DATA_DIR = 'veinpattern'
CNN_MODEL_PATH = 'cnn_model.h5'
SVM_MODEL_PATH = 'Svm_model.pkl'

def train_models():
    if not os.path.exists(DATA_DIR):
        print(f"Error: Dataset directory '{DATA_DIR}' not found.")
        return

    print("Loading dataset...")
    train_ds = tf.keras.preprocessing.image_dataset_from_directory(
        DATA_DIR,
        validation_split=0.2,
        subset="training",
        seed=123,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE
    )

    val_ds = tf.keras.preprocessing.image_dataset_from_directory(
        DATA_DIR,
        validation_split=0.2,
        subset="validation",
        seed=123,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE
    )

    class_names = train_ds.class_names
    print(f"Classes found: {class_names}")

    # Build CNN Model (Feature Extractor) using Functional API for easier feature extraction
    print("Building CNN model...")
    inputs = tf.keras.Input(shape=(224, 224, 3))
    base_model = tf.keras.applications.MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights='imagenet')
    base_model.trainable = False
    
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    features_output = layers.Dense(128, activation='relu')(x)
    outputs = layers.Dense(len(class_names), activation='softmax')(features_output)
    
    model = models.Model(inputs=inputs, outputs=outputs)

    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

    print("Training CNN...")
    model.fit(train_ds, validation_data=val_ds, epochs=5)

    print(f"Saving CNN model to {CNN_MODEL_PATH}...")
    model.save(CNN_MODEL_PATH)

    # Train SVM on top of CNN features (as per original view logic)
    print("Extracting features for SVM training...")
    # Use the Functional API structure to create the extractor
    feature_extractor = models.Model(inputs=model.input, outputs=model.layers[-2].output)
    
    all_features = []
    all_labels = []
    
    # We use the whole dataset (unshuffled) to get matching features/labels if needed, 
    # but here we just need a training set for SVM.
    for images, labels in train_ds:
        features = feature_extractor.predict(images)
        all_features.append(features)
        all_labels.append(labels.numpy())
    
    X = np.concatenate(all_features)
    y = np.concatenate(all_labels)

    print("Training SVM...")
    svm = SVC(probability=True)
    svm.fit(X, y)

    print(f"Saving SVM model to {SVM_MODEL_PATH}...")
    with open(SVM_MODEL_PATH, 'wb') as f:
        pickle.dump(svm, f)

    print("Training complete! You can now run the server.")

if __name__ == "__main__":
    train_models()
