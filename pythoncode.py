# Full Python Implementation

## IoT-Based Neocortex-Inspired Framework for Sheath Blight Prediction in Paddy Plants

```python
# ============================================================
# IoT-Based Neocortex-Inspired Framework
# For Sheath Blight Prediction in Paddy Plants
# ============================================================
# FULL END-TO-END IMPLEMENTATION
# ============================================================

import os
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix

import tensorflow as tf
from tensorflow.keras.layers import *
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.callbacks import ReduceLROnPlateau
from tensorflow.keras.utils import to_categorical

# ============================================================
# CONFIGURATION
# ============================================================

CSV_PATH = "/content/drive/MyDrive/IoT_Sheath_Blight/iot_dataset.csv"

WINDOW_SIZE = 10
NUM_CLASSES = 4
BATCH_SIZE = 32
EPOCHS = 100
LEARNING_RATE = 0.0001

# ============================================================
# LOAD DATASET
# ============================================================

print("\nLoading Dataset...")



df = pd.read_csv(CSV_PATH)

print(df.head())
print(df.shape)

# ============================================================
# LABEL ENCODING
# ============================================================

label_map = {
    "Healthy": 0,
    "Low": 1,
    "Medium": 2,
    "High": 3
}

if df["label"].dtype == object:
    df["label"] = df["label"].map(label_map)

# ============================================================
# FEATURE / LABEL SPLIT
# ============================================================

X = df.drop("label", axis=1).values
Y = df["label"].values

# ============================================================
# NORMALIZATION
# ============================================================

print("\nNormalizing Features...")

scaler = StandardScaler()
X = scaler.fit_transform(X)

# ============================================================
# SLIDING WINDOW CREATION
# ============================================================

print("\nCreating Sliding Windows...")


def create_windows(features, labels, window_size):

    X_windows = []
    Y_windows = []

    for i in range(len(features) - window_size):

        X_windows.append(features[i:i + window_size])
        Y_windows.append(labels[i + window_size])

    return np.array(X_windows), np.array(Y_windows)


X, Y = create_windows(X, Y, WINDOW_SIZE)

print("Windowed Feature Shape :", X.shape)
print("Windowed Label Shape   :", Y.shape)

# ============================================================
# TRAIN TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    Y,
    test_size=0.2,
    random_state=42,
    stratify=Y
)

# ============================================================
# ONE HOT ENCODING
# ============================================================

Y_train = to_categorical(y_train, NUM_CLASSES)
Y_test = to_categorical(y_test, NUM_CLASSES)

# ============================================================
# ABCRE MODULE
# Agro-Biologically Constrained Risk Encoding
# ============================================================


def ABCRE_Module(inputs):

    # ========================================================
    # Environmental Interaction Encoding
    # ========================================================

    bilinear_1 = Conv1D(
        64,
        kernel_size=3,
        padding='same',
        activation='relu'
    )(inputs)

    bilinear_2 = Conv1D(
        64,
        kernel_size=5,
        padding='same',
        activation='relu'
    )(inputs)

    interaction = Multiply()([
        bilinear_1,
        bilinear_2
    ])

    # ========================================================
    # Temporal Persistence Encoding
    # ========================================================

    tcn_1 = Conv1D(
        128,
        kernel_size=3,
        dilation_rate=1,
        padding='causal',
        activation='relu'
    )(interaction)

    tcn_2 = Conv1D(
        128,
        kernel_size=3,
        dilation_rate=2,
        padding='causal',
        activation='relu'
    )(tcn_1)

    tcn_3 = Conv1D(
        128,
        kernel_size=3,
        dilation_rate=4,
        padding='causal',
        activation='relu'
    )(tcn_2)

    # ========================================================
    # Semantic Risk Encoding
    # ========================================================

    semantic = Dense(
        128,
        activation='relu'
    )(tcn_3)

    semantic = Dropout(0.3)(semantic)

    # ========================================================
    # Adaptive Fungal Favorability Prior
    # ========================================================

    ffi = GlobalAveragePooling1D()(semantic)

    ffi = Dense(
        64,
        activation='relu'
    )(ffi)

    ffi = Dense(
        32,
        activation='sigmoid'
    )(ffi)

    return semantic, ffi

# ============================================================
# PRAF MODULE
# Phenological Risk Adaptation Framework
# ============================================================


def PRAF_Module(semantic_features, ffi_vector):

    # ========================================================
    # Phenological State Encoding
    # ========================================================

    phenology = LSTM(
        64,
        return_sequences=True
    )(semantic_features)

    phenology = LayerNormalization()(phenology)

    # ========================================================
    # Phenological Gating
    # ========================================================

    gate = Dense(
        64,
        activation='sigmoid'
    )(phenology)

    gated_features = Multiply()([
        phenology,
        gate
    ])

    # ========================================================
    # Merge with Fungal Favorability Index
    # ========================================================

    ffi_expand = RepeatVector(
        gated_features.shape[1]
    )(ffi_vector)

    adapted = Concatenate()([
        gated_features,
        ffi_expand
    ])

    return adapted

# ============================================================
# GRAPH ATTENTION LAYER
# ============================================================

class GraphAttentionLayer(tf.keras.layers.Layer):

    def __init__(self, units):
        super(GraphAttentionLayer, self).__init__()
        self.units = units

    def build(self, input_shape):

        self.W = self.add_weight(
            shape=(input_shape[-1], self.units),
            initializer='glorot_uniform',
            trainable=True
        )

        self.a = self.add_weight(
            shape=(2 * self.units, 1),
            initializer='glorot_uniform',
            trainable=True
        )

    def call(self, inputs):

        h = tf.matmul(inputs, self.W)

        N = tf.shape(h)[1]

        a_input = tf.concat([
            tf.repeat(h, repeats=N, axis=1),
            tf.tile(h, [1, N, 1])
        ], axis=-1)

        e = tf.nn.leaky_relu(
            tf.matmul(a_input, self.a)
        )

        attention = tf.nn.softmax(e, axis=1)

        output = attention * h

        return output

# ============================================================
# NPCLM MODULE
# Neocortex-Inspired Predictive Cognitive Learning Module
# ============================================================


def NPCLM_Module(inputs):

    # ========================================================
    # Graph-Attentive Relational Learning
    # ========================================================

    graph_features = GraphAttentionLayer(128)(inputs)

    # ========================================================
    # Associative Memory Retrieval
    # ========================================================

    memory_branch = Bidirectional(
        LSTM(
            128,
            return_sequences=True
        )
    )(graph_features)

    # ========================================================
    # Predictive Coding Network
    # ========================================================

    predictive = Bidirectional(
        LSTM(
            256,
            return_sequences=True
        )
    )(memory_branch)

    predictive = LayerNormalization()(predictive)

    predictive = MultiHeadAttention(
        num_heads=4,
        key_dim=64
    )(
        predictive,
        predictive
    )

    predictive = Dropout(0.3)(predictive)

    # ========================================================
    # Predictive Error Adaptation
    # ========================================================

    error_branch = Conv1D(
        128,
        kernel_size=3,
        padding='same',
        activation='relu'
    )(predictive)

    predictive = Add()([
        predictive,
        error_branch
    ])

    # ========================================================
    # Mixture Density Forecasting
    # ========================================================

    pooled = GlobalAveragePooling1D()(predictive)

    dense_1 = Dense(
        256,
        activation='relu'
    )(pooled)

    dense_1 = Dropout(0.4)(dense_1)

    dense_2 = Dense(
        128,
        activation='relu'
    )(dense_1)

    dense_2 = Dropout(0.3)(dense_2)

    output = Dense(
        NUM_CLASSES,
        activation='softmax'
    )(dense_2)

    return output

# ============================================================
# BUILD COMPLETE MODEL
# ============================================================

print("\nBuilding Model...")

input_layer = Input(shape=(X_train.shape[1], X_train.shape[2]))

# ============================================================
# ABCRE
# ============================================================

semantic_features, ffi_vector = ABCRE_Module(input_layer)

# ============================================================
# PRAF
# ============================================================

phenology_features = PRAF_Module(
    semantic_features,
    ffi_vector
)

# ============================================================
# NPCLM
# ============================================================

output_layer = NPCLM_Module(phenology_features)

# ============================================================
# FINAL MODEL
# ============================================================

model = Model(
    inputs=input_layer,
    outputs=output_layer
)

# ============================================================
# COMPILE MODEL
# ============================================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE
    ),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# ============================================================
# MODEL SUMMARY
# ============================================================

model.summary()

# ============================================================
# CALLBACKS
# ============================================================

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=15,
    restore_best_weights=True
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=5,
    verbose=1
)

# ============================================================
# TRAIN MODEL
# ============================================================

print("\nTraining Model...")

history = model.fit(
    X_train,
    Y_train,
    validation_split=0.2,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=[early_stop, reduce_lr],
    verbose=1
)

# ============================================================
# EVALUATION
# ============================================================

print("\nEvaluating Model...")

predictions = model.predict(X_test)

predicted_labels = np.argmax(predictions, axis=1)
true_labels = np.argmax(Y_test, axis=1)

accuracy = accuracy_score(
    true_labels,
    predicted_labels
)

print("\nAccuracy :", accuracy)

print("\nClassification Report\n")

print(classification_report(
    true_labels,
    predicted_labels
))

print("\nConfusion Matrix\n")

print(confusion_matrix(
    true_labels,
    predicted_labels
))

# ============================================================
# SAVE MODEL
# ============================================================

MODEL_SAVE_PATH = "/content/drive/MyDrive/IoT_Sheath_Blight/NPCLM_Model.h5"

model.save(MODEL_SAVE_PATH)

print("\nModel Saved Successfully")
print(MODEL_SAVE_PATH)

# ============================================================
# SAVE SCALER
# ============================================================

import joblib

SCALER_SAVE_PATH = "/content/drive/MyDrive/IoT_Sheath_Blight/scaler.pkl"

joblib.dump(scaler, SCALER_SAVE_PATH)

print("\nScaler Saved Successfully")

# ============================================================
# PREDICTION FUNCTION
# ============================================================


def predict_disease_risk(new_data_sequence):

    # ========================================================
    # LOAD MODEL
    # ========================================================

    loaded_model = tf.keras.models.load_model(
        MODEL_SAVE_PATH,
        custom_objects={
            'GraphAttentionLayer': GraphAttentionLayer
        }
    )

    loaded_scaler = joblib.load(SCALER_SAVE_PATH)

    # ========================================================
    # NORMALIZE
    # ========================================================

    new_data_sequence = loaded_scaler.transform(
        new_data_sequence
    )

    # ========================================================
    # RESHAPE
    # ========================================================

    new_data_sequence = np.expand_dims(
        new_data_sequence,
        axis=0
    )

    # ========================================================
    # PREDICT
    # ========================================================

    pred = loaded_model.predict(new_data_sequence)

    pred_class = np.argmax(pred)

    confidence = np.max(pred)

    classes = {
        0: "Healthy",
        1: "Low Risk",
        2: "Medium Risk",
        3: "High Risk"
    }

    print("\nPrediction :", classes[pred_class])
    print("Confidence :", confidence)

    return classes[pred_class], confidence

# ============================================================
# SAMPLE PREDICTION
# ============================================================

sample_input = X_test[0]

predict_disease_risk(sample_input)

# ============================================================
# TRAINING VISUALIZATION
# ============================================================

import matplotlib.pyplot as plt

# ============================================================
# ACCURACY GRAPH
# ============================================================

plt.figure(figsize=(8, 5))

plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])

plt.title('Model Accuracy')
plt.ylabel('Accuracy')
plt.xlabel('Epoch')

plt.legend(['Train', 'Validation'])

plt.show()

# ============================================================
# LOSS GRAPH
# ============================================================

plt.figure(figsize=(8, 5))

plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])

plt.title('Model Loss')
plt.ylabel('Loss')
plt.xlabel('Epoch')

plt.legend(['Train', 'Validation'])

plt.show()


