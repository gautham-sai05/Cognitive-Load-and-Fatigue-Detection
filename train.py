import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras import applications, layers, models, callbacks

# ===== CONFIG =====
DATASET_DIR = "dataset_final"
IMG_SIZE = (96, 96)
BATCH_SIZE = 32
EPOCHS = 20

MODEL_PATH = "model.h5"
CLASS_INDEX_PATH = "class_indices.json"

# ===== DATA GENERATOR =====
datagen = tf.keras.preprocessing.image.ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=15,
    zoom_range=0.15,
    brightness_range=[0.75, 1.25],  # slightly wider for real-world
    horizontal_flip=True,
    width_shift_range=0.1,
    height_shift_range=0.1
)

train_gen = datagen.flow_from_directory(
    DATASET_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training',
    shuffle=True
)

val_gen = datagen.flow_from_directory(
    DATASET_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation',
    shuffle=False
)

# ===== SAVE CLASS MAP =====
with open(CLASS_INDEX_PATH, "w") as f:
    json.dump(train_gen.class_indices, f)

print("Class mapping:", train_gen.class_indices)

# ===== CLASS WEIGHTS =====
class_counts = np.bincount(train_gen.classes)

class_weights = {
    i: float(class_counts.max() / c)
    for i, c in enumerate(class_counts)
}

print("Class weights:", class_weights)

# ===== MODEL =====
base_model = applications.MobileNetV2(
    input_shape=(96, 96, 3),
    include_top=False,
    weights='imagenet'
)

# Freeze early layers
for layer in base_model.layers[:-40]:
    layer.trainable = False

# Fine-tune last layers
for layer in base_model.layers[-40:]:
    layer.trainable = True

# ===== CUSTOM HEAD =====
x = base_model.output
x = layers.GlobalAveragePooling2D()(x)
x = layers.BatchNormalization()(x)
x = layers.Dense(128, activation='relu')(x)
x = layers.Dropout(0.5)(x)
x = layers.Dense(64, activation='relu')(x)   # 🔥 extra layer (helps subtle classes)
x = layers.Dropout(0.3)(x)
output = layers.Dense(3, activation='softmax')(x)

model = models.Model(inputs=base_model.input, outputs=output)

# ===== COMPILE =====
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=5e-5),
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
    metrics=['accuracy']
)

model.summary()

# ===== CALLBACKS =====
cb = [
    callbacks.EarlyStopping(
        monitor='val_accuracy',
        patience=4,
        restore_best_weights=True
    ),
    callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        patience=2,
        factor=0.5,
        min_lr=1e-6
    ),
    callbacks.ModelCheckpoint(
        MODEL_PATH,
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    )
]

# ===== TRAIN =====
history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=cb
)

# ===== SAVE =====
model.save(MODEL_PATH)
print("Model saved as model.h5")