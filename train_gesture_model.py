import os
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Parameters
DATA_DIR = 'gesture_data'
IMG_SIZE = 96  # MobileNetV2 default is 96x96 or higher
BATCH_SIZE = 16
EPOCHS = 50
MODEL_PATH = 'gesture_model.h5'

# Get gesture classes
if not os.path.exists(DATA_DIR):
    print('No gesture data found. Please collect gesture images first.')
    exit(1)
classes = sorted([d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d))])
if not classes:
    print('No gesture classes found in gesture_data/.')
    exit(1)
print(f'Found gesture classes: {classes}')

# Data generator with augmentation
train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.15,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest',
    validation_split=0.2
)
val_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    validation_split=0.2
)

def rgb_flow_from_directory(datagen, subset):
    # Use color_mode='rgb' to get 3 channels
    return datagen.flow_from_directory(
        DATA_DIR,
        target_size=(IMG_SIZE, IMG_SIZE),
        color_mode='rgb',
        classes=classes,
        class_mode='categorical',
        batch_size=BATCH_SIZE,
        subset=subset,
        shuffle=True
    )

train_gen = rgb_flow_from_directory(train_datagen, 'training')
val_gen = rgb_flow_from_directory(val_datagen, 'validation')

# Transfer Learning Model
base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
base_model.trainable = False  # Freeze base model

inputs = Input(shape=(IMG_SIZE, IMG_SIZE, 3))
x = base_model(inputs, training=False)
x = GlobalAveragePooling2D()(x)
x = Dropout(0.3)(x)
outputs = Dense(len(classes), activation='softmax')(x)
model = Model(inputs, outputs)

model.compile(optimizer=Adam(learning_rate=0.001), loss='categorical_crossentropy', metrics=['accuracy'])

# Training
print('Starting transfer learning training...')
callbacks = [EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)]
history = model.fit(
    train_gen,
    epochs=EPOCHS,
    validation_data=val_gen,
    callbacks=callbacks
)

# Optionally unfreeze and fine-tune
print('Fine-tuning the top layers of the base model...')
base_model.trainable = True
model.compile(optimizer=Adam(learning_rate=1e-5), loss='categorical_crossentropy', metrics=['accuracy'])
history_finetune = model.fit(
    train_gen,
    epochs=10,  # Short fine-tuning
    validation_data=val_gen,
    callbacks=callbacks
)

# Save model
model.save(MODEL_PATH)
print(f'Model saved as {MODEL_PATH}')

# --- Confusion Matrix and Accuracy Report ---
print('Evaluating on validation set...')
val_gen.reset()
y_true = []
y_pred = []
for i in range(len(val_gen)):
    x, y = val_gen[i]
    preds = model.predict(x)
    y_true.extend(np.argmax(y, axis=1))
    y_pred.extend(np.argmax(preds, axis=1))
    if (i+1)*val_gen.batch_size >= val_gen.samples:
        break
print(classification_report(y_true, y_pred, target_names=classes))
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix')
plt.tight_layout()
plt.show() 