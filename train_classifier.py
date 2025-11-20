import os
import tensorflow as tf
from collections import Counter
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input
from tensorflow.keras.optimizers import RMSprop
import matplotlib.pyplot as plt

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 20


base_path = r"C:\Users\HP\Desktop\project2\skin burn dataset"


def load_image_label_pairs(folder):
    folder_path = os.path.join(base_path, folder)
    if not os.path.exists(folder_path):
        raise FileNotFoundError(f"Folder not found: {folder_path}")
    
    image_label_pairs = []


    label_names = sorted([d for d in os.listdir(folder_path) if os.path.isdir(os.path.join(folder_path, d))])
    label_map = {name: idx for idx, name in enumerate(label_names)}
    print(f"Label mapping for '{folder}': {label_map}")

    for label_str in label_names:
        label_dir = os.path.join(folder_path, label_str)
        image_paths = [os.path.join(label_dir, f) for f in os.listdir(label_dir) if f.endswith('.jpg')]

        label = label_map[label_str]
        for img_path in image_paths:
            image_label_pairs.append((img_path, label))
    
    return image_label_pairs

# Function to load test images (no labels)
def load_image_paths(folder):
    folder_path = os.path.join(base_path, folder)
    if not os.path.exists(folder_path):
        raise FileNotFoundError(f"Folder not found: {folder_path}")
    image_paths = [os.path.join(folder_path, f) for f in os.listdir(folder_path) if f.endswith('.jpg')]
    return image_paths


train_data = load_image_label_pairs('train')
val_data = load_image_label_pairs('valid')
test_image_paths = load_image_paths('test')

print("Class distribution in training set:", Counter([label for _, label in train_data]))


data_augmentation = tf.keras.Sequential([
    layers.RandomFlip('horizontal'),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
])


def load_image_and_label(image_path, label):
    image = tf.io.read_file(image_path)
    image = tf.image.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, IMAGE_SIZE)
    image = preprocess_input(image)
    image = data_augmentation(image)
    return image, label

def load_image_only(image_path):
    image = tf.io.read_file(image_path)
    image = tf.image.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, IMAGE_SIZE)
    image = preprocess_input(image)
    return image


def make_dataset(data, augment=True):
    paths, labels = zip(*data)
    dataset = tf.data.Dataset.from_tensor_slices((list(paths), list(labels)))
    dataset = dataset.map(load_image_and_label, num_parallel_calls=tf.data.AUTOTUNE)
    if augment:
        dataset = dataset.shuffle(1000)
    dataset = dataset.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    return dataset

def make_test_dataset(image_paths):
    dataset = tf.data.Dataset.from_tensor_slices(image_paths)
    dataset = dataset.map(lambda x: load_image_only(x), num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    return dataset

train_ds = make_dataset(train_data)
val_ds = make_dataset(val_data, augment=False)
test_ds = make_test_dataset(test_image_paths)


base_model = VGG16(weights="imagenet", include_top=False, input_shape=(224,224,3))
base_model.trainable = False

model = models.Sequential([
    base_model,
    layers.Flatten(),
    layers.Dense(50, activation='relu'),
    layers.Dense(20, activation='relu'),
    layers.Dense(len(set(label for _, label in train_data)), activation='softmax')  
])

model.compile(optimizer=RMSprop(learning_rate=1e-4),
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

early_stop = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)


history = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=[early_stop])

model.save(r'C:\Users\HP\Desktop\project2\skin_burn_classifier_vgg16_model')


plt.plot(history.history['accuracy'], label='train_acc')
plt.plot(history.history['val_accuracy'], label='val_acc')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.show()


predictions = model.predict(test_ds)
predicted_classes = predictions.argmax(axis=1)
with open(r'C:\Users\HP\Desktop\project2\test_predictions.txt', 'w') as f:
    for img_path, pred in zip(test_image_paths, predicted_classes):
        f.write(f"{os.path.basename(img_path)} {pred}\n")

print("Test predictions saved to 'test_predictions.txt'")
