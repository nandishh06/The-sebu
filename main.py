# main.py
# Apple Dataset Generator for "The sebu"
# Generates realistic variations of Indian apple breeds using Keras

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Suppress TensorFlow warnings

import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array

# -------------------------------
# CONFIGURATION
# -------------------------------
INPUT_DIR = "Input sebu"
OUTPUT_DIR = "Generated sebu"
IMAGE_SIZE = (224, 224)
TARGET_IMAGES_PER_BREED = 1500

# List of Indian apple breeds and their image files
apple_breeds = {
    "Sunehari": "sunehari apple.png",
    "Splendour": "splendour apple.png",
    "Sharbati": "sharbati apple.png",
    "Maharaji": "maharaji apple.png",
    "Lal Ambri": "lal ambri apple.png",
    "Himsona": "himsona apple.png",
    "Himkiran": "himkiran apple.png",
    "Himachal": "himachal apple.png",
    "Early Choice": "early choice apple.png"
}

# Image augmentation settings
datagen = ImageDataGenerator(
    rotation_range=30,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.3,
    horizontal_flip=True,
    brightness_range=[0.7, 1.3],
    fill_mode='nearest',
    rescale=1.0/255  # Normalize pixel values
)

# -------------------------------
# GENERATE AUGMENTED IMAGES
# -------------------------------
os.makedirs(OUTPUT_DIR, exist_ok=True)

for breed_name, image_file in apple_breeds.items():
    input_path = os.path.join(INPUT_DIR, image_file)
    
    if not os.path.exists(input_path):
        print(f"⚠️ Missing: {input_path} — Skipping {breed_name}")
        continue

    # Create output folder for this breed
    breed_output = os.path.join(OUTPUT_DIR, breed_name)
    os.makedirs(breed_output, exist_ok=True)

    print(f"\n🚀 Generating dataset for: {breed_name}")
    print(f"   Base Image: {image_file}")
    print(f"   Output: {breed_output}/")

    # Load and preprocess image
    img = load_img(input_path, target_size=IMAGE_SIZE)
    x = img_to_array(img)
    x = np.expand_dims(x, axis=0)

    # Generate augmented images
    i = 0
    for batch in datagen.flow(
        x,
        batch_size=1,
        save_to_dir=breed_output,
        save_prefix=breed_name.lower(),
        save_format='jpeg'
    ):
        i += 1
        if i % 100 == 0:
            print(f"   ✅ Generated {i}/{TARGET_IMAGES_PER_BREED}")
        if i >= TARGET_IMAGES_PER_BREED:
            break

    print(f"✅ Completed: {breed_name} — {TARGET_IMAGES_PER_BREED} images saved")

print("\n🎉 ALL DATASETS GENERATED!")
print(f"📁 Check: {os.path.abspath(OUTPUT_DIR)}")