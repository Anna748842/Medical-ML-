"""
Script to generate synthetic medical sample dataset for testing the pipeline.
Creates classes under dataset/train, dataset/val, and dataset/test.
"""
import os
import random
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

def make_directories():
    base = os.path.join(os.path.dirname(__file__), "dataset")
    dirs = [
        os.path.join(base, "train", "benign"),
        os.path.join(base, "train", "malignant"),
        os.path.join(base, "val", "benign"),
        os.path.join(base, "val", "malignant"),
        os.path.join(base, "test"),
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
    return base

def generate_medical_image(label_type="benign", size=(224, 224)):
    # Create noisy background representing medical scan/tissue (grayscale/RGB)
    arr = np.random.normal(loc=120, scale=25, size=(size[1], size[0])).astype(np.uint8)
    img = Image.fromarray(arr, mode='L').convert('RGB')
    draw = ImageDraw.Draw(img)

    # Draw synthetic lesion patterns
    center_x = random.randint(size[0]//3, 2*size[0]//3)
    center_y = random.randint(size[1]//3, 2*size[1]//3)
    radius = random.randint(25, 45)

    if label_type == "benign":
        # Smooth regular circle/ellipse
        bbox = [center_x - radius, center_y - radius, center_x + radius, center_y + radius]
        draw.ellipse(bbox, fill=(60, 60, 65), outline=(90, 90, 95))
    elif label_type == "malignant":
        # Irregular star/polygon shape
        points = []
        num_pts = random.randint(7, 12)
        for i in range(num_pts):
            angle = (2 * np.pi * i) / num_pts
            r = radius + random.randint(-15, 20)
            px = center_x + int(r * np.cos(angle))
            py = center_y + int(r * np.sin(angle))
            points.append((px, py))
        draw.polygon(points, fill=(200, 190, 180), outline=(230, 220, 210))
    else:
        # Random mix for test set
        if random.random() > 0.5:
            bbox = [center_x - radius, center_y - radius, center_x + radius, center_y + radius]
            draw.ellipse(bbox, fill=(70, 70, 75))
        else:
            bbox = [center_x - radius//2, center_y - radius//2, center_x + radius//2, center_y + radius//2]
            draw.rectangle(bbox, fill=(180, 180, 180))

    img = img.filter(ImageFilter.GaussianBlur(radius=random.choice([1.0, 1.5, 2.0])))
    return img

def main():
    base = make_directories()
    print("Generating synthetic medical dataset in", base)

    # Generate train
    for i in range(1, 26):
        img = generate_medical_image("benign")
        img.save(os.path.join(base, "train", "benign", f"benign_{i:03d}.jpg"))
        
        img = generate_medical_image("malignant")
        img.save(os.path.join(base, "train", "malignant", f"malignant_{i:03d}.jpg"))

    # Generate val
    for i in range(1, 11):
        img = generate_medical_image("benign")
        img.save(os.path.join(base, "val", "benign", f"benign_val_{i:03d}.jpg"))
        
        img = generate_medical_image("malignant")
        img.save(os.path.join(base, "val", "malignant", f"malignant_val_{i:03d}.jpg"))

    # Generate test
    for i in range(1, 11):
        img = generate_medical_image("test")
        img.save(os.path.join(base, "test", f"test_{i:03d}.jpg"))

    print("Finished generating dataset:")
    print(" - train/benign: 25 images")
    print(" - train/malignant: 25 images")
    print(" - val/benign: 10 images")
    print(" - val/malignant: 10 images")
    print(" - test: 10 images")

if __name__ == "__main__":
    main()

