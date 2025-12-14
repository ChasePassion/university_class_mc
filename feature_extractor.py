import os
import json
import torch
import torchvision.transforms as transforms
import torchvision.models as models
from PIL import Image
import numpy as np
from tqdm import tqdm
from image_handle import adaptive_scalar_quantization
import cv2


def get_feature_extractor(model_name='resnet18'):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if model_name == 'resnet18':
        model = models.resnet18(pretrained=True)
    elif model_name == 'resnet50':
        model = models.resnet50(pretrained=True)
    else:
        raise ValueError(f"不支持的模型: {model_name}")

    feature_extractor = torch.nn.Sequential(*list(model.children())[:-1])
    feature_extractor = feature_extractor.to(device).eval()
    return feature_extractor, device


def extract_features_from_labels(label_path, output_path, model_name='resnet18'):
    with open(label_path, 'r') as f:
        labels = json.load(f)

    extractor, device = get_feature_extractor(model_name)
    transform = transforms.Compose([
        transforms.Resize(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    features = []
    for item in tqdm(labels, desc="提取特征"):
        img = Image.open(item['image_path']).convert('RGB')
        img_tensor = transform(img).unsqueeze(0).to(device)

        with torch.no_grad():
            feat = extractor(img_tensor).squeeze().cpu().numpy()

        features.append({
            'image_path': item['image_path'],
            'class_label': item['class_label'],
            'adv_label': item['adv_label'],
            'features': feat.tolist()
        })

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(features, f, indent=2)

    return features


def process_test_images(test_dir, output_dir):
    for root, _, files in os.walk(test_dir):
        for file in files:
            if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                img_path = os.path.join(root, file)
                rel_path = os.path.relpath(root, test_dir)
                save_dir = os.path.join(output_dir, rel_path)
                os.makedirs(save_dir, exist_ok=True)

                img = cv2.imread(img_path)
                processed = adaptive_scalar_quantization(img)
                cv2.imwrite(os.path.join(save_dir, file), processed)