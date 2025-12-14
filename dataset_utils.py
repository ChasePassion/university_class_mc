import os
import json
import numpy as np
import torchvision
import torchvision.transforms as transforms
from PIL import Image
import torch
from tqdm import tqdm
from torchvision.transforms.functional import resize

CIFAR10_CONFIG = {
    'num_classes': 10,
    'class_names': ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck'),
    'samples_per_class': 5000,
    'train_ratio': 0.8,
    'train_samples_per_class': 4000,
    'test_samples_per_class': 1000,
    'total_train_samples': 40000,
    'total_test_samples': 10000
}


def check_dataset_exists():
    print("=== 检查数据集是否已存在 ===")
    # 1. 检查文件夹结构
    required_dirs = [
        './data/train',
        './data/test/clean',
        './data/test/noise'
    ]
    for dir_path in required_dirs:
        if not os.path.exists(dir_path):
            print(f"文件夹不存在：{dir_path}")
            return False

    train_dir = './data/train'
    for cls_name in CIFAR10_CONFIG['class_names']:
        cls_dir = os.path.join(train_dir, cls_name)
        if not os.path.exists(cls_dir):
            print(f"训练集类别文件夹缺失：{cls_dir}")
            return False
        file_count = len([f for f in os.listdir(cls_dir) if f.endswith('.png')])
        if file_count != CIFAR10_CONFIG['train_samples_per_class']:
            print(f"训练集{cls_name}类别样本数错误（实际：{file_count}，期望：{CIFAR10_CONFIG['train_samples_per_class']}）")
            return False

    test_clean_dir = './data/test/clean'
    test_noise_dir = './data/test/noise'
    for cls_name in CIFAR10_CONFIG['class_names']:
        clean_cls_dir = os.path.join(test_clean_dir, cls_name)
        if not os.path.exists(clean_cls_dir):
            print(f"测试集干净样本类别文件夹缺失：{clean_cls_dir}")
            return False
        clean_count = len([f for f in os.listdir(clean_cls_dir) if f.endswith('.png')])
        if clean_count != CIFAR10_CONFIG['test_samples_per_class'] // 2:
            print(f"测试集{cls_name}干净样本数错误（实际：{clean_count}，期望：500）")
            return False

        noise_cls_dir = os.path.join(test_noise_dir, cls_name)
        if not os.path.exists(noise_cls_dir):
            print(f"测试集对抗样本类别文件夹缺失：{noise_cls_dir}")
            return False
        noise_count = len([f for f in os.listdir(noise_cls_dir) if f.endswith('.png')])
        if noise_count != CIFAR10_CONFIG['test_samples_per_class'] // 2:
            print(f"测试集{cls_name}对抗样本数错误（实际：{noise_count}，期望：500）")
            return False

    required_labels = [
        './data/train_labels.json',
        './data/test_labels.json'
    ]
    for label_path in required_labels:
        if not os.path.exists(label_path):
            print(f"标签文件缺失：{label_path}")
            return False
        try:
            with open(label_path, 'r') as f:
                labels = json.load(f)
            # 检查训练集标签数量
            if 'train' in label_path and len(labels) != CIFAR10_CONFIG['total_train_samples']:
                print(f"训练集标签数错误（实际：{len(labels)}，期望：{CIFAR10_CONFIG['total_train_samples']}）")
                return False
            # 检查测试集标签数量
            if 'test' in label_path and len(labels) != CIFAR10_CONFIG['total_test_samples']:
                print(f"测试集标签数错误（实际：{len(labels)}，期望：{CIFAR10_CONFIG['total_test_samples']}）")
                return False
        except Exception as e:
            print(f"标签文件格式错误：{label_path}，错误信息：{str(e)}")
            return False

    print("=== 数据集已存在且校验通过！跳过生成步骤 ===")
    return True


def split_cifar10(train_ratio=0.8, seed=42):
    print("正在加载CIFAR10数据集...")
    transform = transforms.Compose([transforms.ToTensor()])
    full_dataset = torchvision.datasets.CIFAR10(
        root='./data', train=True, download=True, transform=transform
    )
    print("数据集加载完成！开始按类别拆分...")

    class_indices = {i: [] for i in range(10)}
    for idx, (_, label) in tqdm(enumerate(full_dataset), desc="按类别分组", total=len(full_dataset)):
        class_indices[label].append(idx)

    train_indices = []
    test_indices = []
    np.random.seed(seed)
    print("开始拆分训练集/测试集（8:2比例，按类别均分）...")
    for cls in tqdm(range(10), desc="处理类别"):
        indices = class_indices[cls]
        np.random.shuffle(indices)
        split = int(len(indices) * train_ratio)
        train_indices.extend(indices[:split])
        test_indices.extend(indices[split:])

    print(f"拆分完成！训练集样本数：{len(train_indices)}，测试集样本数：{len(test_indices)}")
    return train_indices, test_indices, full_dataset


def generate_adversarial_samples(train_indices, test_indices, full_dataset):
    if check_dataset_exists():
        save_dirs = {
            'train': './data/train',
            'test_clean': './data/test/clean',
            'test_noise': './data/test/noise'
        }
        return save_dirs

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = CIFAR10_CONFIG['class_names']

    save_dirs = {
        'train': './data/train',
        'test_clean': './data/test/clean',
        'test_noise': './data/test/noise'
    }
    for dir_path in save_dirs.values():
        os.makedirs(dir_path, exist_ok=True)
        for cls in classes:
            os.makedirs(os.path.join(dir_path, cls), exist_ok=True)

    train_labels = []
    print("\n正在保存训练集图像...")
    for idx in tqdm(train_indices, desc="保存训练集", total=len(train_indices)):
        img_tensor, label = full_dataset[idx]
        cls_name = classes[label]
        save_path = os.path.join(save_dirs['train'], cls_name, f"train_{idx}.png")

        img_np = img_tensor.permute(1, 2, 0).numpy()
        img_np = (img_np * 255).astype(np.uint8)
        Image.fromarray(img_np).save(save_path)

        train_labels.append({
            'image_path': save_path,
            'class_label': label,
            'adv_label': 0  # 训练集都是干净样本
        })

    with open('./data/train_labels.json', 'w') as f:
        json.dump(train_labels, f, indent=2)
    print(f"训练集保存完成！共{len(train_labels)}个样本，标签文件：./data/train_labels.json")

    print("\n正在初始化PGD攻击模型...")
    try:
        model = torchvision.models.resnet18(pretrained=True)
    except:
        model = torchvision.models.resnet18(pretrained=False)
        model.load_state_dict(torch.load(torch.hub.load_state_dict_from_url(
            "https://download.pytorch.org/models/resnet18-f37072fd.pth", trust_repo=True
        )))
    model.fc = torch.nn.Linear(model.fc.in_features, 10)
    model = model.to(device).eval()

    test_labels = []
    test_transform = transforms.Compose([
        transforms.Resize(224),
        transforms.ToTensor()
    ])
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    print("\n正在生成测试集（含对抗样本）...")
    total_test = len(test_indices)
    pbar = tqdm(total=total_test, desc="生成测试集")

    for cls in range(10):
        cls_indices = [idx for idx in test_indices if full_dataset[idx][1] == cls]
        np.random.shuffle(cls_indices)
        split = len(cls_indices) // 2
        noise_indices = set(cls_indices[:split])
        clean_indices = set(cls_indices[split:])

        for idx in cls_indices:
            img, label = full_dataset[idx]
            img_224 = test_transform(Image.fromarray((img.permute(1, 2, 0).numpy() * 255).astype(np.uint8)))
            img_tensor = img_224.unsqueeze(0).to(device)
            label_tensor = torch.tensor([label]).to(device)

            if idx in noise_indices:
                # PGD攻击
                img_adv = pgd_attack(model, img_tensor, label_tensor, normalize)
                save_dir = save_dirs['test_noise']
                adv_label = 1
                save_tensor = img_adv.squeeze(0).detach().cpu()
            else:
                save_dir = save_dirs['test_clean']
                adv_label = 0
                save_tensor = img_tensor.squeeze(0).cpu()

            # 兼容低版本PyTorch（移除antialias参数）
            save_tensor = resize(save_tensor, (32, 32))
            img_np = save_tensor.permute(1, 2, 0).numpy()
            img_np = (img_np * 255).astype(np.uint8)

            cls_name = classes[label]
            save_path = os.path.join(save_dir, cls_name, f"test_{idx}.png")
            Image.fromarray(img_np).save(save_path)

            test_labels.append({
                'image_path': save_path,
                'class_label': label,
                'adv_label': adv_label
            })
            pbar.update(1)

    pbar.close()
    with open('./data/test_labels.json', 'w') as f:
        json.dump(test_labels, f, indent=2)

    adv_count = sum(1 for item in test_labels if item['adv_label'] == 1)
    clean_count = len(test_labels) - adv_count
    print(f"\n测试集生成完成！共{len(test_labels)}个样本（对抗样本：{adv_count}个，干净样本：{clean_count}个）")
    print(f"标签文件：./data/test_labels.json")

    return save_dirs


def pgd_attack(model, img, label, normalize, epsilon=8 / 255, alpha=2 / 255, num_iter=20):
    x = img.clone().detach().requires_grad_(True)
    for _ in range(num_iter):
        outputs = model(normalize(x))
        loss = torch.nn.functional.cross_entropy(outputs, label)
        model.zero_grad()
        loss.backward()
        x = x + alpha * x.grad.sign()
        eta = torch.clamp(x - img, min=-epsilon, max=epsilon)
        x = torch.clamp(img + eta, min=0, max=1).detach().requires_grad_(True)
    return x