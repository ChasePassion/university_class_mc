import os
import json
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, accuracy_score, recall_score, f1_score, precision_score
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

from dataset_utils import split_cifar10, generate_adversarial_samples
from feature_extractor import extract_features_from_labels, process_test_images
from classifiers import RandomForestClassifier, visualize_results, plot_prediction_comparison


def load_features(feature_path):
    with open(feature_path, 'r') as f:
        data = json.load(f)

    X = np.array([item['features'] for item in data])
    y_class = np.array([item['class_label'] for item in data])
    y_adv = np.array([item['adv_label'] for item in data])
    paths = [item['image_path'] for item in data]

    return X, y_class, y_adv, paths


def check_classifier_weight_exists(classifier):
    weight_path = os.path.join('./models', f"{classifier.name}_weights.pt")
    return os.path.exists(weight_path)


def get_next_run_number():
    results_dir = './results'
    os.makedirs(results_dir, exist_ok=True)

    run_folders = [f for f in os.listdir(results_dir) if
                   f.startswith('run_') and os.path.isdir(os.path.join(results_dir, f))]

    if not run_folders:
        return 1

    run_numbers = []
    for folder in run_folders:
        try:
            num = int(folder.split('_')[1])
            run_numbers.append(num)
        except:
            continue

    return max(run_numbers) + 1 if run_numbers else 1


def save_metrics_to_txt(metrics, save_path):
    with open(save_path, 'w', encoding='utf-8') as f:
        f.write("=" * 50 + "\n")
        f.write("对抗样本检测评估指标\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"分类器名称：{metrics['classifier_name']}\n")
        f.write(f"运行时间：{pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write("1. 混淆矩阵相关\n")
        f.write(f"   真阴性(TN)：{metrics['tn']}（真实干净，检测为干净）\n")
        f.write(f"   假阳性(FP)：{metrics['fp']}（真实干净，误检测为对抗）\n")
        f.write(f"   假阴性(FN)：{metrics['fn']}（真实对抗，误检测为干净）\n")
        f.write(f"   真阳性(TP)：{metrics['tp']}（真实对抗，检测为对抗）\n\n")
        f.write("2. 核心评估指标\n")
        f.write(f"   准确率(Accuracy)：{metrics['accuracy']:.4f}\n")
        f.write(f"   精确率(Precision)：{metrics['precision']:.4f}\n")
        f.write(f"   召回率(Recall)：{metrics['recall']:.4f}\n")
        f.write(f"   F1值(F1-Score)：{metrics['f1']:.4f}\n\n")
        f.write("3. 分类器基础性能\n")
        f.write(f"   第一次分类准确率（原始测试集）：{metrics['acc1']:.4f}\n")
        f.write(f"   第二次分类准确率（处理后测试集）：{metrics['acc2']:.4f}\n")
        f.write("=" * 50 + "\n")


def plot_train_set_scatter_2d(X_train, y_train, save_path):
    print("\n=== 生成训练集二维散点图（PCA降维）===")
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False

    print(f"训练集特征维度：{X_train.shape}（样本数×特征数）")
    pca = PCA(n_components=2, random_state=42)
    X_train_2d = pca.fit_transform(X_train)
    print(f"PCA降维后维度：{X_train_2d.shape}（样本数×2维）")

    var1 = pca.explained_variance_ratio_[0]
    var2 = pca.explained_variance_ratio_[1]
    total_var = sum(pca.explained_variance_ratio_)
    print(f"PCA解释方差比例：维度1={var1:.4f}，维度2={var2:.4f}（累计：{total_var:.4f}）")

    cifar10_classes = ['飞机', '汽车', '鸟', '猫', '鹿', '狗', '青蛙', '马', '船', '卡车']
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FECA57',
              '#FF9FF3', '#54A0FF', '#5F27CD', '#00D2D3', '#FF7675']

    plt.figure(figsize=(12, 8))
    for i in range(10):
        mask = (y_train == i)
        plt.scatter(
            X_train_2d[mask, 0],
            X_train_2d[mask, 1],
            c=colors[i],
            label=cifar10_classes[i],
            alpha=0.6,
            s=20,
            edgecolors='white',
            linewidth=0.3
        )

    plt.xlabel(f'PCA维度1（解释方差：{var1:.4f}）', fontsize=12)
    plt.ylabel(f'PCA维度2（解释方差：{var2:.4f}）', fontsize=12)
    plt.title('训练集特征二维散点图（PCA降维）', fontsize=14, fontweight='bold', pad=20)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=10)
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.tight_layout()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"训练集二维散点图已保存至：{save_path}")
    plt.show()


def plot_train_set_scatter_3d(X_train, y_train, save_path):
    print("\n=== 生成训练集三维散点图（PCA降维）===")
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False

    print(f"训练集特征维度：{X_train.shape}（样本数×特征数）")
    pca_3d = PCA(n_components=3, random_state=42)
    X_train_3d = pca_3d.fit_transform(X_train)
    print(f"PCA降维后维度：{X_train_3d.shape}（样本数×3维）")

    var1 = pca_3d.explained_variance_ratio_[0]
    var2 = pca_3d.explained_variance_ratio_[1]
    var3 = pca_3d.explained_variance_ratio_[2]
    total_var = sum(pca_3d.explained_variance_ratio_)
    print(f"PCA解释方差比例：维度1={var1:.4f}，维度2={var2:.4f}，维度3={var3:.4f}（累计：{total_var:.4f}）")

    cifar10_classes = ['飞机', '汽车', '鸟', '猫', '鹿', '狗', '青蛙', '马', '船', '卡车']
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FECA57',
              '#FF9FF3', '#54A0FF', '#5F27CD', '#00D2D3', '#FF7675']

    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection='3d')

    for i in range(10):
        mask = (y_train == i)
        ax.scatter(
            X_train_3d[mask, 0],
            X_train_3d[mask, 1],
            X_train_3d[mask, 2],
            c=colors[i],
            label=cifar10_classes[i],
            alpha=0.6,
            s=15,
            edgecolors='white',
            linewidth=0.2
        )

    ax.set_xlabel(f'PCA维度1（解释方差：{var1:.4f}）', fontsize=11)
    ax.set_ylabel(f'PCA维度2（解释方差：{var2:.4f}）', fontsize=11)
    ax.set_zlabel(f'PCA维度3（解释方差：{var3:.4f}）', fontsize=11)
    ax.set_title('训练集特征三维散点图（PCA降维）', fontsize=14, fontweight='bold', pad=30)
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=10)
    ax.view_init(elev=20, azim=45)  # 默认视角

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0.5)
    print(f"训练集三维散点图已保存至：{save_path}")
    plt.show()


def main():
    run_num = get_next_run_number()
    run_dir = f'./results/run_{run_num}'
    os.makedirs(run_dir, exist_ok=True)
    print(f"=== 当前运行序号：{run_num}，结果保存至：{run_dir} ===")

    print("\n=== 准备数据集 ===")
    train_indices, test_indices, full_dataset = split_cifar10()
    dirs = generate_adversarial_samples(train_indices, test_indices, full_dataset)

    print("\n=== 提取特征 ===")
    # TODO 提取特征（可替换为其他特征提取方法）
    train_feature_path = './features/train_features.json'
    if not os.path.exists(train_feature_path):
        train_feats = extract_features_from_labels(
            './data/train_labels.json',
            train_feature_path,
            model_name='resnet50'
        )
    else:
        print(f"训练集特征已存在：{train_feature_path}，跳过提取")

    test_feature_path = './features/test_features.json'
    if not os.path.exists(test_feature_path):
        test_feats = extract_features_from_labels(
            './data/test_labels.json',
            test_feature_path,
            model_name='resnet50'
        )
    else:
        print(f"测试集特征已存在：{test_feature_path}，跳过提取")

    print("\n=== 分类器权重检查与加载 ===")
    X_train, y_train, _, _ = load_features(train_feature_path)

    scatter_2d_path = os.path.join(run_dir, "train_set_pca_scatter_2d.png")
    plot_train_set_scatter_2d(X_train, y_train, scatter_2d_path)

    scatter_3d_path = os.path.join(run_dir, "train_set_pca_scatter_3d.png")
    plot_train_set_scatter_3d(X_train, y_train, scatter_3d_path)

    # TODO 选择分类器（可替换为其他分类器）
    classifier = RandomForestClassifier()  # 随机森林

    if check_classifier_weight_exists(classifier):
        classifier.load()
        print(f"已加载{classifier.name}的预训练权重，跳过训练步骤")
    else:
        print(f"{classifier.name}权重不存在，开始训练...")
        classifier.train(X_train, y_train)
        classifier.save()

    print("\n=== 第一次测试 ===")
    X_test, y_test_class, y_test_adv, test_paths = load_features(test_feature_path)
    y_pred1 = classifier.predict(X_test)
    acc1 = accuracy_score(y_test_class, y_pred1)

    cm1_save_path = os.path.join(run_dir, f"{classifier.name}_confusion_matrix_1.png")
    visualize_results(y_test_class, y_pred1, f"第一次分类结果（{classifier.name}）", cm1_save_path)

    print("\n=== 处理测试集 ===")
    # TODO 处理测试集（可替换为其他处理方法）
    processed_test_dir = './data/test_processed'
    if not os.path.exists(processed_test_dir):
        process_test_images('./data/test', processed_test_dir)
    else:
        print(f"处理后的测试集已存在：{processed_test_dir}，跳过处理")

    processed_label_path = './data/test_processed_labels.json'
    if not os.path.exists(processed_label_path):
        with open('./data/test_labels.json', 'r') as f:
            test_labels = json.load(f)
        processed_labels = []
        for item in test_labels:
            path = item['image_path'].replace('./data/test', processed_test_dir)
            processed_labels.append({
                'image_path': path,
                'class_label': item['class_label'],
                'adv_label': item['adv_label']
            })
        with open(processed_label_path, 'w') as f:
            json.dump(processed_labels, f, indent=2)
    else:
        print(f"处理后的测试集标签已存在：{processed_label_path}，跳过生成")

    processed_feature_path = './features/test_processed_features.json'
    print("\n=== 提取处理后测试集的特征 ===")
    if not os.path.exists(processed_feature_path):
        extract_features_from_labels(processed_label_path, processed_feature_path, model_name='resnet50')
    else:
        print(f"处理后的测试集特征已存在：{processed_feature_path}，跳过提取")

    print("\n=== 第二次测试 ===")
    X_test_proc, _, _, _ = load_features(processed_feature_path)
    y_pred2 = classifier.predict(X_test_proc)
    acc2 = accuracy_score(y_test_class, y_pred2)

    cm2_save_path = os.path.join(run_dir, f"{classifier.name}_confusion_matrix_2.png")
    visualize_results(y_test_class, y_pred2, f"第二次分类结果（{classifier.name}）", cm2_save_path)

    comparison_save_path = os.path.join(run_dir, f"{classifier.name}_prediction_comparison.png")
    plot_prediction_comparison(y_pred1, y_pred2, y_test_adv, comparison_save_path)

    print("\n=== 对抗样本检测评估 ===")
    pred_adv = (y_pred1 != y_pred2).astype(int)
    cm = confusion_matrix(y_test_adv, pred_adv)
    tn, fp, fn, tp = cm.ravel()

    accuracy = accuracy_score(y_test_adv, pred_adv)
    precision = precision_score(y_test_adv, pred_adv)
    recall = recall_score(y_test_adv, pred_adv)
    f1 = f1_score(y_test_adv, pred_adv)

    print(f"真阴性(TN)：{tn}，假阳性(FP)：{fp}")
    print(f"假阴性(FN)：{fn}，真阳性(TP)：{tp}")
    print(f"准确率：{accuracy:.4f}，精确率：{precision:.4f}")
    print(f"召回率：{recall:.4f}，F1值：{f1:.4f}")

    metrics = {
        'classifier_name': classifier.name,
        'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp,
        'accuracy': accuracy, 'precision': precision, 'recall': recall, 'f1': f1,
        'acc1': acc1, 'acc2': acc2
    }

    excel_filename = f"detection_results_{classifier.name}.xlsx"
    excel_path = os.path.join(run_dir, excel_filename)
    results_df = pd.DataFrame({
        '图像路径': test_paths,
        '真实类别': y_test_class,
        '是否对抗样本（真实）': y_test_adv,
        '第一次预测类别': y_pred1,
        '第二次预测类别': y_pred2,
        '是否对抗样本（检测）': pred_adv,
        '检测结果是否正确': (pred_adv == y_test_adv).astype(int)
    })
    results_df.to_excel(excel_path, index=False)
    print(f"\nExcel结果已保存到：{excel_path}")

    txt_filename = f"evaluation_metrics_{classifier.name}.txt"
    txt_path = os.path.join(run_dir, txt_filename)
    save_metrics_to_txt(metrics, txt_path)
    print(f"评估指标已保存到：{txt_path}")

    print(f"\n=== 运行{run_num}完成！所有结果已保存至：{run_dir} ===")
    print(f"包含文件清单：")
    print(f"  1. {excel_filename} → 详细预测结果（每条样本的预测情况）")
    print(f"  2. {txt_filename} → 核心评估指标（准确率/精确率/召回率等）")
    print(f"  3. {os.path.basename(cm1_save_path)} → 第一次分类混淆矩阵图")
    print(f"  4. {os.path.basename(cm2_save_path)} → 第二次分类混淆矩阵图")
    print(f"  5. {os.path.basename(comparison_save_path)} → 两次预测一致性对比图")
    print(f"  6. {os.path.basename(scatter_2d_path)} → 训练集二维散点图（PCA降维）")
    print(f"  7. {os.path.basename(scatter_3d_path)} → 训练集三维散点图（PCA降维）")


if __name__ == "__main__":
    main()