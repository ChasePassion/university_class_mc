import numpy as np
from sklearn.ensemble import RandomForestClassifier as SKRandomForestClassifier
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns
import os


class BaseClassifier:
    def __init__(self):
        self.name = self.__class__.__name__
        self.model = None

    def train(self, X, y):
        raise NotImplementedError

    def predict(self, X):
        raise NotImplementedError

    def save(self, save_dir='./models'):
        os.makedirs(save_dir, exist_ok=True)
        weight_path = os.path.join(save_dir, f"{self.name}_weights.pt")
        self._save_impl(weight_path)
        print(f"权重已保存至：{weight_path}")

    def _save_impl(self, path):
        raise NotImplementedError

    def load(self, load_dir='./models'):
        weight_path = os.path.join(load_dir, f"{self.name}_weights.pt")
        self._load_impl(weight_path)
        print(f"已加载权重：{weight_path}")

    def _load_impl(self, path):
        raise NotImplementedError


class RandomForestClassifier(BaseClassifier):
    def __init__(self, n_estimators=300, max_depth=20, min_samples_split=8, min_samples_leaf=2):
        super().__init__()
        self.model = SKRandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            random_state=42  # 固定随机种子，结果可复现
        )
        
    def train(self, X, y):
        self.model.fit(X, y)

    def predict(self, X):
        return self.model.predict(X)

    def _save_impl(self, path):
        import joblib
        joblib.dump(self.model, path)

    def _load_impl(self, path):
        import joblib
        self.model = joblib.load(path)


def visualize_results(y_true, y_pred, title, save_path=None):
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False

    acc = accuracy_score(y_true, y_pred)
    print(f"准确率: {acc:.4f}")
    print(classification_report(y_true, y_pred))

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=[str(i) for i in range(10)],
                yticklabels=[str(i) for i in range(10)])
    plt.xlabel('预测标签')
    plt.ylabel('真实标签')
    plt.title(f'{title} (准确率: {acc:.4f})')

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"混淆矩阵图已保存至：{save_path}")

    plt.show()


def plot_prediction_comparison(y_pred1, y_pred2, y_test_adv, save_path):
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False

    adv_consistent = sum((y_pred1 == y_pred2) & (y_test_adv == 1))
    adv_inconsistent = sum((y_pred1 != y_pred2) & (y_test_adv == 1))
    clean_consistent = sum((y_pred1 == y_pred2) & (y_test_adv == 0))
    clean_inconsistent = sum((y_pred1 != y_pred2) & (y_test_adv == 0))

    labels = ['对抗样本', '干净样本']
    consistent = [adv_consistent, clean_consistent]
    inconsistent = [adv_inconsistent, clean_inconsistent]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    rects1 = ax.bar(x - width / 2, consistent, width, label='两次预测一致', color='skyblue')
    rects2 = ax.bar(x + width / 2, inconsistent, width, label='两次预测不一致', color='lightcoral')

    ax.set_xlabel('样本类型')
    ax.set_ylabel('样本数量')
    ax.set_title('两次分类结果一致性对比')
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()

    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height}',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha='center', va='bottom')

    autolabel(rects1)
    autolabel(rects2)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"两次预测对比图已保存至：{save_path}")
    plt.show()