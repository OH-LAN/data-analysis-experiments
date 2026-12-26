import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

folder = r"F:\Titanic"
train = pd.read_csv(folder + r"\titanic_student_train_polluted.csv")
test = pd.read_csv(folder + r"\titanic_student_test_polluted.csv")

def clean_data(data):
    data = data.copy()
    data["Pclass"] = data["Pclass"].astype("string").str.strip().str.lower()
    data["Pclass"] = data["Pclass"].replace({"first": "1", "third": "3"})
    data["Pclass"] = pd.to_numeric(data["Pclass"], errors="coerce")
    data.loc[~data["Pclass"].isin([1, 2, 3]), "Pclass"] = np.nan

    data["Sex"] = data["Sex"].astype("string").str.strip().str.lower()
    data["Sex"] = data["Sex"].replace({"man": "male", "m": "male", "woman": "female", "f": "female"})

    data["Embarked"] = data["Embarked"].astype("string").str.strip().str.lower()
    data["Embarked"] = data["Embarked"].replace({"southampton": "s", "cherbourg": "c", "queenstown": "q"})
    data.loc[~data["Embarked"].isin(["s", "c", "q"]), "Embarked"] = np.nan

    for col, low, high in [("Age", 0, 100), ("Fare", 0, 1000), ("SibSp", 0, 10), ("Parch", 0, 10)]:
        data[col] = pd.to_numeric(data[col], errors="coerce")
        data.loc[~data[col].between(low, high), col] = np.nan
    return data


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))


def loss_function(y, p):
    p = np.clip(p, 1e-10, 1 - 1e-10)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


def make_features(data, fill_values=None, fit=False):
    data = clean_data(data)
    if fit:
        fill_values = {
            "Age": data["Age"].median(), "Fare": data["Fare"].median(),
            "Pclass": data["Pclass"].mode()[0], "SibSp": data["SibSp"].mode()[0],
            "Parch": data["Parch"].mode()[0], "Embarked": data["Embarked"].mode()[0]
        }
    data = data.fillna(fill_values)
    data["HasCabin"] = data["Cabin"].notna().astype(int)
    data["Sex"] = data["Sex"].map({"male": 0, "female": 1})
    for port in ["s", "c", "q"]:
        data["Embarked_" + port.upper()] = (data["Embarked"] == port).astype(int)
    data = data.drop(columns=["Cabin", "Embarked"])
    return data, fill_values


# 划分训练部分和验证部分，避免用验证集信息处理数据
train = clean_data(train)
fit_data, val_data = train_test_split(train, test_size=0.2, random_state=42, stratify=train["Survived"])
fit_data, val_data = fit_data.copy(), val_data.copy()

fit_data, fill_values = make_features(fit_data, fit=True)
val_data, _ = make_features(val_data, fill_values=fill_values)
test_data, _ = make_features(test, fill_values=fill_values)

X_fit = fit_data.drop(columns="Survived")
y_fit = fit_data["Survived"].to_numpy(float)
X_val = val_data.drop(columns="Survived")
y_val = val_data["Survived"].to_numpy(float)
X_test = test_data

scaler = StandardScaler()
X_fit = scaler.fit_transform(X_fit)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)


def train_gd(X, y, method, epochs=1000, batch_size=32, learning_rate=0.1):
    n, d = X.shape
    w, b = np.zeros(d), 0.0
    rng = np.random.default_rng(42)
    losses, times = [], []
    start = time.perf_counter()

    for epoch in range(epochs):
        order = rng.permutation(n) if method != "BGD" else np.arange(n)
        size = n if method == "BGD" else (1 if method == "SGD" else batch_size)
        rate = 0.01 if method == "SGD" else learning_rate

        for begin in range(0, n, size):
            index = order[begin:begin + size]
            error = sigmoid(X[index] @ w + b) - y[index]
            w -= rate * (X[index].T @ error / len(index))
            b -= rate * error.mean()

        loss = loss_function(y, sigmoid(X @ w + b))
        losses.append(loss)
        times.append(time.perf_counter() - start)

        if (epoch + 1) % 100 == 0:
            print(f"{method} 第{epoch + 1}轮，损失：{loss:.4f}")
    return w, b, losses, times


results = {}
for method in ["BGD", "SGD", "Mini-batch"]:
    w, b, losses, times = train_gd(X_fit, y_fit, method)
    prediction = (sigmoid(X_val @ w + b) >= 0.5).astype(int)
    accuracy = np.mean(prediction == y_val)
    results[method] = {"w": w, "b": b, "losses": losses, "times": times, "accuracy": accuracy}
    print(f"{method} 验证集准确率：{accuracy:.2%}")


print("\n三种方法预测结果是否完全相同：")
print("BGD和SGD：", np.array_equal(results["BGD"]["w"], results["SGD"]["w"]))
print("BGD和Mini-batch：", np.array_equal(results["BGD"]["w"], results["Mini-batch"]["w"]))

print("\n训练耗时比较：")
for method, result in results.items():
    print(f"{method}: {result['times'][-1]:.4f} 秒")

plt.figure(figsize=(9, 5))
for method, result in results.items():
    plt.plot(result["times"], result["losses"], label=method)
plt.xlabel("Elapsed Time (seconds)")
plt.ylabel("Binary Cross-Entropy Loss")
plt.title("Training Loss by Time")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(folder + r"\loss_by_time.png", dpi=300)
plt.show()

# 训练损失随训练轮数变化
plt.figure(figsize=(9, 5))
for method, result in results.items():
    plt.plot(result["losses"], label=method)
plt.xlabel("Epoch")
plt.ylabel("Binary Cross-Entropy Loss")
plt.title("Training Loss by Epoch")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(folder + r"\loss_curve.png", dpi=300)
plt.show()

# 三种方法的训练耗时比较
method_names = list(results.keys())
time_values = [results[name]["times"][-1] for name in method_names]
plt.figure(figsize=(8, 5))
bars = plt.bar(method_names, time_values, color=["#4C72B0", "#55A868", "#C44E52"])
plt.xlabel("Gradient Descent Method")
plt.ylabel("Time (seconds)")
plt.title("Training Time Comparison")
for bar, value in zip(bars, time_values):
    plt.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.2f}s", ha="center", va="bottom")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(folder + r"\time_comparison.png", dpi=300)
plt.show()

print("\n验证集准确率比较：")
for method, result in results.items():
    print(f"{method}: {result['accuracy']:.2%}")

best_method = max(results, key=lambda name: results[name]["accuracy"])
best = results[best_method]
test_prediction = (sigmoid(X_test @ best["w"] + best["b"]) >= 0.5).astype(int)
np.savetxt(folder + r"\submit_sample_result.txt", test_prediction, fmt="%d")

print("\n最佳方法：", best_method)
print("测试集预测数量：", len(test_prediction))
print("提交文件：", folder + r"\submit_sample_result.txt")
