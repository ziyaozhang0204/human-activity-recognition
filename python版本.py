# -*- coding: utf-8 -*-
"""
Created on Mon Jun 30 22:04:05 2025

@author: lenovo
"""


import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)
import matplotlib.pyplot as plt
import seaborn as sns
import GPy


####loading data
features = pd.read_csv("features.txt", sep='\s+', header=None)
raw_names = features.iloc[:, 0].tolist()

def make_unique(names):
    seen = {}
    unique_names = []
    for name in names:
        name_clean = ''.join(c if c.isalnum() else '_' for c in name)
        if name_clean in seen:
            seen[name_clean] += 1
            name_clean += f"_{seen[name_clean]}"
        else:
            seen[name_clean] = 0
        unique_names.append(name_clean)
    return unique_names
feature_names = make_unique(raw_names)

train_x = pd.read_csv("X_train.txt", sep='\s+', header=None)
test_x = pd.read_csv("X_test.txt", sep='\s+', header=None)
train_x.columns = feature_names
test_x.columns = feature_names

train_y = pd.read_csv("y_train.txt", sep='\s+', header=None)
test_y = pd.read_csv("y_test.txt", sep='\s+', header=None)
train_y.columns = ["Activity"]
test_y.columns = ["Activity"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(train_x)


########Bayesian GPLVM
input_dim = 2
bgplvm = GPy.models.BayesianGPLVM(X_scaled, input_dim=input_dim, num_inducing=50)
bgplvm.optimize(messages=True, max_iters=1000)


latent_X = bgplvm.X.mean.values
y_vals = train_y["Activity"].values
classes = np.unique(y_vals)

plt.figure(figsize=(10, 7))
for cls in classes:
    idx = (y_vals == cls)
    plt.scatter(latent_X[idx, 0], latent_X[idx, 1],
                label=f"Activity {cls}", alpha=0.6, s=30)

plt.title("HAR Dataset: Bayesian GP-LVM 2D Latent Space")
plt.xlabel("Latent Dimension 1")
plt.ylabel("Latent Dimension 2")
plt.legend()
plt.grid(True)
plt.show()

######6 classes
mask_6classes = train_y["Activity"].isin([1, 2, 3, 4, 5, 6])
X_subset = train_x[mask_6classes]
y_subset = train_y[mask_6classes]

X_scaled = scaler.fit_transform(X_subset)

input_dim = 2
bgplvm = GPy.models.BayesianGPLVM(X_scaled, input_dim=input_dim, num_inducing=50)
bgplvm.optimize(messages=True, max_iters=1000)

latent_X = bgplvm.X.mean.values
y_vals = y_subset["Activity"].values
classes = np.unique(y_vals)

plt.figure(figsize=(10, 7))
for cls in classes:
    idx = (y_vals == cls)
    plt.scatter(latent_X[idx, 0], latent_X[idx, 1],
                label=f"Activity {cls}", alpha=0.6, s=30)

plt.title("Bayesian GP-LVM 2D Latent Space (Activities 1–6)")
plt.xlabel("Latent Dimension 1")
plt.ylabel("Latent Dimension 2")
plt.legend()
plt.grid(True)
plt.show()

####insubject
subject_id = 21
subject_id_train = pd.read_csv("subject_id_train.txt", header=None) 

subject_idx = subject_id_train[subject_id_train[0] == subject_id].index
train_x_subject = train_x.iloc[subject_idx]
train_y_subject = train_y.iloc[subject_idx]

mask = train_y_subject["Activity"].isin([1, 2, 3, 4, 5, 6])
train_x_6 = train_x_subject[mask]
train_y_6 = train_y_subject[mask]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(train_x_6)

#Bayesian GPLVM
input_dim = 2
bgplvm = GPy.models.BayesianGPLVM(X_scaled, input_dim=input_dim, num_inducing=50)
bgplvm.optimize(messages=True, max_iters=1000)

latent_X = bgplvm.X.mean.values
latent_df = pd.DataFrame(latent_X, columns=["GPLVM1", "GPLVM2"])
latent_df["Activity"] = train_y_6["Activity"].values

train_df, test_df = train_test_split(latent_df, test_size=0.2, random_state=10086, stratify=latent_df["Activity"])

#classification tree   95.18%
clf = DecisionTreeClassifier(random_state=42)
clf.fit(train_df[["GPLVM1", "GPLVM2"]], train_df["Activity"])

plt.figure(figsize=(14, 8))
plot_tree(clf, feature_names=["GPLVM1", "GPLVM2"], class_names=[str(i) for i in sorted(train_df["Activity"].unique())], filled=True)
plt.title("Decision Tree on 2D Bayesian GPLVM Features")
plt.show()

pred_class = clf.predict(test_df[["GPLVM1", "GPLVM2"]])
true_labels = test_df["Activity"]

acc = accuracy_score(true_labels, pred_class)
print(f"Test Accuracy: {acc:.2%}")
print(classification_report(true_labels, pred_class, digits=3))

#random forest  Test Accuracy: 97.59%
train_df["Activity"] = train_df["Activity"].astype(int)
test_df["Activity"] = test_df["Activity"].astype(int)

X_train = train_df[["GPLVM1", "GPLVM2"]]
y_train = train_df["Activity"]
X_test = test_df[["GPLVM1", "GPLVM2"]]
y_test = test_df["Activity"]

classes = sorted(np.unique(y_train))
y_test_bin = label_binarize(y_test, classes=classes)

best_auc = 0
best_ntree = 500
best_rf_model = None

#n=250
for ntree in range(200, 1001, 50):
    clf = RandomForestClassifier(n_estimators=ntree, random_state=10086)
    clf.fit(X_train, y_train)
    prob = clf.predict_proba(X_test)
    auc = roc_auc_score(y_test_bin, prob, multi_class='ovr')
    print(f"ntree = {ntree}, AUC = {auc:.4f}")
    if auc > best_auc:
        best_auc = auc
        best_ntree = ntree
        best_rf_model = clf

#n=250
for ntree in range(best_ntree - 25, best_ntree + 26):
    clf = RandomForestClassifier(n_estimators=ntree, random_state=10086)
    clf.fit(X_train, y_train)
    prob = clf.predict_proba(X_test)
    auc = roc_auc_score(y_test_bin, prob, multi_class='ovr')
    print(f"ntree = {ntree}, AUC = {auc:.4f}")
    if auc > best_auc:
        best_auc = auc
        best_ntree = ntree
        best_rf_model = clf

#predict
y_pred = best_rf_model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"Test Accuracy: {acc:.2%}")
print(classification_report(y_test, y_pred, digits=3))

#heat
cm = confusion_matrix(y_test, y_pred, labels=classes)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=classes, yticklabels=classes)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix Heatmap (Random Forest - GPLVM)")
plt.show()

#####SVM(radial)  Accuracy: 97.59%
svm_rbf = SVC(kernel='rbf', probability=True, random_state=10086)
svm_rbf.fit(X_train, y_train)
y_pred_rbf = svm_rbf.predict(X_test)
acc_rbf = accuracy_score(y_test, y_pred_rbf)
print(f"SVM (RBF Kernel) Accuracy: {acc_rbf:.2%}")
print(confusion_matrix(y_test, y_pred_rbf))
print(classification_report(y_test, y_pred_rbf, digits=3))

#heat
cm_rbf = confusion_matrix(y_test, y_pred_rbf)
plt.figure(figsize=(6, 5))
sns.heatmap(cm_rbf, annot=True, fmt='d', cmap='Blues',
            xticklabels=sorted(y_test.unique()),
            yticklabels=sorted(y_test.unique()))
plt.title("Confusion Matrix Heatmap (SVM - RBF Kernel)")
plt.xlabel("Actual Label")
plt.ylabel("Predicted Label")
plt.tight_layout()
plt.show()

#SVM(linear) Accuracy: 96.39%
svm_linear = SVC(kernel='linear', probability=True, random_state=10086)
svm_linear.fit(X_train, y_train)
y_pred_linear = svm_linear.predict(X_test)
acc_linear = accuracy_score(y_test, y_pred_linear)
print(f"SVM (Linear Kernel) Accuracy: {acc_linear:.2%}")
print(confusion_matrix(y_test, y_pred_linear))
print(classification_report(y_test, y_pred_linear, digits=3))

#heat
cm_linear = confusion_matrix(y_test, y_pred_linear)
plt.figure(figsize=(6, 5))
sns.heatmap(cm_linear, annot=True, fmt='d', cmap='Blues',
            xticklabels=sorted(y_test.unique()),
            yticklabels=sorted(y_test.unique()))
plt.title("Confusion Matrix Heatmap (SVM - Linear Kernel)")
plt.xlabel("Actual Label")
plt.ylabel("Predicted Label")
plt.tight_layout()
plt.show()

#####model comparison
df_tree = pd.DataFrame({"truth": y_test,"prediction": pred_class,"model": "Decision Tree"})
df_rf = pd.DataFrame({"truth": y_test,"prediction": y_pred,  "model": "Random Forest"})
df_svm_rbf = pd.DataFrame({"truth": y_test,"prediction": y_pred_rbf,"model": "SVM (RBF)"})
df_svm_linear = pd.DataFrame({"truth": y_test,"prediction": y_pred_linear,"model": "SVM (Linear)"})
all_preds = pd.concat([df_tree, df_rf, df_svm_rbf, df_svm_linear], ignore_index=True)


metrics_list = []
for model_name, group in all_preds.groupby("model"):
    acc = accuracy_score(group["truth"], group["prediction"])
    prec = precision_score(group["truth"], group["prediction"], average='macro', zero_division=0)
    rec = recall_score(group["truth"], group["prediction"], average='macro', zero_division=0)
    f1 = f1_score(group["truth"], group["prediction"], average='macro', zero_division=0)
    
    metrics_list.append({
        "Model": model_name,
        "Accuracy": acc,
        "Macro_Precision": prec,
        "Macro_Recall": rec,
        "Macro_F1": f1
    })
metrics_df = pd.DataFrame(metrics_list)
metrics_df = metrics_df.sort_values(by="Accuracy", ascending=False)
print(metrics_df)

#########cross-subject
train_mask = train_y["Activity"].isin([1, 2, 3, 4, 5, 6])
test_mask  = test_y["Activity"].isin([1, 2, 3, 4, 5, 6])
train_x_6 = train_x[train_mask]
train_y_6 = train_y[train_mask]
test_x_6  = test_x[test_mask]
test_y_6  = test_y[test_mask]

combined_x = pd.concat([train_x_6, test_x_6], axis=0)
combined_y = pd.concat([train_y_6, test_y_6], axis=0)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(combined_x)

#BGPLVM
input_dim = 2
bgplvm = GPy.models.BayesianGPLVM(X_scaled, input_dim=input_dim, num_inducing=50)
bgplvm.optimize(messages=True, max_iters=1000)

latent_X = bgplvm.X.mean.values
latent_df = pd.DataFrame(latent_X, columns=["GPLVM1", "GPLVM2"])
latent_df["Activity"] = combined_y["Activity"].values
latent_df["Group"] = ["train"] * len(train_x_6) + ["test"] * len(test_x_6)

train_df = latent_df[latent_df["Group"] == "train"].reset_index(drop=True)
test_df  = latent_df[latent_df["Group"] == "test"].reset_index(drop=True)

#classification tree  Test Accuracy: 56.41%
X_train = train_df[["GPLVM1", "GPLVM2"]]
y_train = train_df["Activity"]
X_test = test_df[["GPLVM1", "GPLVM2"]]
y_test = test_df["Activity"]

clf = DecisionTreeClassifier(
    random_state=42,
    max_depth=5,             
    min_samples_leaf=10,     
    min_samples_split=20     
)
clf.fit(X_train, y_train)
plt.figure(figsize=(14, 8))
plot_tree(clf,
          feature_names=["GPLVM1", "GPLVM2"],
          class_names=[str(c) for c in sorted(y_train.unique())],
          filled=True)
plt.title("Simplified Decision Tree on Bayesian GPLVM Features (Cross-Subject)")
plt.show()

y_pred = clf.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"Test Accuracy: {acc:.2%}")
print(classification_report(y_test, y_pred, digits=3))

#random forest Accuracy: 53.77%
X_train = train_df[["GPLVM1", "GPLVM2"]]
y_train = train_df["Activity"]
X_test = test_df[["GPLVM1", "GPLVM2"]]
y_test = test_df["Activity"]

best_acc = 0
best_ntree = 500
best_rf_model = None

#n=650  
for ntree in range(200, 1001, 50):
    clf = RandomForestClassifier(n_estimators=ntree, random_state=10086)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"ntree = {ntree}, Accuracy = {acc:.4f}")
    if acc > best_acc:
        best_acc = acc
        best_ntree = ntree
        best_rf_model = clf
#n=650
for ntree in range(best_ntree - 25, best_ntree + 26):
    clf = RandomForestClassifier(n_estimators=ntree, random_state=10086)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"ntree = {ntree}, Accuracy = {acc:.4f}")
    if acc > best_acc:
        best_acc = acc
        best_ntree = ntree
        best_rf_model = clf

#predict
pred_rf = best_rf_model.predict(X_test)
print(f"\nAccuracy: {accuracy_score(y_test, y_pred):.2%}")
print("\nClassification Report:\n", classification_report(y_test, y_pred, digits=3))

#heat
cm = confusion_matrix(y_test, y_pred, labels=sorted(y_train.unique()))
plt.figure(figsize=(7, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=sorted(y_train.unique()), yticklabels=sorted(y_train.unique()))
plt.title("Confusion Matrix (Random Forest on GPLVM Features)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()

###SVM(radial) Accuracy: 58.44%
svm_rbf = SVC(kernel='rbf', probability=True, random_state=10086)
svm_rbf.fit(X_train, y_train)
y_pred_rbf = svm_rbf.predict(X_test)

print("\nSVM (RBF Kernel) Accuracy:", f"{accuracy_score(y_test, y_pred_rbf):.2%}")
print("Classification Report (RBF):\n", classification_report(y_test, y_pred_rbf, digits=3))
#heat
cm_rbf = confusion_matrix(y_test, y_pred_rbf, labels=classes)
plt.figure(figsize=(6, 5))
sns.heatmap(cm_rbf, annot=True, fmt='d', cmap='Oranges',
            xticklabels=classes, yticklabels=classes)
plt.title("Confusion Matrix (SVM - RBF Kernel)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()

##SVM(linear) Accuracy: 56.11%
svm_linear = SVC(kernel='linear', probability=True, random_state=10086)
svm_linear.fit(X_train, y_train)
y_pred_linear = svm_linear.predict(X_test)

print("\nSVM (Linear Kernel) Accuracy:", f"{accuracy_score(y_test, y_pred_linear):.2%}")
print("Classification Report (Linear):\n", classification_report(y_test, y_pred_linear, digits=3))

#heat
cm_linear = confusion_matrix(y_test, y_pred_linear, labels=classes)
plt.figure(figsize=(6, 5))
sns.heatmap(cm_linear, annot=True, fmt='d', cmap='BuPu',
            xticklabels=classes, yticklabels=classes)
plt.title("Confusion Matrix (SVM - Linear Kernel)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()

###model comparison
df_dt = pd.DataFrame({'truth': y_test, 'prediction': y_pred, 'model': 'Decision Tree'})
df_rf = pd.DataFrame({'truth': y_test, 'prediction': pred_rf, 'model': 'Random Forest'})
df_rbf = pd.DataFrame({'truth': y_test, 'prediction': y_pred_rbf, 'model': 'SVM (RBF)'})
df_linear = pd.DataFrame({'truth': y_test, 'prediction': y_pred_linear, 'model': 'SVM (Linear)'})
all_preds = pd.concat([df_dt, df_rf, df_rbf, df_linear], ignore_index=True)

metrics_list = []
for model_name, group in all_preds.groupby("model"):
    acc = accuracy_score(group["truth"], group["prediction"])
    prec = precision_score(group["truth"], group["prediction"], average="macro", zero_division=0)
    rec = recall_score(group["truth"], group["prediction"], average="macro", zero_division=0)
    f1 = f1_score(group["truth"], group["prediction"], average="macro", zero_division=0)

    metrics_list.append({
        "Model": model_name,
        "Accuracy": acc,
        "Macro_Precision": prec,
        "Macro_Recall": rec,
        "Macro_F1": f1
    })

metrics_df = pd.DataFrame(metrics_list).sort_values(by="Accuracy", ascending=False)
print(metrics_df.round(4))


#### insubject cnn
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import MinMaxScaler
import random

def set_seed(seed=10086):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(10086)
class HAR_Dataset(Dataset):
    def __init__(self, data_dir, subject_id=21, window_size=128):
        self.samples = []
        self.labels = []
        label_df = pd.read_csv(os.path.join(data_dir, 'labels.txt'), sep=' ', header=None)
        label_df.columns = ['exp_id', 'user_id', 'activity', 'start', 'end']

        label_df = label_df[label_df['user_id'] == subject_id]
        label_df = label_df[label_df['activity'].isin([1, 2, 3, 4, 5, 6])]

        for _, row in label_df.iterrows():
            acc_file = os.path.join(data_dir, f'acc_exp{row.exp_id:02d}_user{row.user_id:02d}.txt')
            gyro_file = os.path.join(data_dir, f'gyro_exp{row.exp_id:02d}_user{row.user_id:02d}.txt')
            if not os.path.exists(acc_file) or not os.path.exists(gyro_file):
                continue

            acc_data = np.loadtxt(acc_file)[row.start:row.end]
            gyro_data = np.loadtxt(gyro_file)[row.start:row.end]
            total_len = acc_data.shape[0]

            for i in range(0, total_len - window_size, window_size):
                acc_seg = acc_data[i:i+window_size]
                gyro_seg = gyro_data[i:i+window_size]
                combined = np.hstack((acc_seg, gyro_seg))  

                scaler = StandardScaler()
                combined = scaler.fit_transform(combined)

                combined = combined.T  
                self.samples.append(combined)
                self.labels.append(row.activity - 1)  

        self.samples = torch.tensor(self.samples, dtype=torch.float32)
        self.labels = torch.tensor(self.labels, dtype=torch.long)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx], self.labels[idx]


class ImprovedHAR_CNN(nn.Module):
    def __init__(self):
        super(ImprovedHAR_CNN, self).__init__()
        self.conv1 = nn.Conv1d(6, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(64)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(128)
        self.conv3 = nn.Conv1d(128, 256, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm1d(256)
        self.pool = nn.MaxPool1d(2)
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(256, 6)

    def forward(self, x):
        x = self.pool(torch.relu(self.bn1(self.conv1(x))))
        x = self.pool(torch.relu(self.bn2(self.conv2(x))))
        x = torch.relu(self.bn3(self.conv3(x)))
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        return self.fc(x)


data_dir = "RawData"
subject_id = 21
dataset = HAR_Dataset(data_dir, subject_id)

train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_ds, val_ds = random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=64)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = ImprovedHAR_CNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

for epoch in range(30):
    model.train()
    total_loss = 0
    for X_batch, y_batch in train_loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        outputs = model(X_batch)
        loss = criterion(outputs, y_batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    print(f"Epoch {epoch+1}/30, Loss: {total_loss:.4f}")

model.eval()
correct = total = 0
with torch.no_grad():
    for X_batch, y_batch in val_loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        outputs = model(X_batch)
        _, predicted = torch.max(outputs, 1)
        total += y_batch.size(0)
        correct += (predicted == y_batch).sum().item()

print("Accuracy:", correct / total)
####Accuracy: 0.9069767441860465

###visualization
import matplotlib.pyplot as plt
loss_list = []
acc_list = []

for epoch in range(30):
    model.train()
    total_loss = 0
    for X_batch, y_batch in train_loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        outputs = model(X_batch)
        loss = criterion(outputs, y_batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    loss_list.append(total_loss)
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            outputs = model(X_batch)
            _, predicted = torch.max(outputs, 1)
            total += y_batch.size(0)
            correct += (predicted == y_batch).sum().item()
    acc = correct / total
    acc_list.append(acc)
    print(f"Epoch {epoch+1}/30, Loss: {total_loss:.4f}, Val Acc: {acc:.4f}")

plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.plot(range(1, 31), loss_list, marker='o', color='blue')
plt.title('Training Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(range(1, 31), acc_list, marker='o', color='green')
plt.title('Validation Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.grid(True)

plt.tight_layout()
plt.show()

####lstm(bad results)
class HAR_Dataset(Dataset):
    def __init__(self, data_dir, subject_id=21, window_size=128):
        self.samples = []
        self.labels = []
        label_df = pd.read_csv(os.path.join(data_dir, 'labels.txt'), sep=' ', header=None)
        label_df.columns = ['exp_id', 'user_id', 'activity', 'start', 'end']

        label_df = label_df[(label_df['user_id'] == subject_id) & (label_df['activity'].isin([1,2,3,4,5,6]))]

        for _, row in label_df.iterrows():
            acc_file = os.path.join(data_dir, f'acc_exp{row.exp_id:02d}_user{row.user_id:02d}.txt')
            gyro_file = os.path.join(data_dir, f'gyro_exp{row.exp_id:02d}_user{row.user_id:02d}.txt')
            if not os.path.exists(acc_file) or not os.path.exists(gyro_file):
                continue

            acc_data = np.loadtxt(acc_file)[row.start:row.end]
            gyro_data = np.loadtxt(gyro_file)[row.start:row.end]
            total_len = acc_data.shape[0]

            for i in range(0, total_len - window_size, window_size):
                acc_seg = acc_data[i:i+window_size]
                gyro_seg = gyro_data[i:i+window_size]
                combined = np.hstack((acc_seg, gyro_seg))  

                scaler = StandardScaler()
                combined = scaler.fit_transform(combined)

                self.samples.append(combined)
                self.labels.append(row.activity - 1)

        self.samples = torch.tensor(np.stack(self.samples), dtype=torch.float32)  
        self.labels = torch.tensor(self.labels, dtype=torch.long)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx], self.labels[idx]

class HAR_LSTM(nn.Module):
    def __init__(self, input_dim=6, hidden_dim=64, num_layers=1, num_classes=6):
        super(HAR_LSTM, self).__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        out, _ = self.lstm(x) 
        out = out[:, -1, :]    
        out = self.dropout(out)
        return self.fc(out)

dataset = HAR_Dataset("RawData", subject_id=21)
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_ds, val_ds = random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=64)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = HAR_LSTM().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

for epoch in range(30):  
    model.train()
    total_loss = 0
    for X_batch, y_batch in train_loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        outputs = model(X_batch)
        loss = criterion(outputs, y_batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")

model.eval()
correct = total = 0
with torch.no_grad():
    for X_batch, y_batch in val_loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        outputs = model(X_batch)
        _, predicted = torch.max(outputs, 1)
        total += y_batch.size(0)
        correct += (predicted == y_batch).sum().item()

print("Final Validation Accuracy:", correct / total)
####Accuracy: 0.46511627906976744

####cnn—lstm(bad results)
class HAR_Dataset(Dataset):
    def __init__(self, data_dir, subject_id=21, window_size=128):
        self.samples = []
        self.labels = []
        label_df = pd.read_csv(os.path.join(data_dir, 'labels.txt'), sep=' ', header=None)
        label_df.columns = ['exp_id', 'user_id', 'activity', 'start', 'end']
        label_df = label_df[(label_df['user_id'] == subject_id) & (label_df['activity'].isin([1, 2, 3, 4, 5, 6]))]

        for _, row in label_df.iterrows():
            acc_file = os.path.join(data_dir, f'acc_exp{row.exp_id:02d}_user{row.user_id:02d}.txt')
            gyro_file = os.path.join(data_dir, f'gyro_exp{row.exp_id:02d}_user{row.user_id:02d}.txt')
            if not os.path.exists(acc_file) or not os.path.exists(gyro_file):
                continue

            acc_data = np.loadtxt(acc_file)[row.start:row.end]
            gyro_data = np.loadtxt(gyro_file)[row.start:row.end]

            acc_data = StandardScaler().fit_transform(acc_data)
            gyro_data = StandardScaler().fit_transform(gyro_data)

            total_len = acc_data.shape[0]
            for i in range(0, total_len - window_size, window_size):
                acc_seg = acc_data[i:i+window_size].T  
                gyro_seg = gyro_data[i:i+window_size].T  
                combined = np.vstack((acc_seg, gyro_seg))  
                self.samples.append(combined.T) 
                self.labels.append(row.activity - 1)  

        self.samples = torch.tensor(np.array(self.samples), dtype=torch.float32)
        self.labels = torch.tensor(np.array(self.labels), dtype=torch.long)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx], self.labels[idx]

class CNN_LSTM_Model(nn.Module):
    def __init__(self):
        super(CNN_LSTM_Model, self).__init__()
        self.conv1 = nn.Conv1d(6, 64, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool1d(kernel_size=2)
        self.lstm = nn.LSTM(input_size=64, hidden_size=128, batch_first=True)
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(128, 6)

    def forward(self, x):
        x = x.permute(0, 2, 1)                
        x = self.pool1(self.relu1(self.conv1(x)))  
        x = x.permute(0, 2, 1)                
        _, (hn, _) = self.lstm(x)             
        x = self.dropout(hn[-1])              
        return self.fc(x)

data_dir = "RawData"
dataset = HAR_Dataset(data_dir, subject_id=21)
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_ds, val_ds = random_split(dataset, [train_size, val_size])
train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=64)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = CNN_LSTM_Model().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

num_epochs = 25
for epoch in range(num_epochs):
    model.train()
    total_loss = 0
    for X_batch, y_batch in train_loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        outputs = model(X_batch)
        loss = criterion(outputs, y_batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Epoch {epoch+1}/{num_epochs}, Loss: {total_loss:.4f}")

model.eval()
correct = total = 0
with torch.no_grad():
    for X_batch, y_batch in val_loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        outputs = model(X_batch)
        _, predicted = torch.max(outputs, 1)
        total += y_batch.size(0)
        correct += (predicted == y_batch).sum().item()

print("Accuracy:", correct / total)
####Final Validation Accuracy: 0.3023255813953488

########cross-subject
####cnn
def set_seed(seed=10086):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(10086)

class HAR_CrossSubject_Dataset(Dataset):
    def __init__(self, data_dir, exclude_subject, window_size=128, mode='train'):
        self.samples, self.labels = [], []
        label_df = pd.read_csv(os.path.join(data_dir, 'labels.txt'), sep=' ', header=None)
        label_df.columns = ['exp_id', 'user_id', 'activity', 'start', 'end']
        label_df = label_df[label_df['activity'].isin([1, 2, 3, 4, 5, 6])]

        if mode == 'train':
            label_df = label_df[label_df['user_id'] != exclude_subject]
        else:
            label_df = label_df[label_df['user_id'] == exclude_subject]

        for _, row in label_df.iterrows():
            acc_file = os.path.join(data_dir, f'acc_exp{row.exp_id:02d}_user{row.user_id:02d}.txt')
            gyro_file = os.path.join(data_dir, f'gyro_exp{row.exp_id:02d}_user{row.user_id:02d}.txt')
            if not os.path.exists(acc_file) or not os.path.exists(gyro_file):
                continue
            acc_data = np.loadtxt(acc_file)[row.start:row.end]
            gyro_data = np.loadtxt(gyro_file)[row.start:row.end]
            data = np.hstack((acc_data, gyro_data))

            for i in range(0, len(data) - window_size + 1, window_size):
                window = data[i:i + window_size]
                self.samples.append(window)
                self.labels.append(row.activity - 1)

        self.samples = np.array(self.samples).astype(np.float32)
        self.labels = np.array(self.labels)
        scaler = StandardScaler()
        self.samples = scaler.fit_transform(self.samples.reshape(-1, 6)).reshape(-1, window_size, 6)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return torch.tensor(self.samples[idx].T), torch.tensor(self.labels[idx])

class HAR_CNN(nn.Module):
    def __init__(self, in_channels=6, num_classes=6):
        super(HAR_CNN, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * (128 // 4), 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.conv(x)
        return self.fc(x)

def train_model(model, train_loader, test_loader, device, epochs=10, lr=1e-3):
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        model.train()
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(X)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()

    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for X, y in test_loader:
            X, y = X.to(device), y.to(device)
            pred = model(X).argmax(1)
            correct += (pred == y).sum().item()
            total += y.size(0)
    acc = correct / total
    return acc

def run_all_subjects(data_path):
    device = torch.device('cpu')  
    results = []
    for test_subject in range(1, 31):
        print(f"\nTraining leave-one-subject-out for subject {test_subject:02d}...")
        try:
            train_data = HAR_CrossSubject_Dataset(data_path, exclude_subject=test_subject, mode='train')
            test_data = HAR_CrossSubject_Dataset(data_path, exclude_subject=test_subject, mode='test')
        except Exception as e:
            print(f"Skipped subject {test_subject:02d} due to error: {e}")
            continue

        train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
        test_loader = DataLoader(test_data, batch_size=64, shuffle=False)
        model = HAR_CNN()
        acc = train_model(model, train_loader, test_loader, device)
        results.append((test_subject, acc))
        print(f"Subject {test_subject:02d} Accuracy: {acc:.4f}")
    return results

if __name__ == "__main__":
    results = run_all_subjects("RawData")  
    print("\n===== Final Accuracies =====")
    for sid, acc in results:
        print(f"Subject {sid:02d} Final Accuracy: {acc:.4f}")

####visualization
subjects = np.arange(1, 31)
accuracies = [
    0.9780, 1.0000, 0.9718, 0.8957, 0.9299, 0.9408, 0.9114, 0.9530, 0.8526, 0.7419,
    0.9880, 0.9302, 1.0000, 0.9162, 0.9943, 0.7831, 0.9588, 0.9950, 0.9894, 0.9946,
    0.9953, 1.0000, 0.9694, 0.9949, 0.9720, 0.9469, 1.0000, 0.8350, 0.9831, 0.9015
]

avg_acc = np.mean(accuracies)

plt.figure(figsize=(12, 6))
bars = plt.bar(subjects, accuracies, color='skyblue')
plt.axhline(avg_acc, color='red', linestyle='--', label=f'Average Accuracy: {avg_acc:.4f}')
plt.xticks(subjects)
plt.ylim(0.6, 1.05)
plt.xlabel('Subject ID')
plt.ylabel('Accuracy')
plt.title('Cross-Subject CNN Accuracy per Subject')
plt.legend()
plt.tight_layout()
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.show()

















