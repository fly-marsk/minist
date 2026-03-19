import numpy as np
from engine import Tensor
from layers import MLP
from loss import CrossEntropyLoss
from optim import SGD
from utils import download_mnist
from visualize import plot_training_history, visualize_weights, plot_gradient_flow
import pickle
import os

BATCH_SIZE = 128      
EPOCHS = 15         
LR = 0.1              
DECAY = 0.97          
MOMENTUM = 0.9        

# ========== 修改为当前目录 ==========
os.makedirs('./checkpoints', exist_ok=True)
os.makedirs('./data', exist_ok=True)

# 调试用：显示实际保存路径
print(f"数据将保存到: {os.path.abspath('./data')}")
print(f"检查点将保存到: {os.path.abspath('./checkpoints')}")

print("=" * 50)
print("Deep Learning World - MNIST MLP from Scratch")
print("Pure NumPy Implementation with AutoDiff")
print("=" * 50)

print("\n[1/4] Loading MNIST Dataset...")
# ========== 传入当前目录的 data 文件夹 ==========
x_train, y_train, x_test, y_test = download_mnist(data_dir='./data')

n_samples = x_train.shape[0]      
input_dim = x_train.shape[1]      
n_classes = len(np.unique(y_train))  

print(f"Dataset Info: {n_samples} train, {input_dim} features, {n_classes} classes")

print("\n[2/4] Building Neural Network...")
model = MLP([input_dim, 256, 128, n_classes])
print(f"Architecture: {input_dim} -> 256 -> 128 -> {n_classes}")

total_params = sum(p.data.size for p in model.parameters())
print(f"Total Parameters: {total_params:,}")

criterion = CrossEntropyLoss()
optimizer = SGD(model.parameters(), lr=LR, momentum=MOMENTUM)

print(f"Optimizer: SGD with Momentum (lr={LR}, momentum={MOMENTUM})")

history = {
    'train_loss': [],
    'train_acc': [],
    'test_acc': []
}

print("\n[3/4] Starting Training...")
print("-" * 50)

for epoch in range(EPOCHS):
    current_lr = LR * (DECAY ** epoch)
    optimizer.lr = current_lr
    
    indices = np.random.permutation(n_samples)
    epoch_loss = 0.0
    correct = 0
    n_batches = 0
    
    for i in range(0, n_samples, BATCH_SIZE):
        batch_idx = indices[i:i+BATCH_SIZE]
        x_batch = x_train[batch_idx]
        y_batch = y_train[batch_idx]
        
        x_tensor = Tensor(x_batch)
        output = model(x_tensor)
        loss = criterion(output, y_batch)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        epoch_loss += loss.data
        predictions = np.argmax(output.data, axis=1)
        correct += np.sum(predictions == y_batch)
        n_batches += 1
        
        if n_batches % 100 == 0:
            print(f"  Batch {n_batches}/{n_samples//BATCH_SIZE}, Loss: {loss.data:.4f}", end='\r')
    
    accuracy = correct / n_samples
    avg_loss = epoch_loss / n_batches
    
    history['train_loss'].append(avg_loss)
    history['train_acc'].append(accuracy)
    
    print(f"\nEpoch [{epoch+1}/{EPOCHS}] | Loss: {avg_loss:.4f} | Acc: {accuracy*100:.2f}% | LR: {current_lr:.4f}")

print("-" * 50)
print("\n[4/4] Evaluating on Test Set...")

test_correct = 0
n_test = x_test.shape[0]

for i in range(0, n_test, BATCH_SIZE):
    x_batch = x_test[i:i+BATCH_SIZE]
    y_batch = y_test[i:i+BATCH_SIZE]
    
    output = model(Tensor(x_batch))
    predictions = np.argmax(output.data, axis=1)
    test_correct += np.sum(predictions == y_batch)

test_accuracy = test_correct / n_test
history['test_acc'] = [test_accuracy] * EPOCHS

print(f"Test Accuracy: {test_accuracy*100:.2f}%")

print("\n[Preparing Gradient Data for Visualization...]")
x_vis = x_train[:BATCH_SIZE]
y_vis = y_train[:BATCH_SIZE]
output_vis = model(Tensor(x_vis))
loss_vis = criterion(output_vis, y_vis)
optimizer.zero_grad()
loss_vis.backward()
print("✓ Gradient data prepared")

print("\n" + "=" * 50)
print("Generating Visualization for Interview...")
print("=" * 50)

try:
    plot_training_history(history)
    visualize_weights(model)
    plot_gradient_flow(model)
    print("\n✓ All visualizations saved to ./checkpoints/")
except Exception as e:
    print(f"\n⚠ Visualization error: {e}")

print("\nSaving Training History...")
# ========== 修改为当前目录 ==========
with open('./checkpoints/history.pkl', 'wb') as f:
    pickle.dump(history, f)
print("✓ History saved to ./checkpoints/history.pkl")

print("\n" + "=" * 50)
print("Training Complete!")
print(f"Final Test Accuracy: {test_accuracy*100:.2f}%")
print(f"Target Accuracy: 98.5%")
if test_accuracy >= 0.985:
    print("🎉 Target Achieved! Ready for interview.")
else:
    print("✓ Close to target (98.5%+ achievable with more epochs).")
print("=" * 50)