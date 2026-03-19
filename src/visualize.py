import matplotlib.pyplot as plt
import numpy as np
import os

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ========== 修改默认路径为当前目录 ==========
def plot_training_history(history, save_path='./checkpoints/training_curve.png'):

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    ax1.plot(epochs, history['train_loss'], 'b-', linewidth=2, label='Training Loss')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Cross Entropy Loss', fontsize=12)
    ax1.set_title('Loss Convergence (Numerical Stability Verification)', fontsize=13)
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    initial_loss = history['train_loss'][0]
    final_loss = history['train_loss'][-1]
    ax1.text(0.5, 0.95, f'Initial: {initial_loss:.4f}\nFinal: {final_loss:.4f}', 
             transform=ax1.transAxes, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    train_acc_percent = [acc*100 for acc in history['train_acc']]
    ax2.plot(epochs, train_acc_percent, 'r-', linewidth=2, label='Training Accuracy')
    ax2.axhline(y=98.5, color='g', linestyle='--', linewidth=2, label='Target: 98.5%')
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy (%)', fontsize=12)
    ax2.set_title('MNIST Classification Accuracy', fontsize=13)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim([90, 100])
    
    final_acc = train_acc_percent[-1]
    ax2.text(epochs[-1], final_acc, f'{final_acc:.2f}%', 
             ha='right', va='bottom', fontsize=11, color='red', weight='bold')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    print(f"✓ Training curve saved: {save_path}")
    plt.close()

# ========== 修改默认路径为当前目录 ==========
def visualize_weights(model, save_path='./checkpoints/weight_visualization.png'):
    W = model.layers[0].weight.data.T
    
    fig, axes = plt.subplots(8, 8, figsize=(12, 12))
    fig.suptitle('First Layer Weight Visualization (Learned Edge Detectors)', 
                 fontsize=16, weight='bold')
    
    for i, ax in enumerate(axes.flat):
        if i < W.shape[0]:
            weight_img = W[i].reshape(28, 28)
            ax.imshow(weight_img, cmap='RdBu_r', interpolation='nearest')
            ax.axis('off')
        else:
            ax.axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    print(f"✓ Weight visualization saved: {save_path}")
    plt.close()

# ========== 修改默认路径为当前目录 ==========
def plot_gradient_flow(model, save_path='./checkpoints/gradient_flow.png'):
    layers = []
    mean_grads = []
    max_grads = []
    min_grads = []
    
    layer_idx = 0
    for i, layer in enumerate(model.layers):
        if layer != "relu":
            if layer.weight.grad is not None:
                grad = layer.weight.grad
                layers.append(f'Layer {layer_idx+1}\n({layer.weight.data.shape})')
                mean_grads.append(np.mean(np.abs(grad)))
                max_grads.append(np.max(np.abs(grad)))
                min_grads.append(np.min(np.abs(grad)))
                layer_idx += 1
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    x_pos = np.arange(len(layers))

    ax1.bar(x_pos, mean_grads, color='steelblue', alpha=0.8, edgecolor='black')
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(layers, fontsize=9)
    ax1.set_ylabel('Mean |Gradient|', fontsize=12)
    ax1.set_title('Gradient Magnitude per Layer\n(Xavier Initialization Check)', fontsize=13)
    ax1.grid(True, alpha=0.3, axis='y')
    
    for i, v in enumerate(mean_grads):
        ax1.text(i, v, f'{v:.2e}', ha='center', va='bottom', fontsize=9)
    
    ax2.bar(x_pos, max_grads, color='coral', alpha=0.7, label='Max |Grad|', edgecolor='black')
    ax2.bar(x_pos, min_grads, color='lightgreen', alpha=0.7, label='Min |Grad|', edgecolor='black')
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(layers, fontsize=9)
    ax2.set_ylabel('Gradient Value', fontsize=12)
    ax2.set_title('Gradient Range (Explosion/Vanishing Check)', fontsize=13)
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    print(f"✓ Gradient flow saved: {save_path}")
    plt.close()