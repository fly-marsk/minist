import os
import numpy as np
import requests
from tqdm import tqdm

def download_mnist(data_dir=None):

    if data_dir is None:
        # 默认使用当前工作目录下的 data
        data_dir = './data'
    
    os.makedirs(data_dir, exist_ok=True)
    
    save_path = os.path.join(data_dir, 'mnist.npz')
    
    if os.path.exists(save_path):
        print("✓ MNIST数据集已存在，跳过下载")
    else:
        print("正在下载MNIST数据集（约11MB）...")
        print("数据来源：GitHub镜像...")
        
        url = "https://github.com/lehaifeng/TSC/raw/master/code/datasets/mnist.npz"
        
        try:
            response = requests.get(url, stream=True, timeout=30)
            response.raise_for_status() 
            
            total_size = int(response.headers.get('content-length', 0))
            
            with open(save_path, 'wb') as f:
                for data in tqdm(response.iter_content(chunk_size=1024), 
                               total=total_size//1024, 
                               unit='KB'):
                    f.write(data)
            
            print("✓ 下载完成！")
            
        except Exception as e:
            print(f"下载失败: {e}")
            print("请手动下载MNIST数据集并放入data文件夹")
            print("下载链接：https://s3.amazonaws.com/img-datasets/mnist.npz")
            raise
    
    print("正在加载数据...")
    
    with np.load(save_path) as data:
        x_train = data['x_train'] 
        y_train = data['y_train']  
        x_test = data['x_test']    
        y_test = data['y_test']   
    
 
    x_train = x_train.astype(np.float32) / 255.0
    x_test = x_test.astype(np.float32) / 255.0
    x_train = x_train.reshape(x_train.shape[0], -1)  
    x_test = x_test.reshape(x_test.shape[0], -1)
    
    print(f"✓ 数据加载完成！")
    print(f"  训练集：{x_train.shape[0]}张图像，每张{x_train.shape[1]}维")
    print(f"  测试集：{x_test.shape[0]}张图像，共{len(np.unique(y_test))}个类别")
    
    return x_train, y_train, x_test, y_test

if __name__ == "__main__":
    x_train, y_train, x_test, y_test = download_mnist()
    print(f"\n数据类型：{x_train.dtype}, 范围：[{x_train.min():.2f}, {x_train.max():.2f}]")
    print(f"标签示例：{y_train[:10]}")