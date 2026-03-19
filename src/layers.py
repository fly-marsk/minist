import numpy as np
from engine import Tensor

class Linear:
    def __init__(self, in_features, out_features):
        limit = np.sqrt(6.0 / (in_features + out_features))
        
        self.weight = Tensor(
            np.random.uniform(-limit, limit, (in_features, out_features)),
            requires_grad=True
        )
        self.bias = Tensor(
            np.zeros(out_features),  
            requires_grad=True
        )
    def __call__(self, x):
        return x @ self.weight + self.bias
    def parameters(self):
        return [self.weight, self.bias]

class MLP:
    def __init__(self, layer_sizes):
        
        self.layers = []
        for i in range(len(layer_sizes) - 1):
            self.layers.append(Linear(layer_sizes[i], layer_sizes[i+1]))
            if i < len(layer_sizes) - 2:
                self.layers.append("relu")  
    
    def __call__(self, x):
        for layer in self.layers:
            if layer == "relu":
                x = x.relu()  
            else:
                x = layer(x)  
        return x

    def parameters(self):
        params = []
        for layer in self.layers:
            if layer != "relu":  
                params.extend(layer.parameters())
        return params