import numpy as np
from engine import Tensor

class CrossEntropyLoss:
    def __call__(self, logits, targets):
        batch_size = logits.data.shape[0]

        shifted_logits = logits.data - np.max(logits.data, axis=1, keepdims=True)

        exp_logits = np.exp(shifted_logits)
        
        probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
        
        correct_log_probs = -np.log(probs[range(batch_size), targets] + 1e-8)  

        loss_value = np.mean(correct_log_probs)
        
        loss = Tensor(loss_value)
        
        def _backward():
            dlogits = probs.copy()  
            dlogits[range(batch_size), targets] -= 1  
            
            dlogits /= batch_size
            
            logits.grad = dlogits
        
        loss._backward = _backward
        loss._prev = {logits} 
        
        return loss