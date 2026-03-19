class SGD:
    def __init__(self, parameters, lr=0.01, momentum=0.9):
       
        self.params = parameters     
        self.lr = lr                  
        self.momentum = momentum      
        
        self.velocities = [None] * len(parameters)
        for i, p in enumerate(parameters):
            self.velocities[i] = __import__('numpy').zeros_like(p.data)
    
    def step(self):
        for i, param in enumerate(self.params):
            if param.grad is not None: 
                self.velocities[i] = (
                    self.momentum * self.velocities[i] 
                    - self.lr * param.grad
                )
                param.data += self.velocities[i]
                param.grad = None
    
    def zero_grad(self):
        for param in self.params:
            param.grad = None