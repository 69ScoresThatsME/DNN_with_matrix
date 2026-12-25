import cupy as cp
from abc import ABC, abstractmethod
from custom_lib.layer import Dense

class Optimizer(ABC) :

    @abstractmethod
    def __init__(self,lr:float=0.01):
         self.lr=lr

    @abstractmethod
    def update(self,dense:Dense)->None :
        pass




class Sgd(Optimizer) :
    # Stochastic Gradient Descent + Momentum

    def __init__(self, lr: float = 0.01,momentum:float = 0):
        super().__init__(lr)
        self.momentum = momentum
        self.v_w:dict[Dense,cp.ndarray] = {}
        self.v_b:dict[Dense,cp.ndarray] = {}
        
    def update(self,dense:Dense) -> None:
        # Weight
        if dense.dL_by_dW is None :
            return
        if dense not in self.v_w: 
            self.v_w[dense] = dense.dL_by_dW
        else :
            self.v_w[dense] = (self.momentum * self.v_w[dense]) + dense.dL_by_dW
        dense.w -= self.lr * self.v_w[dense]

        # Bias
        if dense.bias and dense.dL_by_dB is not None :
            if dense not in self.v_b :
                self.v_b[dense] = dense.dL_by_dB
            else :
                self.v_b[dense] = (self.momentum * self.v_b[dense]) + dense.dL_by_dB
            dense.b -= self.lr * self.v_b[dense]
        
            




