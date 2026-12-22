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





class SGD(Optimizer) :
    # Stochastic Gradient Descent

    def __init__(self, lr: float = 0.01):
        super().__init__(lr)
        
    def update(self,dense:Dense) -> None:
            dense.w -= self.lr*dense.dL_by_dW
            if dense.bias :
                 dense.b-=self.lr*dense.dL_by_dB