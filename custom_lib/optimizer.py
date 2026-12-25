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
    def __init__(self, lr: float = 0.01,
                 momentum:float = 0.9, 
                 ema:bool = False):
        super().__init__(lr)
        self.v_w:dict[Dense,cp.ndarray] = {}
        self.v_b:dict[Dense,cp.ndarray] = {}
        self.ema = ema
        self.momentum:None|float = None
        if self.ema and (momentum == 0.9) :
            self.momentum = 0.99 
            print("Important !!! : change momentum 0.9 to 0.99")
        else : 
            self.momentum = momentum
        self.one_minus_b:float = 1.0 if not self.ema else 1.0-self.momentum


        
    def update(self,dense:Dense) -> None:
        # Weight
        if dense.dL_by_dW is None :
            return
        
        if dense not in self.v_w: 
            self.v_w[dense] = dense.dL_by_dW * self.one_minus_b
        else :
            self.v_w[dense] = (self.momentum * self.v_w[dense]) + (dense.dL_by_dW * self.one_minus_b)
        dense.w -= self.lr * self.v_w[dense]

        # Bias
        if dense.bias and dense.dL_by_dB is not None :
            if dense not in self.v_b :
                self.v_b[dense] = dense.dL_by_dB * self.one_minus_b
            else :
                self.v_b[dense] = (self.momentum * self.v_b[dense]) + (dense.dL_by_dB*self.one_minus_b)
            dense.b -= self.lr * self.v_b[dense]




class Rmsprop(Optimizer) :

    def __init__(self, lr: float = 0.01,
                 beta:float = 0.99, 
                 epsilon:float = 1e-8):
        super().__init__(lr)
        self.v_w:dict[Dense,cp.ndarray] = {}
        self.v_b:dict[Dense,cp.ndarray] = {}
        self.beta = beta
        self.epsilon = epsilon
        self.one_minus_beta = 1.0 - beta

    def update(self, dense:Dense) -> None :

        if dense.dL_by_dW is None :
            return

        if dense not in self.v_w :
            self.v_w[dense] = (self.one_minus_beta) * (dense.dL_by_dW**2)
        else :
            self.v_w[dense] = (self.v_w[dense] * self.beta) + ((self.one_minus_beta) * (dense.dL_by_dW**2))
        dense.dL_by_dW -= self.lr * (  dense.dL_by_dW / (cp.sqrt(self.v_w[dense]) + self.epsilon)  )

        if dense.bias and dense.dL_by_dB is not None  :
            if dense not in self.v_b :
                self.v_w[dense] = (self.one_minus_beta) * (dense.dL_by_dB**2)
            else :
                self.v_w[dense] = (self.v_b[dense] * self.beta) + ((self.one_minus_beta) * (dense.dL_by_dB**2))
            dense.dL_by_dB -= self.lr * (  dense.dL_by_dB / (cp.sqrt(self.v_w[dense]) + self.epsilon)  )
            
        




