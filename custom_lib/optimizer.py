import cupy as cp
from abc import ABC, abstractmethod
from custom_lib.layer import Dense,Dropout,Layer

class Optimizer(ABC) :

    @abstractmethod
    def __init__(self,lr:float=0.01):
         self.lr=lr

    @abstractmethod
    def update(self,dense:Layer)->None :
        pass






class Sgd(Optimizer) :
    # Stochastic Gradient Descent + Momentum
    def __init__(self, lr: float = 0.01,
                 momentum:float = 0.9, 
                 ema:bool = False):
        super().__init__(lr)
        
        self.m_w:dict[Dense,cp.ndarray] = {}
        self.m_b:dict[Dense,cp.ndarray] = {}
        self.ema = ema
        self.momentum:None|float = None
        if self.ema and (momentum == 0.9) :
            self.momentum = 0.99 
            print("Important !!! : change momentum 0.9 to 0.99")
        else : 
            self.momentum = momentum
        self.one_minus_b:float = 1.0 if not self.ema else 1.0-self.momentum


        
    def update(self,dense:Layer) -> None:
        # Weight

        if not isinstance(dense, Dense): 
            return

        if dense.dL_by_dW is None :
            return
        penalty =(dense.l1 * cp.sign(dense.w)) +  (dense.l2 * dense.w) 
        if dense not in self.m_w: 
            self.m_w[dense] = (dense.dL_by_dW + penalty) * self.one_minus_b 
        else :
            self.m_w[dense] = (self.momentum * self.m_w[dense]) + ((dense.dL_by_dW + penalty) * self.one_minus_b ) 
        dense.w -= self.lr * self.m_w[dense]

        # Bias
        if dense.bias and dense.dL_by_dB is not None :
            if dense not in self.m_b :
                self.m_b[dense] = dense.dL_by_dB * self.one_minus_b
            else :
                self.m_b[dense] = (self.momentum * self.m_b[dense]) + (dense.dL_by_dB*self.one_minus_b)
            dense.b -= self.lr * self.m_b[dense]




class Rmsprop(Optimizer) :

    def __init__(self, lr: float = 0.001,
                 beta:float = 0.999, 
                 epsilon:float = 1e-8):
        super().__init__(lr)
        self.v_w:dict[Dense,cp.ndarray] = {}
        self.v_b:dict[Dense,cp.ndarray] = {}
        self.beta = beta
        self.epsilon = epsilon
        self.one_minus_beta = 1.0 - beta

    def update(self, dense:Layer) -> None :

        if not isinstance(dense, Dense): 
            return
        
        if dense.dL_by_dW is None :
            return

        penalty = (dense.l1 * cp.sign(dense.w)) +  (dense.l2 * dense.w) 
        

        if dense not in self.v_w :
            self.v_w[dense] = (self.one_minus_beta) * ((dense.dL_by_dW + penalty)**2)
        else :
            self.v_w[dense] = (self.v_w[dense] * self.beta) + ((self.one_minus_beta) * ((dense.dL_by_dW + penalty)**2))
        dense.w -= self.lr * (  (dense.dL_by_dW + penalty) / (cp.sqrt(self.v_w[dense]) + self.epsilon)  )

        if dense.bias and dense.dL_by_dB is not None  :
            if dense not in self.v_b :
                self.v_b[dense] = (self.one_minus_beta) * (dense.dL_by_dB**2)
            else :
                self.v_b[dense] = (self.v_b[dense] * self.beta) + ((self.one_minus_beta) * (dense.dL_by_dB**2))
            dense.b -= self.lr * (  dense.dL_by_dB / (cp.sqrt(self.v_b[dense]) + self.epsilon)  )




class Adam(Optimizer) : #Finally I got thisss!!!!!!!

        def __init__(self, lr: float = 0.001,
                     epsilon:float = 1e-8,
                     beta0:float = 0.9, 
                     beta1:float = 0.999,
                     weight_decay:bool = False,
                     lamda:float = 0.01):
            super().__init__(lr)
            self.epsilon = epsilon
            # from SgdEma
            self.m_w:dict[Dense,cp.ndarray] = {}
            self.m_b:dict[Dense,cp.ndarray] = {}
            #from Rmsprop
            self.v_w:dict[Dense,cp.ndarray] = {}
            self.v_b:dict[Dense,cp.ndarray] = {}

            self.t:dict[Dense,int] ={}
            self.beta0 = beta0
            self.beta1 = beta1
            self.one_minus_beta0 = 1.0 - self.beta0
            self.one_minus_beta1 = 1.0 - self.beta1
            self.weight_decay = weight_decay
            self.lamda = lamda

            

        def update(self,dense:Layer) -> None :

            if not isinstance(dense, Dense): 
                return
                
            if dense.dL_by_dW is None :
                return

            penalty = (dense.l1 * cp.sign(dense.w)) +  (dense.l2 * dense.w)
            
            #Trust m_dict is same denses as v_dict
            if dense not in self.m_w :
                self.t[dense] = 1
                self.m_w[dense] = (self.one_minus_beta0) * (dense.dL_by_dW + penalty)
                self.v_w[dense] = (self.one_minus_beta1) * (dense.dL_by_dW + penalty)**2
            else :
                self.t[dense] += 1
                self.m_w[dense] = (self.beta0 * self.m_w[dense]) + ((self.one_minus_beta0) * (dense.dL_by_dW + penalty))
                self.v_w[dense] = (self.beta1 * self.v_w[dense]) + (self.one_minus_beta1) * (dense.dL_by_dW + penalty)**2
            m_hat = self.m_w[dense] / (1.0 - self.beta0**(self.t[dense]))
            v_hat = self.v_w[dense] / (1.0 - self.beta1**(self.t[dense]))

            if self.weight_decay :
                dense.w -= self.lr * ((self.lamda * dense.w) + (m_hat/(cp.sqrt(v_hat)+self.epsilon)))
            else :
                dense.w -= self.lr * (m_hat/(cp.sqrt(v_hat)+self.epsilon))

            if dense.bias and dense.dL_by_dB is not None :
                if dense not in self.m_b :
                    self.m_b[dense] = (self.one_minus_beta0) * dense.dL_by_dB
                    self.v_b[dense] = (self.one_minus_beta1) * dense.dL_by_dB**2
                else :
                    self.m_b[dense] = (self.beta0 * self.m_b[dense]) + ((self.one_minus_beta0) * dense.dL_by_dB)
                    self.v_b[dense] = (self.beta1 * self.v_b[dense]) + (self.one_minus_beta1) * dense.dL_by_dB**2
                m_hat = self.m_b[dense] / (1.0 - self.beta0**(self.t[dense]))
                v_hat = self.v_b[dense] / (1.0 - self.beta1**(self.t[dense]))

                dense.b -= self.lr * (m_hat/(cp.sqrt(v_hat)+self.epsilon))


