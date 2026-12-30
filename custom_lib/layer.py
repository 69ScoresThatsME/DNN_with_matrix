# import numpy as np
import cupy as cp
import math
from custom_lib.activation_func import Relu,Sigmoid,Softmax,Tanh,LeakyRelu,Linear,Activation_func
from abc import ABC, abstractmethod

class Layer(ABC) :

    @abstractmethod
    def __init__(self,input_dim:tuple):
        self.output_dim:tuple|None
        self.input_dim:tuple|None
        pass

    @abstractmethod
    def forward(self, x:cp.ndarray) -> cp.ndarray:
        pass

    @abstractmethod
    def backward(self, grad:cp.ndarray) -> cp.ndarray:
        pass

    def penalty(self) -> float:
        return 0.0




class Dense(Layer):


    def __init__ (self, 
                  layer:int, 
                  bias = True, 
                  activation:Activation_func | None = None,
                  l1:float = 0,
                  l2:float = 0):

        
        self.layer_dim=layer
        self.bias=bias
        self.activation = activation if activation is not None else Relu()
        # self.momentum_save_w :cp.ndarray|None  = None
        # self.momentum_save_b :cp.ndarray|None = None
        self.dL_by_dW        :cp.ndarray|None  = None
        self.dL_by_dB        :cp.ndarray|None  = None
        self.l1 = l1
        self.l2 = l2
        self.input_dim = None
        self.output_dim = None

        if layer <= 0:
            raise ValueError("layer must > 0 !!!")
        
        self.x:cp.ndarray=None
        
        


    def _build(self,input_dim:tuple) :
        self.input_dim=input_dim
        temp=list(self.input_dim)[:-1]
        temp.append(self.layer_dim)
        self.output_dim=(tuple(temp))
        value = 1.0
        if isinstance(self.activation,(LeakyRelu,Relu)) :
                value = 2.0
        elif isinstance(self.activation,(Sigmoid,Softmax,Tanh,Linear)) :
                value = 1.0
        self.w = cp.random.randn(self.input_dim[-1], self.layer_dim,
                    dtype=cp.float32) * math.sqrt(value/self.input_dim[-1])
        self.b=cp.zeros((1,self.layer_dim), 
                    dtype=cp.float32) if self.bias==True else None



    def forward(self,x:cp.ndarray) -> cp.ndarray :
        self.x:cp.ndarray = x #for back-prop
        out = x @ self.w
        if self.bias:
            out += self.b

        if self.activation is not None:
            out = self.activation.forward(out)

        return out



    def backward(self,grad:cp.ndarray) -> cp.ndarray :
        # dL/dW and dL/dB
        xt=self.x.reshape(-1,self.x.shape[-1]).T
        grad=self.activation.backward(grad)
        grad_re=grad.reshape(-1,grad.shape[-1])
        self.dL_by_dW=xt@grad_re
        if self.bias :
            self.dL_by_dB=grad_re.sum(axis=0,keepdims=True)
        #return dL/dX
        return grad @ self.w.T



    def penalty(self) -> float :
        penalty:float = 0.0
        if self.l1 > 0 :
            penalty += self.l1 * cp.sum(cp.absolute(self.w))
        if self.l2 > 0 :
            penalty += self.l2 * 0.5 * (cp.sum(cp.square(self.w)))
        return penalty



    
class Dropout(Layer) :

    def __init__(self,pass_:float = 0.8) :
        self.input_dim:tuple|None = None
        self.output_dim:tuple|None = None
        self.pass_ = pass_
        self.mask:cp.ndarray | None = None

    def generate_mask(self,x_shape:tuple|None = None,) -> cp.ndarray:
        shape = x_shape if x_shape is not None else self.input_dim
        if shape is None:
            raise ValueError("shape IS NONEEEEEE!!!")
        self.mask = (cp.random.rand(*shape) < self.pass_).astype(cp.float32) / self.pass_
        return self.mask

    def forward(self,x:cp.ndarray,training:bool = False) -> cp.ndarray :
        if training :
            return x * self.generate_mask(x.shape)
        else :
            return x

    def backward(self,grad:cp.ndarray,training:bool = False) -> cp.ndarray :
        if training :
            return grad * self.mask
        else :
            return grad

    