# import numpy as np
import cupy as cp
import math
from custom_lib.activation_func import Relu,Sigmoid,Softmax,Tanh,LeakyRelu,Linear,Activation_func




class Dense:


    def __init__ (self, 
                  input_dim:tuple, 
                  layer:int, 
                  bias = True, 
                  activation:Activation_func | None = None,
                  l1:float = 0,
                  l2:float = 0):

        self.input_dim=input_dim
        self.layer_dim=layer
        self.bias=bias
        self.activation = activation if activation is not None else Relu()
        # self.momentum_save_w :cp.ndarray|None  = None
        # self.momentum_save_b :cp.ndarray|None = None
        self.dL_by_dW        :cp.ndarray|None  = None
        self.dL_by_dB        :cp.ndarray|None  = None
        self.l1 = l1
        self.l2 = l2

        if layer <= 0:
            raise ValueError("layer must > 0 !!!")
        temp=list(self.input_dim)[:-1]
        temp.append(self.layer_dim)
        self.output_dim=(tuple(temp))
        self.x:cp.ndarray=None
        value = 1.0
        if isinstance(self.activation,(LeakyRelu,Relu)) :
            value = 2.0
        elif isinstance(self.activation,(Sigmoid,Softmax,Tanh,Linear)) :
            value = 1.0
        self.w = cp.random.randn(self.input_dim[-1], self.layer_dim,
                                        dtype=cp.float32) * math.sqrt(value/self.input_dim[-1])
        self.b=cp.zeros((1,self.layer_dim), 
                        dtype=cp.float32) if bias==True else None
        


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
