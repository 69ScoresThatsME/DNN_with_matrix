import cupy as cp
from abc import ABC,abstractmethod

from cupy._core import ndarray




class Activation_func(ABC) :

    @abstractmethod
    def forward(self
                ,x:cp.ndarray) -> cp.ndarray :
        pass

    @abstractmethod
    def backward(self
                 ,grad:cp.ndarray) -> cp.ndarray :
        pass



class Relu(Activation_func) :
    
    def forward(self
                ,x:cp.ndarray) -> cp.ndarray :
        self.x=x
        return cp.maximum(x,0)

    def backward(self
                ,grad:cp.ndarray) -> cp.ndarray :
        if self.x is None:
            raise ValueError("x IS NONEEEEEEEEEEEE !!")
        result = ( grad * (self.x > 0) ) .astype(grad.dtype)
        self.x = None
        return result




class LeakyRelu(Activation_func) :

    def __init__(self
                 ,value:float = 0.01) :
        self.value = value

    def forward(self
                ,x:cp.ndarray) -> cp.ndarray :
        self.x = x
        return cp.where(self.x>0,self.x,self.value*self.x)

    def backward(self
                 ,grad:cp.ndarray) -> cp.ndarray :
        if self.x is None:
            raise ValueError("Must call forward before backward")
        result=grad*cp.where(self.x>0, 1, self.value).astype(cp.float32)
        self.x=None
        return result




class Linear(Activation_func) :

    def forward(self,x:cp.ndarray) -> cp.ndarray :
        return x

    def backward(self, grad:cp.ndarray) -> cp.ndarray:
        return grad




class Sigmoid(Activation_func) :

    def sigmoid(self)  -> cp.ndarray :
        f=cp.exp(-cp.abs(self.x))
        if self.x is None:
            raise ValueError("Must call forward before backward")
        return cp.where(self.x>=0, 1/(1+f), f/(1+f))

    def forward(self,x:cp.ndarray) -> cp.ndarray :
        self.x = x
        self.fx:cp.ndarray = self.sigmoid()
        self.fx=cp.clip(self.fx,1e-7,1.0-1e-7)
        return self.fx

    def backward(self,grad:cp.ndarray) -> cp.ndarray :
        result = grad * (self.fx * (1 - self.fx))
        self.fx = None
        self.x = None
        return result




class Tanh(Activation_func) :

    def tanh(self) -> cp.ndarray :
        return cp.tanh(self.x)

    def forward(self,x:cp.ndarray) -> cp.ndarray :
        self.x = x
        self.fx:cp.ndarray = self.tanh()
        return self.fx

    def backward(self, grad: cp.ndarray) -> cp.ndarray:
        result=grad*(1-(self.fx**2))
        self.x=None
        self.fx=None
        return result




class Softmax(Activation_func) :

    def softmax(self) -> cp.ndarray :
        x_shift=self.x-cp.max(self.x,axis=-1,keepdims=True)
        ex = cp.exp(x_shift)
        sum_ex=cp.sum(ex,axis=-1,keepdims=True)
        return ex/sum_ex

    def forward(self, x: cp.ndarray) -> cp.ndarray:
        self.x = x
        self.fx = self.softmax()
        self.fx = cp.maximum(self.fx,1e-12)
        self.fx = self.fx/self.fx.sum(axis=-1, keepdims=True) 
        return self.fx

    def backward(self, grad: cp.ndarray) -> cp.ndarray:
        dot = cp.sum(grad*self.fx,axis=-1,keepdims=True)
        result = self.fx * (grad-dot)
        self.x = None
        self.fx = None
        return result