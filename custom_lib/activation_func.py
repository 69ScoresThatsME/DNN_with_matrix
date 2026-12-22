import cupy as cp
from abc import ABC,abstractmethod

from cupy._core import ndarray




class Activation_func(ABC) :

    @abstractmethod
    def forward(self
                ,x:cp.ndarray) -> cp.ndarray :
        pass

    def backward(self
                 ,grad_x:cp.ndarray) -> cp.ndarray :
        pass



class Relu(Activation_func) :
    
    def forward(self
                ,x:cp.ndarray) -> cp.ndarray :
        self.x=x
        return cp.maximum(x,0)

    def backward(self
                ,grad_x:cp.ndarray) -> cp.ndarray :
        return grad_x*(self.x>0).astype(grad_x.dtype)




class LeakyRelu(Activation_func) :

    def __init__(self
                 ,value:float = 0.01) :
        self.value = value

    def forward(self
                ,x:cp.ndarray) -> cp.ndarray :
        self.x = x
        return cp.where(self.x>0,self.x,self.value*self.x)

    def backward(self
                 ,grad_x:cp.ndarray) -> cp.ndarray :
        return grad_x*cp.where(self.x>0,1,self.value)




class Linear(Activation_func) :

    def forward(self,x:cp.ndarray) -> cp.ndarray :
        self.x=x
        return x

    def backward(self, grad_x: cp.ndarray) -> cp.ndarray:
        return grad_x

# test=Relu().backward(cp.array([[[1,2],[-1,2]]]))
# print(test)