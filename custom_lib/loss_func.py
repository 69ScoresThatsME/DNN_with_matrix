from abc import ABC, abstractmethod
import cupy as cp
from cupy._core import ndarray




class Loss_func(ABC) :

    @abstractmethod
    def forward(self,y_pred:cp.ndarray
                ,y_true:cp.ndarray) -> float :
        pass

    @abstractmethod
    def backward(self) -> cp.ndarray:
        pass

    @staticmethod
    def _validate_shape(y_pred: cp.ndarray, 
                        y_true: cp.ndarray) :
        if y_pred.shape != y_true.shape:
            raise ValueError(f"Shape Not Equal pred={y_pred.shape} != true={y_true.shape}")



class Mse_loss(Loss_func) :

    def forward(self,y_pred:cp.ndarray
                    ,y_true:cp.ndarray) -> float :
        self._validate_shape(y_pred,y_true)
        self.y_pred:cp.ndarray = y_pred
        self.y_true:cp.ndarray = y_true
        return cp.mean((y_pred - y_true)**2)

    def backward(self) -> cp.ndarray :
        value = (self.y_pred - self.y_true)*(2.0/self.y_pred.size)
        self.y_pred = None
        self.y_true = None
        return value

class Mae_loss(Loss_func) :
    
    def forward(self,y_pred:cp.ndarray
                    ,y_true:cp.ndarray) -> float :
        self._validate_shape(y_pred,y_true)
        self.y_pred:cp.ndarray = y_pred
        self.y_true:cp.ndarray = y_true
        return cp.mean(cp.absolute((y_pred-y_true)))

    def backward(self) -> cp.ndarray:
        value = self.y_pred - self.y_true
        value =  (1/self.y_pred.size)*cp.where(value>0,1,cp.where(value<0,-1,0)).astype(cp.float32)
        self.y_pred = None
        self.y_true = None
        return value