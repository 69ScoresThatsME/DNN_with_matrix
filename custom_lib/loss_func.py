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




class Cce_loss(Loss_func) :

    def forward(self,y_pred:cp.ndarray
                ,y_true:cp.ndarray) -> float :
        self._validate_shape(y_pred,y_true)
        self.n:int = y_pred.shape[0]
        # self.y_pred:cp.ndarray = cp.clip(y_pred,1e-7,1.0-1e-7)
        self.y_pred:cp.ndarray = y_pred
        self.y_true:cp.ndarray = y_true
        value = cp.sum(y_true*cp.log(self.y_pred)).astype(cp.float32)
        return -value/self.n

    def backward(self) -> cp.ndarray :
        result = (-self.y_true/self.y_pred)/self.n
        self.y_true = None
        self.y_pred = None
        return result



class Bce_loss(Loss_func) :

    def forward(self, y_pred: cp.ndarray, y_true: cp.ndarray) -> float:
        self._validate_shape(y_pred,y_true)
        self.y_pred:cp.ndarray=y_pred
        self.y_true:cp.ndarray = y_true
        self.n:int = y_pred.size
        value = cp.sum((self.y_true*cp.log(self.y_pred))+((1-self.y_true)*cp.log(1-self.y_pred)))
        return -value/self.n

    def backward(self) -> cp.ndarray:
        result=(self.y_pred-self.y_true)/(self.n*self.y_pred*(1-self.y_pred))
        self.y_true = None
        self.y_pred = None
        return result



