import cupy as cp 
from typing import Self
from copy import deepcopy
from custom_lib.activation_func import Relu,Sigmoid,Softmax,Tanh,LeakyRelu,Linear,Activation_func
from custom_lib.layer import Dense
from custom_lib.optimizer import Optimizer,Sgd
from custom_lib.loss_func import Loss_func,Mae_loss,Mse_loss,Cce_loss,Bce_loss
import pickle
import joblib

class Model:



    def __init__(self) :
        self.dense_list:list[Dense]          = []

    "Sequential Only"
    def insert_Dense(self,
                     dense:Dense) ->Self :
        self.dense_list.append(dense)
        return self




    def forward(self,x:cp.ndarray) -> cp.ndarray :

        for dense in self.dense_list :
            x=dense.forward(x)

        return x



    def backward(self,grad:cp.ndarray) -> None :
        for dense in reversed(self.dense_list) :
            grad=dense.backward(grad)



    def update(self) -> None :
        for dense in self.dense_list :
            self.optimizer.update(dense)



    def compile(self,optimizer:Optimizer,loss:Loss_func) -> None:
        self.optimizer:Optimizer = optimizer
        self.loss:Loss_func = loss

    def fit(self,
            x:cp.ndarray,
            y:cp.ndarray,
            verbos:bool = False,
            batch_size:int = 32,
            epochs:int = 100,) -> str|None :
        x = cp.asarray(x, dtype=cp.float32)
        y = cp.asarray(y, dtype=cp.float32)
        n=x.shape[0]
        
        for epoch in range(1,epochs+1) :
            #batch
            idx=cp.random.permutation(n)
            self.loss_show = 0
            for i in range(0,n,batch_size):
                batch=idx[i:i+batch_size]
                xb=x[batch]
                yb=y[batch]
                self.loss_show+=self.loss.forward(self.forward(xb),yb)*len(batch)
                self.backward(self.loss.backward())
                self.update()
            self.loss_show /= n
            if verbos :
                print(f"epoch : {epoch} / {epochs} ||| loss : {self.loss_show:.4f}")



    def predict(self,x) -> cp.ndarray :
        x = x.astype(cp.float32)
        return self.forward(x)



    def copy(self) -> Self:
        return deepcopy(self)

    def save(self,path:str = "model", method:str = "joblib") -> bool :
        if method is "pickle" :
            with open(path+".pkl","wb") as f :
                pickle.dump(self,f)
        else :
            joblib.dump(self,path + ".joblib",compress=3)
        return True

    def load(self,path:str = "model", method:str = "joblib") -> Self :
        if method is "pickle" :
            with open(path+".pkl","rb") as f :
                return pickle.load(f)
        else :
            return joblib.load(path + ".joblib")