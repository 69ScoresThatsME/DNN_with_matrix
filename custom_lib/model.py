import cupy as cp 
from typing import Self
from copy import deepcopy
from custom_lib.activation_func import Relu,Sigmoid,Softmax,Tanh,LeakyRelu,Linear,Activation_func
from custom_lib.layer import Dense,Layer,Dropout
from custom_lib.optimizer import Optimizer,Sgd
from custom_lib.loss_func import Loss_func,Mae_loss,Mse_loss,Cce_loss,Bce_loss
import pickle
import joblib

class Model:



    def __init__(self) :
        self.layer_list:list[Layer]  = []

    "Sequential Only"
    def insert_Layer(self,
                     layer:Layer,
                     strict_dim:tuple|None = None) ->Self :
        if strict_dim is not None and isinstance(layer,Dense) and len(self.layer_list) == 0:
            layer._build(strict_dim)
        elif len(self.layer_list) > 0 :
            prev = self.layer_list[-1]
            if prev.output_dim is not None :
                if isinstance(layer,Dropout) :
                    layer.input_dim = prev.output_dim
                    layer.output_dim = prev.output_dim
                elif isinstance(layer,Dense) :
                    layer._build(prev.output_dim)
        self.layer_list.append(layer)
        return self




    def forward(self,x:cp.ndarray,training:bool = False) -> cp.ndarray :
        if self.layer_list[0].input_dim is None and isinstance(self.layer_list[0],Dense):
            self.layer_list[0]._build(x.shape)
        for layer in self.layer_list :
            if isinstance(layer,Dropout):
                x=layer.forward(x,training=training)
                continue
            x = layer.forward(x)

        return x



    def backward(self,grad:cp.ndarray,training:bool = False) -> None :
        for layer in reversed(self.layer_list) :
            if isinstance(layer,Dropout):
                grad=layer.backward(grad,training=training)
                continue
            grad=layer.backward(grad)



    def penalty(self) :
        total:float = 0.0
        for layer in self.layer_list :
            total += layer.penalty()
        return total



    def update(self) -> None :
        for layer in self.layer_list :
            self.optimizer.update(layer)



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
                self.loss_show+=((self.loss.forward(self.forward(xb, training=True),yb) + self.penalty()) * len(batch)) 
                self.backward(self.loss.backward(), training=True)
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
        if method == "pickle" :
            with open(path+".pkl","wb") as f :
                pickle.dump(self,f)
        else :
            joblib.dump(self,path + ".joblib",compress=3)
        return True



    def load(self,path:str = "model", method:str = "joblib") -> Self :
        if method == "pickle" :
            with open(path+".pkl","rb") as f :
                return pickle.load(f)
        else :
            return joblib.load(path + ".joblib")