import cupy as cp 
from typing import Self
from custom_lib.activation_func import Relu,LeakyRelu,Linear
from custom_lib.layer import Dense
from custom_lib.optimizer import Optimizer,SGD
from custom_lib.loss_func import Loss_func,Mae_loss,Mse_loss
from custom_lib.model import Model
import joblib

x=[[0,0],[1,0],[0,1],[1,1]]
y=[[0],[0],[0],[1]]
x=cp.array(x).reshape(4,2)
y=cp.array(y).reshape(4,1)

model=Model()
model.insert_Dense(Dense(activation=Relu(),bias=False,layer=1,input_dim=(4,2)))
model.compile(SGD(),Mse_loss())
model.fit(x,y,verbos=True,batch_size=4,epochs=500)
result=model.predict(x)
print(result)