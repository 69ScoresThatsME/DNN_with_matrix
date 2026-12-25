import numpy as np

class To_point :

    def __init__(self) :
        self.width = 1920 - 1
        self.height  = 1080 - 1
        self.point = np.array([self.height/2.0,self.height/20.])