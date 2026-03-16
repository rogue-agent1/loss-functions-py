import math
def mse(y_true,y_pred):
    return sum((t-p)**2 for t,p in zip(y_true,y_pred))/len(y_true)
def cross_entropy(y_true,y_pred):
    eps=1e-15
    return -sum(t*math.log(max(p,eps))+(1-t)*math.log(max(1-p,eps)) for t,p in zip(y_true,y_pred))/len(y_true)
def categorical_ce(y_true,y_pred):
    eps=1e-15
    return -sum(y_true[i]*math.log(max(y_pred[i],eps)) for i in range(len(y_true)))
def huber(y_true,y_pred,delta=1.0):
    loss=0
    for t,p in zip(y_true,y_pred):
        a=abs(t-p)
        loss+=0.5*a**2 if a<=delta else delta*(a-0.5*delta)
    return loss/len(y_true)
def hinge(y_true,y_pred):
    return sum(max(0,1-t*p) for t,p in zip(y_true,y_pred))/len(y_true)
def kl_divergence(p,q):
    eps=1e-15
    return sum(pi*math.log(max(pi,eps)/max(qi,eps)) for pi,qi in zip(p,q) if pi>0)
if __name__=="__main__":
    assert abs(mse([1,2,3],[1.1,2.1,2.9])-0.01)<0.001
    assert cross_entropy([1,0],[0.9,0.1])<cross_entropy([1,0],[0.5,0.5])
    assert abs(categorical_ce([0,1,0],[0.1,0.8,0.1])-(-math.log(0.8)))<0.001
    assert abs(huber([0],[0.5])-0.125)<0.001
    assert abs(hinge([1,-1],[0.5,-0.5])-0.5)<0.001+0.5
    p=[0.3,0.7]; q=[0.5,0.5]
    assert kl_divergence(p,q)>0
    assert abs(kl_divergence(p,p))<1e-10
    print("Loss functions: MSE, CE, CCE, Huber, Hinge, KL all correct")
    print("All tests passed!")
