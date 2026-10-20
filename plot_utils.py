import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style='darkgrid')
sns.despine()

def draw_forward_pass(x_train,y_train,yhat, b_ini, w_ini, figsize=(7,4),size=6):

    fig, ax = plt.subplots(1, 1, figsize=figsize)
    ax.set_xlabel('x_train')
    ax.set_ylabel('y_train')

    #outside figure description box properties
    props = dict(boxstyle='round',facecolor='grey',alpha=0.15)

    # Dataset
    ax.scatter(x_train, y_train,s=size,label='Ground truth',c='mediumblue')
    # Predictions
    ax.scatter(x_train, yhat, label='Model\'s predictions', c='orangered',s=size)

    text = 'Prediction formula: ' + '\n' + \
        'yhat = %.3f + %.3f x' %(b_ini[0], w_ini[0])
    ax.text(1.03,0.98,text,transform=ax.transAxes,fontsize=12,\
        verticalalignment='top',bbox=props,c='orangered')

    ax.legend(loc=0)
    fig.tight_layout()

def train_model(x_train,y_train, L=0.1, n_epochs=100, seed=42):
    np.random.seed(seed)
    b = np.random.randn(1)
    w = np.random.randn(1)

    losses = []

    for epoch in range(n_epochs):
        yhat = b + w * x_train
        error = (yhat - y_train)
        loss = (error ** 2).mean()
        losses.append(loss)

        b_grad = 2 * error.mean()
        w_grad = 2 * (x_train * error).mean()
        b = b - L * b_grad
        w = w - L * w_grad

    error = yhat - y_train
    loss = (error ** 2).mean()
    return b, w, loss, losses

def draw_prediction(x_train,y_train, f=None, b=None, w=None, a=None):
    yhat = f(x_train)

    fig, ax = plt.subplots(1, 1, figsize=(6, 4))
    ax.set_xlabel('x')
    ax.set_ylabel('y')

    # Dataset
    ax.scatter(x_train, y_train,s=5, c='mediumblue',label='Ground truth')
    # Predictions
    ax.scatter(x_train, yhat, label='Model\'s predictions', c='r', s=5)

    ax.legend(loc=0)

    #outside figure description box properties
    props = dict(boxstyle='round',facecolor='grey',alpha=0.15)
    if b and w:
        text = 'Prediction formula' +  '\n' + \
            '$y = %.2f x + %.2f$' %(w,b)
    elif a:
        text = 'Prediction formula' +  '\n' + \
            '$y = sin(%.2f x)$' %a

    ax.text(1.03,0.68,text,transform=ax.transAxes,fontsize=12,\
        verticalalignment='top',bbox=props,c='r')
    fig.tight_layout()
