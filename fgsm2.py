import torch
import torch.nn as nn


# fix seed so that random initialization always performs the same 
torch.manual_seed(13)


# create the model N as described in the question
N = nn.Sequential(nn.Linear(10, 10, bias=False),
                  nn.ReLU(),
                  nn.Linear(10, 10, bias=False),
                  nn.ReLU(),
                  nn.Linear(10, 3, bias=False))

# random input
x = torch.rand((1,10)) # the first dimension is the batch size; the following dimensions the actual dimension of the data
x.requires_grad_() # this is required so we can compute the gradient w.r.t x

t = 0 # target class

epsReal = 0.5  #depending on your data this might be large or small
eps = epsReal - 1e-7 # small constant to offset floating-point erros

# The network N classifies x as belonging to class 2
original_class = N(x).argmax(dim=1).item()  # TO LEARN: make sure you understand this expression
print("Original Class: ", original_class)
assert(original_class == 2)

alpha = 0.01
max_iterations = 100
t = 0

adv_x = x.clone().detach().requires_grad_(True)

for i in range(max_iterations):
    if adv_x.grad is not None:
        adv_x.grad.zero_()
    
    L = nn.CrossEntropyLoss()

    loss = L(N(adv_x), torch.tensor([t], dtype=torch.long))
    loss.backward()

    eta = alpha * torch.sign(adv_x.grad)
    adv_x_new = adv_x - eta

    adv_x = torch.clamp(adv_x_new, x - eps, x + eps)
    adv_x = adv_x.detach().requires_grad_(True)

    predicted_class = N(adv_x).argmax(dim=1).item()
    print(f"Iteration {i+1}: Predicted class = {predicted_class}")
    
    if predicted_class == t:
        print(f"Succeeded after {i+1} iterations")
        break
else:
    print("fail")

new_class = N(adv_x).argmax(dim=1).item()
print("New Class: ", new_class)
assert(new_class == t)
# it is not enough that adv_x is classified as t. We also need to make sure it is 'close' to the original x. 
print(torch.norm((x-adv_x),  p=float('inf')).data)
assert( torch.norm((x-adv_x), p=float('inf')) <= epsReal)