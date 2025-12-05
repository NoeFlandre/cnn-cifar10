from torchvision import transforms, datasets
from torchvision.transforms import Compose
from model import Net
from torch import nn
import torch
from torch.utils.data import DataLoader
import os
import csv

LEARNING_RATE = 0.01
MOMENTUM = 0.9
BATCH_SIZE = 256
EPOCHS = 10

transform = Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

model = Net()
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(params=model.parameters(), lr=LEARNING_RATE, momentum=MOMENTUM)

train_set = datasets.CIFAR10(root="data", train=True, download=True, transform=transform)
test_set = datasets.CIFAR10(root="data", train=False, download=True, transform=transform)

train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False)

def loop(model, loader, loss_fn, optimizer, train):
    model.train()
    loss_values, correct = 0, 0
    size = len(loader.dataset)
    num_batches = len(loader)
    for batch, (X, Y) in enumerate(loader):
        if train :
            model.train()
            logits = model(X)
            Y_pred = logits.argmax(1)
            loss = loss_fn(logits, Y)
            loss_values += loss.item()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            correct += (Y_pred == Y).sum().type(torch.float)

        else :
            model.eval()
            with torch.no_grad():
                logits = model(X)
                Y_pred = logits.argmax(1)
                loss = loss_fn(logits, Y)
                loss_values += loss.item()
                correct += (Y_pred == Y).sum().type(torch.float)

    accuracy = correct / size
    loss_values /= num_batches
    if train :
        if not os.path.exists("train_metrics.csv"):
            with open("train_metrics.csv", "a", newline="") as f :
                writer = csv.writer(f)
                writer.writerow(['Train Loss','Train Accuracy'])
        print(f"Train Loss : {loss_values} | Train Accuracy : {accuracy}")  
        with open("train_metrics.csv", "a", newline="") as f:
            writer = csv.writer(f) 
            writer.writerow([loss_values, accuracy.item()])
    else :
        if not os.path.exists("test_metrics.csv"):
            with open("test_metrics.csv", "a", newline="") as f :
                writer = csv.writer(f)
                writer.writerow(["Test Loss", "Test Accuracy"])
        print(f"Test Loss : {loss_values} | Test Accuracy : {accuracy}")
        with open("test_metrics.csv", "a", newline="") as f :
            writer = csv.writer(f) 
            writer.writerow([loss_values, accuracy.item()])


for epoch in range(EPOCHS):
    print(f"Epoch : {epoch}")
    loop(model=model, loader=train_loader, loss_fn=loss_fn, optimizer=optimizer, train=True)
    loop(model=model, loader=test_loader, loss_fn=loss_fn, optimizer=optimizer, train=False)