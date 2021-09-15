import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import lr_scheduler
import torch.utils.model_zoo as model_zoo
import torchvision.models as models
from torch.utils.data import DataLoader
from torch.utils.data.sampler import SubsetRandomSampler

from model import *
from DLdataLoader import MeetingDataset

def set_parameter_requires_grad(model, feature_extracting):
    if feature_extracting:
        for param in model.parameters():
            param.requires_grad = False

data_cfgs = {"name": "Vmeeting", "num_classes": 9, "dir":"./data/DL20"}
train_cfgs = {"batch_size": 1, "lr": 0.001}

### load small version of ResNet
# model = Small_ResNet(BasicBlock, [3, 3, 3], num_classes=data_cfgs['num_classes']).to('cuda')
# model,_ = initialize_model(num_classes=data_cfgs['num_classes'], feature_extract=False, use_pretrained=True)

class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.linear1 = torch.nn.Linear(in_features=20, out_features=128, bias = True)
        self.linear2 = torch.nn.Linear(in_features=128, out_features=64, bias = True)
        self.linear3 = torch.nn.Linear(in_features=64, out_features=9, bias = True)

    def forward(self, x):
        x = F.relu(self.linear1(x))
        x = F.relu(self.linear2(x))
        x = self.linear3(x)
        return x

### load train/valid/test dataset
train_dataset = MeetingDataset('./model/loaded_conf_data.npz')
test_dataset = MeetingDataset('./model/loaded_conf_test_data.npz')

# split training dataset with the ratios of train : val = 5 : 1
train_dataset_size = len(train_dataset)
indices = list(range(train_dataset_size))
split = int(np.floor(train_dataset_size / 6))
train_indices, val_indices = indices[split:], indices[:split]

train_sampler = SubsetRandomSampler(train_indices)
valid_sampler = SubsetRandomSampler(val_indices)

train_loader = DataLoader(train_dataset, batch_size=train_cfgs["batch_size"], shuffle=False, sampler=train_sampler)
valid_loader = DataLoader(train_dataset, batch_size=train_cfgs["batch_size"], shuffle=False, sampler=valid_sampler)
test_loader = DataLoader(test_dataset)


def train_model(model, optimizer, criterion, patience, num_epochs):

    train_losses = []
    valid_losses = []
    mean_train_losses = []
    mean_valid_losses = [] 
    p = 0
    min_valid_loss = 100

    for epoch in range(1, num_epochs + 1):

        model.train() 
        for train_data, target in train_loader:
            if torch.cuda.is_available():
                device = torch.device("cuda")
                train_data, target = train_data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(train_data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        model.eval() 
        for valid_data, target in valid_loader:
            if torch.cuda.is_available():
                device = torch.device("cuda")
                valid_data, target = valid_data.to(device), target.to(device)
            output = model(valid_data)
            loss = criterion(output, target)
            valid_losses.append(loss.item())

        train_loss = np.mean(train_losses)
        valid_loss = np.mean(valid_losses)
        mean_train_losses.append(train_loss)
        mean_valid_losses.append(valid_loss)
        
        if min_valid_loss > valid_loss:
            min_valid_loss = valid_loss
            # print(f'min_valid_loss: {min_valid_loss}')

        epoch_len = len(str(num_epochs))
        print_msg = (f'[{epoch:>{epoch_len}}/{num_epochs:>{epoch_len}}] ' +
                     f'train_loss: {train_loss:.5f} ' +
                     f'valid_loss: {valid_loss:.5f}')
        print(print_msg)
        
        train_losses = []
        valid_losses = []
        
        if min_valid_loss < valid_loss and epoch > 1:
            p = p + 1
            #print(f'patience: {p}')
        else:
            p = 0
            torch.save(model.state_dict(), 'bestmodel.pt')
            print("Saving Model...")
        
        if patience == p:
            print("Early stopping")
            break

    model.load_state_dict(torch.load('bestmodel.pt'))

    return  model, mean_train_losses, mean_valid_losses

def weight_reset(m):
    if isinstance(m, nn.Linear):
        m.reset_parameters()

def print_test_accuracy(model, test_loader):
  class_correct = list(0. for i in range(9))
  class_total = list(0. for i in range(9))

  model.eval()

  with torch.no_grad():
    for test_data, target in test_loader:
        if torch.cuda.is_available():
            device = torch.device("cuda")
            test_data, target = test_data.to(device), target.to(device)
        output = model(test_data)
        _, predicted = torch.max(output, 1)
        c = np.squeeze(predicted.eq(target.data.view_as(predicted)))

        label = target.data[0]
        class_correct[label] += c.item()
        class_total[label] += 1

        '''
        for i in range(len(target.data)):
            label = target.data[i]
            class_correct[label] += c[i].item()
            class_total[label] += 1
        '''

  model.apply(weight_reset)

  print('Test Accuracy (Total): %.2f %% (%d/%d)\n' % (
      100. * np.sum(class_correct) / np.sum(class_total),
      np.sum(class_correct), np.sum(class_total)))

class LabelSmoothing(nn.Module):
    """NLL loss with label smoothing.
    """
    def __init__(self, smoothing=0.0):
        """Constructor for the LabelSmoothing module.
        :param smoothing: label smoothing factor
        """
        super(LabelSmoothing, self).__init__()
        self.confidence = 1.0 - smoothing
        self.smoothing = smoothing

    def forward(self, x, target):
        logprobs = torch.nn.functional.log_softmax(x, dim=-1)
        nll_loss = -logprobs.gather(dim=-1, index=target.unsqueeze(1))
        nll_loss = nll_loss.squeeze(1)
        smooth_loss = -logprobs.mean(dim=-1)
        loss = self.confidence * nll_loss + self.smoothing * smooth_loss
        return loss.mean()

model = Net()
model = model.to('cuda')

num_epochs = 500
patience = 15

### define Adam optimizer: one of the popular optimizers in Deep Learning community
optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), train_cfgs["lr"], eps=1e-6, weight_decay=0.0001)

### define loss function for classification
# criterion = nn.CrossEntropyLoss()
criterion = LabelSmoothing(smoothing = 0.3)

final_model, train_losses, valid_losses= train_model(model, optimizer, criterion, patience, num_epochs)
# model.load_state_dict(torch.load('bestmodel.pt'))
# final_model = model
print_test_accuracy(final_model, test_loader)


