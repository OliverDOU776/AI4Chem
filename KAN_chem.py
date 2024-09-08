import torch
from kan import *
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
import moviepy.video.io.ImageSequenceClip
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


if torch.cuda.is_available():
  device = torch.device("cuda")
else:
  device = torch.device("cpu")

print(device)

# Step 1: Load the data
file_path = r'data.csv'
try:
    df = pd.read_csv(file_path, encoding='ISO-8859-1')
except UnicodeDecodeError:
    df = pd.read_csv(file_path, encoding='cp1252')

# Step 2: Split the data into features (X) and targets (Y)
X = df.iloc[:, :-3].values
Y = df.iloc[:, -3:].values

# Step 3: Preprocess the data
# Split into training and testing sets
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

# Normalize the features
scaler_X = StandardScaler()
X_train = scaler_X.fit_transform(X_train)
X_test = scaler_X.transform(X_test)

# Normalize the targets
scaler_Y = StandardScaler()
Y_train = scaler_Y.fit_transform(Y_train)
Y_test = scaler_Y.transform(Y_test)

print("Train data shape: {}".format(X_train.shape))
print("Train target shape: {}".format(X_test.shape))
print("Test data shape: {}".format(Y_train.shape))
print("Test target shape: {}".format(Y_test.shape))
print("====================================")

X_train = torch.from_numpy(X_train).to(device)
X_test = torch.from_numpy(X_test).to(device)
Y_train = torch.from_numpy(Y_train).to(device)
Y_test = torch.from_numpy(Y_test).to(device)


dataset = {}
dataset['train_input'] = X_train
dataset['test_input'] = X_test
dataset['train_label'] = Y_train
dataset['test_label'] = Y_test

width = [X_train.shape[1], 64, 32, Y_train.shape[1]]
grid = 5  # Example value, adjust as needed
k = 3     # Example value, adjust as needed
seed = 0  # Seed for reproducibility

# Initialize the KAN model
# Assuming the constructor and method calls are similar to the provided example
model = KAN(width=width, grid=grid, k=k, seed=seed, device=device)

def train_mse():
    with torch.no_grad():
        predictions_train = model(X_train)
        mse = torch.nn.functional.mse_loss(predictions_train, Y_train)
    return mse

def test_mse():
    with torch.no_grad():
        predictions_test = model(X_test)
        mse = torch.nn.functional.mse_loss(predictions_test, Y_test)
    return mse

image_folder='video_img'

results = model.train(dataset, opt="LBFGS", device=device, metrics=(train_mse, test_mse),
                      loss_fn=torch.nn.MSELoss(), steps=100, lamb=0.01, lamb_entropy=2., save_fig=True, img_folder=image_folder)

print(results)

# results = model.train(dataset, opt="LBFGS", device=device, metrics=(train_mse, test_mse),
#                       loss_fn=torch.nn.MSELoss(), steps=25, lamb=0.01, lamb_entropy=2.)

model.save_ckpt('ckpt1')

# model.plot(beta=50, scale=1, out_vars=['Biochar (wt.%)', 'Gas (wt.%)', 'Bio-oil (wt.%)'])

import moviepy.video.io.ImageSequenceClip

video_name='video'
fps=10

fps = fps
files = os.listdir(image_folder)
train_index = []
for file in files:
    if file[0].isdigit() and file.endswith('.jpg'):
        train_index.append(int(file[:-4]))

train_index = np.sort(train_index)

image_files = [image_folder+'/'+str(train_index[index])+'.jpg' for index in train_index]

clip = moviepy.video.io.ImageSequenceClip.ImageSequenceClip(image_files, fps=fps)
clip.write_videofile(video_name+'.mp4')