import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pandas as pd
import numpy as np

# Load the data from 'useful_data.xlsx'
file_path = 'data/useful_data.xlsx'
data = pd.read_excel(file_path)

# Define input features and output targets
input_features = ['PP', 'PS', 'PVC', 'OTHER', 'C', 'H', 'N', 'O', 'Cl', 'Particle Size (mm)', 'Reaction temperature (℃)', 'Catalyst']
output_targets = ['Liquid', 'Gas', 'Solid', 'Gasoline range hydrocarbons (C5-C12)', 'Diesel range hydrocarbons (C13-C20)', 'Wax (>C21)', 'Aromatics', 'BTX', 'Styrene']


# Fill missing values for inputs and outputs
X = data[input_features].fillna(0)
y = data[output_targets].fillna(0)

# Convert 'Catalyst' column to numerical (1 for Yes, 0 for No)
X['Catalyst'] = X['Catalyst'].apply(lambda x: 1 if x == 'Yes' else 0)

# Normalize input features
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Split the data into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Load and preprocess the data
input_features = ['PP', 'PS', 'PVC', 'OTHER', 'C', 'H', 'N', 'O', 'Cl', 'Particle Size (mm)', 'Reaction temperature (℃)', 'Catalyst']
output_targets = ['Liquid', 'Gas', 'Solid', 'Gasoline range hydrocarbons (C5-C12)', 'Diesel range hydrocarbons (C13-C20)', 'Wax (>C21)', 'Aromatics', 'BTX', 'Styrene']

X = data[input_features].fillna(0)
y = data[output_targets].fillna(0)

# Convert categorical Catalyst into numeric
X['Catalyst'] = X['Catalyst'].apply(lambda x: 1 if x == 'Yes' else 0)

# Normalize input features
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Define the Neural Network
class SimpleNN(nn.Module):
    def __init__(self, input_size, output_size):
        super(SimpleNN, self).__init__()
        self.fc1 = nn.Linear(input_size, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, output_size)
        
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        return x

# Define custom loss function to account for constraints
def custom_loss(predictions, targets, inputs):
    # Basic MSE loss
    mse_loss = nn.MSELoss()(predictions, targets)
    
    # Add constraints for PS -> Styrene and Aromatics
    ps_high_styrene_aromatics = torch.mean((inputs[:, 1] * predictions[:, -1]) + (inputs[:, 1] * predictions[:, -2])) # PS affects Styrene and Aromatics
    
    # Constraint for PVC -> Contains Cl (Chlorine)
    pvc_cl_constraint = torch.mean(inputs[:, 2] * inputs[:, 8])  # PVC should correspond to high Cl
    
    # Penalize predictions where the constraints are not satisfied
    constraint_penalty = torch.abs(ps_high_styrene_aromatics - pvc_cl_constraint)
    
    return mse_loss + constraint_penalty

# Initialize model, optimizer, and loss function
model = SimpleNN(input_size=X_train.shape[1], output_size=y_train.shape[1])
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Function to save training results to a file
def save_training_results(results, filename="training_results.txt"):
    with open(filename, 'w') as f:
        for epoch, loss in results.items():
            f.write(f"Epoch {epoch}: Loss = {loss}\n")

# Function to save test results
def save_test_results(predictions, targets, filename="test_results.csv"):
    df = pd.DataFrame({'Predicted': predictions.numpy().tolist(), 'Actual': targets.numpy().tolist()})
    df.to_csv(filename, index=False)

# Training loop with best model saving
num_epochs = 20000
best_loss = float('inf')
best_model_path = "best_model.pth"
training_results = {}

for epoch in range(num_epochs):
    model.train()
    
    # Convert to tensors
    inputs = torch.tensor(X_train, dtype=torch.float32)
    targets = torch.tensor(y_train.values, dtype=torch.float32)
    
    # Forward pass
    outputs = model(inputs)
    loss = custom_loss(outputs, targets, inputs)
    
    # Backward pass and optimization
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    # Save the best model
    if loss.item() < best_loss:
        best_loss = loss.item()
        torch.save(model.state_dict(), best_model_path)
    
    # Record the loss for each epoch
    training_results[epoch] = loss.item()
    
    if (epoch+1) % 10 == 0:
        print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}')

# Save training results to file
save_training_results(training_results, filename="training_results.txt")

# Load the best model for evaluation
model.load_state_dict(torch.load(best_model_path))

# Evaluation on test data
model.eval()
with torch.no_grad():
    test_inputs = torch.tensor(X_test, dtype=torch.float32)
    test_targets = torch.tensor(y_test.values, dtype=torch.float32)
    test_outputs = model(test_inputs)
    test_loss = custom_loss(test_outputs, test_targets, test_inputs)
    print(f'Test Loss: {test_loss.item():.4f}')
    
    # Save test results
    save_test_results(test_outputs, test_targets, filename="test_results.csv")