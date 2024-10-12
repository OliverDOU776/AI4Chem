import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pandas as pd
import numpy as np

# Load and preprocess the data (same as before)
file_path = 'data/useful_data.xlsx'
data = pd.read_excel(file_path)

input_features = ['PP', 'PS', 'PVC', 'OTHER', 'C', 'H', 'N', 'O', 'Cl', 'Particle Size (mm)', 'Reaction temperature (℃)', 'Catalyst']
output_targets = ['Liquid', 'Gas', 'Solid', 'Gasoline range hydrocarbons (C5-C12)', 'Diesel range hydrocarbons (C13-C20)', 'Wax (>C21)', 'Aromatics', 'BTX', 'Styrene']

X = data[input_features].fillna(0)
y = data[output_targets].fillna(0)

X['Catalyst'] = X['Catalyst'].apply(lambda x: 1 if x == 'Yes' else 0)
scaler = StandardScaler()
X = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Define the Kernel Attention Network
class KAN(nn.Module):
    def __init__(self, input_size, output_size):
        super(KAN, self).__init__()
        self.fc1 = nn.Linear(input_size, 64)
        self.fc2 = nn.Linear(64, 32)
        self.attention = nn.Linear(32, 1)
        self.fc3 = nn.Linear(32, output_size)
        
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        attention_weights = F.softmax(self.attention(x), dim=1)
        x = x * attention_weights
        x = self.fc3(x)
        return x

# Custom loss function with constraints
def custom_loss(predictions, targets, inputs):
    mse_loss = nn.MSELoss()(predictions, targets)
    ps_high_styrene_aromatics = torch.mean((inputs[:, 1] * predictions[:, -1]) + (inputs[:, 1] * predictions[:, -2]))
    pvc_cl_constraint = torch.mean(inputs[:, 2] * inputs[:, 8])
    constraint_penalty = torch.abs(ps_high_styrene_aromatics - pvc_cl_constraint)
    return mse_loss + constraint_penalty

# Define the accuracy metric (e.g., Mean Absolute Percentage Error)
def accuracy_metric(predictions, targets):
    epsilon = 1e-6  # Small value to avoid division by zero
    return torch.mean(torch.abs((targets - predictions) / (targets + epsilon))) * 100

# Function to train the model
def train_model(model, criterion, optimizer, num_epochs=100, use_constraints=True):
    train_accuracies = []
    test_accuracies = []
    
    for epoch in range(num_epochs):
        model.train()
        inputs = torch.tensor(X_train, dtype=torch.float32)
        targets = torch.tensor(y_train.values, dtype=torch.float32)
        
        outputs = model(inputs)
        if use_constraints:
            loss = custom_loss(outputs, targets, inputs)
        else:
            loss = criterion(outputs, targets)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Calculate train accuracy
        train_accuracy = accuracy_metric(outputs, targets)
        train_accuracies.append(train_accuracy.item())
        
        # Evaluate on test data
        model.eval()
        with torch.no_grad():
            test_inputs = torch.tensor(X_test, dtype=torch.float32)
            test_targets = torch.tensor(y_test.values, dtype=torch.float32)
            test_outputs = model(test_inputs)
            if use_constraints:
                test_loss = custom_loss(test_outputs, test_targets, test_inputs)
            else:
                test_loss = criterion(test_outputs, test_targets)
            
            # Calculate test accuracy
            test_accuracy = accuracy_metric(test_outputs, test_targets)
            test_accuracies.append(test_accuracy.item())
        
        if (epoch + 1) % 10 == 0:
            print(f'Epoch [{epoch+1}/{num_epochs}], Train Accuracy: {train_accuracy:.4f}, Test Accuracy: {test_accuracy:.4f}')
    
    return train_accuracies, test_accuracies

# Train both models: with and without constraints
model_with_constraints = KAN(input_size=X_train.shape[1], output_size=y_train.shape[1])
model_without_constraints = KAN(input_size=X_train.shape[1], output_size=y_train.shape[1])

criterion = nn.MSELoss()
optimizer_with_constraints = optim.Adam(model_with_constraints.parameters(), lr=0.001)
optimizer_without_constraints = optim.Adam(model_without_constraints.parameters(), lr=0.001)

num_epochs = 2000

# Train the model with constraints
train_accuracies_with_constraints, test_accuracies_with_constraints = train_model(
    model_with_constraints, criterion, optimizer_with_constraints, num_epochs=num_epochs, use_constraints=True)

# Train the model without constraints
train_accuracies_without_constraints, test_accuracies_without_constraints = train_model(
    model_without_constraints, criterion, optimizer_without_constraints, num_epochs=num_epochs, use_constraints=False)

# Plot the training and testing accuracies
plt.figure(figsize=(10, 6))
plt.plot(train_accuracies_with_constraints, label='Train Accuracy (With Constraints)', color='blue')
plt.plot(test_accuracies_with_constraints, label='Test Accuracy (With Constraints)', color='blue', linestyle='--')
plt.plot(train_accuracies_without_constraints, label='Train Accuracy (Without Constraints)', color='orange')
plt.plot(test_accuracies_without_constraints, label='Test Accuracy (Without Constraints)', color='orange', linestyle='--')
plt.xlabel('Epoch')
plt.ylabel('Accuracy (%)')
plt.title('Training and Testing Accuracy Comparison (With/Without Constraints)')
plt.legend()
# Save the plot as a PNG file
plt.savefig('comparison_KAN.png')

# Evaluation of final test accuracies for both models
final_test_accuracy_with_constraints = test_accuracies_with_constraints[-1]
final_test_accuracy_without_constraints = test_accuracies_without_constraints[-1]

print(f"Final Test Accuracy (With Constraints): {final_test_accuracy_with_constraints:.4f}%")
print(f"Final Test Accuracy (Without Constraints): {final_test_accuracy_without_constraints:.4f}%")
