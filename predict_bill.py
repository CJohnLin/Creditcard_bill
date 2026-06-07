import os
import kagglehub
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

# Set random seed for reproducibility
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

# Set plotting style
sns.set_theme(style='whitegrid')
plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei', 'Arial']  # support Chinese chars
plt.rcParams['axes.unicode_minus'] = False

def load_data():
    print("Downloading dataset using kagglehub...")
    path = kagglehub.dataset_download("jishnukoliyadan/taiwan-default-credit-card-clients")
    file_list = os.listdir(path)
    dataset_file = [f for f in file_list if f.endswith('.csv')][0]
    csv_path = os.path.join(path, dataset_file)
    print("Loading data from:", csv_path)
    df = pd.read_csv(csv_path)
    return df

def preprocess_data(df):
    # Features (previous 5 months: BILL_AMT2 to BILL_AMT6)
    # Target (next month: BILL_AMT1)
    features = ['BILL_AMT2', 'BILL_AMT3', 'BILL_AMT4', 'BILL_AMT5', 'BILL_AMT6']
    target = 'BILL_AMT1'
    
    X = df[features].values
    y = df[target].values
    
    # Train-test split (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Standard scaling
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    
    X_train_scaled = scaler_X.fit_transform(X_train)
    X_test_scaled = scaler_X.transform(X_test)
    
    y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten()
    y_test_scaled = scaler_y.transform(y_test.reshape(-1, 1)).flatten()
    
    return X_train_scaled, X_test_scaled, y_train_scaled, y_test_scaled, y_test, scaler_y

# PyTorch MLP Model
class MLPRegressorModel(nn.Module):
    def __init__(self, input_dim=5):
        super(MLPRegressorModel, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1)
        )
        
    def forward(self, x):
        return self.net(x).squeeze(-1)

# PyTorch LSTM Model
class LSTMRegressorModel(nn.Module):
    def __init__(self, input_dim=1, hidden_dim=32, num_layers=1):
        super(LSTMRegressorModel, self).__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)
        
    def forward(self, x):
        # x shape: (batch_size, seq_len, input_dim)
        out, _ = self.lstm(x)
        # take the output of the last time step
        out = out[:, -1, :]
        return self.fc(out).squeeze(-1)

def train_pytorch_model(model, train_loader, epochs=50, lr=0.005, device='cpu'):
    model.to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    loss_history = []
    model.train()
    for epoch in range(epochs):
        epoch_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            pred = model(batch_x)
            loss = criterion(pred, batch_y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * batch_x.size(0)
        
        epoch_loss /= len(train_loader.dataset)
        loss_history.append(epoch_loss)
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:02d}/{epochs} - Loss: {epoch_loss:.6f}")
            
    return loss_history

def evaluate_model(y_true, y_pred, model_name):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    print(f"\n[{model_name}] Evaluation Results:")
    print(f"  MAE : {mae:.2f}")
    print(f"  RMSE: {rmse:.2f}")
    print(f"  R2  : {r2:.4f}")
    return {"Model": model_name, "MAE": mae, "RMSE": rmse, "R2": r2}

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    
    # Load and preprocess
    df = load_data()
    X_train, X_test, y_train, y_test_scaled, y_test, scaler_y = preprocess_data(df)
    
    results = []
    
    # ------------------ 1. Linear Regression ------------------
    print("\n--- Training Linear Regression ---")
    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)
    lr_pred_scaled = lr_model.predict(X_test)
    lr_pred = scaler_y.inverse_transform(lr_pred_scaled.reshape(-1, 1)).flatten()
    results.append(evaluate_model(y_test, lr_pred, "Linear Regression"))
    
    # ------------------ 2. Random Forest ------------------
    print("\n--- Training Random Forest Regressor ---")
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    rf_model.fit(X_train, y_train)
    rf_pred_scaled = rf_model.predict(X_test)
    rf_pred = scaler_y.inverse_transform(rf_pred_scaled.reshape(-1, 1)).flatten()
    results.append(evaluate_model(y_test, rf_pred, "Random Forest"))
    
    # Prep PyTorch DataLoaders
    # Features sequence for LSTM should be chronological (BILL_AMT6 to BILL_AMT2)
    # The X array features are in order: [BILL_AMT2, BILL_AMT3, BILL_AMT4, BILL_AMT5, BILL_AMT6]
    # So to make it chronological, we reverse the columns: [BILL_AMT6, BILL_AMT5, BILL_AMT4, BILL_AMT3, BILL_AMT2]
    X_train_seq = X_train[:, ::-1].copy()
    X_test_seq = X_test[:, ::-1].copy()
    
    # MLP tensors
    train_ds_mlp = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.float32))
    train_loader_mlp = DataLoader(train_ds_mlp, batch_size=256, shuffle=True)
    
    # LSTM tensors (batch_size, seq_len=5, input_dim=1)
    X_train_seq_tensor = torch.tensor(X_train_seq, dtype=torch.float32).unsqueeze(-1)
    X_test_seq_tensor = torch.tensor(X_test_seq, dtype=torch.float32).unsqueeze(-1)
    train_ds_lstm = TensorDataset(X_train_seq_tensor, torch.tensor(y_train, dtype=torch.float32))
    train_loader_lstm = DataLoader(train_ds_lstm, batch_size=256, shuffle=True)
    
    # ------------------ 3. PyTorch MLP ------------------
    print("\n--- Training PyTorch MLP Regressor ---")
    mlp_model = MLPRegressorModel(input_dim=5)
    mlp_loss_history = train_pytorch_model(mlp_model, train_loader_mlp, epochs=60, lr=0.005, device=device)
    
    mlp_model.eval()
    with torch.no_grad():
        X_test_tensor = torch.tensor(X_test, dtype=torch.float32).to(device)
        mlp_pred_scaled = mlp_model(X_test_tensor).cpu().numpy()
        mlp_pred = scaler_y.inverse_transform(mlp_pred_scaled.reshape(-1, 1)).flatten()
    results.append(evaluate_model(y_test, mlp_pred, "PyTorch MLP"))
    
    # ------------------ 4. PyTorch LSTM ------------------
    print("\n--- Training PyTorch LSTM Regressor ---")
    lstm_model = LSTMRegressorModel(input_dim=1, hidden_dim=32, num_layers=1)
    lstm_loss_history = train_pytorch_model(lstm_model, train_loader_lstm, epochs=60, lr=0.005, device=device)
    
    lstm_model.eval()
    with torch.no_grad():
        lstm_pred_scaled = lstm_model(X_test_seq_tensor.to(device)).cpu().numpy()
        lstm_pred = scaler_y.inverse_transform(lstm_pred_scaled.reshape(-1, 1)).flatten()
    results.append(evaluate_model(y_test, lstm_pred, "PyTorch LSTM"))
    
    # Print comparison table
    df_results = pd.DataFrame(results)
    print("\n" + "="*50)
    print("             SUMMARY COMPARISON TABLE")
    print("="*50)
    print(df_results.to_string(index=False))
    print("="*50)
    
    # ------------------ Plotting & Saving Figures ------------------
    # Plot 1: Model Comparison (MAE, RMSE, R2)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    metrics = ["MAE", "RMSE", "R2"]
    colors = ['#4e79a7', '#f28e2b', '#e15759', '#76b7b2']
    
    for i, metric in enumerate(metrics):
        sns.barplot(data=df_results, x="Model", y=metric, ax=axes[i], palette=colors, hue="Model", legend=False)
        axes[i].set_title(f"Model Comparison - {metric}", fontsize=14, fontweight='bold')
        axes[i].set_xlabel("Model", fontsize=12)
        axes[i].set_ylabel(metric, fontsize=12)
        axes[i].tick_params(axis='x', rotation=15)
        # Annotate values
        for p in axes[i].patches:
            height = p.get_height()
            axes[i].annotate(f'{height:.2f}' if metric != 'R2' else f'{height:.4f}',
                             (p.get_x() + p.get_width() / 2., height),
                             ha='center', va='bottom', fontsize=10, xytext=(0, 3),
                             textcoords='offset points')
            
    plt.tight_layout()
    comparison_path = "model_comparison.png"
    plt.savefig(comparison_path, dpi=150)
    print(f"Saved comparison plot to {comparison_path}")
    plt.close()
    
    # Plot 2: PyTorch Loss Curves
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, 61), mlp_loss_history, label='PyTorch MLP Training Loss', color='#e15759', linewidth=2)
    plt.plot(range(1, 61), lstm_loss_history, label='PyTorch LSTM Training Loss', color='#76b7b2', linewidth=2)
    plt.title('Training Loss Curves (PyTorch Models)', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Mean Squared Error (Scaled)', fontsize=12)
    plt.legend(fontsize=12)
    loss_path = "loss_curves.png"
    plt.savefig(loss_path, dpi=150)
    print(f"Saved loss curves plot to {loss_path}")
    plt.close()
    
    # Plot 3: Predicted vs Actual (first 100 test samples)
    plt.figure(figsize=(14, 6))
    plt.plot(y_test[:100], label='Actual Bill Amount (BILL_AMT1)', color='black', alpha=0.8, linewidth=1.5)
    plt.plot(lr_pred[:100], label='Linear Regression', color='#4e79a7', linestyle='--', alpha=0.7)
    plt.plot(rf_pred[:100], label='Random Forest', color='#f28e2b', linestyle=':', alpha=0.8, linewidth=2)
    plt.plot(mlp_pred[:100], label='PyTorch MLP', color='#e15759', linestyle='-.', alpha=0.8)
    plt.plot(lstm_pred[:100], label='PyTorch LSTM', color='#76b7b2', alpha=0.8)
    plt.title('Actual vs Predicted Bill Amount (First 100 Samples)', fontsize=14, fontweight='bold')
    plt.xlabel('Sample Index', fontsize=12)
    plt.ylabel('Bill Amount (NTD)', fontsize=12)
    plt.legend(fontsize=11)
    pred_vs_act_path = "predicted_vs_actual.png"
    plt.savefig(pred_vs_act_path, dpi=150)
    print(f"Saved prediction comparison plot to {pred_vs_act_path}")
    plt.close()

if __name__ == '__main__':
    main()
