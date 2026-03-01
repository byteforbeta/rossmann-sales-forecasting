import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
import pandas as pd
import numpy as np

class StoreEmbeddingNet(nn.Module):
    def __init__(self, num_stores, embedding_dim):
        super(StoreEmbeddingNet, self).__init__()
        self.store_embedding = nn.Embedding(num_embeddings=num_stores, embedding_dim=embedding_dim)
        self.fc = nn.Linear(in_features=embedding_dim, out_features=1) 

    def forward(self, x):
        embeds = self.store_embedding(x)  
        prediction = self.fc(embeds)      
        return prediction

def generate_store_embeddings(train_df, test_df, num_stores=1115, embedding_dim=50, epochs=5, batch_size=2048):
    print("Preparing data for PyTorch embeddings...")
    
    # PyTorch requires 0-based indexing for embeddings
    store_ids = train_df['Store'].astype(int).values - 1 
    
    # Scale target to prevent exploding gradients
    scaler = StandardScaler()
    sales_raw = train_df['Sales'].astype(float).values.reshape(-1, 1)
    sales_scaled = scaler.fit_transform(sales_raw)
    
    store_tensor = torch.tensor(store_ids, dtype=torch.long)
    sales_tensor = torch.tensor(sales_scaled, dtype=torch.float32)
    
    dataset = TensorDataset(store_tensor, sales_tensor)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    model = StoreEmbeddingNet(num_stores=num_stores, embedding_dim=embedding_dim)
    criterion = nn.MSELoss() 
    optimizer = optim.Adam(model.parameters(), lr=0.01) 
    
    print("Starting PyTorch Dummy Training...")
    for epoch in range(epochs):
        total_loss = 0
        for batch_stores, batch_sales in dataloader:
            predictions = model(batch_stores)
            loss = criterion(predictions, batch_sales)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        avg_loss = total_loss / len(dataloader)
        print(f"Epoch {epoch+1}/{epochs} | Average Loss: {avg_loss:.4f}")
        
    # Extract weights
    extracted_embeddings = model.store_embedding.weight.detach().numpy()
    
    # Map back to Pandas
    embedding_cols = [f"Store_Embed_{i}" for i in range(embedding_dim)]
    embedding_df = pd.DataFrame(extracted_embeddings, columns=embedding_cols)
    embedding_df['Store'] = embedding_df.index + 1 
    
    # Merge
    train_df = train_df.merge(embedding_df, on='Store', how='left')
    test_df = test_df.merge(embedding_df, on='Store', how='left')
    
    print("Embeddings successfully merged into train and test dataframes!")
    return train_df, test_df