import torch
import torch.nn as nn
import json
from torch.utils.data import DataLoader
import math
from data import create_dataloader
import time
import model
import matplotlib.pyplot as plt

class GPT(nn.Module):
    def __init__(self, vocab_size:int, d_model:int, seq_len: int, h:int, num_layers:int, d_ff: int, dropout:float):
        super().__init__()
        self.embedding = model.InputEmbedding(d_model=d_model, vocab_size=vocab_size)
        self.pos_embed = model.PositionalEncoding(d_model=d_model, seq_len=seq_len, dropout=dropout)
        layers = nn.ModuleList([
            model.AttentionBlock(
                features=d_model, 
                
                self_attention_block=model.MultiHeadAttention(d_model=d_model, h=h, dropout=dropout,pos_encoding_fn=self.pos_embed),

                feed_forward_block=model.FeedForwardNetwork(d_model=d_model, d_ff=d_ff, dropout=dropout),

                dropout=dropout
                ) for _ in range(num_layers)
        ])
        self.transformer = model.StandardAttention(features=d_model, layers=layers)

        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, x):
        x = self.embedding(x)

        x = self.transformer(x, mask=None)

        return self.lm_head(x)

@torch.no_grad()
def run_validation(model, dataloader, loss_fn, vocab_size, device, eval_iters=None):
    model.eval()
    total_loss = 0.0
    eval_full = 0
    for i, batch in enumerate(dataloader):
        eval_full+=1
        if eval_iters is not None and i >= eval_iters:
            break
        x = batch["input_ids"].to(device)
        y = batch["labels"].to(device)
        
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            logits = model(x)
            logits = logits.view(-1, vocab_size)
            y = y.view(-1)
            loss = loss_fn(logits, y)

            
        total_loss += loss.item()
        
    model.train()
    avg_loss = total_loss / eval_iters if eval_iters != None else total_loss/eval_full
    return avg_loss

def run():
    with open('data.json', 'r') as file:
        data = json.load(file)
    
    device = data["device"]
    vocab_size = data.get('vocab_size', 50257) # Standard GPT-2 tokenizer vocab size
    d_model = data.get('d_model',256)
    seq_len = data.get('seq_len', 512)
    h = data.get('h', 8)
    num_layers = data.get('num_layers', 6)
    d_ff = data.get("d_ff",1024)
    dropout = data.get("dropout", 0.1)
    epochs = data.get("epochs",5)

    steps_per_epoch = 200

    gpt = GPT(vocab_size, d_model, seq_len, h, num_layers, d_ff, dropout).to(device)
    optimizer = torch.optim.AdamW(gpt.parameters(), lr=3e-4)
    loss_fn = nn.CrossEntropyLoss()
    print("Loading datasets...")
    train_loader = create_dataloader(split="train", shuffle=True)
    val_loader = create_dataloader(split="validation", shuffle=False)
    
    # 4. Tracking metrics
    train_losses = []
    val_losses = []

    for epoch in range(epochs):
        gpt.train()
        total_train_loss = 0.0
        
        start_time = time.time()
        for step, batch in enumerate(train_loader):
            if step >= steps_per_epoch:
                break
                
            x = batch["input_ids"].to(device)
            y = batch["labels"].to(device)
            
            optimizer.zero_grad()
            
            # Using autocast matching your validation loop
            with torch.autocast(device_type=device if device == "cuda" else "cpu", dtype=torch.float16 if device == "cuda" else torch.bfloat16):
                logits = gpt(x)
                logits = logits.view(-1, vocab_size)
                y = y.view(-1)
                loss = loss_fn(logits, y)
                
            loss.backward()
            torch.nn.utils.clip_grad_norm_(gpt.parameters(), max_norm=1.0)
            optimizer.step()
            
            total_train_loss += loss.item()
            
        avg_train_loss = total_train_loss / steps_per_epoch
        train_losses.append(avg_train_loss)
        
        # Run validation
        print(f"Running validation for epoch {epoch+1}")
        avg_val_loss = run_validation(gpt, val_loader, loss_fn, vocab_size, device, eval_iters=20)
        val_losses.append(avg_val_loss)
        
        epoch_time = time.time() - start_time
        print(f"Epoch {epoch+1}/{epochs} | Time: {epoch_time:.2f}s | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

    print("Generating loss plot...")
    plt.figure(figsize=(10, 6))
    
    # Plot both train and validation losses
    plt.plot(range(1, epochs + 1), train_losses, label='Training Loss', marker='o', linestyle='-', color='blue')
    plt.plot(range(1, epochs + 1), val_losses, label='Validation Loss', marker='s', linestyle='--', color='red')
    
    # Formatting the plot
    plt.title('Model Loss Over Epochs')
    plt.xlabel('Epochs')
    plt.ylabel('Cross Entropy Loss')
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.legend()
    plt.tight_layout()
    
    # Save the output
    save_path = 'training_loss_plot.png'
    plt.savefig(save_path, dpi=300)
    print(f"Plot successfully saved to: {save_path}")

if __name__ == "__main__":
    run()