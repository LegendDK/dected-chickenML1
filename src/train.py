import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import ChickenDataset
from src.model import CNN
from src.config import *

def train():
    dataset = ChickenDataset(CSV_PATH)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    model = CNN(len(CLASS_NAMES)).to(DEVICE)

    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    for epoch in range(EPOCHS):
        total_loss = 0

        loop = tqdm(loader, desc=f"Epoch {epoch+1}/{EPOCHS}")

        for images, labels in loop:
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            outputs = model(images)
            loss = loss_fn(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            loop.set_postfix(loss=loss.item())

        print(f"Epoch {epoch+1} Loss: {total_loss:.4f}")

    torch.save(model.state_dict(), MODEL_PATH)
    print("Model saved!")

if __name__ == "__main__":
    train()