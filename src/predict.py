import torch
from PIL import Image
from torchvision import transforms

from src.model import CNN
from src.config import *

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor()
])

def predict(image_path):
    model = CNN(len(CLASS_NAMES))
    model.load_state_dict(torch.load(MODEL_PATH_RUN, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()

    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = model(image)
        pred = torch.argmax(output, 1).item()

    return CLASS_NAMES[pred]


if __name__ == "__main__":
    img = "dataset/images/healthy.1748.jpg"
    print("Prediction:", predict(img))