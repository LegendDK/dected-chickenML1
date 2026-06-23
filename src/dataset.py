import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from src.config import IMAGE_SIZE, IMAGE_DIR, CLASS_NAMES


label_map = {name: i for i, name in enumerate(CLASS_NAMES)}


transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor()
])


class ChickenDataset(Dataset):
    def __init__(self, csv_file):
        self.data = pd.read_csv(csv_file)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]

        img_path = IMAGE_DIR / row["images"]
        image = Image.open(img_path).convert("RGB")
        image = transform(image)

        label = label_map[row["label"]]

        return image, label