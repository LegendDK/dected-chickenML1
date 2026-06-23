from src.dataset import ChickenDataset

dataset = ChickenDataset()

print("Jumlah Data :", len(dataset))

image, label = dataset[0]

print(image.shape)

print(label)