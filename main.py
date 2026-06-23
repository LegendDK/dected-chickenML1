import os
from src.train import train
from src.predict import predict
from src.config import IMAGE_FOLDER

def menu():
    print("\n=== CHICKEN DISEASE AI ===")
    print("1. Train Model")
    print("2. Predict Image")
    print("3. Exit")

    choice = input("Pilih: ").strip()

    match choice:
        case "1":
            train()

        case "2":
            filename = input("Nama file (contoh: healthy.jpg): ").strip()

            path = os.path.join(IMAGE_FOLDER, filename)

            if not os.path.exists(path):
                print("❌ File tidak ditemukan:", path)
                return

            print("Hasil:", predict(path))

        case "3":
            print("Exit...")
            exit()

        case _:
            print("❌ Pilihan tidak valid")

if __name__ == "__main__":
    while True:
        menu()