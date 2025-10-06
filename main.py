import cv2
import torch
import torch.nn as nn
import torchvision.transforms as T
import os
import torch.optim as optim
import copy
from PersonManager import PersonManager
from SimpleFaceAi import SimpleFaceCNN
from FaceTrainer import FaceTrainer
from FaceRecognitionApp import FaceRecognitionApp


def main():
    app = FaceRecognitionApp()

    while True:
        print("\n" + "=" * 40)
        print("SYSTEM ROZPOZNAWANIA TWARZY")
        print("=" * 40)
        print("1. Dodaj nową osobę i naucz jej twarz")
        print("2. Douczenie istniejącej osoby")
        print("3. Rozpoznaj twarz z obrazu")
        print("4. Rozpoznaj twarz z kamery")
        print("5. Pokaż wszystkie osoby")
        print("6. Analiza wartości neuronów dla obrazu")
        print("7. Wyjście")

        choice = input("\nWybierz opcję (1-7): ")

        if choice == '1':
            name = input("Podaj imię nowej osoby: ")
            app.add_new_person(name)

        elif choice == '2':
            print("\nDostępne osoby:")
            for pid, pname in app.person_manager.person_map.items():
                print(f"  {pid}: {pname}")
            try:
                person_id = int(input("Podaj ID osoby do douczenia: "))
                app.retrain_existing_person(person_id)
            except ValueError:
                print("Nieprawidłowe ID")

        elif choice == '3':
            image_path = input("Podaj ścieżkę do obrazu: ")
            app.recognize_face_from_image(image_path)

        elif choice == '4':
            app.recognize_from_camera()

        elif choice == '5':
            print("\nZarejestrowane osoby:")
            if app.person_manager.person_map:
                for pid, pname in app.person_manager.person_map.items():
                    print(f"  {pid}: {pname}")
            else:
                print("  Brak zarejestrowanych osób")

        elif choice == '6':
            image_path = input("Podaj ścieżkę do obrazu: ")
            app.analyze_face_neurons(image_path)

        elif choice == '7':
            print("Zamykanie programu...")
            break

        else:
            print("Nieprawidłowy wybór!")


if __name__ == "__main__":
    main()