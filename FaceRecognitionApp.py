import cv2
import torch
import torchvision.transforms as T
import os
from PersonManager import PersonManager
from SimpleFaceAi import SimpleFaceCNN
from FaceTrainer import FaceTrainer

class FaceRecognitionApp:
    def __init__(self):
        self.person_manager = PersonManager()
        self.model = SimpleFaceCNN(num_classes=10)
        self.model_path = 'face_model.pth'
        self.load_model()
        self.trainer = FaceTrainer(self.model, self.model_path)
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        self.transform = T.Compose([
            T.ToPILImage(),
            T.Grayscale(),
            T.Resize((64, 64)),
            T.ToTensor(),
            T.Normalize(mean=[0.5], std=[0.5])
        ])

    def load_model(self):
        if os.path.exists(self.model_path):
            self.model.load_state_dict(
                torch.load(self.model_path, map_location='cpu')
            )
            print("Załadowano istniejący model")
        else:
            print("Tworzę nowy model")
            torch.save(self.model.state_dict(), self.model_path)

    def add_new_person(self, name):
        new_id = self.person_manager.get_max_id() + 1
        self.person_manager.add_person(new_id, name)

        print(f"Dodaję nową osobę: {name} (ID: {new_id})")
        success = self.trainer.train_face(new_id)

        if success:
            print(f"✓ Pomyślnie nauczono twarz osoby {name}")
        else:
            print("✗ Nie udało się nauczyć twarzy")

        return success

    def retrain_existing_person(self, person_id):
        if person_id not in self.person_manager.person_map:
            print(f"Nie znaleziono osoby o ID: {person_id}")
            return False

        name = self.person_manager.get_name(person_id)
        print(f"Douczanie osoby: {name} (ID: {person_id})")

        choice = input("1 - z kamery\n2 - z pliku\nWybierz opcję: ")

        if choice == "1":
            return self.trainer.train_face(person_id)
        elif choice == "2":
            image_path = input("Podaj ścieżkę do pliku: ")
            return self.trainer.train_face_from_file(person_id, image_path)
        else:
            print("Nieprawidłowy wybór!")
            return False

    def analyze_face_neurons(self, image_path):
        img = cv2.imread(image_path)
        if img is None:
            print("Nie udało się wczytać obrazu!")
            return

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray, scaleFactor=1.3, minNeighbors=3
        )

        if len(faces) == 0:
            print("Nie wykryto żadnej twarzy")
            return

        self.model.eval()
        x, y, w, h = faces[0]
        face_img = gray[y:y + h, x:x + w]
        input_tensor = self.transform(face_img).unsqueeze(0)

        with torch.no_grad():
            output = self.model(input_tensor)
            probabilities = torch.softmax(output, dim=1)

            print("\n" + "=" * 60)
            print("ANALIZA WARTOŚCI NEURONÓW")
            print("=" * 60)

            print("\n1. WARTOŚCI SUROWE (logits):")
            print("-" * 40)
            for i in range(output.shape[1]):
                person_name = self.person_manager.get_name(i)
                print(f"Neuron {i:2d} ({person_name:20s}): {output[0][i].item():8.4f}")

            print("\n2. PRAWDOPODOBIEŃSTWA PO SOFTMAX:")
            print("-" * 40)
            for i in range(probabilities.shape[1]):
                person_name = self.person_manager.get_name(i)
                prob = probabilities[0][i].item()
                bar = "█" * int(prob * 50)
                print(f"Osoba {i:2d} ({person_name:20s}): {prob:.4f} ({prob*100:6.2f}%) {bar}")

            print("\n3. TOP 3 PRZEWIDYWANIA:")
            print("-" * 40)
            top_k = min(3, probabilities.shape[1])
            top_probs, top_indices = torch.topk(probabilities[0], k=top_k)
            for rank, (prob, idx) in enumerate(zip(top_probs, top_indices), 1):
                person_name = self.person_manager.get_name(idx.item())
                print(f"{rank}. {person_name}: {prob.item():.4f} ({prob.item()*100:.2f}%)")

            print("=" * 60)

    def recognize_face_from_image(self, image_path):
        img = cv2.imread(image_path)
        if img is None:
            print("Nie udało się wczytać obrazu!")
            return

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray, scaleFactor=1.3, minNeighbors=3
        )

        if len(faces) == 0:
            print("Nie wykryto żadnej twarzy")
            return

        self.model.eval()
        for (x, y, w, h) in faces:
            face_img = gray[y:y + h, x:x + w]
            input_tensor = self.transform(face_img).unsqueeze(0)

            with torch.no_grad():
                output = self.model(input_tensor)
                probabilities = torch.softmax(output, dim=1)
                confidence, pred = torch.max(probabilities, dim=1)
                pred_id = pred.item()
                conf_score = confidence.item()

            name = self.person_manager.get_name(pred_id)

            if conf_score > 0.5:
                color = (0, 255, 0)
                label = f"{name} ({conf_score:.2f})"
            else:
                color = (0, 0, 255)
                label = f"Nieznany ({conf_score:.2f})"

            print(f"Rozpoznano: {label}")
            cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
            cv2.putText(
                img, label, (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
            )

        cv2.imshow('Rozpoznana twarz', img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    def recognize_from_camera(self):
        cap = cv2.VideoCapture(0)
        print("Naciśnij 'q' aby zakończyć")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(
                gray, scaleFactor=1.3, minNeighbors=5
            )

            self.model.eval()
            for (x, y, w, h) in faces:
                face_img = gray[y:y + h, x:x + w]
                input_tensor = self.transform(face_img).unsqueeze(0)

                with torch.no_grad():
                    output = self.model(input_tensor)
                    probabilities = torch.softmax(output, dim=1)
                    confidence, pred = torch.max(probabilities, dim=1)
                    pred_id = pred.item()
                    conf_score = confidence.item()

                name = self.person_manager.get_name(pred_id)

                if conf_score > 0.5:
                    color = (0, 255, 0)
                    label = f"{name} ({conf_score:.2f})"
                else:
                    color = (0, 0, 255)
                    label = f"Nieznany ({conf_score:.2f})"

                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv2.putText(
                    frame, label, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
                )

            cv2.imshow('Rozpoznawanie - naciśnij q aby zakończyć', frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()