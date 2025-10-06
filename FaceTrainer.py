import cv2
import torch
import torch.nn as nn
import torchvision.transforms as T
import torch.optim as optim
import copy


class FaceTrainer:
    def __init__(self, model, model_path='face_model.pth'):
        self.model = model
        self.model_path = model_path
        self.transform = T.Compose([
            T.ToPILImage(),
            T.Grayscale(),
            T.Resize((64, 64)),
            T.ToTensor(),
            T.Normalize(mean=[0.5], std=[0.5])
        ])
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )

    def capture_face_from_camera(self):
        cap = cv2.VideoCapture(0)
        print("Naciśnij SPACJĘ aby zrobić zdjęcie twarzy, ESC aby anulować")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(
                gray, scaleFactor=1.3, minNeighbors=5
            )

            for (x, y, w, h) in faces:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

            cv2.imshow('Naciśnij SPACJĘ aby zrobić zdjęcie', frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord(' '):
                if len(faces) > 0:
                    x, y, w, h = faces[0]
                    face_img = gray[y:y + h, x:x + w]
                    cap.release()
                    cv2.destroyAllWindows()
                    return face_img
                else:
                    print("Nie wykryto twarzy! Spróbuj ponownie.")
            elif key == 27:
                cap.release()
                cv2.destroyAllWindows()
                return None

        cap.release()
        cv2.destroyAllWindows()
        return None

    def train_face(self, person_id, epochs=5000, learning_rate=5e-5):
        print(f"Przygotowuję się do nauki twarzy dla osoby ID: {person_id}")

        face_img = self.capture_face_from_camera()
        if face_img is None:
            print("Anulowano przechwytywanie twarzy")
            return False

        augment_transform = T.Compose([
            T.ToPILImage(),
            T.Grayscale(),
            T.Resize((64, 64)),
            T.RandomRotation(15),
            T.RandomHorizontalFlip(p=0.5),
            T.ColorJitter(brightness=0.4, contrast=0.4),
            T.RandomAffine(degrees=0, translate=(0.1, 0.1)),
            T.ToTensor(),
            T.Normalize(mean=[0.5], std=[0.5])
        ])

        training_data = [augment_transform(face_img) for _ in range(50)]
        training_labels = [person_id] * 50
        training_batch = torch.stack(training_data)
        target_batch = torch.tensor(training_labels, dtype=torch.long)

        for param in self.model.parameters():
            param.requires_grad = False
        for param in self.model.fc3.parameters():
            param.requires_grad = True

        initial_weights = copy.deepcopy(self.model.fc3.weight.data)
        initial_bias = copy.deepcopy(self.model.fc3.bias.data)

        optimizer = optim.Adam(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=learning_rate,
            weight_decay=1e-3
        )
        criterion = nn.CrossEntropyLoss()

        print(f"Rozpoczynam trening: {epochs} epok, {len(training_data)} próbek")
        print(f"LR: {learning_rate}, Weight decay: 1e-3, Lambda reg: 0.5")

        self.model.train()
        best_loss = float('inf')
        patience = 10
        patience_counter = 0

        for epoch in range(epochs):
            indices = torch.randperm(len(training_data))
            total_loss = 0

            for i in range(0, len(training_data), 4):
                batch_idx = indices[i:i + 4]
                batch_data = training_batch[batch_idx]
                batch_labels = target_batch[batch_idx]

                optimizer.zero_grad()
                output = self.model(batch_data)

                ce_loss = criterion(output, batch_labels)

                reg_loss = 0.0
                for class_id in range(self.model.fc3.weight.shape[0]):
                    if class_id != person_id:
                        reg_loss += torch.sum(
                            (self.model.fc3.weight[class_id] - initial_weights[class_id]) ** 2
                        )
                        reg_loss += (
                            self.model.fc3.bias[class_id] - initial_bias[class_id]
                        ) ** 2

                lambda_reg = 0.5
                total_loss_batch = ce_loss + lambda_reg * reg_loss

                total_loss_batch.backward()

                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

                optimizer.step()
                total_loss += total_loss_batch.item()

            avg_loss = total_loss / (len(training_data) // 4)

            if avg_loss < best_loss:
                best_loss = avg_loss
                patience_counter = 0
            else:
                patience_counter += 1

            if (epoch + 1) % 10 == 0:
                print(f"Epoka {epoch + 1}/{epochs}, Loss: {avg_loss:.4f}, Best: {best_loss:.4f}")

            if patience_counter >= patience:
                print(f"Early stopping na epoce {epoch + 1}")
                break

        torch.save(self.model.state_dict(), self.model_path)
        print(f"✓ Trening zakończony! Najlepszy loss: {best_loss:.4f}")
        return True

    def train_face_from_file(self, person_id, image_path, epochs=50000, learning_rate=5e-5):
        print(f"Uczenie twarzy z pliku dla osoby ID: {person_id}")

        img = cv2.imread(image_path)
        if img is None:
            print("Nie udało się wczytać obrazu!")
            return False

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray, scaleFactor=1.3, minNeighbors=3
        )

        if len(faces) == 0:
            print("Nie wykryto żadnej twarzy w obrazie!")
            return False

        x, y, w, h = max(faces, key=lambda face: face[2] * face[3])
        face_img = gray[y:y + h, x:x + w]

        augment_transform = T.Compose([
            T.ToPILImage(),
            T.Grayscale(),
            T.Resize((64, 64)),
            T.RandomRotation(15),
            T.RandomHorizontalFlip(p=0.5),
            T.ColorJitter(brightness=0.4, contrast=0.4),
            T.RandomAffine(degrees=0, translate=(0.1, 0.1)),
            T.ToTensor(),
            T.Normalize(mean=[0.5], std=[0.5])
        ])

        training_data = [augment_transform(face_img) for _ in range(50)]
        training_labels = [person_id] * 50
        training_batch = torch.stack(training_data)
        target_batch = torch.tensor(training_labels, dtype=torch.long)

        for param in self.model.parameters():
            param.requires_grad = False
        for param in self.model.fc3.parameters():
            param.requires_grad = True

        initial_weights = copy.deepcopy(self.model.fc3.weight.data)
        initial_bias = copy.deepcopy(self.model.fc3.bias.data)

        optimizer = optim.Adam(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=learning_rate,
            weight_decay=1e-3
        )
        criterion = nn.CrossEntropyLoss()

        print(f"Rozpoczynam trening: {epochs} epok, {len(training_data)} próbek")

        self.model.train()
        best_loss = float('inf')
        patience = 10
        patience_counter = 0

        for epoch in range(epochs):
            indices = torch.randperm(len(training_data))
            total_loss = 0

            for i in range(0, len(training_data), 4):
                batch_idx = indices[i:i + 4]
                batch_data = training_batch[batch_idx]
                batch_labels = target_batch[batch_idx]

                optimizer.zero_grad()
                output = self.model(batch_data)
                ce_loss = criterion(output, batch_labels)

                reg_loss = 0.0
                for class_id in range(self.model.fc3.weight.shape[0]):
                    if class_id != person_id:
                        reg_loss += torch.sum(
                            (self.model.fc3.weight[class_id] - initial_weights[class_id]) ** 2
                        )
                        reg_loss += (
                            self.model.fc3.bias[class_id] - initial_bias[class_id]
                        ) ** 2

                lambda_reg = 0.5
                total_loss_batch = ce_loss + lambda_reg * reg_loss
                total_loss_batch.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()
                total_loss += total_loss_batch.item()

            avg_loss = total_loss / (len(training_data) // 4)

            if avg_loss < best_loss:
                best_loss = avg_loss
                patience_counter = 0
            else:
                patience_counter += 1

            if (epoch + 1) % 10 == 0:
                print(f"Epoka {epoch + 1}/{epochs}, Loss: {avg_loss:.4f}")

            if patience_counter >= patience:
                print(f"Early stopping na epoce {epoch + 1}")
                break

        torch.save(self.model.state_dict(), self.model_path)
        print(f"✓ Trening zakończony! Najlepszy loss: {best_loss:.4f}")
        return True

    def TrainModelFromFile(self, person_id, fileFolder):
        filelist=os.listdir(fileFolder)
        for file in filelist:
            if not file.endwith(".png"):
                filelist.remove(file)
        for file2 in filelist:
            self.train_face_from_file(person_id,fileFolder+"/"+file2)