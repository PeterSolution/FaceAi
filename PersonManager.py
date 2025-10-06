import os


class PersonManager:
    def __init__(self, file_path='person.txt'):
        self.file_path = file_path
        self.person_map = {}
        self.load_person_map()

    def load_person_map(self):
        if os.path.exists(self.file_path):
            with open(self.file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        parts = line.split(' ', 1)
                        if len(parts) == 2:
                            person_id = int(parts[0])
                            name = parts[1]
                            self.person_map[person_id] = name
            print(f"Wczytano mapowanie osób: {self.person_map}")
        else:
            print("Plik person.txt nie istnieje. Tworzę nowy...")
            self.save_person_map()

    def save_person_map(self):
        with open(self.file_path, 'w', encoding='utf-8') as f:
            for person_id, name in sorted(self.person_map.items()):
                f.write(f"{person_id} {name}\n")

    def add_person(self, person_id, name):
        self.person_map[person_id] = name
        self.save_person_map()

    def get_name(self, person_id):
        return self.person_map.get(person_id, f"Nieznana osoba {person_id}")

    def get_max_id(self):
        return max(self.person_map.keys()) if self.person_map else -1
