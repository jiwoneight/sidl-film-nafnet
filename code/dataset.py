import os
import cv2
import torch
from torch.utils.data import Dataset


class SIDLDataset(Dataset):
    """SIDL 데이터셋 로더

    - train 구조: <split>/<타입>/input, <split>/<타입>/target
    - val/test 구조: <split>/<타입>/<난이도>/input, <split>/<타입>/<난이도>/target
    - 오염 타입은 파일 이름에서 읽는다. (예: Case001_D_001.png → D)
    - 반환값: (입력 이미지, 정답 이미지, 타입 레이블, 난이도 레이블)
      난이도가 없는 train 데이터는 난이도 레이블이 -1이다.
    """

    def __init__(self, data_root, split='train', patch_size=256, max_samples=None):
        self.data_root = data_root
        self.split = split
        self.patch_size = patch_size

        self.type_map = {
            'D': 0,  # Dust
            'F': 1,  # Fingerprint
            'S': 2,  # Scratch
            'W': 3,  # Water
            'M': 4,  # Mixed
        }

        self.difficulty_map = {
            'easy': 0,
            'medium': 1,
            'hard': 2
        }

        self.samples = []
        self._load_samples()

        if max_samples:
            self.samples = self.samples[:max_samples]

    def _load_samples(self):
        split_dir = os.path.join(self.data_root, self.split)

        for type_folder in os.listdir(split_dir):
            if type_folder == 'clean' or type_folder == 'all':
                continue

            type_dir = os.path.join(split_dir, type_folder)

            # train 구조: 타입/input, 타입/target
            input_dir = os.path.join(type_dir, 'input')
            target_dir = os.path.join(type_dir, 'target')

            if os.path.exists(input_dir):
                self._add_samples(input_dir, target_dir, type_folder, difficulty=None)
            else:
                # val/test 구조: 타입/난이도/input, 타입/난이도/target
                for difficulty in os.listdir(type_dir):
                    diff_dir = os.path.join(type_dir, difficulty)
                    input_dir = os.path.join(diff_dir, 'input')
                    target_dir = os.path.join(diff_dir, 'target')
                    if os.path.exists(input_dir):
                        self._add_samples(input_dir, target_dir, type_folder, difficulty)

    def _add_samples(self, input_dir, target_dir, type_folder, difficulty):
        for fname in os.listdir(input_dir):
            if not fname.endswith('.png'):
                continue

            parts = fname.split('_')
            if len(parts) < 2:
                continue
            type_code = parts[1]

            if type_code not in self.type_map:
                continue

            input_path = os.path.join(input_dir, fname)
            target_path = os.path.join(target_dir, fname)

            if os.path.exists(target_path):
                self.samples.append({
                    'input': input_path,
                    'target': target_path,
                    'type': self.type_map[type_code],
                    'difficulty': self.difficulty_map.get(difficulty, -1)
                })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        input_img = cv2.imread(sample['input'])
        target_img = cv2.imread(sample['target'])

        input_img = cv2.cvtColor(input_img, cv2.COLOR_BGR2RGB)
        target_img = cv2.cvtColor(target_img, cv2.COLOR_BGR2RGB)

        input_img = cv2.resize(input_img, (256, 256))
        target_img = cv2.resize(target_img, (256, 256))

        input_img = torch.FloatTensor(input_img).permute(2, 0, 1) / 255.0
        target_img = torch.FloatTensor(target_img).permute(2, 0, 1) / 255.0

        type_label = torch.LongTensor([sample['type']])
        difficulty_label = torch.LongTensor([sample['difficulty']])

        return input_img, target_img, type_label, difficulty_label


if __name__ == '__main__':
    import sys
    data_root = sys.argv[1] if len(sys.argv) > 1 else './data'

    train_dataset = SIDLDataset(data_root, split='train')
    print(f'train 샘플 수: {len(train_dataset)}')

    val_dataset = SIDLDataset(data_root, split='val')
    print(f'val 샘플 수: {len(val_dataset)}')

    img, target, type_label, diff_label = train_dataset[0]
    print(f'이미지 크기: {img.shape}')
    print(f'타입: {type_label}, 난이도: {diff_label}')
