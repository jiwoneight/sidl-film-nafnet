import os
import sys
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# 공식 NAFNet 저장소 위치 (basicsr 모듈을 불러오기 위해 필요)
NAFNET_ROOT = os.environ.get('NAFNET_ROOT', '../NAFNet')
sys.path.append(NAFNET_ROOT)
DATA_ROOT = os.environ.get('DATA_ROOT', '../data')

from basicsr.models.archs.NAFNet_film_arch import NAFNetFiLM
from basicsr.models.archs.NAFNet_arch import NAFNet
from dataset import SIDLDataset

os.makedirs('./visualizations', exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# 모델 로드
def load_model(path, condition):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if condition == 'none':
        model = NAFNet(img_channel=3, width=16, middle_blk_num=1,
                       enc_blk_nums=[1, 1, 1, 8], dec_blk_nums=[1, 1, 1, 1]).to(device)
    else:
        model = NAFNetFiLM(img_channel=3, width=16, middle_blk_num=1,
                           enc_blk_nums=[1, 1, 1, 8], dec_blk_nums=[1, 1, 1, 1],
                           num_types=5, condition_dim=64).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model


model_none = load_model('./checkpoints/none/best_model.pth', 'none')
model_gt = load_model('./checkpoints/gt/best_model.pth', 'gt')

type_names = {0: 'Dust', 1: 'Fingerprint', 2: 'Scratch', 3: 'Water'}
diff_names = {0: 'Easy', 1: 'Medium', 2: 'Hard'}

val_dataset = SIDLDataset(DATA_ROOT, split='val')

# 타입별, 난이도별 샘플 하나씩 뽑기
samples = {}
for i in range(len(val_dataset)):
    inp, tgt, t, d = val_dataset[i]
    key = (t.item(), d.item())
    if key not in samples and key[0] in type_names and key[1] in diff_names:
        samples[key] = (inp, tgt, t, d)
    if len(samples) == len(type_names) * len(diff_names):
        break


def tensor_to_img(t):
    img = t.cpu().numpy().transpose(1, 2, 0)
    return np.clip(img, 0, 1)


def draw_row(axes, row, sample, first_title):
    inp, tgt, type_label, diff_label = sample
    inp_b = inp.unsqueeze(0).to(device)
    type_b = type_label.unsqueeze(0).to(device)

    with torch.no_grad():
        out_none = model_none(inp_b)
        out_gt = model_gt(inp_b, type_b)

    images = [inp, out_none.squeeze(0), out_gt.squeeze(0), tgt]
    titles = [first_title, 'Baseline', 'GT Condition', 'Ground Truth']
    for col, (img, title) in enumerate(zip(images, titles)):
        axes[row, col].imshow(tensor_to_img(img))
        axes[row, col].set_title(title)
        axes[row, col].axis('off')


# 타입별 시각화 (Easy만)
fig, axes = plt.subplots(len(type_names), 4, figsize=(16, 4 * len(type_names)))
fig.suptitle('Restoration Results by Degradation Type (Easy)', fontsize=14)
for row, (t_idx, t_name) in enumerate(type_names.items()):
    key = (t_idx, 0)  # Easy
    if key in samples:
        draw_row(axes, row, samples[key], f'{t_name} - Input')
plt.tight_layout()
plt.savefig('./visualizations/type_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print('타입별 시각화 저장 완료')

# 난이도별 시각화 (Dust만)
fig, axes = plt.subplots(len(diff_names), 4, figsize=(16, 4 * len(diff_names)))
fig.suptitle('Restoration Results by Difficulty Level (Dust)', fontsize=14)
for row, (d_idx, d_name) in enumerate(diff_names.items()):
    key = (0, d_idx)  # Dust
    if key in samples:
        draw_row(axes, row, samples[key], f'{d_name} - Input')
plt.tight_layout()
plt.savefig('./visualizations/difficulty_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print('난이도별 시각화 저장 완료')

print('\n모든 시각화 저장 완료: ./visualizations/')
