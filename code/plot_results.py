import os
import matplotlib
matplotlib.use('Agg')  # 화면 없이 저장
import matplotlib.pyplot as plt

# 학습 로그 데이터 (학습 중 터미널에 출력된 epoch별 값을 옮겨 적은 것)
none_loss = [0.0680, 0.0636, 0.0616, 0.0601, 0.0587, 0.0571, 0.0556, 0.0539, 0.0524, 0.0509,
             0.0495, 0.0481, 0.0467, 0.0453, 0.0440, 0.0426, 0.0415, 0.0402, 0.0390, 0.0378,
             0.0367, 0.0355, 0.0345, 0.0334, 0.0323, 0.0313, 0.0302, 0.0294, 0.0285, 0.0275,
             0.0267, 0.0259, 0.0251, 0.0243, 0.0236, 0.0229, 0.0223, 0.0217, 0.0211, 0.0206,
             0.0201, 0.0197, 0.0194, 0.0190, 0.0188, 0.0186, 0.0184, 0.0183, 0.0182, 0.0182]

none_psnr = [22.53, 22.62, 22.80, 23.07, 22.70, 23.02, 22.71, 22.82, 22.29, 22.63,
             22.95, 22.71, 22.68, 22.73, 22.86, 22.61, 22.94, 22.90, 22.86, 22.82,
             22.76, 22.96, 23.03, 22.94, 22.90, 23.00, 23.09, 23.10, 23.11, 23.17,
             23.14, 23.22, 23.02, 23.12, 23.11, 23.14, 23.07, 23.08, 23.12, 23.07,
             23.03, 23.01, 23.04, 23.02, 23.04, 23.02, 23.01, 23.01, 23.00, 23.00]

gt_loss = [0.0679, 0.0635, 0.0617, 0.0603, 0.0590, 0.0579, 0.0565, 0.0552, 0.0537, 0.0523,
           0.0505, 0.0492, 0.0477, 0.0460, 0.0446, 0.0432, 0.0417, 0.0407, 0.0394, 0.0380,
           0.0368, 0.0358, 0.0347, 0.0336, 0.0325, 0.0315, 0.0306, 0.0296, 0.0288, 0.0279,
           0.0271, 0.0263, 0.0256, 0.0249, 0.0242, 0.0236, 0.0230, 0.0225, 0.0220, 0.0216,
           0.0212, 0.0209, 0.0206, 0.0203, 0.0201, 0.0199, 0.0198, 0.0197, 0.0197, 0.0196]

gt_psnr = [22.74, 22.71, 22.93, 23.04, 23.06, 23.00, 23.18, 22.83, 22.84, 22.95,
           22.84, 22.80, 22.69, 22.81, 23.08, 23.02, 22.88, 23.08, 23.18, 22.91,
           23.08, 22.88, 22.86, 23.20, 23.06, 23.18, 22.83, 23.16, 23.07, 23.15,
           23.11, 23.39, 23.23, 23.18, 23.14, 23.11, 23.09, 23.18, 23.20, 23.21,
           23.17, 23.22, 23.21, 23.18, 23.18, 23.19, 23.18, 23.18, 23.18, 23.18]

pred_loss = [0.0694, 0.0654, 0.0634, 0.0621, 0.0609, 0.0599, 0.0585, 0.0572, 0.0556, 0.0541,
             0.0525, 0.0509, 0.0492, 0.0478, 0.0463, 0.0449, 0.0434, 0.0421, 0.0409, 0.0396,
             0.0383, 0.0372, 0.0361, 0.0349, 0.0340, 0.0329, 0.0318, 0.0309, 0.0300, 0.0291,
             0.0282, 0.0274, 0.0266, 0.0258, 0.0251, 0.0244, 0.0238, 0.0232, 0.0227, 0.0222,
             0.0217, 0.0213, 0.0210, 0.0207, 0.0205, 0.0203, 0.0201, 0.0200, 0.0200, 0.0199]

pred_psnr = [22.62, 22.70, 22.54, 22.66, 22.70, 23.07, 22.82, 22.60, 22.87, 22.79,
             22.31, 22.73, 22.76, 22.24, 22.39, 22.71, 22.71, 22.83, 22.89, 22.67,
             22.68, 22.82, 22.80, 23.07, 22.67, 22.93, 22.83, 23.07, 22.87, 22.81,
             23.02, 22.96, 23.07, 22.99, 23.02, 22.89, 23.04, 23.04, 23.01, 22.93,
             22.90, 22.97, 22.92, 22.91, 22.92, 22.90, 22.92, 22.93, 22.91, 22.91]

epochs = list(range(1, 51))

os.makedirs('./plots', exist_ok=True)

# 1. Loss 곡선
plt.figure(figsize=(10, 5))
plt.plot(epochs, none_loss, label='Baseline (none)', color='blue')
plt.plot(epochs, gt_loss, label='GT Type Condition', color='green')
plt.plot(epochs, pred_loss, label='Predicted Condition', color='red')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training Loss Curve')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('./plots/loss_curve.png', dpi=150)
plt.close()
print('Loss 곡선 저장 완료')

# 2. PSNR 곡선
plt.figure(figsize=(10, 5))
plt.plot(epochs, none_psnr, label='Baseline (none)', color='blue')
plt.plot(epochs, gt_psnr, label='GT Type Condition', color='green')
plt.plot(epochs, pred_psnr, label='Predicted Condition', color='red')
plt.xlabel('Epoch')
plt.ylabel('PSNR (dB)')
plt.title('Validation PSNR Curve')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('./plots/psnr_curve.png', dpi=150)
plt.close()
print('PSNR 곡선 저장 완료')

# 3. 타입별 PSNR 비교 막대그래프 (test.py 결과)
types = ['Dust', 'Fingerprint', 'Scratch', 'Water']
none_type = [22.19, 22.43, 24.97, 23.30]
gt_type = [22.04, 22.86, 25.31, 23.35]
pred_type = [22.17, 22.24, 24.71, 23.02]

x = range(len(types))
width = 0.25

plt.figure(figsize=(10, 6))
plt.bar([i - width for i in x], none_type, width, label='Baseline', color='blue', alpha=0.7)
plt.bar([i for i in x], gt_type, width, label='GT Condition', color='green', alpha=0.7)
plt.bar([i + width for i in x], pred_type, width, label='Pred Condition', color='red', alpha=0.7)
plt.xticks(x, types)
plt.ylabel('PSNR (dB)')
plt.title('PSNR by Degradation Type')
plt.legend()
plt.grid(True, axis='y')
plt.tight_layout()
plt.savefig('./plots/type_psnr.png', dpi=150)
plt.close()
print('타입별 PSNR 저장 완료')

# 4. 난이도별 PSNR 비교 (타입 4개 평균)
difficulties = ['Easy', 'Medium', 'Hard']

none_diff = [
    (25.19 + 24.75 + 27.69 + 26.16) / 4,
    (24.02 + 23.39 + 26.43 + 24.38) / 4,
    (17.79 + 21.15 + 21.18 + 21.02) / 4
]
gt_diff = [
    (24.28 + 26.12 + 28.12 + 26.53) / 4,
    (24.14 + 24.48 + 27.33 + 24.66) / 4,
    (18.01 + 20.94 + 20.88 + 20.68) / 4
]
pred_diff = [
    (25.47 + 24.41 + 27.19 + 25.88) / 4,
    (23.86 + 23.61 + 26.30 + 24.27) / 4,
    (17.66 + 20.83 + 20.99 + 20.53) / 4
]

x = range(len(difficulties))
plt.figure(figsize=(10, 6))
plt.bar([i - width for i in x], none_diff, width, label='Baseline', color='blue', alpha=0.7)
plt.bar([i for i in x], gt_diff, width, label='GT Condition', color='green', alpha=0.7)
plt.bar([i + width for i in x], pred_diff, width, label='Pred Condition', color='red', alpha=0.7)
plt.xticks(x, difficulties)
plt.ylabel('PSNR (dB)')
plt.title('PSNR by Difficulty Level')
plt.legend()
plt.grid(True, axis='y')
plt.tight_layout()
plt.savefig('./plots/difficulty_psnr.png', dpi=150)
plt.close()
print('난이도별 PSNR 저장 완료')

# 5. 전체 평균 비교
models = ['Baseline\n(none)', 'GT Condition\n(gt)', 'Pred Condition\n(pred)']
avg_psnr = [23.22, 23.39, 23.03]
avg_ssim = [0.8071, 0.8061, 0.7996]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

colors = ['blue', 'green', 'red']
ax1.bar(models, avg_psnr, color=colors, alpha=0.7)
ax1.set_ylabel('PSNR (dB)')
ax1.set_title('Overall PSNR Comparison')
ax1.set_ylim(22.5, 24.0)
ax1.grid(True, axis='y')
for i, v in enumerate(avg_psnr):
    ax1.text(i, v + 0.02, f'{v:.2f}', ha='center')

ax2.bar(models, avg_ssim, color=colors, alpha=0.7)
ax2.set_ylabel('SSIM')
ax2.set_title('Overall SSIM Comparison')
ax2.set_ylim(0.79, 0.82)
ax2.grid(True, axis='y')
for i, v in enumerate(avg_ssim):
    ax2.text(i, v + 0.0002, f'{v:.4f}', ha='center')

plt.tight_layout()
plt.savefig('./plots/overall_comparison.png', dpi=150)
plt.close()
print('전체 비교 저장 완료')

print('\n모든 그래프 저장 완료: ./plots/')
