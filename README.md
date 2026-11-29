# FiLM-NAFNet: 오염 타입을 알려주는 스마트폰 렌즈 오염 복원

2026년 딥러닝 수업 기말 프로젝트입니다. 스마트폰 렌즈가 지문, 먼지, 긁힘, 물방울로 더러워진 채 찍힌 사진을 깨끗하게 되돌리는 문제를 다룹니다. 데이터는 SIDL(AAAI-25)을 썼습니다.

## 무엇을 했나

SIDL 논문은 오염 타입마다 모델을 따로 학습했습니다. 실제로 사진을 찍을 때는 렌즈에 무엇이 묻었는지 미리 알 수 없습니다. 그래서 이 프로젝트는 **모든 타입을 섞어서 한 모델로 학습하되, 오염 타입 정보를 넣어주면 복원이 더 잘 되는지** 실험했습니다.

- NAFNet(공식 코드)의 모든 블록에 **FiLM**을 넣었습니다. FiLM은 오염 타입을 숫자 벡터로 바꾼 뒤, 그 벡터로 중간 특징값을 늘리거나(scale) 옮기는(shift) 방식으로 조건을 줍니다.
- FiLM은 처음에 scale=1, shift=0으로 시작합니다. 그래서 학습 초반에는 원래 NAFNet과 똑같이 동작합니다.

| 실험 | 설명 |
|---|---|
| Baseline (`none`) | 조건 없이 원래 NAFNet으로 학습 |
| GT Condition (`gt`) | 정답 오염 타입을 FiLM으로 넣음 |
| Pred Condition (`pred`) | ResNet-18 분류기가 예측한 타입을 FiLM으로 넣음 (분류기도 같은 루프에서 함께 학습) |

## 결과

검증 데이터 기준입니다. Mixed는 검증 데이터에 없어서 빠졌습니다.

| 실험 | 평균 PSNR | 평균 SSIM |
|---|---|---|
| Baseline | 23.22 | 0.8071 |
| GT Condition | **23.39** | 0.8061 |
| Pred Condition | 23.03 | 0.7996 |

타입별 평균 PSNR:

| 타입 | Baseline | GT | Pred | GT − Baseline |
|---|---|---|---|---|
| Dust | 22.19 | 22.04 | 22.17 | −0.15 |
| Fingerprint | 22.43 | 22.86 | 22.24 | +0.43 |
| Scratch | 24.97 | 25.31 | 24.71 | +0.34 |
| Water | 23.30 | 23.35 | 23.02 | +0.05 |

정리하면 이렇습니다.

- 정답 타입을 넣으면 평균 PSNR이 0.17 dB 올랐습니다. 지문과 긁힘에서 효과가 컸습니다.
- 먼지와 Hard 난이도에서는 오히려 조금 낮았습니다. FiLM은 이미지 전체에 같은 조정을 주는 방식이라, 특정 위치에만 생기는 심한 오염에는 한계가 있는 것으로 봤습니다.
- 예측 타입을 넣으면 Baseline보다 낮았습니다. 분류가 틀리면 잘못된 조건이 들어가서 복원에 방해가 됩니다.

자세한 분석은 [보고서](docs/report.pdf)에 있습니다.

| 학습 Loss | 검증 PSNR |
|---|---|
| ![](results/figures/loss_curve.png) | ![](results/figures/psnr_curve.png) |

| 타입별 PSNR | 난이도별 PSNR |
|---|---|
| ![](results/figures/type_psnr.png) | ![](results/figures/difficulty_psnr.png) |

![전체 비교](results/figures/overall_comparison.png)

타입별 복원 결과 (Easy):

![타입별 복원](results/figures/type_comparison.png)

## 폴더 구성

```
code/
├── NAFNet_film_arch.py   # NAFNet + FiLM (공식 NAFNet 저장소의 basicsr/models/archs/ 에 넣어서 사용)
├── dataset.py            # SIDL 데이터 로더 (파일 이름에서 타입, 폴더에서 난이도를 읽음)
├── classifier.py         # ResNet-18 오염 타입 분류기
├── train.py              # 학습 (--condition none | gt | pred)
├── test.py               # 타입별·난이도별 PSNR/SSIM 평가
├── visualize.py          # 복원 결과 이미지 비교
└── plot_results.py       # 학습 곡선과 막대그래프
results/figures/          # 결과 그래프와 복원 이미지
docs/                     # 보고서, 포스터, 발표자료
```

## 실행 방법

```bash
# 1. 공식 NAFNet 받고 FiLM 파일 넣기
git clone https://github.com/megvii-research/NAFNet
cp code/NAFNet_film_arch.py NAFNet/basicsr/models/archs/

# 2. 필요한 패키지
pip install torch torchvision opencv-python scikit-image tqdm matplotlib

# 3. 학습 (code 폴더에서 실행)
cd code
export NAFNET_ROOT=../NAFNet
python train.py --data_root ../data --condition none --epochs 50 --batch_size 4 --save_dir ./checkpoints/none
python train.py --data_root ../data --condition gt   --epochs 50 --batch_size 4 --save_dir ./checkpoints/gt
python train.py --data_root ../data --condition pred --epochs 50 --batch_size 4 --save_dir ./checkpoints/pred

# 4. 평가
python test.py --data_root ../data --model_path ./checkpoints/gt/best_model.pth
```

데이터는 아래 구조로 둡니다. SIDL 데이터셋은 이 저장소에 포함하지 않았습니다.

```
data/
├── train/<타입>/input, target
└── val/<타입>/<easy|medium|hard>/input, target
```

## 학습 설정

- 이미지 256×256으로 줄여서 사용
- NAFNet: width 16, encoder [1, 1, 1, 8], middle 1, decoder [1, 1, 1, 1]
- FiLM 조건 벡터 차원 64
- AdamW (lr 1e-3, weight decay 1e-3), Cosine 스케줄, L1 Loss
- 50 epoch, 배치 4
- RTX 5060 8GB 3대에서 실험 3개를 동시에 돌렸고, 실험 하나에 7~9시간 정도 걸렸습니다.

## 알려진 한계

- 이 코드는 연구실 서버에서 작성하고 돌린 원본을 다시 모은 것입니다. 학습된 모델 파일(.pth)은 서버에만 있어서 올리지 못했습니다.
- `train.py`는 분류기 가중치를 저장하지 않습니다. 그래서 `test.py`의 `pred` 평가에서는 학습되지 않은 분류기가 쓰입니다. Pred 결과를 제대로 다시 내려면 분류기도 함께 저장하고 불러오도록 고쳐야 합니다.
- 분류기의 타입별 정확도(혼동 행렬)는 따로 측정하지 않았습니다.
- 학습 곡선 그래프는 학습 중 터미널에 찍힌 값을 옮겨 적어서 그렸습니다.

## 참고 문헌

- Choi et al., *SIDL: A Real-World Dataset for Restoring Smartphone Images with Dirty Lenses*, AAAI 2025
- Chen et al., *Simple Baselines for Image Restoration (NAFNet)*, ECCV 2022 — https://github.com/megvii-research/NAFNet
- Perez et al., *FiLM: Visual Reasoning with a General Conditioning Layer*, AAAI 2018
