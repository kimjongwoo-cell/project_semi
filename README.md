# 빔 표면 결함 분류 프로젝트

이 프로젝트는 빔(beam) 표면의 이미지를 분석하여 결함을 분류하는 딥러닝 모델을 학습하고 평가하는 것을 목표로 합니다.

## 파일 구조

- `beam_dataset.py`: 이미지 및 특징 데이터를 로드하기 위한 PyTorch `Dataset` 클래스를 정의합니다.
- `model.py`: ResNet, EfficientNet 등을 기반으로 하는 분류 모델을 빌드하는 함수를 포함합니다.
- `extract_features.py`: 원본 이미지에서 특징(feature)을 추출하여 파일로 저장합니다.
- `train.py`: 특징 또는 원본 이미지를 사용하여 모델을 학습시킵니다.
- `evaluate.py`: 학습된 모델의 성능을 평가하고 상세한 리포트를 생성합니다.
- `utils.py`: 학습 및 평가에 사용되는 헬퍼 함수들을 포함합니다.
- `inspect_data.py`: 데이터셋을 시각적으로 확인하는 스크립트입니다.

## 설치

프로젝트 실행에 필요한 주요 라이브러리는 다음과 같습니다. `pip`을 사용하여 설치할 수 있습니다.

```bash
pip install torch torchvision pandas scikit-learn matplotlib seaborn tifffile imagecodecs
```

## 실행 순서

프로젝트는 일반적으로 데이터 확인, 특징 추출, 모델 학습, 평가의 순서로 진행됩니다.

### 1단계: 데이터 확인 (선택 사항)

`inspect_data.py` 스크립트를 사용하여 데이터셋의 이미지가 어떻게 생겼는지 확인할 수 있습니다. 스크립트 내의 파일 경로를 올바르게 수정해야 할 수 있습니다.

### 2단계: 특징 추출

`extract_features.py` 스크립트는 원본 이미지(.tif)를 ResNet18과 같은 인코더로 처리하여 특징 벡터(.pt 파일)를 추출합니다. 이렇게 하면 이후의 모델 학습 속도가 매우 빨라집니다.

- **Task 1 (3클래스: Ref, Particle, Crack) 특징 추출:**
  ```bash
  python extract_features.py --encoder resnet18 --task 1 --output_dir features
  ```
- **Task 2 (2클래스: Ref, Degree) 특징 추출:**
  ```bash
  python extract_features.py --encoder resnet18 --task 2 --output_dir features
  ```
- **Task 3 (2클래스: Ref, Distance) 특징 추출:**
  ```bash
  python extract_features.py --encoder resnet18 --task 3 --output_dir features
  ```
실행이 완료되면 `features/resnet18/` 폴더 아래에 `task1`, `task2`, `task3` 폴더가 생성되고 그 안에 특징 벡터 파일들이 저장됩니다.

### 3단계: 모델 학습

`train.py` 스크립트를 사용하여 분류 모델을 학습시킵니다. **2단계에서 추출한 특징을 사용하는 것이 훨씬 빠르고 효율적입니다.**

- **Task 1 모델 학습 (추출된 특징 사용):**
  ```bash
  python train.py --features_dir features/resnet18/task1 --task 1 --encoder resnet18 --epochs 50
  ```
- **Task 2 모델 학습 (추출된 특징 사용):**
  ```bash
  python train.py --features_dir features/resnet18/task2 --task 2 --encoder resnet18 --epochs 50
  ```
- **Task 3 모델 학습 (추출된 특징 사용):**
  ```bash
  python train.py --features_dir features/resnet18/task3 --task 3 --encoder resnet18 --epochs 50
  ```

학습이 완료되면 `experiments/` 폴더 아래에 실행 결과(학습 로그, TensorBoard 로그, 모델 체크포인트)가 저장됩니다.

