# U_TriS
U_TriS code


This repository provides the **U_TriS** trainer and network files. You do **not** need to modify the network logic; just place the files into the correct nnU-Net directories.

---

## 1. Download nnU-Net and place files

1) Download nnU-Net (link):  
- https://github.com/MIC-DKFZ/nnUNet

2) Move the files to the following locations:

- Put these two files into: `nnunetv2/training/nnUNetTrainer/`
  - `nnUNetTrainer1.py`
  - `nnUNetTrainerU_TriS1.py`

- Put these two files into: `nnunetv2/nets/`
  - `U_TriS_2d1.py`
  - `U_TriS_3d1.py`

> If `nnunetv2/nets/` does not exist, create it manually.

Example directory layout (for reference):

```text
nnUNet/
└── nnunetv2/
    ├── nets/
    │   ├── U_TriS_2d1.py
    │   └── U_TriS_3d1.py
    └── training/
        └── nnUNetTrainer/
            ├── nnUNetTrainer1.py
            └── nnUNetTrainerU_TriS1.py
```

---

## 2. Environment

**OS**
- Ubuntu 20.04

**Python packages (required versions)**
- torch: 2.1.1+cu118
- torchaudio: 2.1.1+cu118
- torchvision: 0.16.1+cu118
- triton: 2.1.0
- numpy: 1.26.4
- mamba-ssm: 1.1.1
- causal-conv1d: 1.1.3

---

## 3. Commands

### 3.1 Preprocessing

```bash
nnUNetv2_plan_and_preprocess -d DATASET_ID --verify_dataset_integrity
```

### 3.2 Training

```bash
nnUNetv2_train DATASET_ID 2d/3d_fullres all -tr nnUNetTrainerU_TriS1
```

### 3.3 Inference

```bash
nnUNetv2_predict -i INPUT_FOLDER -o OUTPUT_FOLDER -d DATASET_ID -c 2d/3d_fullres -f all -tr nnUNetTrainerU_TriS1 --disable_tta
```

---

## Acknowledgements

We thank the following repositories:

- nnU-Net: https://github.com/MIC-DKFZ/nnUNet  
- U-Mamba: https://github.com/bowang-lab/U-Mamba
