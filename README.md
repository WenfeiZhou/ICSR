# ICSR

ICSR is a training method for infrared small-target detection that combines risk-weighted background suppression with instance-level target retention.

## Training

Place IRSTD-1K and SIRST-v2 under `datasets/`, then train on a CUDA device.

```bash
python -m pip install -r requirements.txt
python train.py --model DNANet
```

For SCTransNet or MSHNet, run the corresponding [setup script](scripts/) before training.

## Model Checkpoints

Download the trained weights for your backbone.

[DNANet](https://github.com/WenfeiZhou/ICSR/releases/download/v1/ICSR_DNANet.pth) · [L2SK-UNet](https://github.com/WenfeiZhou/ICSR/releases/download/v1/ICSR_L2SK-UNet.pth) · [MSHNet](https://github.com/WenfeiZhou/ICSR/releases/download/v1/ICSR_MSHNet.pth) · [SCTransNet](https://github.com/WenfeiZhou/ICSR/releases/download/v1/ICSR_SCTransNet.pth)
