import torch
import numpy as np
import argparse
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd

from model import build_model
from train import build_loaders
from utils import load_checkpoint
from beam_dataset import DEFAULT_LABEL_NAMES, DEFAULT_LABEL_MAP

def evaluate(checkpoint_path, data_dir, use_augmentation=False):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = load_checkpoint(checkpoint_path, map_location=device)
    config = ckpt['config']
    print("[INFO] Loaded training configuration:", config)

    num_classes = 2 if config['task'] == 2 else len(DEFAULT_LABEL_MAP)
    model = build_model(
        encoder_name=config['encoder'],
        num_classes=num_classes,
        in_channels=1,
        pretrained=False,
        freeze_encoder=False
    ).to(device)
    
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    print(f"[INFO] Model '{config['encoder']}' loaded from checkpoint.")

    _, _, test_loader, _ = build_loaders(
        data_dir=data_dir,
        target_size=(config['target_h'], config['target_w']),
        batch_size=config['batch_size'],
        num_workers=config['num_workers'],
        seed=config['seed'],
        use_augmentation=use_augmentation,
        normalize=True,
        filter_labels=[1,2] if config['filter_particle_crack'] else None,
        task=config['task'],
        augment_test=True
    )
    print("[INFO] Test data loader created.")

    all_preds = []
    all_labels = []
    with torch.no_grad():
        for imgs, labels, _ in test_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            preds = outputs.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    if config.get('task', 1) == 1:
        labels = list(DEFAULT_LABEL_NAMES.keys())
        target_names = [DEFAULT_LABEL_NAMES[i] for i in labels]
    else:
        labels = [0,1]
        target_names = ["Normal", "Abnormal"]

    print("\n" + "="*50)
    print(" " * 15, "Classification Report")
    print("="*50)
    report = classification_report(all_labels, all_preds, labels=labels, target_names=target_names, digits=4, zero_division=0)
    print(report)

    print("\n" + "="*50)
    print(" " * 17, "Confusion Matrix")
    print("="*50)
    cm = confusion_matrix(all_labels, all_preds, labels=labels)
    cm_df = pd.DataFrame(cm, index=target_names, columns=target_names)
    print(cm_df)
    print("\n")

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm_df, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    
    save_path = os.path.dirname(checkpoint_path)
    cm_img_path = os.path.join(save_path, 'confusion_matrix_test.png')
    plt.savefig(cm_img_path)
    print(f"[INFO] Confusion matrix plot saved to: {cm_img_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Evaluate a model checkpoint.")
    parser.add_argument('-c', '--checkpoint', type=str, required=True,
                        help='Path to the model checkpoint file (e.g., .../model_best.pth.tar)')
    parser.add_argument('-d', '--data_dir', type=str, default='dataset',
                        help='Path to the dataset directory.')
    parser.add_argument('--use_augmentation', action='store_true',
                        help='Apply data augmentation ')
    args = parser.parse_args()

    import os
    
    evaluate(args.checkpoint, args.data_dir, use_augmentation=True)