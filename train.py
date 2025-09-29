import os, json, time
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
import pandas as pd

from beam_dataset import RingBeamDataset, BeamFeatureDataset
from utils import seed_everything, AverageMeter, accuracy, save_checkpoint, load_checkpoint, plot_confusion_matrix_image
from model import build_model, get_encoder_feature_dim, FeatureClassifier
from skimage.transform import rotate

import argparse
from collections import Counter

def get_task_details(task: int) -> (int, list[str]):
    if task == 1:
        return 3, ['Ref', 'Particle', 'Crack']
    elif task == 2:
        return 2, ['Ref', 'Degree']
    elif task == 3:
        return 2, ['Ref', 'Distance']
    else:
        raise ValueError(f"Unknown task: {task}")

def build_image_loaders(data_dir, target_size, batch_size, num_workers, seed, use_augmentation, test_frac=0.1, val_frac=0.2, task=1):
    print("[INFO] Building loaders from raw image data.")
    full_ds = RingBeamDataset(root_path=data_dir, target_size=target_size, normalize=True, task=task)
    base_items = full_ds.items

    augment_factor = 10 if use_augmentation else 1
    augmented_items_with_labels = []
    for path, label in base_items:
        for i in range(augment_factor):
            augmented_items_with_labels.append(((path, i), label))

    augmented_items = [item for item, label in augmented_items_with_labels]
    augmented_labels = [label for item, label in augmented_items_with_labels]

    items_trainval, items_test, y_trainval, y_test = train_test_split(
        augmented_items, augmented_labels, test_size=test_frac, stratify=augmented_labels, random_state=seed
    )
    items_train, items_val, y_train, y_val = train_test_split(
        items_trainval, y_trainval, test_size=val_frac, stratify=y_trainval, random_state=seed
    )

    _, class_names = get_task_details(task)
    train_counts, val_counts, test_counts = Counter(y_train), Counter(y_val), Counter(y_test)
    print(f"- Train: {len(items_train)} samples. Distribution: {{ {', '.join([f'{class_names[k]}: {v}' for k, v in sorted(train_counts.items())])} }}")
    print(f"- Validation: {len(items_val)} samples. Distribution: {{ {', '.join([f'{class_names[k]}: {v}' for k, v in sorted(val_counts.items())])} }}")
    print(f"- Test: {len(items_test)} samples. Distribution: {{ {', '.join([f'{class_names[k]}: {v}' for k, v in sorted(test_counts.items())])} }}")

    def _apply_augmentation(img, aug_idx):
        if aug_idx == 1: return np.fliplr(img)
        if aug_idx == 2: return np.flipud(img)
        if aug_idx == 3: return rotate(img, angle=90, resize=False, preserve_range=True)
        if aug_idx == 4: return rotate(img, angle=270, resize=False, preserve_range=True)
        return img

    class AugmentedSubset(torch.utils.data.Dataset):
        def __init__(self, items, labels):
            self.items = items
            self.labels = labels

        def __len__(self): return len(self.items)

        def __getitem__(self, idx):
            path, aug_idx = self.items[idx]
            label = self.labels[idx]
            from beam_dataset import read_image, downsample_image_np
            img = read_image(path, normalize=full_ds.normalize, max_value=full_ds.max_value)
            if full_ds.target_size is not None:
                img = downsample_image_np(img, full_ds.target_size)
            img = _apply_augmentation(img, aug_idx)
            tensor = torch.from_numpy(img.copy()).unsqueeze(0)
            return tensor, int(label), os.path.basename(path)

    train_ds, val_ds, test_ds = AugmentedSubset(items_train, y_train), AugmentedSubset(items_val, y_val), AugmentedSubset(items_test, y_test)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, test_loader, Counter(y_train)

def build_feature_loaders(features_dir, batch_size, num_workers, seed, test_frac=0.1, val_frac=0.2, task=1):
    print(f"[INFO] Building loaders from pre-extracted features in: {features_dir}")
    full_ds = BeamFeatureDataset(features_root_dir=features_dir)
    
    indices = list(range(len(full_ds)))
    labels = [full_ds[i][1] for i in indices]

    trainval_indices, test_indices = train_test_split(indices, test_size=test_frac, stratify=labels, random_state=seed)
    
    trainval_labels = [labels[i] for i in trainval_indices]
    train_indices, val_indices = train_test_split(trainval_indices, test_size=val_frac, stratify=trainval_labels, random_state=seed)

    train_ds, val_ds, test_ds = Subset(full_ds, train_indices), Subset(full_ds, val_indices), Subset(full_ds, test_indices)

    _, class_names = get_task_details(task)
    train_labels = [labels[i] for i in train_indices]
    val_labels = [labels[i] for i in val_indices]
    test_labels = [labels[i] for i in test_indices]
    train_counts, val_counts, test_counts = Counter(train_labels), Counter(val_labels), Counter(test_labels)
    print(f"- Train: {len(train_ds)} samples. Distribution: {{ {', '.join([f'{class_names[k]}: {v}' for k, v in sorted(train_counts.items())])} }}")
    print(f"- Validation: {len(val_ds)} samples. Distribution: {{ {', '.join([f'{class_names[k]}: {v}' for k, v in sorted(val_counts.items())])} }}")
    print(f"- Test: {len(test_ds)} samples. Distribution: {{ {', '.join([f'{class_names[k]}: {v}' for k, v in sorted(test_counts.items())])} }}")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, test_loader, Counter(train_labels)

def run_one_epoch(model, loader, criterion, optimizer, device, train=True):
    model.train() if train else model.eval()
    loss_meter, acc_meter = AverageMeter(), AverageMeter()
    all_preds, all_labels = [], []

    with torch.set_grad_enabled(train):
        for data_items in loader:
            inputs, labels = data_items[0], data_items[1]
            inputs, labels = inputs.to(device), labels.to(device)
            
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            
            batch_acc = accuracy(outputs, labels)
            n = inputs.size(0)
            loss_meter.update(loss.item(), n)
            acc_meter.update(batch_acc, n)
            all_preds.append(outputs.argmax(1).detach().cpu().numpy())
            all_labels.append(labels.detach().cpu().numpy())

    return loss_meter.avg, acc_meter.avg, np.concatenate(all_labels), np.concatenate(all_preds)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='dataset', help="Root directory for raw data (used if --features_dir is not set).")
    parser.add_argument('--features_dir', type=str, default=None, help="Root directory for pre-extracted features. If set, this overrides --data_dir.")
    parser.add_argument('--exp_dir', type=str, default='./experiments')
    parser.add_argument('--encoder', type=str, default='resnet18', choices=['resnet18', 'efficientnet_b0', 'mobilenet_v3_small'])
    parser.add_argument('--unfreeze_encoder', action='store_true', help='If set, the encoder is not frozen and will be fine-tuned (image mode only).')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-5)
    parser.add_argument('--early_stop', type=int, default=20)
    parser.add_argument('--use_class_weights', action='store_true')
    parser.add_argument('--target_h', type=int, default=256, help="(Image mode only)")
    parser.add_argument('--target_w', type=int, default=256, help="(Image mode only)")
    parser.add_argument('--use_augmentation', action='store_true', help='Use data augmentation (image mode only)')
    parser.add_argument('--task', type=int, default=1, choices=[1, 2, 3])
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--resume', type=str, default=None)
    
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    num_classes, class_names = get_task_details(args.task)
    if args.features_dir is None:
        args.features_dir = os.path.join("features", args.encoder, f"task{args.task}")
    if args.features_dir:
        train_loader, val_loader, test_loader, label_counts = build_feature_loaders(
            features_dir=args.features_dir,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            seed=args.seed,
            task=args.task
        )
        num_features = get_encoder_feature_dim(args.encoder)
        model = FeatureClassifier(num_features, num_classes).to(device)
        print(f"[INFO] Model: FeatureClassifier built for '{args.encoder}' features.")
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    else:
        train_loader, val_loader, test_loader, label_counts = build_image_loaders(
            args.data_dir, (args.target_h, args.target_w), args.batch_size, args.num_workers, args.seed, 
            use_augmentation=args.use_augmentation, task=args.task
        )
        model = build_model(
            encoder_name=args.encoder, num_classes=num_classes, in_channels=1,
            pretrained=True, freeze_encoder=not args.unfreeze_encoder
        ).to(device)
        print(f"[INFO] Model: Full image classifier built with '{args.encoder}' encoder.")
        if not args.unfreeze_encoder:
            optimizer = torch.optim.Adam(model.classifier.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        else:
            optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    if args.use_class_weights:
        counts = np.array([label_counts.get(i, 1) for i in range(num_classes)], dtype=np.float32)
        weights = 1.0 / counts
        weights = weights / weights.sum() * num_classes
        class_weights = torch.tensor(weights, dtype=torch.float32).to(device)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
    else:
        criterion = nn.CrossEntropyLoss()

    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)

    run_name = f"task{args.task}_{args.encoder}_{time.strftime('%Y%m%d-%H%M%S')}"
    run_dir = os.path.join(args.exp_dir, run_name)
    os.makedirs(run_dir, exist_ok=True)
    ckpt_dir = os.path.join(run_dir, 'checkpoints'); os.makedirs(ckpt_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=os.path.join(run_dir, 'tb'))
    start_epoch, best_val_acc, no_improve = 1, 0.0, 0

    if args.resume:
        ckpt = load_checkpoint(args.resume, model=model, optimizer=optimizer, scheduler=scheduler, map_location=device)
        start_epoch = ckpt.get('epoch', 0) + 1
        best_val_acc = ckpt.get('best_val_acc', 0.0)

    for epoch in range(start_epoch, args.epochs + 1):
        tr_loss, tr_acc, _, _ = run_one_epoch(model, train_loader, criterion, optimizer, device, train=True)
        va_loss, va_acc, y_true_val, y_pred_val = run_one_epoch(model, val_loader, criterion, optimizer, device, train=False)
        scheduler.step()

        writer.add_scalar('train/loss', tr_loss, epoch)
        writer.add_scalar('train/acc', tr_acc, epoch)
        writer.add_scalar('val/loss', va_loss, epoch)
        writer.add_scalar('val/acc', va_acc, epoch)
        writer.add_scalar('lr', optimizer.param_groups[0]['lr'], epoch)

        cm_img = plot_confusion_matrix_image(y_true_val, y_pred_val, class_names=class_names)
        writer.add_image('val/confusion_matrix', cm_img, epoch, dataformats='HWC')

        print(f"[{epoch:03d}/{args.epochs}] train_loss={tr_loss:.4f} acc={tr_acc:.4f} | val_loss={va_loss:.4f} acc={va_acc:.4f}")

        is_best = va_acc > best_val_acc
        if is_best:
            best_val_acc = va_acc
            save_checkpoint({'epoch': epoch, 'state_dict': model.state_dict(), 'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(), 'best_val_acc': best_val_acc, 'config': vars(args)}, ckpt_dir, "model_best.pth.tar")
            no_improve = 0
        else:
            no_improve += 1
        
        if no_improve >= args.early_stop:
            print(f"Early stopping at epoch {epoch}.")
            break

    print("Training finished. Running final evaluation on test set.")
    best_path = os.path.join(ckpt_dir, "model_best.pth.tar")
    if os.path.exists(best_path):
        load_checkpoint(best_path, model=model, map_location=device)
    te_loss, te_acc, y_true, y_pred = run_one_epoch(model, test_loader, criterion, optimizer, device, train=False)
    print(f"[TEST] loss={te_loss:.4f}, acc={te_acc:.4f}")

    print("\n" + "="*50)
    print(" " * 17, "Test Confusion Matrix")
    print("="*50)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    cm_df = pd.DataFrame(cm, index=class_names, columns=class_names)
    print(cm_df)
    print("\n")

    cm_img_test = plot_confusion_matrix_image(y_true, y_pred, class_names=class_names)
    writer.add_image('test/confusion_matrix', cm_img_test, 0, dataformats='HWC')

    with open(os.path.join(run_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"best_val_acc": best_val_acc, "test_acc": float(te_acc), "config": vars(args)}, f, indent=2, ensure_ascii=False)

    writer.close()
    print(f"Run dir: {run_dir}")

if __name__ == "__main__":
    main()