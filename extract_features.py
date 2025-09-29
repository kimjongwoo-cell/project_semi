import os
import argparse
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from beam_dataset import RingBeamDataset
from model import build_model

def get_class_names_for_task(task: int) -> list[str]:
    if task == 1:
        return ['Ref', 'Particle', 'Crack']
    elif task == 2:
        return ['Ref', 'Degree']
    elif task == 3:
        return ['Ref', 'Distance']
    else:
        raise ValueError(f"Unknown task: {task}")

def main():
    parser = argparse.ArgumentParser(description="Extract features from the beam dataset.")
    parser.add_argument('--data_dir', type=str, default='dataset', help='Root directory of the dataset.')
    parser.add_argument('--output_dir', type=str, default='features', help='Directory to save the extracted features.')
    parser.add_argument('--encoder', type=str, default='resnet18', choices=['resnet18', 'efficientnet_b0', 'mobilenet_v3_small'], help='Encoder model to use for feature extraction.')
    parser.add_argument('--task', type=int, required=True, choices=[1, 2, 3], help='Task ID to process.')
    parser.add_argument('--target_h', type=int, default=256, help='Target image height.')
    parser.add_argument('--target_w', type=int, default=256, help='Target image width.')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size for processing.')
    parser.add_argument('--num_workers', type=int, default=0, help='Number of workers for data loading.')
    
    args = parser.parse_args()

    print(f"[INFO] Starting feature extraction for Task {args.task} using encoder '{args.encoder}'.")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    target_size = (args.target_h, args.target_w)

    model = build_model(
        encoder_name=args.encoder,
        num_classes=2, 
        in_channels=1,
        pretrained=True,
        freeze_encoder=True
    )
    encoder = model.encoder.to(device)
    encoder.eval()

    dataset = RingBeamDataset(
        root_path=args.data_dir,
        target_size=target_size,
        task=args.task
    )
    
    data_loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers
    )

    class_names = get_class_names_for_task(args.task)
    task_output_dir = os.path.join(args.output_dir, args.encoder, f'task{args.task}')
    for name in class_names:
        os.makedirs(os.path.join(task_output_dir, name), exist_ok=True)
    
    print(f"[INFO] Features will be saved to: {task_output_dir}")

    with torch.no_grad():
        for imgs, labels, fnames in tqdm(data_loader, desc="Extracting Features"):
            imgs = imgs.to(device)
            
            features = encoder(imgs)
            
            features = features.cpu()
            
            for i in range(features.size(0)):
                feature = features[i]
                label = labels[i]
                fname = fnames[i]
                
                class_name = class_names[label.item()]
                
                output_filename = os.path.splitext(fname)[0] + '.pt'
                output_path = os.path.join(task_output_dir, class_name, output_filename)
                
                torch.save({'feature': feature, 'label': label.item()}, output_path)

    print(f"\n[INFO] Feature extraction completed successfully for {len(dataset)} files.")

if __name__ == '__main__':
    main()