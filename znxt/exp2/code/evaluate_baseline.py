import argparse
import sys
from pathlib import Path

from digit_recognizer import data_root, training_files, validation_split

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pytorch_starter as starter


def cached_dataset(paths, labels, indices):
    # 基线每轮使用相同的频谱，提前提取特征可避免重复读 WAV。
    dataset = starter.AudioDataset([paths[i] for i in indices], [int(labels[i]) + 1 for i in indices])
    features, targets = zip(*(dataset[i] for i in range(len(dataset))))
    return TensorDataset(torch.stack(features), torch.stack(targets))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=Path, default=Path('.'))
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--epochs', type=int, default=10)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    paths, labels = training_files(data_root(args.data_dir))
    train_ids, valid_ids = validation_split(paths, args.seed)
    train_ids = [i for label in range(len(starter.CLASSES))
                 for i in train_ids[labels[train_ids] == label][:starter.SAMPLES_PER_CLASS]]
    train = DataLoader(cached_dataset(paths, labels, train_ids), batch_size=128, shuffle=True)
    valid = DataLoader(cached_dataset(paths, labels, valid_ids), batch_size=128)
    device = torch.device('cpu')
    model = starter.SimpleNet().to(device)
    objective = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    print('Official baseline with {} training and {} validation clips'.format(len(train_ids), len(valid_ids)))
    for epoch in range(1, args.epochs + 1):
        model.train()
        for features, targets in train:
            optimizer.zero_grad()
            loss = objective(model(features), targets)
            loss.backward()
            optimizer.step()
        accuracy = starter.evaluate(model, valid, device)
        print('Epoch {:2d}/{:d}  validation {:.2%} ({}/{})'.format(
            epoch, args.epochs, accuracy, round(accuracy * len(valid_ids)), len(valid_ids)
        ), flush=True)


if __name__ == '__main__':
    main()
