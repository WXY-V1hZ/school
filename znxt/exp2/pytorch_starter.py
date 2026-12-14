"""PyTorch 数字语音识别入门版。

程序会先使用 train/ 训练，然后在 test/ 上预测并生成 result.csv。
保存模型参数是可选项，在线评测时也不需要上传模型文件。
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import argparse
import csv
import wave
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


CLASSES = ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
SAMPLE_RATE = 16000
NUM_SAMPLES = 2 * SAMPLE_RATE
FFT_SIZE = 400
HOP_SIZE = 160
SAMPLES_PER_CLASS = 200


def _frame_signal(wave_data, frame_size, hop_size):
    """按 hop_size 把一维音频切成 (n_frames, frame_size) 的帧矩阵。

    numpy 1.20 才新增 sliding_window_view，老版本（如评测环境的 <1.20）
    会报 AttributeError，这里用下标索引实现等价逻辑。
    """
    if len(wave_data) < frame_size:
        wave_data = np.pad(wave_data, (0, frame_size - len(wave_data)))
    n_frames = 1 + (len(wave_data) - frame_size) // hop_size
    starts = np.arange(n_frames)[:, None] * hop_size
    indices = starts + np.arange(frame_size)[None, :]
    return wave_data[indices]


def read_audio(path):
    """读取 16 kHz、16 位、单声道 WAV，并统一为两秒。"""
    with wave.open(str(path), "rb") as audio:
        if (
            audio.getframerate() != SAMPLE_RATE
            or audio.getnchannels() != 1
            or audio.getsampwidth() != 2
        ):
            raise ValueError(f"音频格式不支持：{path}")
        raw = audio.readframes(audio.getnframes())

    wave_data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if len(wave_data) >= NUM_SAMPLES:
        start = (len(wave_data) - NUM_SAMPLES) // 2
        wave_data = wave_data[start : start + NUM_SAMPLES]
    else:
        offset = (NUM_SAMPLES - len(wave_data)) // 2
        padded = np.zeros(NUM_SAMPLES, dtype=np.float32)
        padded[offset : offset + len(wave_data)] = wave_data
        wave_data = padded

    peak = np.max(np.abs(wave_data))
    if peak > 0:
        wave_data /= peak

    # 分帧后计算频谱，再对时间维求平均，得到 201 维的入门特征。
    frames = _frame_signal(wave_data, FFT_SIZE, HOP_SIZE)
    frames = frames * np.hanning(FFT_SIZE)
    spectrum = np.log1p(np.abs(np.fft.rfft(frames, axis=1))).mean(axis=0)
    spectrum = (spectrum - spectrum.mean()) / (spectrum.std() + 1e-5)
    return torch.from_numpy(spectrum.astype(np.float32))


class AudioDataset(Dataset):
    def __init__(self, paths, labels):
        self.paths = paths
        self.labels = labels

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        # CrossEntropyLoss 的内部标签从 0 开始。
        return read_audio(self.paths[index]), torch.tensor(self.labels[index] - 1)


class SimpleNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(FFT_SIZE // 2 + 1, 128),
            nn.ReLU(),
            nn.Linear(128, len(CLASSES)),
        )

    def forward(self, x):
        return self.network(x)


def evaluate(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            prediction = model(x.to(device)).argmax(dim=1).cpu()
            correct += (prediction == y).sum().item()
            total += len(y)
    return correct / total


def find_data_root(argument):
    root = Path(argument) if argument else Path(".")
    if (root / "train").is_dir():
        return root
    if (root / "dataset" / "train").is_dir():
        return root / "dataset"
    raise FileNotFoundError("找不到 train/，请用 --data-dir 指定数据目录")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--save-model", action="store_true")
    args = parser.parse_args()

    device = torch.device("cpu")
    root = find_data_root(args.data_dir)

    paths = []
    labels = []
    for label, name in enumerate(CLASSES, start=1):
        # files = sorted((root / "train" / name).glob("*.wav"))
        files = sorted((root / "train" / name).glob("*.wav"))[:SAMPLES_PER_CLASS]
        paths.extend(files)
        labels.extend([label] * len(files))

    order = torch.randperm(len(paths))
    split = int(len(paths) * 0.9)
    train_index = order[:split]
    valid_index = order[split:]
    train_set = AudioDataset([paths[i] for i in train_index], [labels[i] for i in train_index])
    valid_set = AudioDataset([paths[i] for i in valid_index], [labels[i] for i in valid_index])
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    valid_loader = DataLoader(valid_set, batch_size=args.batch_size)

    model = SimpleNet().to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        accuracy = evaluate(model, valid_loader, device)


    if args.save_model:
        torch.save(model.state_dict(), "starter_model.pt")


    test_dir = root / "test"
    if not test_dir.is_dir():

        return

    test_files = sorted(test_dir.glob("*.wav"), key=lambda p: int(p.stem))
    if not test_files:

        return

    test_set = AudioDataset(test_files, [1] * len(test_files))
    test_loader = DataLoader(test_set, batch_size=args.batch_size)
    model.eval()
    predictions = []
    with torch.no_grad():
        for x, _ in test_loader:
            predictions.extend((model(x.to(device)).argmax(dim=1) + 1).cpu().tolist())

    with open("result.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "label"])
        for index, label in enumerate(predictions, start=1):
            writer.writerow([index, label])



if __name__ == "__main__":
    main()
