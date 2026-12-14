import argparse
import csv
import hashlib
import math
import os
import tempfile
import time
import wave
from collections import deque
from pathlib import Path

# 梅尔滤波矩阵较小，单线程可避免在每批频谱上反复调度线程。
os.environ['OPENBLAS_NUM_THREADS'] = '1'

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


DIGITS = ('one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine')
RATE = 16000
BANDS = 40
FRAMES = 80
FRAME = 400
HOP = 240
FFT = 512
CLIP = FRAME + (FRAMES - 1) * HOP
LOG_FLOOR = math.log(1e-5)
FRAME_INDICES = np.arange(FRAMES)[:, None] * HOP + np.arange(FRAME)
WINDOW = np.hanning(FRAME).astype(np.float32)


def mel_filters():
    bounds = 2595 * np.log10(1 + np.array([55, 7800]) / 700)
    centers = 700 * (10 ** (np.linspace(bounds[0], bounds[1], BANDS + 2) / 2595) - 1)
    frequencies = np.arange(FFT // 2 + 1) * RATE / FFT
    left = (frequencies[:, None] - centers[:-2]) / (centers[1:-1] - centers[:-2])
    right = (centers[2:] - frequencies[:, None]) / (centers[2:] - centers[1:-1])
    filters = np.maximum(0, np.minimum(left, right))
    return (filters / filters.sum(axis=0)).astype(np.float32)


MEL_FILTERS = mel_filters()


def read_wave(path):
    with wave.open(str(path), 'rb') as audio:
        width = audio.getsampwidth()
        channels = audio.getnchannels()
        rate = audio.getframerate()
        raw = audio.readframes(audio.getnframes())
    if width == 1:
        samples = np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128
    elif width == 3:
        parts = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        unsigned = parts[:, 0] | (parts[:, 1] << 8) | (parts[:, 2] << 16)
        samples = ((unsigned ^ 0x800000) - 0x800000).astype(np.float32)
    else:
        samples = np.frombuffer(raw, dtype={2: '<i2', 4: '<i4'}[width]).astype(np.float32)
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    samples /= float(1 << (8 * width - 1))
    if rate != RATE and len(samples):
        if rate > RATE:
            # 重采样前用窗函数低通滤波，减少高频混叠。
            taps = np.arange(-24, 25)
            ratio = 0.9 * RATE / rate
            kernel = ratio * np.sinc(ratio * taps) * np.hanning(len(taps))
            samples = np.convolve(np.pad(samples, 24, mode='edge'),
                                  kernel / kernel.sum(), mode='valid')
        positions = np.arange(max(1, int(round(len(samples) * RATE / rate)))) * rate / RATE
        samples = np.interp(positions, np.arange(len(samples)), samples).astype(np.float32)
    return samples


def center_clip(samples):
    clip = np.zeros(CLIP, dtype=np.float32)
    if not len(samples):
        return clip
    samples = samples - samples.mean()
    block = RATE // 100
    padded = np.pad(samples, (0, -len(samples) % block))
    energy = (padded.reshape(-1, block) ** 2).mean(axis=1)
    floor = np.percentile(energy, 20)
    peak = np.percentile(energy, 95)
    # 限制峰值的权重，避免爆破音或单次噪声把窗口拉偏。
    weights = np.sqrt(np.clip(energy - floor * 1.35, 0, max(peak * 2, 1e-12)))
    weights[weights < weights.max() * 0.13] = 0
    if weights.sum():
        center = int(np.average(np.arange(len(weights)) + 0.5, weights=weights) * block)
    else:
        center = len(samples) // 2
    start = center - CLIP // 2
    start = int(np.clip(start, min(0, len(samples) - CLIP), max(0, len(samples) - CLIP)))
    left = max(0, start)
    right = min(len(samples), start + CLIP)
    clip[left - start:right - start] = samples[left:right]
    clip[1:] -= 0.94 * clip[:-1]
    return clip


def padded_sample(samples, rng):
    # 用随机位置、增益与低幅噪声模拟两秒录音中的短数字词。
    if len(samples) > 2 * RATE:
        return samples
    offset = rng.randint(2 * RATE - len(samples) + 1)
    gain = rng.uniform(0.3, 1.5)
    level = np.sqrt(np.mean(samples ** 2)) if len(samples) else 0
    noise = rng.normal(0, gain * level * 0.1, 2 * RATE).astype(np.float32)
    noise[offset:offset + len(samples)] += gain * samples
    return noise


def extract(paths, padded=False):
    features = np.empty((len(paths), BANDS, FRAMES), dtype=np.float32)
    rng = np.random.RandomState(541)
    for start in range(0, len(paths), 64):
        clips = []
        for path in paths[start:start + 64]:
            samples = read_wave(path)
            if padded:
                samples = padded_sample(samples, rng)
            clips.append(center_clip(samples))
        frames = np.asarray(clips)[:, FRAME_INDICES] * WINDOW
        spectra = np.fft.rfft(frames, n=FFT, axis=-1)
        power = (spectra.real ** 2 + spectra.imag ** 2).astype(np.float32)
        mel = np.matmul(power.reshape(-1, FFT // 2 + 1), MEL_FILTERS)
        mel = mel.reshape(len(clips), FRAMES, BANDS)
        mel /= np.maximum(mel.max(axis=(1, 2), keepdims=True), 1e-12)
        features[start:start + len(clips)] = np.log(np.maximum(mel, 1e-5)).transpose(0, 2, 1)
    return torch.from_numpy(features)


def warp(features, shift, stretch):
    frames = features.size(2)
    axis = torch.arange(0, frames).float() - (frames - 1) / 2
    positions = axis[None, :] * stretch + (frames - 1) / 2 - shift
    starts = positions.floor()
    fractions = (positions - starts).unsqueeze(1)
    left = starts.long().clamp(0, frames - 1).unsqueeze(1).expand(-1, BANDS, -1)
    right = (starts + 1).long().clamp(0, frames - 1).unsqueeze(1).expand(-1, BANDS, -1)
    mixed = features.gather(2, left) * (1 - fractions) + features.gather(2, right) * fractions
    inside = ((positions >= 0) & (positions <= frames - 1)).unsqueeze(1).float()
    return mixed * inside + LOG_FLOOR * (1 - inside)


def normalize(features):
    means = features.mean(2, keepdim=True)
    return (features - 0.75 * means - 0.25 * means.mean(1, keepdim=True)) * 0.4


def augment(features):
    batch = len(features)
    features = warp(features, torch.rand(batch, 1) * 14 - 7, torch.rand(batch, 1) * 0.24 + 0.88)
    freq = torch.arange(0, BANDS).view(1, BANDS, 1)
    bins = (freq + torch.randint(-1, 2, (batch, 1, 1))).clamp(0, BANDS - 1)
    features = features.gather(1, bins.expand(-1, -1, FRAMES))
    floor = LOG_FLOOR + 4.5 * torch.rand(batch, 1, 1) + 0.5 * torch.randn(batch, BANDS, 1)
    features = normalize(torch.max(features, floor))
    band = freq - torch.randint(0, BANDS, (batch, 1, 1))
    frame = torch.arange(0, FRAMES).view(1, 1, FRAMES) - torch.randint(0, FRAMES, (batch, 1, 1))
    keep_band = (band < 0) | (band >= torch.randint(0, 6, (batch, 1, 1)))
    keep_frame = (frame < 0) | (frame >= torch.randint(0, 10, (batch, 1, 1)))
    return features * keep_band.float() * keep_frame.float()


class ResidualBlock(nn.Module):
    def __init__(self, inputs, outputs, stride):
        super().__init__()
        self.stride = stride
        self.body = nn.Sequential(
            nn.Conv1d(inputs, outputs, 5, stride=stride, padding=2, bias=False),
            nn.BatchNorm1d(outputs), nn.ReLU(inplace=True),
            nn.Conv1d(outputs, outputs, 3, padding=1, bias=False),
            nn.BatchNorm1d(outputs),
        )
        self.skip = None
        if stride != 1 or inputs != outputs:
            self.skip = nn.Sequential(
                nn.Conv1d(inputs, outputs, 1, bias=False),
                nn.BatchNorm1d(outputs),
            )

    def forward(self, inputs):
        residual = inputs
        if self.skip is not None:
            # 先抽帧再投影，避开 PyTorch 1.0 的带步长点卷积反向传播错误。
            residual = self.skip(inputs[:, :, ::self.stride].contiguous())
        return F.relu(self.body(inputs) + residual)


class SpectralStem(nn.Module):
    def __init__(self):
        super().__init__()
        self.filters = nn.Sequential(
            nn.Conv2d(1, 8, (5, 5), stride=2, padding=2, bias=False),
            nn.BatchNorm2d(8), nn.ReLU(inplace=True),
        )
        self.projection = nn.Conv1d(8 * (BANDS // 2), 32, 1, bias=False)

    def forward(self, inputs):
        hidden = self.filters(inputs.unsqueeze(1))
        return self.projection(hidden.reshape(hidden.size(0), -1, hidden.size(3)))


class DigitNet(nn.Module):
    def __init__(self, spectral):
        super().__init__()
        # 第二个模型使用时频卷积提取局部谱形，提供与一维卷积互补的预测。
        stem = SpectralStem() if spectral else nn.Conv1d(BANDS, 32, 5, stride=2, padding=2, bias=False)
        self.encoder = nn.Sequential(
            stem, nn.BatchNorm1d(32), nn.ReLU(inplace=True),
            ResidualBlock(32, 32, 1),
            ResidualBlock(32, 48, 2),
            ResidualBlock(48, 48, 1),
            ResidualBlock(48, 72, 2),
            ResidualBlock(72, 72, 1),
        )
        self.classifier = nn.Sequential(nn.Dropout(0.15), nn.Linear(72 * 3, len(DIGITS)))

    def forward(self, inputs):
        hidden = self.encoder(inputs)
        # 保留语音前半段和后半段的顺序，同时提取全局峰值。
        middle = hidden.size(2) // 2
        summary = torch.cat((hidden[:, :, :middle].mean(2), hidden[:, :, middle:].mean(2),
                             hidden.max(2)[0]), dim=1)
        return self.classifier(summary)


def training_files(root):
    paths, labels = [], []
    for label, digit in enumerate(DIGITS):
        directory = root / 'train' / digit
        files = sorted(path for path in directory.iterdir() if path.suffix.lower() == '.wav')
        if not files:
            raise ValueError('No WAV files in {}'.format(directory))
        paths.extend(files)
        labels.extend([label] * len(files))
    return paths, np.array(labels, dtype=np.int64)


def validation_split(paths, seed):
    # Speech Commands 文件名的 _nohash_ 前缀标识说话者。
    is_valid = []
    for path in paths:
        speaker = path.stem.split('_nohash_', 1)[0]
        digest = hashlib.sha1('{}:{}'.format(seed, speaker).encode('utf-8')).digest()
        is_valid.append(int.from_bytes(digest[:4], 'big') % 10 == 0)
    return np.flatnonzero(np.logical_not(is_valid)), np.flatnonzero(is_valid)


def probabilities(model, features, views=False):
    model.eval()
    results = []
    with torch.no_grad():
        for batch in features.split(128):
            scores = F.softmax(model(normalize(batch)), dim=1)
            if views:
                for offset, scale in ((-3, 0.95), (3, 1.05), (-3, 1.05), (3, 0.95)):
                    transformed = warp(batch, torch.full((len(batch), 1), float(offset)), scale)
                    scores += 0.5 * F.softmax(model(normalize(transformed)), dim=1)
                scores /= 3
            results.append(scores.numpy())
    return np.concatenate(results)


def snapshot(model):
    return {key: value.clone() for key, value in model.state_dict().items()}


def train(features, labels, seed, epochs, deadline, valid=None, spectral=False):
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    model = DigitNet(spectral)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003, weight_decay=1e-4)
    snapshots = deque(maxlen=4)
    started = time.monotonic()
    batch_size = 128
    epoch_seconds = None
    planned = epochs
    for epoch in range(1, epochs + 1):
        if epoch > 1 and time.monotonic() >= deadline:
            break
        epoch_start = time.monotonic()
        if epoch_seconds is not None:
            remaining = max(1, int((deadline - epoch_start) / epoch_seconds))
            planned = min(planned, epoch - 1 + remaining)
        progress = (epoch - 1) / max(1, planned - 1)
        lr = 0.00025 + 0.00275 * (1 + math.cos(math.pi * min(progress, 1))) / 2
        for group in optimizer.param_groups:
            group['lr'] = lr
        model.train()
        total = 0
        for step, indices in enumerate(torch.randperm(len(labels)).split(batch_size)):
            # 每隔数批检查评测时限，为最后推理留出时间。
            if step % 4 == 0 and time.monotonic() >= deadline:
                break
            batch = augment(features[indices])
            target = labels[indices]
            optimizer.zero_grad()
            if step % 4 == 0:
                mix = rng.beta(0.35, 0.35)
                mix = max(mix, 1 - mix)
                output = model(mix * batch + (1 - mix) * batch.flip((0,)))
                loss = mix * F.cross_entropy(output, target)
                loss += (1 - mix) * F.cross_entropy(output, target.flip((0,)))
            else:
                loss = F.cross_entropy(model(batch), target)
            loss.backward()
            optimizer.step()
            total += len(target)
        if not total:
            break
        if total == len(labels) or not snapshots:
            snapshots.append(snapshot(model))
        measured = time.monotonic() - epoch_start
        if total == len(labels):
            epoch_seconds = measured if epoch_seconds is None else 0.65 * epoch_seconds + 0.35 * measured
        message = 'Epoch {:2d}/{:d}  lr {:.5f}  train {:.1f}s'.format(epoch, planned, lr, measured)
        if valid is not None:
            valid_features, valid_labels = valid
            predicted = probabilities(model, valid_features).argmax(axis=1)
            message += '  validation {:.2%}'.format((predicted == valid_labels).mean())
        print(message, flush=True)
        if epoch >= planned:
            break
    if not snapshots:
        raise RuntimeError('Training time budget expired before the first batch')
    print('Training elapsed: {:.1f}s'.format(time.monotonic() - started), flush=True)
    # 最后一轮与前几轮的概率平均可降低单个检查点的波动。
    return model, list(snapshots)[-3:], epoch_seconds


def predict(members, features):
    ensemble = []
    for model, states in members:
        scores = []
        for state in states:
            model.load_state_dict(state)
            scores.append(probabilities(model, features, views=True))
        weights = np.arange(1, len(scores) + 1)
        ensemble.append(np.average(scores, axis=0, weights=weights))
    return np.mean(ensemble, axis=0).argmax(axis=1)


def data_root(path):
    for directory in (path, path / 'dataset'):
        if (directory / 'train').is_dir():
            return directory
    raise FileNotFoundError('Could not find train/ in {}'.format(path))


def report(name, predictions, labels):
    correct = int((predictions == labels).sum())
    print('{}: {:.2%} ({}/{})'.format(name, correct / len(labels), correct, len(labels)))
    confusion = np.zeros((len(DIGITS), len(DIGITS)), dtype=int)
    np.add.at(confusion, (labels, predictions), 1)
    print('Confusion matrix (rows true, columns predicted, digits 1–9):')
    print(confusion)


def main():
    started = time.monotonic()
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=Path, default=Path('.'))
    parser.add_argument('--output', type=Path, default=Path('result.csv'))
    parser.add_argument('--validate', action='store_true')
    parser.add_argument('--epochs', type=int, default=38)
    parser.add_argument('--seconds', type=float, default=270)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--limit-per-class', type=int)
    parser.add_argument('--members', type=int, choices=(1, 2), default=2)
    parser.add_argument('--spectral', action='store_true', help='train the spectral model first')
    args = parser.parse_args()
    if args.threads < 1 or args.epochs < 1 or args.seconds <= 0:
        parser.error('threads, epochs and seconds must be positive')
    if args.limit_per_class is not None and args.limit_per_class < 1:
        parser.error('limit-per-class must be positive')
    torch.set_num_threads(args.threads)
    root = data_root(args.data_dir)
    paths, labels = training_files(root)
    if args.validate:
        train_ids, valid_ids = validation_split(paths, args.seed)
        if not len(valid_ids):
            raise ValueError('The speaker split did not produce any validation files')
        test_features = extract([paths[i] for i in valid_ids])
        valid_labels = labels[valid_ids]
        validation = (test_features, valid_labels)
    else:
        test_paths = [root / 'test' / '{}.wav'.format(i) for i in range(1, 101)]
        missing = [str(path) for path in test_paths if not path.is_file()]
        if missing:
            raise FileNotFoundError('Missing evaluation WAV: {}'.format(missing[0]))
        train_ids = np.arange(len(paths))
        test_features = extract(test_paths)
        validation = None
    if args.limit_per_class is not None:
        rng = np.random.RandomState(args.seed)
        train_ids = np.concatenate([
            rng.permutation(train_ids[labels[train_ids] == label])[:args.limit_per_class]
            for label in range(len(DIGITS))
        ])
    features = extract([paths[i] for i in train_ids])
    targets = torch.from_numpy(labels[train_ids])
    print('Extracted {} training clips in {:.1f}s'.format(len(targets), time.monotonic() - started), flush=True)
    deadline = started + args.seconds
    print('Training the {} model'.format('spectral' if args.spectral else 'temporal'), flush=True)
    model, states, epoch_seconds = train(features, targets, args.seed, args.epochs, deadline,
                                         validation, spectral=args.spectral)
    members = [(model, states)]
    # 仅在剩余时间足以训练第二个模型时使用集成。
    minimum_epochs = min(args.epochs, 14)
    if args.members == 2 and epoch_seconds and time.monotonic() + 1.35 * epoch_seconds * minimum_epochs < deadline:
        print('Training the {} model'.format('temporal' if args.spectral else 'spectral'), flush=True)
        second, second_states, _ = train(features, targets, args.seed + 1, args.epochs, deadline,
                                        validation, spectral=not args.spectral)
        members.append((second, second_states))
    predictions = predict(members, test_features)
    if args.validate:
        report('Original validation', predictions, valid_labels)
        shifted = extract([paths[i] for i in valid_ids], padded=True)
        report('Two-second shifted/noisy validation', predict(members, shifted), valid_labels)
    else:
        with tempfile.NamedTemporaryFile(mode='w', dir=str(args.output.parent), newline='',
                                         encoding='utf-8', delete=False) as file:
            temporary = Path(file.name)
            try:
                writer = csv.writer(file, lineterminator='\n')
                writer.writerow(('id', 'label'))
                writer.writerows((index, label + 1) for index, label in enumerate(predictions, 1))
                file.close()
                temporary.replace(args.output)
            finally:
                if temporary.exists():
                    temporary.unlink()
        print('Wrote {} predictions to {}'.format(len(predictions), args.output))
    print('Total elapsed: {:.1f}s'.format(time.monotonic() - started))


if __name__ == '__main__':
    main()
