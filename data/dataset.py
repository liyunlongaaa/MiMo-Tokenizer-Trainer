from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
import torchaudio
import random
import torch
import numpy as np
import json
import os
from pathlib import Path
from torchaudio.transforms import MelSpectrogram
from utils.utils import preprocess_audio_to_mel

def collate_fn(data):
    # return pad_sequence(data, batch_first=True)
    # return pad_sequence(*data)
    is_one_data = not isinstance(data[0], tuple)
    outputs = []
    if is_one_data:
        for datum in data:
            if isinstance(datum, torch.Tensor):
                output = datum.unsqueeze(0)
            else:
                output = torch.tensor([datum])
            outputs.append(output)
        return tuple(outputs)        
    for datum in zip(*data):
        if isinstance(datum[0], torch.Tensor):
            output = pad_sequence(datum, batch_first=True)
        else:
            output = torch.tensor(list(datum))
        outputs.append(output)

    return tuple(outputs)

def get_dataloader(ds, **kwargs):
    return DataLoader(ds, collate_fn=collate_fn, **kwargs)

class audioDataset(Dataset):
    
    def __init__(self,
                 file_list,
                 segment_size,
                 sample_rate,
                 downsample_rate = 320,
                 valid=False):
        super().__init__()
        self.file_list = file_list
        self.segment_size = segment_size
        self.sample_rate = sample_rate
        self.valid = valid
        self.downsample_rate = downsample_rate
        
    def __len__(self):
        return len(self.file_list)
    
    
    def __getitem__(self, index):
        file = self.file_list[index].strip()
        audio_file, feature_file = file.split('\t')
        audio, sr = torchaudio.load(audio_file)
        feature = torch.from_numpy(np.load(feature_file)).squeeze(0)
        audio = audio.mean(axis=0)
        if sr != self.sample_rate:
            audio = torchaudio.functional.resample(audio, sr, self.sample_rate)
        if audio.size(-1) > self.segment_size:
            if self.valid:
                # 验证集：从开头固定裁剪
                return audio[:self.segment_size], feature[:self.segment_size // self.downsample_rate]
            # 训练集：随机位置裁剪
            max_audio_start = audio.size(-1) - self.segment_size
            audio_start = random.randint(0, max_audio_start)
            audio = audio[audio_start:audio_start+self.segment_size]
            feature_start = min(int(audio_start / self.downsample_rate), feature.size(0) - self.segment_size // self.downsample_rate)
            feature = feature[feature_start:feature_start + self.segment_size // self.downsample_rate, :]
        else:
            if not self.valid:
                audio = torch.nn.functional.pad(audio, (0, self.segment_size - audio.size(-1)), 'constant')
        return audio, feature
    
class AudioTextDataset(Dataset):
    def __init__(self, config, wav_scp_path, text_path=None, tokenizer=None, max_mel_length=300, max_text_length=100, sample_rate=24000, is_val=False):
        """
        Args:
            wav_scp_path: wav.scp文件路径，格式: ID AUDIO_PATH
            text_path: 文本文件路径，格式: ID TEXT
            tokenizer: 文本tokenizer
            max_mel_length: 最大音频长度（帧数）
            max_text_length: 最大文本长度（token数）
            sample_rate: 音频采样率
        """
        self.config = config
        self.tokenizer = tokenizer
        self.max_mel_length = max_mel_length
        self.max_text_length = max_text_length
        self.sample_rate = sample_rate
        self.is_val = is_val

        # 加载音频路径映射
        self.audio_paths = {}
        with open(wav_scp_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    parts = line.split()
                    if len(parts) >= 2:
                        audio_id = parts[0]
                        audio_path = ' '.join(parts[1:])  # 处理路径中可能包含空格的情况
                        self.audio_paths[audio_id] = audio_path
        
        self.texts = {}
        if not is_val:
            with open(text_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        parts = line.split(' ', 1)  # 只分割第一个空格
                        if len(parts) == 2:
                            text_id, text = parts
                            self.texts[text_id] = text
        
        # 创建样本列表（只包含同时有音频和文本的样本）
        self.samples = []
        for audio_id in self.audio_paths:
            if is_val:
                self.samples.append(audio_id)
            elif audio_id in self.texts:
                self.samples.append(audio_id)

        
        print(f"数据集加载完成: {len(self.samples)} 个样本")
        print(f"音频文件数: {len(self.audio_paths)}")
    
    def __len__(self):
        return len(self.samples)
    
    def load_audio_features(self, audio_path):
        try:
            wav, mel_spec, mel_len = preprocess_audio_to_mel(audio_path, self.config) 
            return wav, mel_spec, mel_len
            
        except Exception as e:
            print(f"加载音频失败 {audio_path}: {e}")
            # 返回空的mel特征
            return torch.zeros(1, 128), torch.zeros(0), torch.tensor(0)
    
    def __getitem__(self, idx):
        audio_id = self.samples[idx]
        audio_path = self.audio_paths[audio_id]
        
        # 处理音频特征
        raw_wav, audio_features, audio_features_lens = self.load_audio_features(audio_path)
        # 处理文本
        if not self.is_val:
            text = self.texts[audio_id]
            text_encoding = self.tokenizer(
                text,
                max_length=self.max_text_length,
                padding='max_length',
                truncation=True,
                return_tensors='pt'
            )
        
            if audio_features.shape[0] > self.max_mel_length:
                audio_features = audio_features[:self.max_mel_length]
                raw_wav = raw_wav[:self.max_mel_length // 100 * self.config.sampling_rate]
                print(f'音频长度{audio_features.shape[0]}过长，截断为{self.max_mel_length}')
            elif audio_features.shape[0] < self.max_mel_length:
                padding = torch.zeros(self.max_mel_length - audio_features.shape[0], 
                                    audio_features.shape[1])
                audio_features = torch.cat([audio_features, padding], dim=0) # T, D
                raw_wav = torch.nn.functional.pad(raw_wav, (0, self.max_mel_length // 100 * self.config.sampling_rate - raw_wav.size(-1)), 'constant')

            return raw_wav, audio_features, audio_features_lens, text_encoding['input_ids'].squeeze(0), text_encoding['attention_mask'].squeeze(0)
        
        return raw_wav, audio_features, audio_features_lens

    def get_sample_info(self, idx):
        audio_id = self.samples[idx]
        return {
            'audio_id': audio_id,
            'audio_path': self.audio_paths[audio_id],
            'text': self.texts[audio_id]
        }

class AudioDataset(Dataset):
    def __init__(self, config, wav_scp_path, max_wav_length=24000 * 3, sample_rate=24000, is_val=False):

        self.config = config
        self.max_wav_length = max_wav_length
        self.sample_rate = sample_rate
        self.is_val = is_val

        # 加载音频路径映射
        self.audio_paths = {}
        with open(wav_scp_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    parts = line.split()
                    if len(parts) >= 2:
                        audio_id = parts[0]
                        audio_path = ' '.join(parts[1:])  # 处理路径中可能包含空格的情况
                        self.audio_paths[audio_id] = audio_path
        
        self.samples = []
        for audio_id in self.audio_paths:
                self.samples.append(audio_id)

        print(f"数据集加载完成: {len(self.samples)} 个样本")
        print(f"音频文件数: {len(self.audio_paths)}")
    
    def __len__(self):
        return len(self.samples)
    
    def load_audio_features(self, audio_path):
        try:
            wav, mel_spec, mel_len = preprocess_audio_to_mel(audio_path, self.config) 
            return wav, mel_spec, mel_len
            
        except Exception as e:
            print(f"加载音频失败 {audio_path}: {e}")
            return torch.zeros(1, 128), torch.zeros(0), torch.tensor(0)
    
    def __getitem__(self, idx):
        audio_id = self.samples[idx]
        audio_path = self.audio_paths[audio_id]
        wav, original_sr = torchaudio.load(audio_path)
        if wav.ndim == 2:
            wav = wav.mean(dim=0)  
        if original_sr != self.config.sampling_rate:
            wav = torchaudio.functional.resample(wav, original_sr, self.config.sampling_rate)
        # 处理音频特征
        if not self.is_val:
            if wav.shape[0] > self.max_wav_length:
                # wav = wav[: self.max_wav_length]
                max_audio_start = wav.size(-1) - self.max_wav_length
                audio_start = random.randint(0, max_audio_start)
                wav = wav[audio_start:audio_start + self.max_wav_length]

            elif wav.shape[0] < self.max_wav_length:
               wav = torch.nn.functional.pad(wav, (0, self.max_wav_length - wav.size(-1)), 'constant')
        
        raw_wav, audio_features, audio_features_lens = self.load_audio_features(wav)

        return raw_wav, audio_features, audio_features_lens

    def get_sample_info(self, idx):
        audio_id = self.samples[idx]
        return {
            'audio_id': audio_id,
        }

class AudioDataset2(Dataset):
    def __init__(self, config, wav_scp_path, max_wav_length=24000 * 3, is_val=False):
        self.config = config
        self.max_wav_length = max_wav_length
        self.sample_rate = config.sampling_rate
        self.is_val = is_val
        
        # 初始化梅尔变换器，避免重复创建
        self.mel_transform = MelSpectrogram(
            sample_rate=config.sampling_rate,
            n_fft=config.nfft,
            hop_length=config.hop_length,
            win_length=config.window_size,
            f_min=config.fmin,
            f_max=config.fmax,
            n_mels=config.n_mels,
            power=1.0,
            center=False,  #True会让recon wav多960个样本点，一个win，不知道为啥，逆issft那里？
        )
        
        self.audio_paths = {}
        with open(wav_scp_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    parts = line.split()
                    if len(parts) >= 2:
                        audio_id = parts[0]
                        audio_path = ' '.join(parts[1:])
                        self.audio_paths[audio_id] = audio_path
        
        self.samples = list(self.audio_paths.keys())
        print(f"数据集加载完成: {len(self.samples)} 个样本")

    def __len__(self):
        return len(self.samples)
    
    def load_audio_features(self, wav_tensor):

        spec = self.mel_transform(wav_tensor.unsqueeze(0))
        mel = torch.log(torch.clip(spec, min=1e-7)).squeeze().transpose(0, 1)
        segment_size = 6000
        input_len = mel.size(0)
        return wav_tensor, mel, torch.tensor([input_len])
            
    
    def __getitem__(self, idx):
        audio_id = self.samples[idx]
        audio_path = self.audio_paths[audio_id]
        
        try:
            wav, original_sr = torchaudio.load(audio_path)
            if wav.ndim == 2:
                wav = wav.mean(dim=0)  # 立体声转单声道
            if original_sr != self.sample_rate:
                wav = torchaudio.functional.resample(wav, original_sr, self.sample_rate)
            
            # 长度处理
            if wav.shape[0] > self.max_wav_length:
                if self.is_val:
                    pass
                else:
                    max_start = wav.shape[0] - self.max_wav_length
                    start = random.randint(0, max_start)
                    wav = wav[start:start + self.max_wav_length]
            elif wav.shape[0] < self.max_wav_length:
                padding = self.max_wav_length - wav.shape[0]
                wav = torch.nn.functional.pad(wav, (0, padding), 'constant')
            raw_wav, audio_features, audio_features_lens = self.load_audio_features(wav)
            
            return raw_wav, audio_features, audio_features_lens
            
        except Exception as e:
            print(f"加载音频失败 {audio_path}: {e}")
            # 返回空数据
            return (torch.zeros(self.max_wav_length), 
                   torch.zeros(0, self.config.n_mels), 
                   torch.tensor([0]))

if __name__ == '__main__':
    from ..mimo_audio_tokenizer import MiMoAudioTokenizer

    mimo_audio_tokenizer_path = "mimo_audio_tokenizer/models/XiaomiMiMo__MiMo-Audio-Tokenizer/main"
    # 加载完整tokenizer
    # config = MiMoAudioTokenizerConfig()
    # tokenizer = MiMoAudioTokenizer(config).cuda().bfloat16()
    mimo_tokenizer = MiMoAudioTokenizer.from_pretrained(mimo_audio_tokenizer_path, process=False, verbose=True).cuda().bfloat16().eval()

    from transformers import Qwen2Tokenizer
    tokenizer = Qwen2Tokenizer.from_pretrained("/mnt/models/Qwen__Qwen2.5-1.5B-Instruct/main")
    tokenizer.pad_token = tokenizer.eos_token
    wav_scp_path = '/mnt/volumes/ss-sai-bd-ga/yanggaobin/code/MiMo-Audio-Tokenizer/mimo_audio_tokenizer/train_dataset/librispeech/wav.scp'
    text_path = '/mnt/volumes/ss-sai-bd-ga/yanggaobin/code/MiMo-Audio-Tokenizer/mimo_audio_tokenizer/train_dataset/librispeech/text'
    dataset = AudioTextDataset(
                config=mimo_tokenizer.config,
                wav_scp_path=wav_scp_path,
                text_path=text_path,
                tokenizer=tokenizer,
                max_mel_length=600,
                max_text_length=100,
                sample_rate=16000
            )
    print(f"✓ 数据集初始化成功，共 {len(dataset)} 个样本")
    sample = dataset[0]
    print(f"音频ID: {sample['audio_id']}")
    print(f"音频特征长度: {sample['audio_features_lens']}")
    print(f"输入ID形状: {sample['input_ids'].shape}")
    print(f"注意力掩码形状: {sample['text_attention_mask'].shape} 长度{sum(sample['text_attention_mask'])}")
    # print(f"标签形状: {sample['labels'].shape}")
    
    # 解码文本
    input_text = tokenizer.decode(sample['input_ids'], skip_special_tokens=True)
    print(f"输入文本: {input_text}")
    
    # 检查标签是否与输入相同
    labels_match = torch.equal(sample['input_ids'], sample['labels'])
    print(f"标签与输入是否匹配: {labels_match}")

    sample_info = dataset.get_sample_info(0)
    print(f"样本0信息: {sample_info}")