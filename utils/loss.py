import torch
import torchaudio
import matplotlib.pylab as plt
from utils.utils import mel_spectrogram
import torch
from torch import nn
import torchaudio
import torch.nn.functional as F

# 全局缓存字典
mel_basis = {}
hann_window = {}

def plot_spectrogram(spectrogram):
    fig, ax = plt.subplots(figsize=(10, 2))
    im = ax.imshow(spectrogram, aspect="auto", origin="lower",
                   interpolation='none')
    plt.colorbar(im, ax=ax)

    fig.canvas.draw()
    plt.close()

    return fig

def recon_loss(x, x_hat):
    length = min(x.size(-1), x_hat.size(-1))
    return torch.nn.functional.l1_loss(x[:, :, :length], x_hat[:, :, :length])


def dynamic_range_compression_torch(x, C=1, clip_val=1e-5):
    return torch.log(torch.clamp(x, min=clip_val) * C)


def spectral_normalize_torch(magnitudes):
    output = dynamic_range_compression_torch(magnitudes)
    return output

def mel_spectrogram2(y, n_fft, num_mels, sample_rate, hop_size, win_size, fmin, fmax, center=False):

    global mel_basis, hann_window
    if fmax not in mel_basis:
        mel_transform = torchaudio.transforms.MelScale(n_mels=num_mels, sample_rate=sample_rate, n_stft=n_fft//2+1, f_min=fmin, f_max=fmax, norm='slaney', mel_scale="htk")
        mel_basis[str(fmax)+'_'+str(y.device)] = mel_transform.fb.float().T.to(y.device)
        hann_window[str(y.device)] = torch.hann_window(win_size).to(y.device)

    y = torch.nn.functional.pad(y.unsqueeze(1), (int((n_fft-hop_size)/2), int((n_fft-hop_size)/2)), mode='reflect')
    y = y.squeeze(1)

    spec = torch.stft(y, n_fft, hop_length=hop_size, win_length=win_size, window=hann_window[str(y.device)],
                      center=center, pad_mode='reflect', normalized=False, onesided=True, return_complex=True)
    spec = torch.abs(spec) + 1e-9
    spec = torch.matmul(mel_basis[str(fmax)+'_'+str(y.device)], spec)
    spec = spectral_normalize_torch(spec)

    return spec

def mel_loss(x, x_hat, **kwargs):
    x_mel = mel_spectrogram2(x.squeeze(1), **kwargs)
    x_hat_mel = mel_spectrogram2(x_hat.squeeze(1), **kwargs)
    length = min(x_mel.size(2), x_hat_mel.size(2))
    return torch.nn.functional.l1_loss(x_mel[:, :, :length], x_hat_mel[:, :, :length])

def feature_loss(fmap_r, fmap_g):
    loss = 0
    for dr, dg in zip(fmap_r, fmap_g):
        for rl, gl in zip(dr, dg):
            loss += torch.mean(torch.abs(rl - gl))

    return loss*2


def discriminator_loss(disc_real_outputs, disc_generated_outputs):
    loss = 0
    for dr, dg in zip(disc_real_outputs, disc_generated_outputs):
        r_loss = torch.mean((1 - dr) ** 2)
        g_loss = torch.mean(dg ** 2)
        loss += (r_loss + g_loss)

    return loss


def adversarial_loss(disc_outputs):
    loss = 0
    for dg in disc_outputs:
        l = torch.mean((1 - dg) ** 2)
        loss += l

    return loss


def d_axis_distill_loss(feature, target_feature):
    n = min(feature.size(1), target_feature.size(1))
    distill_loss = - torch.log(torch.sigmoid(torch.nn.functional.cosine_similarity(feature[:, :n], target_feature[:, :n], axis=1))).mean()
    return distill_loss

def t_axis_distill_loss(feature, target_feature, lambda_sim=1):
    n = min(feature.size(1), target_feature.size(1))
    l1_loss = torch.functional.l1_loss(feature[:, :n], target_feature[:, :n], reduction='mean')
    sim_loss = - torch.log(torch.sigmoid(torch.nn.functional.cosine_similarity(feature[:, :n], target_feature[:, :n], axis=-1))).mean()
    distill_loss = l1_loss + lambda_sim * sim_loss
    return distill_loss 


class MultiScaleMelLoss(nn.Module):
    
    def __init__(self, sampling_rate=16000, nfft=1024, fmin=0, fmax=8000, scales=[5, 6, 7]):
        super().__init__()
        self.sampling_rate = sampling_rate
        self.scales = scales
        self.mel_transforms = nn.ModuleDict()
        for scale in scales:
            n_bins = 2 ** scale
            window_size = 15 * 2 ** (scale - 1)
            hop_length = 15 * 2 ** (scale - 2)
            
            window_size = min(window_size, nfft)
            hop_length = max(hop_length, 1)
            
            mel_transform = torchaudio.transforms.MelSpectrogram(
                sample_rate=sampling_rate,
                n_fft=nfft, 
                hop_length=hop_length,
                win_length=window_size,
                f_min=fmin,
                f_max=fmax,
                n_mels=n_bins,
                power=1.0,
                center=True,
                normalized=True
            )
            self.mel_transforms[str(scale)] = mel_transform
        
        print(f"Initialized MultiScaleMelLoss with scales: {scales}")
        for scale in scales:
            transform = self.mel_transforms[str(scale)]
            print(f"Scale {scale}: n_mels={transform.n_mels}, win_length={transform.win_length}, "
                  f"hop_length={transform.hop_length}")
    
    def forward(self, original_wav, reconstructed_wav):
        """
        计算多尺度mel损失
        
        Args:
            original_wav: 原始音频 [batch_size, audio_len]
            reconstructed_wav: 重建音频 [batch_size, audio_len]
            
        Returns:
            total_loss: 多尺度L1损失之和
        """
        total_loss = 0.0
        
        for scale in self.scales:
            transform = self.mel_transforms[str(scale)]
            
            mel_original = transform(original_wav)
            mel_recon = transform(reconstructed_wav)
            
            mel_original = torch.log(torch.clip(mel_original, min=1e-7))
            mel_recon = torch.log(torch.clip(mel_recon, min=1e-7))
            
            scale_loss = F.l1_loss(mel_recon, mel_original)
            total_loss += scale_loss
        
        return total_loss
    

def multi_scale_mel_spectrogram(y, scale, sampling_rate=24000, nfft=1024, fmin=0, fmax=8000, center=False):
    """
    多尺度mel频谱计算
    
    Args:
        y: 输入音频 [batch_size, audio_len]
        scale: 尺度参数，决定mel频带数和窗长
        sampling_rate: 采样率
        nfft: FFT点数
        fmin: 最小频率
        fmax: 最大频率
        
    Returns:
        mel_spectrogram: 多尺度mel频谱 [B, D, T]
    """
    global mel_basis, hann_window
    # 根据scale计算参数
    n_bins = 2 ** scale
    win_size = 15 * 2 ** (scale - 1)
    hop_size = 15 * 2 ** (scale - 2)

    
    # 生成mel滤波器组
    mel_key = f'{fmax}_{scale}_{y.device}'
    if mel_key not in mel_basis:
        mel_transform = torchaudio.transforms.MelScale(
            n_mels=n_bins, 
            sample_rate=sampling_rate, 
            n_stft=nfft//2+1, 
            f_min=fmin, 
            f_max=fmax, 
            norm='slaney', 
            mel_scale="htk"
        )
        mel_basis[mel_key] = mel_transform.fb.float().T.to(y.device)
    
    win_key = f'{win_size}_{y.device}'
    if win_key not in hann_window:
        hann_window[win_key] = torch.hann_window(win_size).to(y.device)
    
    y = torch.nn.functional.pad(
        y.unsqueeze(1), 
        (int((nfft-hop_size)/2), int((nfft-hop_size)/2)), 
        mode='reflect'
    )
    y = y.squeeze(1)
    
    spec = torch.stft(
        y, nfft, 
        hop_length=hop_size, 
        win_length=win_size, 
        window=hann_window[win_key],
        center=center, 
        pad_mode='reflect', 
        normalized=False, 
        onesided=True, 
        return_complex=True
    )
    
    # 计算mel频谱并归一化
    spec = torch.abs(spec) + 1e-9
    spec = torch.matmul(mel_basis[mel_key], spec)
    spec = torch.log(torch.clamp(spec, min=1e-6))
    
    return spec

def multi_scale_mel_loss(original_wav, reconstructed_wav, wav_length=None, scales=[5, 6, 7], hop_size=480, **kwargs):
    """
    多尺度mel损失函数
    
    Args:
        original_wav: 原始音频 [batch_size, audio_len]
        reconstructed_wav: 重建音频 [batch_size, audio_len]
        scales: 尺度列表，每个scale对应不同的频带数和时频分辨率
        **kwargs: 其他参数传递给multi_scale_mel_spectrogram
        
    Returns:
        total_loss: 多尺度L1损失之和
    """
    assert original_wav.shape != reconstructed_wav

    total_loss = 0.0
    batch_size = original_wav.shape[0]

    if wav_length == None:
        wav_length = torch.tensor([original_wav.shape[1] for i in range(original_wav.shape[0])]).to(original_wav.device)

    for scale in scales:
        mel_original = multi_scale_mel_spectrogram(original_wav, scale, **kwargs)
        mel_recon = multi_scale_mel_spectrogram(reconstructed_wav.squeeze(1), scale, **kwargs)
        
        with torch.no_grad():
            hop_size = 15 * 2 ** (scale - 2)
            mel_frames = (wav_length + hop_size - 1) // hop_size # center=False
            max_mel_frames = mel_original.shape[-1]
            mask = torch.arange(max_mel_frames, device=original_wav.device).expand(batch_size, -1)
            mask = mask < mel_frames.unsqueeze(1)
            mask = mask.unsqueeze(1)  # [batch_size, 1, max_mel_frames]

        masked_original = mel_original * mask
        masked_recon = mel_recon * mask

        valid_elements = mask.sum() * mel_original.shape[1]
        scale_loss = F.l1_loss(masked_recon, masked_original, reduction='sum') / valid_elements
        total_loss += scale_loss
        
    
    return total_loss

def multi_scale_mel_loss2(original_wav, reconstructed_wav, wav_length=None, scales=[5, 6, 7], **kwargs):
    """
    多尺度mel损失函数
    
    Args:
        original_wav: 原始音频 [batch_size, audio_len]
        reconstructed_wav: 重建音频 [batch_size, audio_len]
        scales: 尺度列表，每个scale对应不同的频带数和时频分辨率
        **kwargs: 其他参数传递给multi_scale_mel_spectrogram
        
    Returns:
        total_loss: 多尺度L1损失之和
    """
    assert original_wav.shape != reconstructed_wav and wav_length != None

    total_loss = 0.0

    if wav_length != None:
        original_wav = original_wav[..., : max(wav_length)]
    for scale in scales:
        scale_loss = 0.0
        mel_nums = 0
        for i in range(original_wav.shape[0]):
            mel_original = multi_scale_mel_spectrogram(original_wav[i][:wav_length[i]][None], scale, **kwargs)
            mel_recon = multi_scale_mel_spectrogram(reconstructed_wav[i], scale, **kwargs)
            scale_loss += F.l1_loss(mel_original, mel_recon, reduction='sum')
            mel_nums += mel_recon.numel()
        total_loss += scale_loss / mel_nums
    
    return total_loss