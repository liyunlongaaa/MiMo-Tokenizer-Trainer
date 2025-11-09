# Copyright 2025 Xiaomi Corporation.
import torch, torchaudio
from torchaudio.transforms import MelSpectrogram
from pathlib import Path
import torch.nn as nn
import os
import math, json
import time
import soundfile as sf

from model.configuration_audio_tokenizer import MiMoAudioTokenizerConfig
from modules.quantizer import ResidualVectorQuantizer
from modules.layer import (
    CausalConvTranspose1d,
    TransformerLayer,
    RotaryEmbedding,
    TransformerVocos,
)
from utils.utils import (
    get_position_ids,
    packing,
    unpacking,
)

from transformers import Qwen2ForCausalLM, Qwen2Config

class AudioEncoder(nn.Module):

    def __init__(self, config: MiMoAudioTokenizerConfig):
        super().__init__()

        config._attn_implementation = 'flash_attention_2'
        assert config.activation_function == 'gelu'
        assert config.position_embedding_type == 'rope'
        assert config.avg_pooler != 1
        assert config.num_quantizers != 0

        self.config = config
        self.max_source_positions = (config.max_audio_seconds * config.sampling_rate //
                                     config.hop_length) // config.stride_size
        self.embed_scale = math.sqrt(config.d_model) if config.scale_embedding else 1.0

        self.skip_layer_idx = config.encoder_skip_layer_id
        self.conv1 = nn.Conv1d(config.n_mels, config.d_model, kernel_size=config.kernel_size, padding=1)
        self.conv2 = nn.Conv1d(config.d_model,
                               config.d_model,
                               kernel_size=config.kernel_size,
                               stride=config.stride_size,
                               padding=1)
        self.position_embedding = RotaryEmbedding(config.rope_theta, config.d_model // config.encoder_attention_heads,
                                                  self.max_source_positions, config.rope_type)

        self.layers = nn.ModuleList([
            TransformerLayer(nn.functional.gelu,
                             config.d_model,
                             config.encoder_attention_heads,
                             config.encoder_ffn_dim,
                             causal=self.config.encoder_causal,
                             ln_type=self.config.ln_type,
                             attn_window_size=self.config.encoder_attn_window_size)
            for _ in range(config.encoder_layers)
        ])
        self.layer_norm = nn.LayerNorm(config.d_model)

        self.down_sample_layer = nn.Sequential(
            nn.Conv1d(config.d_model, config.d_model, config.avg_pooler, config.avg_pooler, bias=False), nn.GELU())
        self.down_sample_norm = nn.LayerNorm(config.d_model)

        self.quantizer = ResidualVectorQuantizer(dimension=self.config.d_model,
                                                 n_q=self.config.num_quantizers,
                                                 bins=self.config.codebook_size,
                                                 threshold_ema_dead_code=self.config.threshold_ema_dead_code)

    def forward(
        self,
        input_features,
        input_lens=None,
        output_length=None,
        n_q=None,
        layers = None,
    ):
        """
        Args:
            input_features (torch.Tensor): Input tensor.
            n_q (int): Number of quantizer used to quantize. Default: All quantizers.
            layers (list): Layer that need to return quantized. Defalt: None.
        Returns:
            QuantizedResult:
                The quantized (or approximately quantized) representation with
                the associated numbert quantizers and layer quantized required to return.
        """
        if output_length is None:
            output_length = self.get_output_length(input_lens)

        hidden_states, output_length = self.get_features(
            input_features=input_features, output_length=output_length)  # (batch_size, max_len, d_model), (batch_size)

        hidden_states = packing(hidden_states, output_length)  # (packed_len, d_model)
        self.quantizer.float()
        quantized, codes, commit_loss, quantized_list = self.quantizer(hidden_states.float(), n_q=n_q, layers=layers)  # (n_q, packed_len)
        codes = codes.transpose(0, 1)  # (packed_len, n_q)
        codes = unpacking(codes, output_length)  # (batch_size, max_len, n_q)

        return quantized, codes, output_length, commit_loss, quantized_list

    @torch.no_grad()
    def get_features(self, input_features, output_length):
        """
        Extract encoder features from input features

        Args:
            input_features: Input mel spectrogram features, shape [batch_size, n_mels, seq_len]
            output_length: Output length, shape [batch_size]

        Returns:
            Tuple[Tensor, Tensor]:
                - hidden_states: Hidden states, shape [batch_size, max_len, d_model]
                - output_length: Updated output length, shape [batch_size]
        """
        input_features = input_features.to(self.conv1.weight)
        inputs_embeds = nn.functional.gelu(self.conv1(input_features))  # (bs, channels, frames)
        inputs_embeds = nn.functional.gelu(self.conv2(inputs_embeds))  # (bs, channels, frames // 2)
        inputs_embeds = inputs_embeds.permute(0, 2, 1)  # (bs, frames, channels // 2)
        hidden_states = inputs_embeds

        position_ids = get_position_ids(output_length).long().to(input_features.device)
        rope_position_embeddings = self.position_embedding(input_features, position_ids)

        hidden_states = packing(hidden_states, output_length)
        skip_connect_hidden_states = 0.0
        for idx, encoder_layer in enumerate(self.layers):
            hidden_states = encoder_layer(hidden_states,
                                          output_length,
                                          rope_position_embeddings=rope_position_embeddings)
            if (self.skip_layer_idx is not None) and idx == self.skip_layer_idx - 1:
                skip_connect_hidden_states = hidden_states.clone()
        hidden_states += skip_connect_hidden_states
        hidden_states = self.layer_norm(hidden_states)
        hidden_states = unpacking(hidden_states, output_length)

        if hidden_states.size(1) % self.config.avg_pooler:
            pad_len = self.config.avg_pooler - hidden_states.size(1) % self.config.avg_pooler
            hidden_states = torch.nn.functional.pad(hidden_states, (0, 0, 0, pad_len), mode='constant', value=0.)
        hidden_states = self.down_sample_layer(hidden_states.transpose(1, 2))
        output_length = output_length // self.config.avg_pooler + (output_length % self.config.avg_pooler != 0).int()
        hidden_states = hidden_states.transpose(1, 2)

        hidden_states = self.down_sample_norm(hidden_states)

        return hidden_states, output_length

    def get_output_length(self, mel_len):
        """
        Calculate output length for a given mel spectrogram length

        Args:
            mel_len: Mel spectrogram length, shape [batch_size] or a single integer

        Returns:
            Tensor or int: Calculated output length, with the same shape as input
        """
        tgt_len = mel_len + 3 - self.config.kernel_size
        return (tgt_len + 2 - self.config.kernel_size) // self.config.stride_size + 1

    @torch.no_grad()
    def encode(
        self,
        input_features,
        input_lens=None,
        output_length=None,
        n_q=None,
    ):
        """
        Encode input features into discrete codes

        Args:
            input_features: Input mel spectrogram features, shape [batch_size, n_mels, seq_len]
            input_lens: Input lengths, shape [batch_size]
            output_length: Optional, output lengths, shape [batch_size], if None calculated from input_lens
            n_q: Optional, number of quantizers, if None uses all quantizers

        Returns:
            Tuple[List[Tensor], Tensor]:
                - total_codes: List of quantized codes, each with shape [batch_size, max_len, num_quantizers]
                - output_length: Output lengths, shape [batch_size]
        """
        if output_length is None:
            output_length = self.get_output_length(input_lens)

        hidden_states, output_length = self.get_features(
            input_features=input_features, output_length=output_length)  # (batch_size, max_len, d_model), (batch_size)

        hidden_states = packing(hidden_states, output_length)  # (packed_len, d_model)
        self.quantizer.float()
        codes = self.quantizer.encode(hidden_states.float(), n_q=n_q)  # (n_q, packed_len)
        codes = codes.transpose(0, 1)  # (packed_len, n_q)
        codes = unpacking(codes, output_length)  # (batch_size, max_len, n_q)

        return codes, output_length

    @torch.no_grad()
    def decode_vq(self, codes, output_length):
        """
        Decode quantized codes into hidden states

        Args:
            codes: List of quantized codes, each with shape [batch_size, max_len, num_quantizers]

        Returns:
            Tensor: Decoded hidden states, shape [batch_size, max_len, d_model]
        """
        codes = packing(codes, output_length)  # (packed_len, n_q)
        codes = codes.transpose(0, 1)  # (n_q, packed_len)
        self.quantizer.float()
        hidden_states = self.quantizer.decode(codes)  # (packed_len, d_model)
        hidden_states = unpacking(hidden_states, output_length)  # (batch_size, max_len, d_model)
        return hidden_states

    @classmethod
    def load_from_pretrained(cls, config, model_path, process=True):
        """
        Load encoder from pretrained model

        Args:
            config: Model configuration
            model_path: Pretrained model path
            process: Whether to process parameter names, defaults to True

        Returns:
            AudioEncoder: Encoder model loaded with pretrained weights
        """
        model = cls(config)
        if model_path.endswith('.safetensors'):
            from safetensors.torch import load_file
            params_total = load_file(model_path)
        else:
            params_total = torch.load(model_path, map_location='cpu')
        params = {}
        for k in params_total.keys():
            if process and 'audio_tokenizer.encoder' in k:
                params[k.replace('audio_tokenizer.encoder.', '')] = params_total[k]
            elif 'encoder' in k:
                params[k.replace('encoder.', '')] = params_total[k]
        model.load_state_dict(params)
        return model

    @classmethod
    def from_pretrained(cls, model_path, process=True):
        config = MiMoAudioTokenizerConfig.from_pretrained(model_path)
        if os.path.isfile(f'{model_path}/model.safetensors'):
            return cls.load_from_pretrained(config, f'{model_path}/model.safetensors', process)
        else:
            return cls.load_from_pretrained(config, f'{model_path}/pytorch_model.bin', process)


class AudioDecoder(nn.Module):

    def __init__(self, config: MiMoAudioTokenizerConfig):
        super().__init__()
        assert config.position_embedding_type == 'rope'
        assert config.avg_pooler != 1

        self.config = config
        self.max_source_positions = self.config.max_audio_seconds * self.config.sampling_rate // self.config.hop_length

        self.dconv1 = CausalConvTranspose1d(
            self.config.d_model,
            self.config.d_model,
            self.config.avg_pooler,
            self.config.avg_pooler,
        )
        self.position_embedding = RotaryEmbedding(config.rope_theta, config.d_model // config.decoder_attention_heads,
                                                  self.max_source_positions, config.rope_type)
        # causal transformer layers
        self.layers = nn.ModuleList([
            TransformerLayer(
                nn.functional.gelu,
                self.config.d_model,
                self.config.decoder_attention_heads,
                self.config.decoder_ffn_dim,
                causal=self.config.decoder_causal,  # causal
                ln_type=self.config.ln_type,
                attn_window_size=self.config.decoder_attn_window_size,
            ) for _ in range(self.config.decoder_layers)
        ])
        self.layer_norm = nn.LayerNorm(self.config.d_model)
        self.dconv2 = CausalConvTranspose1d(self.config.d_model, self.config.n_mels, self.config.decoder_kernel_size,
                                            self.config.decoder_stride_size)
        self.vocoder = TransformerVocos(config)

    def forward(
        self,
        audio_embed,
        input_length,
    ):
        """
        Forward pass of the decoder

        Args:
            audio_embed: Audio embeddings, shape [batch_size, seq_len, d_model]
            input_length: Input lengths, shape [batch_size]

        Returns:
            Tensor: Reconstructed waveform, shape [batch_size, 1, wav_length]
            Tensor: Output lengths, shape [batch_size]
        """
        assert (audio_embed.shape[-1] == self.config.d_model)
        audio_embed = audio_embed.to(self.layer_norm.weight)  # device and type
        audio_embed, output_length = self.dconv1(audio_embed, input_length, output_dim=3)  # (b, l*2, d_model)
        hidden_states = audio_embed

        position_ids = get_position_ids(output_length).long().to(hidden_states.device)
        rope_position_embeddings = self.position_embedding(hidden_states, position_ids)

        hidden_states = packing(hidden_states, output_length)
        for _, encoder_layer in enumerate(self.layers):
            hidden_states = encoder_layer(hidden_states,
                                          output_length,
                                          rope_position_embeddings=rope_position_embeddings)
        hidden_states = self.layer_norm(hidden_states)
        hidden_states = unpacking(hidden_states, output_length)

        coarse_mel, output_length = self.dconv2(hidden_states, output_length, output_dim=3)

        recon_wav, wav_length = self.vocoder(
            x=coarse_mel,  # (B, L, C)
            input_length=output_length)  # (B, 1, L_wav), (B)

        return recon_wav, wav_length

    @classmethod
    def load_from_pretrained(cls, config, model_path, process=True):
        """
        Load decoder from pretrained model

        Args:
            config: Model configuration
            model_path: Pretrained model path
            process: Whether to process parameter names, defaults to True

        Returns:
            AudioDecoder: Decoder model loaded with pretrained weights
        """
        model = cls(config)
        if model_path.endswith('.safetensors'):
            from safetensors.torch import load_file
            params_total = load_file(model_path)
        else:
            params_total = torch.load(model_path, map_location='cpu')
        params = {}
        for k in params_total.keys():
            if process and 'audio_tokenizer.decoder' in k:
                params[k.replace('audio_tokenizer.decoder.', '')] = params_total[k]
            elif 'decoder' in k:
                params[k.replace('decoder.', '')] = params_total[k]
        model.load_state_dict(params)
        return model

    @classmethod
    def from_pretrained(cls, model_path, process=True):
        """
        Load decoder from pretrained model path

        Args:
            model_path: Directory path containing the pretrained model
            process: Whether to process parameter names, defaults to True

        Returns:
            AudioDecoder: Decoder model loaded with pretrained weights
        """
        config = MiMoAudioTokenizerConfig.from_pretrained(model_path)
        if os.path.isfile(f'{model_path}/model.safetensors'):
            return cls.load_from_pretrained(config, f'{model_path}/model.safetensors', process)
        else:
            return cls.load_from_pretrained(config, f'{model_path}/pytorch_model.bin', process)


class MiMoAudioTokenizer(nn.Module):

    def __init__(self, config: MiMoAudioTokenizerConfig):
        super().__init__()
        self.config = config
        self.encoder = AudioEncoder(config=config)
        self.decoder = AudioDecoder(config=config)

    def forward(self, mels, mels_lens, n_q=None, **kwargs):
        '''
        Args:
            x : torch.tensor
                Input wavs. Shape: (batch, channels, timesteps).
            n_q : int, optional
                Number of quantizers in RVQ used to encode. The default is all layers.
        Returns:
            recon_wav : torch.tensor
            Output wavs. Shape: (batch, channels, timesteps).
            codes: List of quantized codes, each with shape [batch_size, max_len, num_quantizers]
            encoder_output_length: Output lengths, shape [batch_size]
            commit_loss : torch.tensor
            Commitment loss from residual vector quantizers.
        '''
        n_q = n_q if n_q else self.config.num_quantizers
        quantized, codes, encoder_output_length, commit_loss, quantized_list = self.encoder(mels, mels_lens, n_q=n_q) 
        recon_wav, wav_length = self.decoder(quantized, encoder_output_length)

        return recon_wav, codes, encoder_output_length, commit_loss

    @torch.no_grad()
    def encode(self, mels, mels_lens, n_q=None, **kwargs):
        """
        Encode mel spectrograms into discrete codes

        Args:
            mels: Mel spectrogram features, shape [batch_size, n_mels, seq_len]
            mels_lens: Input lengths, shape [batch_size]
            n_q: Number of quantizers, if None uses all quantizers

        Returns:
            Tuple[List[Tensor], Tensor]:
                - codes: List of quantized codes, each with shape [batch_size, max_len, num_quantizers]
                - encoder_output_length: Output lengths, shape [batch_size]
            Dict: Timing statistics
                - batch_size: Batch size
                - encode_time: Encode time
        """
        timing_stats = {"batch_size": mels.shape[0]}
        start_time = time.time()
        codes, encoder_output_length = self.encoder.encode(
            mels,
            input_lens=mels_lens,
            n_q=n_q,
        )
        end_time = time.time()
        timing_stats["encode_time"] = end_time - start_time
        return codes, encoder_output_length, timing_stats

    @torch.no_grad()
    def decode(self, codes, codes_lens, **kwargs):
        """
        Decode quantized codes into waveform

        Args:
            codes: List of quantized codes, each with shape [batch_size, max_len, num_quantizers]
            output_lens: Output lengths, shape [batch_size]

        Returns:
            Tensor: Reconstructed waveform, shape [batch_size, 1, wav_length]
            Tensor: Output lengths, shape [batch_size]
            Dict: Timing statistics
                - batch_size: Batch size
                - decode_time: Decode time
        """
        timing_stats = {"batch_size": codes.shape[0]}
        start_time = time.time()
        hidden_states = self.encoder.decode_vq(codes, codes_lens)  # (batch_size, max_len, d_model)
        recon_wav, wav_length = self.decoder(hidden_states, codes_lens)
        end_time = time.time()
        timing_stats["decode_time"] = end_time - start_time
        return recon_wav, wav_length, timing_stats

    @classmethod
    def load_from_pretrained(cls, config, model_path, load_encoder_only=False, process=True):
        """
        Load tokenizer from pretrained model

        Args:
            config: Model configuration
            model_path: Pretrained model path
            load_encoder_only: Whether to load only the encoder part, defaults to False
            process: Whether to process parameter names, defaults to True

        Returns:
            MiMoAudioTokenizer: Tokenizer model loaded with pretrained weights
        """
        model = cls(config)
        from safetensors.torch import load_file
        params_total = load_file(model_path)
        if process:
            params = {}
            for k in params_total.keys():
                if 'audio_tokenizer' in k:
                    if load_encoder_only:
                        if 'encoder' not in k:
                            continue
                        else:
                            params[k.replace('audio_tokenizer.encoder.', '')] = params_total[k]
                    else:
                        params[k.replace('audio_tokenizer.', '')] = params_total[k]
        else:
            params = params_total
        if load_encoder_only:
            model.encoder.load_state_dict(params)
        else:
            model.load_state_dict(params)
        return model

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, process=True, verbose=False):
        """
        Load tokenizer from pretrained model path

        Args:
            pretrained_model_name_or_path: Directory path containing the pretrained model
            process: Whether to process parameter names, defaults to True

        Returns:
            MiMoAudioTokenizer: Tokenizer model loaded with pretrained weights
        """
        config = MiMoAudioTokenizerConfig.from_pretrained(pretrained_model_name_or_path)
        model = cls(config)
        if os.path.isfile(f'{pretrained_model_name_or_path}/model.safetensors'):
            model_path = f'{pretrained_model_name_or_path}/model.safetensors'
            from safetensors.torch import load_file
            params_total = load_file(model_path)
        else:
            model_path = f'{pretrained_model_name_or_path}/pytorch_model.bin'
            params_total = torch.load(model_path, map_location='cpu')
        if process:
            params = {}
            for k in params_total.keys():
                if 'audio_tokenizer' in k:
                    params[k.replace('audio_tokenizer.', '')] = params_total[k]
        else:
            params = params_total

        missing_keys, unexpected_keys = model.load_state_dict(params, strict=False)
        if len(missing_keys) > 0 and verbose:
            print(f"Missing keys: {missing_keys}")
        if len(unexpected_keys) > 0 and verbose:
            print(f"Unexpected keys: {unexpected_keys}")
        return model

    def freeze(self):
        for _, param in self.named_parameters():
            param.requires_grad = False

    @property
    def device(self):
        return next(self.parameters()).device
   
class AudioTextQwen(nn.Module):
    def __init__(self, model_name="Qwen/Qwen2.5-1.5B", audio_feature_dim=1280):
        super().__init__()
        
        self.model_name = model_name
        self.model = Qwen2ForCausalLM.from_pretrained(model_name)
        self.config = self.model.config
        self.hidden_size = self.config.hidden_size
        
        self.audio_projection = nn.Linear(audio_feature_dim, self.hidden_size, bias=True)
        
        self.audio_pos_embedding = nn.Embedding(1000, self.hidden_size)
        
    def forward(self, input_ids, quantized, codes_lens, attention_mask=None, labels=None):
        batch_size = input_ids.shape[0]
        quantized_unpacked = unpacking(quantized, codes_lens)  # [batch, max_audio_len, dim]
        max_audio_len = quantized_unpacked.shape[1]

        quantized_unpacked = quantized_unpacked.to(self.audio_projection.weight.dtype)
        # print(quantized_unpacked.dtype, 'dt')
        audio_embeds = self.audio_projection(quantized_unpacked)  # [batch, max_audio_len, hidden_size]
        
        audio_positions = torch.arange(max_audio_len, device=audio_embeds.device).unsqueeze(0)
        audio_pos_embeds = self.audio_pos_embedding(audio_positions)  # [1, max_audio_len, hidden_size]
        audio_embeds = audio_embeds + audio_pos_embeds
        
        text_embeds = self.model.model.embed_tokens(input_ids)  # [batch, text_seq_len, hidden_size]
        
        combined_embeds = torch.cat([audio_embeds, text_embeds], dim=1)  # [batch, total_seq_len, hidden_size]

        # 创建音频attention mask
        audio_mask = torch.zeros(batch_size, max_audio_len, device=audio_embeds.device)
        for i, seq_len in enumerate(codes_lens):
            audio_mask[i, :seq_len] = 1  # 只有实际长度部分为1
        
        if attention_mask is not None:
            combined_mask = torch.cat([audio_mask, attention_mask], dim=1)
        else:
            combined_mask = None
        
        if labels is not None:
            # 为音频部分填充-100（忽略损失）
            audio_labels_padding = torch.full((batch_size, max_audio_len), -100, device=labels.device)
            combined_labels = torch.cat([audio_labels_padding, labels], dim=1)
        else:
            combined_labels = None

        outputs = self.model(
            inputs_embeds=combined_embeds,
            attention_mask=combined_mask,
            labels=combined_labels,
            return_dict=True
        )
    
        return outputs
    
    def generate(self, quantized, codes_lens, max_length=100, **kwargs):
        """生成文本 - 将右padding转换为左padding"""
        batch_size = codes_lens.shape[0]
        
        # 解包音频特征（当前是右padding）
        quantized_unpacked = unpacking(quantized, codes_lens)  # [batch, max_audio_len, dim] - 右padding
        max_audio_len = quantized_unpacked.shape[1]
        
        # 将右padding转换为左padding
        audio_embeds_list = []
        for i in range(batch_size):
            actual_len = codes_lens[i]
            audio_seq = quantized_unpacked[i]  # [max_audio_len, dim]
            
            # 提取有效部分 - 在右padding中，有效数据在左侧！
            valid_audio = audio_seq[:actual_len] if actual_len > 0 else audio_seq
            # 创建左padding序列（有效数据在右侧）
            if actual_len < max_audio_len:
                padding = torch.zeros(max_audio_len - actual_len, audio_seq.shape[-1], 
                                    device=audio_seq.device)
                left_padded_audio = torch.cat([padding, valid_audio], dim=0)
            else:
                left_padded_audio = valid_audio
            audio_embeds_list.append(left_padded_audio)
        
        audio_embeds_left_pad = torch.stack(audio_embeds_list)  # [batch, max_audio_len, dim]
        
        # 处理音频特征
        audio_embeds = self.audio_projection(audio_embeds_left_pad)
        
        # 音频位置编码
        audio_positions = torch.arange(max_audio_len, device=audio_embeds.device).unsqueeze(0)
        audio_pos_embeds = self.audio_pos_embedding(audio_positions)
        audio_embeds = audio_embeds + audio_pos_embeds
        
        # 创建音频attention mask - left padding方式
        audio_mask = torch.zeros(batch_size, max_audio_len, device=audio_embeds.device)
        for i, seq_len in enumerate(codes_lens):
            if seq_len > 0:
                audio_mask[i, -seq_len:] = 1  # 有效音频在右侧
        
        # 使用模型生成
        outputs = self.model.generate(
            inputs_embeds=audio_embeds,
            attention_mask=audio_mask,
            max_length=max_audio_len + max_length,
            pad_token_id=self.config.pad_token_id,
            eos_token_id=self.config.eos_token_id,
            **kwargs
        )
        
        generated_text_ids = outputs[:, max_audio_len:]
        return generated_text_ids
    
    def save_pretrained(self, save_directory):
        save_path = Path(save_directory)
        save_path.mkdir(parents=True, exist_ok=True)
        
        model_state_dict = self.state_dict()
        torch.save(model_state_dict, save_path / "AudioTextQwen_model.bin")
        
        config_to_save = {
            "model_name": self.model_name,
            "llm_config": self.model.config.to_dict(),
            "audio_feature_dim": self.audio_projection.in_features,
            "hidden_size": self.hidden_size,
        }
        
        with open(save_path / "config.json", "w") as f:
            json.dump(config_to_save, f, indent=2)
        
        print(f"AudioTextQwen model saved to {save_path}")
    
    @classmethod
    def from_pretrained(cls, save_directory):
        """从保存的目录加载模型"""
        save_path = Path(save_directory)
        
        # 加载配置
        with open(save_path / "config.json", "r") as f:
            config = json.load(f)
        
        # 创建模型实例
        model = cls(
            model_name=config["model_name"],
            audio_feature_dim=config["audio_feature_dim"]
        )
        
        # 加载权重
        model_state_dict = torch.load(save_path / "AudioTextQwen_model.bin", map_location="cpu")
        model.load_state_dict(model_state_dict)
        
        print(f"AudioTextQwen model loaded from {save_path}")
        return model


class MimoLLMModel(nn.Module):
    def __init__(self, generator, llm):
        super().__init__()
        self.generator = generator
        self.llm = llm
        
    def forward(self, fbank, fbank_lens, text_input_ids=None, text_attention_mask=None):
        # generator 前向
        recon_wav, wav_length, codes, codes_lens, loss_q, quantized = self.generator(fbank, fbank_lens)
        if not self.training:
            return recon_wav, wav_length, codes, codes_lens, loss_q, quantized
        # llm 前向
        llm_outputs = self.llm(
            input_ids=text_input_ids, 
            quantized=quantized, 
            codes_lens=codes_lens, 
            attention_mask=text_attention_mask, 
            labels=text_input_ids
        )
        loss_a2t = llm_outputs.loss
        
        return recon_wav, wav_length, codes, codes_lens, loss_q, quantized, loss_a2t
    
if __name__ == '__main__':
    # from mimo_audio_tokenizer import MiMoAudioTokenizer

    # mimo_audio_tokenizer_path = "mimo_audio_tokenizer/models/XiaomiMiMo__MiMo-Audio-Tokenizer/main"
    # # 加载完整tokenizer
    # # config = MiMoAudioTokenizerConfig()
    # # tokenizer = MiMoAudioTokenizer(config).cuda().bfloat16()
    # tokenizer = MiMoAudioTokenizer.from_pretrained(mimo_audio_tokenizer_path, process=False, verbose=True).cuda().bfloat16().eval()

    # # 编码解码流程
    # # mels = torch.randn(2, 128, 1000).cuda()
    # # mels_lens = torch.tensor([1000, 1000]).cuda()
    # wav_path = '/mnt/volumes/ss-sai-bd-ga/yanggaobin/code/SpeechTokenizer/raw.wav'
    # mels, mels_lens = preprocess_audio_to_mel(wav_path, tokenizer.config, 'cuda', segment_size=6000)
    # print(mels.shape, mels_lens)

    # '''
    #     有一点bug，末尾会被截一点音，和mimo仓库里面的tokenizer实现有一些不一样，先以那个仓库为准。encoder的get_features函数实现有一些不一样
    # '''
    # # 编码
    # codes, codes_lens, encode_stats = tokenizer.encode(mels[None], mels_lens)
    # print(f"Encoded codes: {codes.shape}")

    # # 解码
    # recon_wav, wav_length, decode_stats = tokenizer.decode(codes, codes_lens)
    # print(f"Decoded audio: {recon_wav.shape}")
    # save_wav('mimo2.wav', recon_wav)

    from transformers import Qwen2Tokenizer
    llm_model_name = "/mnt/models/Qwen__Qwen2.5-1.5B-Instruct/main"
    llm = AudioTextQwen(llm_model_name)
    llm.eval()
    #def forward(self, input_ids, quantized, attention_mask=None, labels=None):
    # 创建随机测试输入
    batch_size = 2
    audio_seq_len1 = 300
    audio_seq_len2 = 400

    text_seq_len = 50
    vocab_size = 151936  # Qwen2.5的词汇表大小

    # 1. 随机音频特征 (mel频谱，80维)
    quantized = torch.randn(audio_seq_len1 + audio_seq_len2, 1280)
    print(f"音频特征形状: {quantized.shape}")

    # 2. 随机文本输入 (在词汇表范围内随机生成)
    input_ids = torch.randint(0, vocab_size, (batch_size, text_seq_len))
    attention_mask = torch.ones(batch_size, text_seq_len, dtype=torch.long)
    labels = input_ids.clone()  # labels与input_ids相同

    with torch.no_grad():
        outputs = llm(
        input_ids=input_ids,
        quantized=quantized,
        codes_lens=torch.tensor([audio_seq_len1, audio_seq_len2]),
        attention_mask=attention_mask,
        labels=labels
    )

    print(f"\n模型输出:")
    print(f"损失: {outputs.loss.item() if outputs.loss is not None else 'N/A'}")
    print(f"Logits形状: {outputs.logits.shape}")