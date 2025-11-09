from pathlib import Path
import re
import os
import json
import argparse

import time
from functools import partial

import torch
import torch.distributed as dist
from torch import nn
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from accelerate import Accelerator

from utils.optimizer import get_linear_schedule_with_warmup
from utils.loss import *
from data.dataset import  AudioTextDataset
from model.mimo_audio_tokenizer import MiMoAudioTokenizer, MiMoAudioTokenizerConfig
from model.model import AudioTextQwen, MimoLLMModel
from transformers import Qwen2Tokenizer


def checkpoint_num_steps(checkpoint_path):
    results = re.findall(r'\d+', str(checkpoint_path))
    return int(results[-1]) if results else 0

def setup_training_environment(cfg, accelerator):

    if accelerator.is_main_process:
        results_folder = Path(cfg['results_folder'])
        results_folder.mkdir(parents=True, exist_ok=True)

        with open(results_folder / 'config.json', 'w') as f:
            json.dump(cfg, f, ensure_ascii=False, indent=4)
    else:
        results_folder = Path(cfg['results_folder'])
    
    writer = SummaryWriter(results_folder / 'logs') if accelerator.is_main_process else None
    
    return writer, results_folder

def prepare_data(cfg, model, text_tokenizer, accelerator):
    train_ds = AudioTextDataset(
        config=model.generator.config,
        wav_scp_path=cfg.get('train_wav_scp_path'),
        text_path=cfg.get('train_text_path'),
        tokenizer=text_tokenizer,
        max_mel_length=cfg.get('max_mel_length'),
        max_text_length=cfg.get('max_text_length'),
        sample_rate=model.generator.config.sampling_rate
    )
    
    valid_ds = AudioTextDataset(
        config=model.generator.config,
        wav_scp_path=cfg.get('dev_wav_scp_path'),
        sample_rate=model.generator.config.sampling_rate,
        is_val=True
    )
    
    train_dl = DataLoader(
        train_ds,
        batch_size=cfg['batch_size'],
        shuffle=False, 
        num_workers=cfg.get('num_workers', 0),
        pin_memory=True,
        drop_last=True,
        sampler=DistributedSampler(train_ds, shuffle=True) if accelerator.num_processes > 1 else None
    )
    
    valid_dl = DataLoader(
        valid_ds,
        batch_size=1,
        shuffle=False,
        num_workers=cfg.get('num_workers', 0),
        pin_memory=True,
        drop_last=False
    )
    
    if accelerator.is_main_process:
        print(f'Training with {len(train_ds)} samples')
    
    return train_dl, valid_dl

def setup_loss_functions(cfg):
    return {
        'a2t_loss_lambda': cfg['a2t_loss_lambda'],
        'commitment_loss_lambda': cfg['commitment_loss_lambda'],
        'recon_loss_lambda': cfg['recon_loss_lambda'],
    }

def setup_optimizer_and_scheduler(cfg, model, train_dl):
    num_training_steps = cfg.get('total_steps', 
                                cfg['epochs'] * len(train_dl) // cfg.get('gradient_accumulation_steps', 1))
    warmup_steps = cfg.get('warmup_steps', int(0.01 * num_training_steps))
    
    param_groups = []
    
    generator_params = {
        'params': model.generator.parameters(),
        'lr': cfg.get('generator_learning_rate', cfg['learning_rate']), 
        'weight_decay': cfg.get('generator_wd', cfg.get('wd', 0.01)),
        'name': 'generator'
    }
    param_groups.append(generator_params)
    
    llm_params = {
        'params': model.llm.parameters(),
        'lr': cfg.get('llm_learning_rate', cfg['learning_rate']), 
        'weight_decay': cfg.get('llm_wd', cfg.get('wd', 0.01)),
        'name': 'llm'
    }
    param_groups.append(llm_params)

    optimizer = torch.optim.AdamW(
        param_groups,
        betas=cfg.get('betas', [0.9, 0.999]),
        eps=1e-8,
        amsgrad=cfg.get('amsgrad', False)
    )
    
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=num_training_steps
    )
    
    return optimizer, scheduler



def save_checkpoint(accelerator, best_dev_mel_loss, results_folder, steps, current_dev_loss, num_ckpt_keep):
    if current_dev_loss < best_dev_mel_loss:
        best_dev_mel_loss = current_dev_loss
        config = model.generator.config

        if accelerator.is_main_process:
            best_loss_file = results_folder / "best_loss.txt"
            with open(best_loss_file, 'w') as f:
                f.write(f"{best_dev_mel_loss:.6f}")
            torch.save(
                model.generator.state_dict(), 
                results_folder / 'MimoTokenizer_best_dev.pt'
            )

        config.save_pretrained(results_folder)
        model.llm.save_pretrained(results_folder / 'llm_best_dev')
        checkpoint_dir = results_folder / f"best_dev"
        accelerator.save_state(checkpoint_dir)
        accelerator.print(f"Best models saved at step {steps}")

    checkpoint_dir = results_folder / f"checkpoint-{steps}"
    accelerator.save_state(checkpoint_dir) 
    
    if accelerator.is_main_process:
        ckpts = sorted(results_folder.glob('checkpoint-*'))
        if len(ckpts) >= num_ckpt_keep:
            for c in ckpts[:-num_ckpt_keep]:
                import shutil
                shutil.rmtree(c)
    
    return best_dev_mel_loss

def load_checkpoint(accelerator, results_folder):
    ckpts = sorted(results_folder.glob('checkpoint-*'))
    if not ckpts:
        return 0, float('inf')  
    
    checkpoint_path = ckpts[-1]
    accelerator.load_state(str(checkpoint_path))
    
    steps = checkpoint_num_steps(checkpoint_path)
    
    best_dev_mel_loss = float('inf')
    loss_file = checkpoint_path / "best_loss.txt"
    if loss_file.exists():
        with open(loss_file, 'r') as f:
            best_dev_mel_loss = float(f.read().strip())
    
    return steps, best_dev_mel_loss

def train_step(model, batch, loss_configs, optimizer, scheduler, accelerator):
    x, fbank, fbank_lens, text_input_ids, text_attention_mask = batch
    
    with accelerator.accumulate(model):
        if fbank_lens.dim() > 1:
            fbank_lens = fbank_lens.squeeze(1)
        recon_wav, wav_length, codes, codes_lens, loss_q, quantized, loss_a2t = model(fbank, fbank_lens, text_input_ids, text_attention_mask)

        loss_recon = multi_scale_mel_loss2(
            x, recon_wav, wav_length, 
            scales=[5, 6, 7], 
            sampling_rate=model.generator.config.sampling_rate, 
            nfft=model.generator.config.nfft, 
            fmin=model.generator.config.fmin, 
            fmax=model.generator.config.fmax
        )
        
        lambda_a2t = loss_configs.get('a2t_loss_lambda', 10.0)
        lambda_recon = loss_configs.get('recon_loss_lambda', 1.0)
        lambda_commit = loss_configs.get('commitment_loss_lambda', 1.0)
        
        total_loss = (lambda_a2t * loss_a2t + 
                     lambda_recon * loss_recon + 
                     lambda_commit * loss_q)
        
        optimizer.zero_grad()
        accelerator.backward(total_loss)

        optimizer.step()
        scheduler.step()
    
    losses = {
        'total_loss': total_loss.item(),
        'a2t_loss': loss_a2t.item(),
        'recon_loss': loss_recon.item(),
        'commit_loss': loss_q.item(),
    }
    
    return losses

def validate(model, valid_dl, showpiece_num, sample_rate, writer, steps, plot_gt_once, accelerator):
    total_mel_error = torch.tensor(0.0, device=accelerator.device)
    num_samples = torch.tensor(0, device=accelerator.device)
    
    model.eval()
    with torch.no_grad():
        for i, batch in enumerate(tqdm(valid_dl, desc="Validating")):

            batch = [t.to(accelerator.device) for t in batch]
            x, fbank, fbank_lens = batch[0], batch[1], batch[2].squeeze(1)
            
            recon_wav, wav_length, _, _, _, _ = model(fbank, fbank_lens)
            
            mel_error = multi_scale_mel_loss2(
                x, recon_wav, wav_length, 
                scales=[5, 6, 7], 
                sampling_rate=model.generator.config.sampling_rate, 
                nfft=model.generator.config.nfft, 
                fmin=model.generator.config.fmin, 
                fmax=model.generator.config.fmax
            )
            
            total_mel_error += mel_error.item()
            num_samples += x.size(0)
            
            if accelerator.is_main_process:
                if i < showpiece_num and writer is not None:
                    if not plot_gt_once:
                        writer.add_audio(f'groundtruth/x_{i}', x[0].cpu(), steps, sample_rate=sample_rate)
                        x_spec = multi_scale_mel_spectrogram(x, 6)
                        writer.add_figure(f'groundtruth/x_spec_{i}', plot_spectrogram(x_spec[0].cpu().numpy()), steps)
                    
                    writer.add_audio(f'generate/recon_wav_{i}', recon_wav[0].cpu(), steps, sample_rate=sample_rate)
                    recon_wav_spec = multi_scale_mel_spectrogram(recon_wav.squeeze(1), 6)
                    writer.add_figure(f'generate/recon_wav_spec_{i}', plot_spectrogram(recon_wav_spec[0].cpu().numpy()), steps)

    
    total_mel_error = accelerator.gather(total_mel_error.unsqueeze(0)).sum()
    num_samples = accelerator.gather(num_samples.unsqueeze(0)).sum()
    avg_mel_error = total_mel_error / num_samples
    plot_gt_once = True 
    
    model.train()
    return avg_mel_error.item(), plot_gt_once

def train_speech_tokenizer(model, text_tokenizer, cfg, start_from_checkpoint=False):

    accelerator = Accelerator()
    print(accelerator.deepspeed_plugin)

    writer, results_folder = setup_training_environment(cfg, accelerator)
    
    train_dl, valid_dl = prepare_data(cfg, model, text_tokenizer, accelerator)
    
    loss_configs = setup_loss_functions(cfg)
    
    optimizer, scheduler = setup_optimizer_and_scheduler(cfg, model, train_dl)
    
    model, optimizer, train_dl, valid_dl, scheduler = accelerator.prepare(
        model, optimizer, train_dl, valid_dl, scheduler
    )
    
    start_epoch = 0
    steps = 0
    best_dev_mel_loss = float('inf')
    plot_gt_once = False
    
    if start_from_checkpoint:
        steps, best_dev_mel_loss = load_checkpoint(accelerator, results_folder)
        if accelerator.is_main_process:
            print(f"Resumed from step {steps}, best dev mel loss: {best_dev_mel_loss:.3f}, train dataset len is {len(train_dl)}")
        start_epoch = steps // len(train_dl)
        # train_dl = accelerator.skip_first_batches(train_dl, completed_batches_in_current_epoch)

    log_steps = cfg['log_steps']
    save_model_steps = cfg['save_model_steps']
    epochs = cfg['epochs']
    showpiece_num = cfg.get('showpiece_num', 2)
    sample_rate = cfg['sample_rate']
    
    if accelerator.is_main_process:
        print(f"Starting training for {epochs} epochs...")
        print(f"World size: {accelerator.num_processes}")
        print(f"Using DeepSpeed Zero Stage 2 with Accelerate")
    
    model.train()
    
    step_time_accum = 0
    
    for epoch in range(start_epoch, epochs):
        if start_from_checkpoint:
            activate_dataloader = accelerator.skip_first_batches(train_dl, steps % len(train_dl))
            start_from_checkpoint = False
            accelerator.print(f'skip {steps} in train dataloader')
        else:
            activate_dataloader = train_dl

        if accelerator.is_main_process:
            print(f"Epoch {epoch + 1}/{epochs}, {len(activate_dataloader)} batches")
            pbar = tqdm(
                total=len(activate_dataloader), 
                desc=f"Epoch {epoch+1}/{epochs}", 
                position=0,
                leave=True
            )
        else:
            pbar = None
        
        for batch in activate_dataloader:
            start_time = time.time()
            
            losses = train_step(model, batch, loss_configs, optimizer, scheduler, accelerator)
            
            step_time = time.time() - start_time
            step_time_accum += step_time
            steps += 1
            
            if pbar is not None and accelerator.is_main_process:
                pbar.update(1)
                
                generator_lr = optimizer.param_groups[0]['lr']  
                llm_lr = optimizer.param_groups[1]['lr']       
                
                pbar.set_postfix({
                    'Loss': f"{losses['total_loss']:.2f}",
                    'A2T': f"{losses['a2t_loss']:.2f}",
                    'Recon': f"{losses['recon_loss']:.2f}",
                    'Gen_LR': f"{generator_lr:.2e}",
                    'LLM_LR': f"{llm_lr:.2e}",
                })

            if steps % log_steps == 0 and writer is not None and accelerator.is_main_process:
                generator_lr = optimizer.param_groups[0]['lr']
                llm_lr = optimizer.param_groups[1]['lr']       
                log_data = {
                    "loss/total": losses['total_loss'],
                    "loss/a2t": losses['a2t_loss'],
                    "loss/recon": losses['recon_loss'],
                    "loss/commit": losses['commit_loss'],
                    "optim/learning_rate_generator": generator_lr,
                    "optim/learning_rate_llm": llm_lr,
                }
                
                for key, value in log_data.items():
                    writer.add_scalar(key, value, steps)

            if steps % save_model_steps == 0 and steps > 0:

                print("Running validation...")
                avg_mel_error, plot_gt_once = validate(
                    model, valid_dl, showpiece_num, sample_rate, 
                    writer, steps, plot_gt_once, accelerator
                )
                print(f"Step {steps}: Dev Mel Error: {avg_mel_error}")
                
                if accelerator.is_main_process:
                    if writer is not None:
                        writer.add_scalar("dev/mel_error", avg_mel_error, steps)
                    
                best_dev_mel_loss = save_checkpoint(
                    accelerator, best_dev_mel_loss, results_folder, 
                    steps, avg_mel_error, cfg.get('num_ckpt_keep', 5)
                )
    
    if accelerator.is_main_process:
        print("Training completed!")
        if writer is not None:
            writer.close()

# 便捷函数
def continue_training(generator, cfg):
    """继续训练"""
    train_speech_tokenizer(generator, cfg, start_from_checkpoint=True)



if __name__ == '__main__':
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', '-c', type=str, default='config/stage1.json', help='Config file path')
    parser.add_argument('--continue_train', action='store_true', help='Continue to train from checkpoints')
    parser.add_argument('--local_rank', type=int, default=-1, help='Local rank for distributed training')
    args = parser.parse_args()
    
    with open(args.config) as f:
        cfg = json.load(f)
    
    mimo_audio_tokenizer_path = "/mnt/volumes/ss-sai-bd-ga/yanggaobin/code/MiMo-Audio-Tokenizer/mimo_audio_tokenizer/models/XiaomiMiMo__MiMo-Audio-Tokenizer/main"
    config = MiMoAudioTokenizerConfig.from_pretrained(mimo_audio_tokenizer_path)
    print(config)

    #Change config depending on your compute resource
    config.decoder_ffn_dim = 2048
    config.encoder_ffn_dim = 2048
    config.decoder_layers = 16
    config.encoder_layers = 16
    config.num_quantizers = 8
    model_name = cfg.get("model_name")
    generator = MiMoAudioTokenizer(config).bfloat16()
    llm = AudioTextQwen(model_name=model_name).bfloat16()
    text_tokenizer = Qwen2Tokenizer.from_pretrained("Qwen/Qwen2.5-1.5B")

    def count_parameters(model, model_name):
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"{model_name} 参数量:")
        print(f"  参数量 (百万): {total_params / 1e6:.2f}M")
        print()
        
        return total_params, trainable_params
    
    gen_total, gen_trainable = count_parameters(generator, "MiMoAudioTokenizer")
    llm_total, llm_trainable = count_parameters(llm, "AudioTextQwen")
    model = MimoLLMModel(generator, llm)
    train_speech_tokenizer(model, text_tokenizer, cfg, start_from_checkpoint=args.continue_train)

    #accelerate launch --config_file config/acclerate/accelerate_config_zero2.yaml trainer/trainer_stage1.py  -c config/stage1.json
    