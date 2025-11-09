from pathlib import Path
import re
import json
import time
import itertools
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
from accelerate.utils import set_seed

from data.dataset import get_dataloader, AudioDataset
from utils.optimizer import get_cosine_schedule_with_warmup
from utils.loss import *

from model.discriminators import MultiPeriodDiscriminator, MultiScaleDiscriminator, MultiScaleSTFTDiscriminator
from utils.utils import load_checkpoint
from model.mimo_audio_tokenizer import MiMoAudioTokenizer, MiMoAudioTokenizerConfig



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

def prepare_data(cfg, generator, accelerator):
    train_ds = AudioDataset(
        config=generator.config,
        wav_scp_path=cfg.get('train_wav_scp_path'),
        max_wav_length=cfg.get('max_wav_length'),
        sample_rate=generator.sampling_rate ,
        is_val=False # no need text
    )
    
    valid_ds = AudioDataset(
        config=generator.config,
        wav_scp_path=cfg.get('dev_wav_scp_path'),
        sample_rate=generator.sampling_rate,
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
        'recon_loss_lambda': cfg.get('recon_loss_lambda', 1.0),
        'fm_loss_lambda': cfg.get('fm_loss_lambda', 2.0),
        'adv_loss_lambda': cfg.get('adv_loss_lambda', 1.0),
    }

def setup_optimizer_and_scheduler(cfg, generator, discriminators, train_dl):
    num_training_steps = cfg.get('total_steps', 
                                cfg['epochs'] * len(train_dl) // cfg.get('gradient_accumulation_steps', 1))
    warmup_steps = cfg.get('warmup_steps', int(0.1 * num_training_steps))
    
    generator_optimizer = torch.optim.AdamW(
        generator.parameters(),
        lr=cfg.get('generator_learning_rate', cfg['learning_rate']),
        betas=cfg.get('betas', [0.9, 0.999]),
        eps=1e-8,
        weight_decay=cfg.get('wd', 0.0)
    )

    discriminator_optimizers = {}
    for name, disc in discriminators.items():
        discriminator_optimizers[name] = torch.optim.AdamW(
            disc.parameters(),
            lr=cfg.get('discriminator_lr', cfg['learning_rate']),
            betas=cfg.get('betas', [0.9, 0.999]),
            eps=1e-8,
            weight_decay=cfg.get('wd', 0.0)
        )

    generator_scheduler = get_cosine_schedule_with_warmup(
        generator_optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=num_training_steps
    )

    discriminator_schedulers = {}
    for name, disc_optimizer in discriminator_optimizers.items():
        discriminator_schedulers[name] = get_cosine_schedule_with_warmup(
            disc_optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=num_training_steps
        )
    

    return (generator_optimizer, discriminator_optimizers, generator_scheduler, discriminator_schedulers)

def save_checkpoint(accelerator, best_dev_mel_loss, results_folder, steps, current_dev_loss, num_ckpt_keep):

    if current_dev_loss < best_dev_mel_loss:
        best_dev_mel_loss = current_dev_loss
        if accelerator.is_main_process:
            best_loss_file = results_folder / "best_loss.txt"
            with open(best_loss_file, 'w') as f:
                f.write(f"{best_dev_mel_loss:.6f}")
            torch.save(
                generator.state_dict(), 
                results_folder / 'MimoTokenizer_stage2_best_dev.pt'
            )

    checkpoint_dir = results_folder / f"checkpoint-{steps}"
    accelerator.save_state(checkpoint_dir)
    
    if accelerator.is_main_process:
        ckpts = sorted(results_folder.glob('checkpoint-*'), 
               key=lambda x: int(x.name.split('-')[1]))
        if len(ckpts) > num_ckpt_keep:
            for c in ckpts[:-num_ckpt_keep]:
                import shutil
                shutil.rmtree(c)
    
    return best_dev_mel_loss



def train_step(generator, discriminators, batch, loss_configs, 
               generator_optimizer, discriminator_optimizers, 
               generator_scheduler, discriminator_schedulers, accelerator):

    x, fbank, fbank_lens = batch
    
    
    # with accelerator.accumulate(discriminators):
    # x = x.to(accelerator.device)
    recon_wav, wav_length, codes, codes_lens, loss_q, quantized = generator(fbank, fbank_lens.squeeze(1))
    
    # recon_wav, loss_q, _ = generator(x.unsqueeze(1))
    
    # D loss
    discriminator_outputs = []
    for disc in discriminators.values():
        disc.to(accelerator.device)
        discriminator_outputs.append(disc(x.unsqueeze(1), recon_wav.float().detach()))
    loss_disc_all = sum(discriminator_loss(*output[:2]) for output in discriminator_outputs)
    for disc_optimizer in discriminator_optimizers.values():
        disc_optimizer.zero_grad()
    loss_disc_all.backward()
    for name in discriminators.keys():
        discriminator_optimizers[name].step()
        discriminator_schedulers[name].step()

    # G loss
    mel_loss_kwargs_list = []
    mel_loss_lambdas = [45, 1, 1]
    mult = 1
    for i in range(len(mel_loss_lambdas)):
        mel_loss_kwargs_list.append({'n_fft': 1024 // mult, 'num_mels':128,'sample_rate': 2400,
                                'hop_size': 240 // mult, 'win_size':1024 // mult, 'fmin':0, 
                            'fmax': None})
        mult = mult * 2
    length = min(x.size(-1), recon_wav.size(-1))
    x = x[..., : length]
    recon_wav = recon_wav[..., : length]

    loss_recon = multi_scale_mel_loss(
        x, recon_wav.squeeze(1), None, 
        scales=[5, 6, 7], 
        sampling_rate=generator.module.sampling_rate, 
        nfft=1024, 
        fmin=0, 
        fmax=8000
    )
    #fix lambda
    loss_wav_recon = torch.tensor(0)

    discriminator_outputs = []
    for disc in discriminators.values():
        disc.to(accelerator.device)
        discriminator_outputs.append(disc(x.unsqueeze(1)[..., :length], recon_wav[..., :length].float()))

    loss_feature = sum(feature_loss(*output[2:]) for output in discriminator_outputs)
    loss_adversarial = sum(adversarial_loss(output[1]) for output in discriminator_outputs)
    lambda_recon = loss_configs.get('recon_loss_lambda', 1.0)
    lambda_fm = loss_configs.get('fm_loss_lambda', 2.0)
    lambda_adv = loss_configs.get('adv_loss_lambda', 1.0)

    loss_recon = lambda_recon * loss_recon
    total_loss = (
        # loss_q + 
        # loss_wav_recon +
        loss_recon +
        lambda_adv * loss_adversarial +
        lambda_fm * loss_feature
    )

    generator_optimizer.zero_grad()
    accelerator.backward(total_loss)
    generator_optimizer.step()
    generator_scheduler.step()
    
    losses = {
        'total_loss': total_loss.item(),
        'recon_loss': loss_recon.item(),
        'adv_loss': loss_adversarial.item(),
        'feature_loss': loss_feature.item(),
        'disc_loss': loss_disc_all.item(),
        'wav_recon_loss': loss_wav_recon.item()
    }
    
    return losses

def validate(generator, valid_dl, showpiece_num, sampling_rate, writer, steps, plot_gt_once, accelerator):
    """验证模型"""
    total_mel_error = torch.tensor(0.0, device=accelerator.device)
    num_samples = torch.tensor(0, device=accelerator.device)
    
    generator.eval()
    with torch.no_grad():
        for i, batch in enumerate(tqdm(valid_dl, desc="Validating", disable=not accelerator.is_main_process)):

            batch = [t.to(accelerator.device) for t in batch]
            x, fbank, fbank_lens = batch[0], batch[1], batch[2]
            
            # recon_wav, _, _ = generator(x.unsqueeze(1))
            recon_wav, wav_length, codes, codes_lens, loss_q, quantized = generator(fbank, fbank_lens.squeeze(1))

            length = min(x.size(-1), recon_wav.size(-1))
            x = x[..., : length]
            recon_wav = recon_wav[..., : length]
            mel_error = multi_scale_mel_loss(
                x, recon_wav.squeeze(1), None, 
                scales=[5, 6, 7], 
                sampling_rate=generator.sampling_rate,
                nfft=1024, 
                fmin=0, 
                fmax=8000
            )
            
            total_mel_error += mel_error
            num_samples += x.size(0)
            
            if accelerator.is_main_process:
                if i < showpiece_num and writer is not None:
                    if not plot_gt_once:
                        writer.add_audio(f'groundtruth/x_{i}', x[0].cpu(), steps, sample_rate=sampling_rate)
                        x_spec = multi_scale_mel_spectrogram(x, 6)
                        writer.add_figure(f'groundtruth/x_spec_{i}', plot_spectrogram(x_spec[0].cpu().numpy()), steps)
                    
                    writer.add_audio(f'generate/recon_wav_{i}', recon_wav[0].cpu(), steps, sample_rate=sampling_rate)
                    recon_wav_spec = multi_scale_mel_spectrogram(recon_wav.squeeze(1), 6)
                    writer.add_figure(f'generate/recon_wav_spec_{i}', plot_spectrogram(recon_wav_spec[0].cpu().numpy()), steps)

    total_mel_error = accelerator.gather(total_mel_error.unsqueeze(0)).sum()
    num_samples = accelerator.gather(num_samples.unsqueeze(0)).sum()
    avg_mel_error = total_mel_error / num_samples
    plot_gt_once = True 
    
    generator.train()
    return avg_mel_error.item(), plot_gt_once

def train_speech_tokenizer(generator, discriminators, cfg, start_from_checkpoint=False):
    
    accelerator = Accelerator()
    
    writer, results_folder = setup_training_environment(cfg, accelerator)
    
    train_dl, valid_dl = prepare_data(cfg, generator, accelerator)
    
    loss_configs = setup_loss_functions(cfg)

    (generator_optimizer, discriminator_optimizers, 
     generator_scheduler, discriminator_schedulers) = setup_optimizer_and_scheduler(
        cfg, generator, discriminators, train_dl
    )
    
    if cfg.get('generator_checkpoint_path', False):
        accelerator.print(f"Resumed from ", cfg['generator_checkpoint_path'])
        ckpt = torch.load(cfg['generator_checkpoint_path'], map_location='cpu')
        # accelerator.load_state(cfg['generator_checkpoint_path'])
        generator.load_state_dict(ckpt)
        
    (generator, 
     generator_optimizer,
     generator_scheduler,
     train_dl, valid_dl) = accelerator.prepare(
        generator, 
        generator_optimizer,
        generator_scheduler,
        train_dl, valid_dl
    )
    
    steps = 0
    best_dev_mel_loss = float('inf')
    plot_gt_once = False
    
    if start_from_checkpoint:
        steps, best_dev_mel_loss = load_checkpoint(accelerator, results_folder)
        accelerator.print(f"Resumed from step {steps}, best dev mel loss: {best_dev_mel_loss:.3f}")

    log_steps = cfg['log_steps']
    save_model_steps = cfg['save_model_steps']
    epochs = cfg['epochs']
    showpiece_num = cfg.get('showpiece_num', 8)
    sample_rate = cfg['sample_rate']
    
    if accelerator.is_main_process:
        accelerator.print(f"Starting training for {epochs} epochs...")
        accelerator.print(f"World size: {accelerator.num_processes}")
        accelerator.print(f"Using Accelerate with mixed precision")
    
    generator.train()
    for disc in discriminators.values():
        disc.train()
    
    step_time_accum = 0
    step_count = 0
    
    for epoch in range(epochs):
        if hasattr(train_dl, 'sampler') and hasattr(train_dl.sampler, 'set_epoch'):
            train_dl.sampler.set_epoch(epoch)
        
        if accelerator.is_main_process:
            accelerator.print(f"Epoch {epoch + 1}/{epochs}, {len(train_dl)} batches")
            pbar = tqdm(
                total=len(train_dl), 
                desc=f"Epoch {epoch+1}/{epochs}", 
                position=0,
                leave=True,
                disable=not accelerator.is_main_process
            )
        else:
            pbar = None
        
        for batch in train_dl:
            start_time = time.time()
            
            losses = train_step(
                generator, discriminators, batch, loss_configs,
                generator_optimizer, discriminator_optimizers,
                generator_scheduler, discriminator_schedulers, accelerator
            )
            
            step_time = time.time() - start_time
            step_time_accum += step_time
            step_count += 1
            steps += 1
            
            if pbar is not None and accelerator.is_main_process:
                pbar.update(1)
                
                generator_lr = generator_scheduler.get_last_lr()[0]
                pbar.set_postfix({
                    'Loss': f"{losses['total_loss']:.3f}",
                    'mel_recon': f"{losses['recon_loss']:.3f}",
                    'wav_recon_loss': f"{losses['wav_recon_loss']:.3f}",
                    'Adv': f"{losses['adv_loss']:.3f}",
                    'disc': f"{losses['disc_loss']:.3f}",
                    'LR': f"{generator_lr:.2e}"
                })

            if steps % log_steps == 0 and writer is not None and accelerator.is_main_process:
                generator_lr = generator_scheduler.get_last_lr()[0]
                first_disc_name = list(discriminator_schedulers.keys())[0]
                discriminator_lr = discriminator_schedulers[first_disc_name].get_last_lr()[0]
                
                log_data = {
                    "loss/total": losses['total_loss'],
                    "loss/recon": losses['recon_loss'],
                    "loss/adv": losses['adv_loss'],
                    "loss/feature": losses['feature_loss'],
                    "loss/disc": losses['disc_loss'],
                    "loss/wav_recon": losses['wav_recon_loss'],

                    "optim/learning_rate_generator": generator_lr,
                    "optim/learning_rate_discriminator": discriminator_lr,
                }
                
                for key, value in log_data.items():
                    writer.add_scalar(key, value, steps)

            if steps % save_model_steps == 0 and steps > 0:
                accelerator.wait_for_everyone()
                
                accelerator.print("Running validation...")
                
                avg_mel_error, plot_gt_once = validate(
                    generator, valid_dl, showpiece_num, sample_rate, 
                    writer, steps, plot_gt_once, accelerator
                )
                

                accelerator.print(f"Step {steps}: Dev Mel Error: {avg_mel_error:.3f}")
                if accelerator.is_main_process:
                    if writer is not None:
                        writer.add_scalar("dev/mel_error", avg_mel_error, steps)
                    
                best_dev_mel_loss = save_checkpoint(
                    accelerator, best_dev_mel_loss, results_folder, 
                    steps, avg_mel_error, cfg.get('num_ckpt_keep', 5)
                )
                
                accelerator.wait_for_everyone()
    
    if accelerator.is_main_process:
        accelerator.print("Training completed!")
        if writer is not None:
            writer.close()

def continue_training(generator, discriminators, cfg):
    train_speech_tokenizer(generator, discriminators, cfg, start_from_checkpoint=True)


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', '-c', type=str, default='/mnt/volumes/ss-sai-bd-ga/yanggaobin/code/MiMo-Audio-Tokenizer/mimo_audio_tokenizer/config/stage2.json', help='Config file path')
    parser.add_argument('--continue_train', action='store_true', help='Continue to train from checkpoints')

    args = parser.parse_args()
    
    with open(args.config) as f:
        cfg = json.load(f)
    
    mimo_audio_tokenizer_path = "/mnt/volumes/ss-sai-bd-ga/yanggaobin/code/MiMo-Audio-Tokenizer/mimo_audio_tokenizer/models/XiaomiMiMo__MiMo-Audio-Tokenizer/main"
    config = MiMoAudioTokenizerConfig.from_pretrained(mimo_audio_tokenizer_path)
    
    config.decoder_ffn_dim = 2048
    config.encoder_ffn_dim = 2048
    config.decoder_layers = 16
    config.encoder_layers = 16
    config.num_quantizers = 8
    
    generator = MiMoAudioTokenizer(config)

    discriminators = {
        'mpd': MultiPeriodDiscriminator(),
        'msd': MultiScaleDiscriminator(), 
        'mstftd': MultiScaleSTFTDiscriminator(32)
    }
    
    train_speech_tokenizer(generator, discriminators, cfg, start_from_checkpoint=args.continue_train)

    #accelerate launch --config_file config/acclerate/accelerate_config_zero2.yaml  trainer/trainer_stage2.py -c config/stage2.json