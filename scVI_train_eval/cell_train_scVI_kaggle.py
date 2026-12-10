"""
Train a diffusion model on images.
wandb saves it as the argument passes in --model_name
"""

import argparse
import os
import sys
import torch
import time
import wandb
import numpy as np
import random

from guided_diffusion import dist_util, logger
# from guided_diffusion.cell_datasets import load_data
# from guided_diffusion.cell_datasets_WOT import load_data
# from guided_diffusion.cell_datasets_sapiens import load_data
from guided_diffusion.cell_datasets_muris_scVI import load_data
from guided_diffusion.resample import create_named_schedule_sampler
from guided_diffusion.script_util import (
    model_and_diffusion_defaults,
    create_model_and_diffusion,
    args_to_dict,
    add_dict_to_argparser,
)
from guided_diffusion.train_util import TrainLoop

def main():
    setup_seed(1234)
    args = create_argparser().parse_args()

    wandb.init(
        project="scDiffusion",
        name=f"{args.model_name}-diffusion-training",
        config=vars(args),
    )

    dist_util.setup_dist()
    #logger.configure(dir='output/logs/'+args.model_name)  # log file
    # Kaggle Adaptation
    os.makedirs(args.save_dir, exist_ok=True)
    log_dir = os.path.join(os.path.dirname(args.save_dir), "logs", args.model_name)
    os.makedirs(log_dir, exist_ok=True)
    logger.configure(dir=log_dir)

    logger.log("creating model and diffusion...")
    model, diffusion = create_model_and_diffusion(
        **args_to_dict(args, model_and_diffusion_defaults().keys())
    )
    model.to(dist_util.dev())
    schedule_sampler = create_named_schedule_sampler(args.schedule_sampler, diffusion)

    logger.log("creating scVI data loader...")
    
    diffusion_device = dist_util.dev()

    # Let scVI select a GPU automatically.
    # This avoids Lightning interpreting 0 as "zero devices."
    scvi_device = "auto"

    logger.log(f"diffusion device: {diffusion_device}")
    logger.log(f"scVI device selection: {scvi_device}")

    data = load_data(
        scvi_model_dir=args.scvi_model_dir,
        batch_size=args.batch_size,
        hidden_dim=args.scvi_latent_dim,
        device=scvi_device,
    )

    logger.log("training...")
    TrainLoop(
        model=model,
        diffusion=diffusion,
        data=data,
        batch_size=args.batch_size,
        microbatch=args.microbatch,
        lr=args.lr,
        ema_rate=args.ema_rate,
        log_interval=args.log_interval,
        save_interval=args.save_interval,
        resume_checkpoint=args.resume_checkpoint,
        use_fp16=args.use_fp16,
        fp16_scale_growth=args.fp16_scale_growth,
        schedule_sampler=schedule_sampler,
        weight_decay=args.weight_decay,
        lr_anneal_steps=args.lr_anneal_steps,
        model_name=args.model_name,
        save_dir=args.save_dir,
        max_minutes=args.max_minutes,
        max_steps = args.max_steps
    ).run_loop()


def create_argparser():
    defaults = dict(
        scvi_model_dir="/kaggle/working/scdiffusion/output/tabula_muris_scvi_29663",
        scvi_latent_dim = 128,
        schedule_sampler="uniform",
        lr=1e-4,
        weight_decay=0.0001,
        lr_anneal_steps=500000,
        batch_size=128,
        microbatch=-1,  # -1 disables microbatches
        ema_rate="0.9999",  # comma-separated list of EMA values
        log_interval=100,
        save_interval=200000,
        resume_checkpoint="",
        use_fp16=False,
        fp16_scale_growth=1e-3,
        model_name="muris_scvi_diffusion",
        save_dir='/kaggle/working/scdiffusion/output/diffusion_checkpoint',
        max_minutes=60,
        max_steps =139598
    )
    defaults.update(model_and_diffusion_defaults())
    parser = argparse.ArgumentParser()
    add_dict_to_argparser(parser, defaults)
    return parser


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

if __name__ == "__main__":
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start_time = time.perf_counter()

    print("Python executable:", sys.executable)
    print("PyTorch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
    print("CUDA device count:", torch.cuda.device_count())

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    main()
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        
    elapsed_seconds = time.perf_counter() - start_time

    num_gpus = torch.cuda.device_count()
    total_gpu_hours = (elapsed_seconds / 3600) * num_gpus

    print(f"Total GPU Hours across {num_gpus} GPU(s): {total_gpu_hours:.4f}")