"""
Training script for the neural model
"""
import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from tqdm import tqdm

from model import TransformerModel
from dataset import build_vocab_from_conversations, create_dataset, get_data_statistics
from tinystories_dataset import (
    build_vocab_from_tinystories,
    create_tinystories_dataset,
    get_tinystories_statistics
)
from openhermes_dataset import (
    build_vocab_from_openhermes,
    create_openhermes_dataset,
    get_openhermes_statistics
)
from config import ModelConfig, TrainingConfig
from utils import (
    setup_logging,
    save_checkpoint,
    load_checkpoint,
    save_vocab,
    get_device,
    count_parameters,
    format_number,
    AverageMeter
)


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    epoch: int,
    gradient_accumulation_steps: int = 1
) -> float:
    """Train for one epoch"""
    model.train()
    loss_meter = AverageMeter()
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")
    
    optimizer.zero_grad()
    
    for i, batch in enumerate(pbar):
        input_ids = batch["input_ids"].to(device)
        target_ids = batch["target_ids"].to(device)
        
        # Forward pass
        logits, _ = model(input_ids)
        
        # Reshape for loss computation
        # logits: [batch_size, seq_len, vocab_size]
        # target_ids: [batch_size, seq_len]
        logits = logits.view(-1, logits.size(-1))
        target_ids = target_ids.view(-1)
        
        # Compute loss
        loss = criterion(logits, target_ids)
        
        # Normalize loss for gradient accumulation
        loss = loss / gradient_accumulation_steps
        
        # Backward pass
        loss.backward()
        
        # Update weights if accumulation steps reached
        if (i + 1) % gradient_accumulation_steps == 0:
            # Gradient clipping (tighter clipping for stability)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
            
            optimizer.step()
            optimizer.zero_grad()
        
        # Update metrics (scale back up for logging)
        loss_meter.update(loss.item() * gradient_accumulation_steps, input_ids.size(0))
        pbar.set_postfix({"loss": f"{loss_meter.avg:.4f}"})
    
    # Ensure final step is taken if there are remaining gradients
    # (Optional, but good practice if dataset size isn't divisible by accumulation steps)
    # However, standard practice often drops the last partial accumulation or just steps anyway.
    # For simplicity, we'll leave it as is, or we could force a step here.
    # Let's stick to the standard loop.
    
    return loss_meter.avg


def main():
    parser = argparse.ArgumentParser(description="Train neuro-symbolic chat model")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.0001, help="Learning rate")
    parser.add_argument("--test-mode", action="store_true", help="Run in test mode (1 epoch)")
    parser.add_argument("--dataset", type=str, default="tinystories", 
                        choices=["sample", "tinystories", "openhermes"],
                        help="Dataset to use: 'sample' (built-in), 'tinystories' (pretraining), 'openhermes' (instruction tuning)")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Maximum number of samples to use (useful for testing with Nemotron)")
    parser.add_argument("--max-length", type=int, default=128,
                        help="Maximum sequence length")
    parser.add_argument("--streaming", action="store_true", help="Use streaming for large datasets")
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1, help="Number of steps to accumulate gradients")
    parser.add_argument("--resume-from", type=str, default=None, help="Path to checkpoint to resume from (for two-stage training)")
    parser.add_argument("--early-stopping-patience", type=int, default=3, help="Number of epochs to wait for improvement before stopping")
    parser.add_argument("--use-lr-scheduler", action="store_true", help="Use learning rate scheduler (ReduceLROnPlateau)")
    args = parser.parse_args()
    
    # Setup
    logger = setup_logging()
    device = get_device()
    logger.info(f"Using device: {device}")
    
    # Create directories
    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("data", exist_ok=True)
    
    # Build vocabulary and create dataset based on selected dataset type
    if args.dataset == "tinystories":
        logger.info("Using TinyStories dataset for pretraining")
        logger.info("Building vocabulary from TinyStories dataset...")
        vocab = build_vocab_from_tinystories(
            max_size=30000,
            sample_size=10000
        )
        vocab_path = "data/vocab_tinystories.json"
        save_vocab(vocab, vocab_path)
        logger.info(f"Vocabulary size: {len(vocab)}")
        
        # Create dataset
        logger.info(f"Creating TinyStories dataset (streaming={args.streaming})...")
        dataset = create_tinystories_dataset(
            vocab=vocab,
            split="train",
            max_length=args.max_length,
            max_samples=args.max_samples,
            streaming=args.streaming
        )
        if not args.streaming:
            stats = get_tinystories_statistics(split="train")
            logger.info(f"TinyStories dataset statistics: {stats}")
    
    elif args.dataset == "openhermes":
        logger.info("Using OpenHermes-2.5 dataset for instruction tuning")
        logger.info("Building vocabulary from OpenHermes dataset...")
        vocab = build_vocab_from_openhermes(
            max_size=30000,
            sample_size=10000
        )
        vocab_path = "data/vocab_openhermes.json"
        save_vocab(vocab, vocab_path)
        logger.info(f"Vocabulary size: {len(vocab)}")
        
        # Create dataset
        logger.info(f"Creating OpenHermes dataset (streaming={args.streaming})...")
        dataset = create_openhermes_dataset(
            vocab=vocab,
            split="train",
            max_length=args.max_length,
            max_samples=args.max_samples,
            streaming=args.streaming
        )
        if not args.streaming:
            stats = get_openhermes_statistics(split="train")
            logger.info(f"OpenHermes dataset statistics: {stats}")
    
    else:  # sample dataset
        logger.info("Using sample conversation dataset")
        logger.info("Building vocabulary...")
        vocab = build_vocab_from_conversations()
        vocab_path = "data/vocab.json"
        save_vocab(vocab, vocab_path)
        logger.info(f"Vocabulary size: {len(vocab)}")
        
        # Create dataset
        logger.info("Creating dataset...")
        dataset = create_dataset(vocab, max_length=args.max_length)
        stats = get_data_statistics(dataset)
        logger.info(f"Dataset statistics: {stats}")
    
    # Create dataloader
    # For streaming, shuffle must be False (shuffling is handled by buffer if implemented, or not at all)
    shuffle = not args.streaming
    
    # num_workers must be 0 for streaming datasets (IterableDataset with generators can't be pickled)
    # Also use 0 for Windows compatibility
    num_workers = 0 if (os.name == 'nt' or args.streaming) else 4
    
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=num_workers
    )
    
    # Create model
    logger.info("Creating model...")
    model_config = ModelConfig(vocab_size=len(vocab))
    model = TransformerModel(model_config).to(device)
    
    num_params = count_parameters(model)
    logger.info(f"Model parameters: {format_number(num_params)}")
    
    # Setup training
    criterion = nn.CrossEntropyLoss(ignore_index=vocab["<PAD>"])
    # Add weight decay for regularization
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=0.01)
    
    # Setup learning rate scheduler if requested
    scheduler = None
    if args.use_lr_scheduler:
        scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)
        logger.info("Using ReduceLROnPlateau scheduler (factor=0.5, patience=2)")
    
    # Load checkpoint if resuming
    start_epoch = 1
    if args.resume_from:
        logger.info(f"Loading checkpoint from {args.resume_from}...")
        checkpoint = load_checkpoint(args.resume_from, model, optimizer)
        start_epoch = checkpoint.get('epoch', 0) + 1
        logger.info(f"Resuming from epoch {start_epoch}")
        logger.info(f"Previous loss: {checkpoint.get('loss', 'N/A')}")
    
    # Training loop
    num_epochs = 1 if args.test_mode else args.epochs
    logger.info(f"Starting training for {num_epochs} epochs...")
    
    best_loss = float('inf')
    epochs_without_improvement = 0
    
    for epoch in range(start_epoch, start_epoch + num_epochs):
        avg_loss = train_epoch(
            model, 
            dataloader, 
            optimizer, 
            criterion, 
            device, 
            epoch,
            gradient_accumulation_steps=args.gradient_accumulation_steps
        )
        
        logger.info(f"Epoch {epoch}/{start_epoch + num_epochs - 1} - Loss: {avg_loss:.4f}")
        
        # Update learning rate scheduler if enabled
        if scheduler is not None:
            scheduler.step(avg_loss)
            current_lr = optimizer.param_groups[0]['lr']
            logger.info(f"Current learning rate: {current_lr:.6f}")
        
        # Check for improvement
        if avg_loss < best_loss:
            best_loss = avg_loss
            epochs_without_improvement = 0
            checkpoint_path = "checkpoints/best_model.pt"
            save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                loss=avg_loss,
                path=checkpoint_path,
                metadata={"vocab_size": len(vocab)}
            )
            logger.info(f"Saved best model with loss: {avg_loss:.4f}")
        else:
            epochs_without_improvement += 1
            logger.info(f"No improvement for {epochs_without_improvement} epoch(s)")
            
            # Early stopping check
            if epochs_without_improvement >= args.early_stopping_patience:
                logger.info(f"Early stopping triggered after {epochs_without_improvement} epochs without improvement")
                logger.info(f"Best loss achieved: {best_loss:.4f}")
                break
    
    # Save final model
    final_path = "checkpoints/final_model.pt"
    save_checkpoint(
        model=model,
        optimizer=optimizer,
        epoch=num_epochs,
        loss=avg_loss,
        path=final_path,
        metadata={"vocab_size": len(vocab)}
    )
    
    logger.info("Training completed!")
    logger.info(f"Best loss: {best_loss:.4f}")
    logger.info(f"Model saved to: {final_path}")


if __name__ == "__main__":
    main()
