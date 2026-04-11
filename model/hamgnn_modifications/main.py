"""
/*
 * @Author: Yang Zhong 
 * @Date: 2021-10-12 23:42:11 
 * @Last Modified by: Yang Zhong
 * @Last Modified time: 2021-11-07 19:15:27
 */
 """
import os

# === [Critical fix] NCCL timeout settings - must be set before importing torch ===
# Method 1: Set PyTorch NCCL timeout environment variable (effective in PyTorch 2.0+)
os.environ["TORCH_NCCL_BLOCKING_WAIT"] = "1"
# Method 2: Set the underlying NCCL library timeout (effective on some systems/versions)
os.environ["NCCL_TIMEOUT"] = "5400"  # 90 minutes, in seconds
os.environ["NCCL_ASYNC_ERROR_HANDLING"] = "1"  # Enable async error handling
# Method 3: Set c10d timeout (effective in PyTorch 2.1+)
os.environ["TORCH_DISTRIBUTED_DEBUG"] = "INFO"  # Enable distributed debug info
# =============================================================

import socket
import argparse
from datetime import datetime
import warnings
import yaml
import json
import time as _time

import torch

# #region agent log
_DEBUG_LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".debug_logs")
_RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")  # Use launch time as run ID
def _debug_log(location, message, data=None, hypothesis_id=""):
    try:
        rank = int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", -1)))
        log_entry = {"timestamp": _time.time(), "location": location, "message": message, "data": data or {}, "rank": rank, "hypothesisId": hypothesis_id, "sessionId": "debug-session", "runId": _RUN_ID}
        os.makedirs(_DEBUG_LOG_DIR, exist_ok=True)
        # Write to a separate file per rank to avoid concurrent write conflicts
        log_filename = f"debug_rank{rank}.log" if rank >= 0 else "debug.log"
        log_path = os.path.join(_DEBUG_LOG_DIR, log_filename)
        with open(log_path, "a") as f:
            f.write(json.dumps(log_entry) + "\n")
    except: pass
# #endregion
# import torch.multiprocessing
# # Set sharing strategy to file_system to bypass /dev/shm limitation
# torch.multiprocessing.set_sharing_strategy('file_system')
import torch.nn as nn
import numpy as np
import pytorch_lightning as pl
from pytorch_lightning.loggers import TensorBoardLogger

# === [Modification 1] Import required libraries ===
from datetime import timedelta
from pytorch_lightning.plugins import DDPPlugin 
import torch.distributed as dist
# ===========================

import pprint

from .data.graph_data import graph_data_module
from .config.config_parsing import load_config
from .models.Model import Model
from .version import get_version, get_full_version_info, soft_logo
from .models.hamgnn_transformer import HamGNNTransformer 
from .models.hamgnn_conv import HamGNNConvE3
from .models.hamgnn_output import HamGNNPlusPlusOut
from .utils.hparam import get_hparam_dict
# torch.multiprocessing.set_sharing_strategy('file_system')

def initialize_output_parameters(output_params):
    """
    Initialize default values for output parameters if they don't already exist.
    """
    # Define default parameter values
    default_params = {
        'add_H_nonsoc': False,          # Add non-spin-orbit coupling Hamiltonian
        'get_nonzero_mask_tensor': False, # Generate mask for non-zero elements
        'zero_point_shift': False,       # Apply zero-point energy shift
        'soc_basis': 'so3',           # Spin-orbit coupling basis
    }
    
    # Set default values for parameters not already defined
    for param_name, default_value in default_params.items():
        if not hasattr(output_params, param_name):
            setattr(output_params, param_name, default_value)
    
    return output_params


def prepare_dataset(config):
    """
    Prepare the graph dataset for training, validation, and testing.
    """
    # Extract dataset parameters from config
    train_ratio = config.dataset_params.train_ratio
    val_ratio = config.dataset_params.val_ratio
    test_ratio = config.dataset_params.test_ratio
    batch_size = config.dataset_params.batch_size
    split_file = config.dataset_params.split_file
    graph_data_path = config.dataset_params.graph_data_path

    # === [Added] Get independent path parameters ===
    train_path = getattr(config.dataset_params, 'train_data_path', None)
    val_path = getattr(config.dataset_params, 'val_data_path', None)
    test_path = getattr(config.dataset_params, 'test_data_path', None)
    # === [Added] Multi-LMDB sequential access optimization (avoid DDP sync waiting) ===
    sequential_file_access = getattr(config.dataset_params, 'sequential_file_access', False)
    # ============================
    
    # Modified logic: only try appending the default filename when the path is neither a file nor a directory
    if os.path.exists(graph_data_path):
        pass 
    else:
        temp_path = os.path.join(graph_data_path, 'graph_data.npz')
        if os.path.exists(temp_path):
            graph_data_path = temp_path

    # Get optional parameters with defaults
    num_workers = getattr(config.dataset_params, 'num_workers', 0)
    preload = getattr(config.dataset_params, 'preload', 0)
    data_format = getattr(config.dataset_params, 'data_format', 'auto')
    is_test_mode = (config.setup.stage == 'test')
    
    # Initialize the graph dataset module
    graph_dataset = graph_data_module(
        dataset=graph_data_path, 
        train_ratio=train_ratio, 
        val_ratio=val_ratio, 
        test_ratio=test_ratio, 
        batch_size=batch_size, 
        split_file=split_file,
        num_workers=num_workers,
        preload=preload,
        test_mode=is_test_mode,
        data_format=data_format,
        train_path=train_path,
        val_path=val_path,
        test_path=test_path,
        sequential_file_access=sequential_file_access  # Pass sequential access parameter
    )
    
    return graph_dataset


def build_hamgnn_model(config):
    """
    Build the HamGNN model components based on configuration.
    """
    print("Building model")
    
    # Set radius type for Hamiltonian calculation
    config.representation_nets.HamGNN_pre.radius_type = config.output_nets.HamGNN_out.ham_type.lower()
    
    # Build the graph neural network based on configuration
    gnn_net_type = config.setup.GNN_Net.lower()
    if gnn_net_type in ['hamgnnconv', 'hamgnnpre', 'hamgnn_pre']:
        # Set default parameter if missing
        if 'use_corr_prod' not in config.representation_nets.HamGNN_pre:
            config.representation_nets.HamGNN_pre.use_corr_prod = True
        graph_representation = HamGNNConvE3(config.representation_nets)
    elif gnn_net_type == 'hamgnntransformer':
        graph_representation = HamGNNTransformer(config.representation_nets)
    else:
        print(f"The network: {config.setup.GNN_Net} is not yet supported!")
        raise SystemExit(1)
    
    # Configure output module based on property type
    property_type = config.setup.property.lower()
    if property_type == 'hamiltonian':
        output_params = config.output_nets.HamGNN_out
        
        # Initialize default parameters if not provided
        output_params = initialize_output_parameters(output_params)
        
        # Create output module for Hamiltonian prediction
        output_module = HamGNNPlusPlusOut(
            irreps_in_node=graph_representation.irreps_node_features, 
            irreps_in_edge=graph_representation.irreps_node_features, 
            nao_max=output_params.nao_max, 
            ham_type=output_params.ham_type,
            ham_only=output_params.ham_only, 
            symmetrize=output_params.symmetrize,
            calculate_band_energy=output_params.calculate_band_energy,
            num_k=output_params.num_k,
            k_path=output_params.k_path,
            band_num_control=output_params.band_num_control, 
            soc_switch=output_params.soc_switch, 
            soc_basis=output_params.soc_basis,
            nonlinearity_type=output_params.nonlinearity_type, 
            add_H0=output_params.add_H0, 
            spin_constrained=output_params.spin_constrained, 
            collinear_spin=output_params.collinear_spin, 
            minMagneticMoment=output_params.minMagneticMoment, 
            add_H_nonsoc=output_params.add_H_nonsoc,
            get_nonzero_mask_tensor=output_params.get_nonzero_mask_tensor, 
            zero_point_shift=output_params.zero_point_shift,
        )
    else:
        print(f'Property type "{property_type}" is not supported!')
        raise SystemExit(1)
    
    # No post-processing utility needed for Hamiltonian predictions
    post_processing_utility = None
    
    return graph_representation, output_module, post_processing_utility


# === [Critical modification 2] Define custom plugin class to ensure NCCL timeout settings take effect ===
# Timeout configuration (90 minutes, sufficient for large datasets)
NCCL_TIMEOUT_MINUTES = 90

class CustomDDPPlugin(DDPPlugin):
    def init_ddp_connection(self, global_rank, world_size):
        custom_timeout = timedelta(minutes=NCCL_TIMEOUT_MINUTES)
        
        if not torch.distributed.is_initialized():
            # Case 1: Distributed environment not initialized; we initialize it and set timeout
            print(f"[DDP] Initializing process group with timeout={NCCL_TIMEOUT_MINUTES} minutes")
            torch.distributed.init_process_group(
                backend="nccl",
                init_method="env://",
                world_size=world_size,
                rank=global_rank,
                timeout=custom_timeout
            )
        else:
            # Case 2: Distributed environment already initialized by other means (e.g., torchrun)
            # Try to re-set the ProcessGroup timeout (supported in PyTorch 2.0+)
            print(f"[DDP] Process group already initialized, attempting to update timeout...")
            try:
                # Method A: Set via _get_default_group (supported in some versions)
                default_pg = torch.distributed.distributed_c10d._get_default_group()
                if hasattr(default_pg, '_set_default_timeout'):
                    default_pg._set_default_timeout(custom_timeout)
                    print(f"[DDP] Successfully updated timeout to {NCCL_TIMEOUT_MINUTES} minutes")
            except Exception as e:
                print(f"[DDP] Warning: Could not update timeout dynamically: {e}")
                print(f"[DDP] The timeout might still be the default 10 minutes.")
                print(f"[DDP] Consider using: torchrun --nproc_per_node=8 --timeout 5400 ...")
        
        # Call parent method to continue subsequent configuration
        super().init_ddp_connection(global_rank, world_size)
# =================================================================


def setup_trainer(config, callbacks):
    """
    Set up PyTorch Lightning trainer based on configuration.
    """
    # Set up TensorBoard logger
    tb_logger = TensorBoardLogger(
        save_dir=config.profiler_params.train_dir, 
        name="", 
        default_hp_metric=False
    )

    # === [Critical modification 3] Use custom plugin ===
    # Note: No need to pass timeout parameter here, as we set it manually inside CustomDDPPlugin
    ddp_plugin = CustomDDPPlugin(
        find_unused_parameters=True 
    )
    # ===============================
    
    # Get gradient accumulation steps (default to 1, meaning no accumulation)
    accumulation_steps = getattr(config.optim_params, 'accumulation_steps', 1)
    
    # Print gradient accumulation info on master process
    if int(os.environ.get("LOCAL_RANK", 0)) == 0 and accumulation_steps > 1:
        effective_batch_size = config.dataset_params.batch_size * accumulation_steps
        print(f"[Gradient Accumulation] Enabled with {accumulation_steps} accumulation steps")
        print(f"[Gradient Accumulation] Actual batch size: {config.dataset_params.batch_size}")
        print(f"[Gradient Accumulation] Effective batch size: {effective_batch_size}")
    
    # Configure trainer with parameters from config
    trainer_params = {
        'gpus': config.setup.num_gpus, 
        'precision': config.setup.precision,
        'accelerator': 'ddp',
        'plugins': ddp_plugin, # === Inject custom plugin ===
        'callbacks': callbacks,
        'progress_bar_refresh_rate': 1,
        'logger': tb_logger,
        'gradient_clip_val': config.optim_params.gradient_clip_val,
        'max_epochs': config.optim_params.max_epochs,
        'default_root_dir': config.profiler_params.train_dir,
        'min_epochs': config.optim_params.min_epochs,
        'log_every_n_steps': 1, # Set to 1 to log every batch
        'accumulate_grad_batches': accumulation_steps,  # Gradient accumulation
    }
    
    # Add checkpoint path if resuming training
    if config.setup.resume and config.setup.checkpoint_path:
        trainer_params['resume_from_checkpoint'] = config.setup.checkpoint_path
    
    # Create the trainer with the configured parameters
    trainer = pl.Trainer(**trainer_params)
    
    return trainer, tb_logger


def load_or_create_model(config, graph_representation, output_module, post_processing_utility, losses, metrics):
    """
    Load an existing model from checkpoint or create a new one.
    """
    # Get warmup parameters with defaults
    warmup_steps = getattr(config.optim_params, 'warmup_steps', 0)
    warmup_epochs = getattr(config.optim_params, 'warmup_epochs', 0)
    
    # Set model parameters from config
    model_params = {
        'representation': graph_representation,
        'output': output_module,
        'post_processing': post_processing_utility,
        'losses': losses,
        'validation_metrics': metrics,
        'lr': config.optim_params.lr,
        'lr_decay': config.optim_params.lr_decay,
        'lr_patience': config.optim_params.lr_patience,
        'warmup_steps': warmup_steps,
        'warmup_epochs': warmup_epochs
    }
    
    # Load from checkpoint or create new model
    is_load_checkpoint = config.setup.load_from_checkpoint and not config.setup.resume
    if is_load_checkpoint:
        model = Model.load_from_checkpoint(
            checkpoint_path=config.setup.checkpoint_path,
            **model_params
        )
    else:
        model = Model(**model_params)
    
    # Print model size if master process
    model_parameters = filter(lambda p: p.requires_grad, model.parameters())
    params_count = sum([np.prod(p.size()) for p in model_parameters])
    print(f"The model you built has {params_count:,} parameters.")
    
    return model


def train_model(trainer, model, data_module):
    """
    Train the model using the configured trainer.
    """
    # #region agent log
    _debug_log("main.py:train_model:entry", "Starting train_model", {"is_global_zero": trainer.is_global_zero}, "D")
    # #endregion
    
    # [Fix] Add check to prevent 8 processes from printing simultaneously
    if trainer.is_global_zero:
        print("Starting training...")
    
    # Train the model
    trainer.fit(model, data_module)
    
    # #region agent log
    _debug_log("main.py:train_model:fit_done", "trainer.fit completed", {"is_global_zero": trainer.is_global_zero}, "D")
    # #endregion
    
    # [Fix]
    if trainer.is_global_zero:
        print("Training completed.")
        print("Starting evaluation...")

    # Evaluate the model
    test_results = trainer.test(model, data_module)

    # [Fix]
    if trainer.is_global_zero:
        print("Evaluation completed.")
    
    return test_results


def test_model(trainer, model, data_module):
    """
    Test the model using the configured trainer.
    """
    print("Starting model testing...")
    
    # Test the model
    trainer.test(model=model, datamodule=data_module)
    
    print("Testing completed.")


def train_and_evaluate(config):
    """
    Train and evaluate the HamGNN model based on configuration.
    """
    # Prepare dataset
    data_module = prepare_dataset(config)
    
    # Build model components
    graph_representation, output_module, post_processing_utility = build_hamgnn_model(config)
    
    # Set precision (data type)
    dtype = torch.float32 if config.setup.precision == 32 else torch.float64
    torch.set_default_dtype(dtype)
    
    # Convert model components to correct precision
    graph_representation.to(dtype)
    output_module.to(dtype)
    
    # Get losses and metrics from config
    losses = config.losses_metrics.losses
    metrics = config.losses_metrics.metrics
    
    # Get checkpoint saving interval (default to 0, meaning disabled)
    save_every_n_steps = getattr(config.optim_params, 'save_every_n_steps', 0)
    
    # Setup callbacks
    callbacks = [
        pl.callbacks.LearningRateMonitor(),
        pl.callbacks.EarlyStopping(
            monitor="training/total_loss",
            patience=config.optim_params.stop_patience, 
            min_delta=1e-6,
        ),
        # Save the best model
        pl.callbacks.ModelCheckpoint(
            filename="best-{epoch}-{val_loss:.8f}",
            save_top_k=1,
            every_n_epochs=1,
            verbose=True,
            monitor='validation/total_loss',
            mode='min',
            save_on_train_epoch_end=False # Save after validation step ends
        ),
        # Save checkpoint every epoch (for resuming training)
        pl.callbacks.ModelCheckpoint(
            filename="epoch-{epoch:04d}",
            save_top_k=-1,  # -1 means save all checkpoints
            every_n_epochs=1,
            verbose=True,
            save_on_train_epoch_end=False
        )
    ]
    
    # Add step-based checkpoint saving callback (if configured)
    if save_every_n_steps > 0:
        step_checkpoint_callback = pl.callbacks.ModelCheckpoint(
            filename="step-{step:08d}-epoch-{epoch:04d}",
            save_top_k=-1,  # -1 means save all checkpoints
            every_n_train_steps=save_every_n_steps,
            verbose=True,
            save_on_train_epoch_end=False
        )
        callbacks.append(step_checkpoint_callback)
        
        # Print step-based saving info (only on master process)
        if int(os.environ.get("LOCAL_RANK", 0)) == 0:
            print(f"[Checkpoint] Enabled step-based saving every {save_every_n_steps} training steps")
    
    # Training stage
    if config.setup.stage == 'fit':
        # Load or create model
        model = load_or_create_model(
            config, graph_representation, output_module, 
            post_processing_utility, losses, metrics
        )
        
        # Setup trainer
        trainer, tb_logger = setup_trainer(config, callbacks)
        
        # Log version info to TensorBoard
        # [Fix] Key: Only the master process (Rank 0) is allowed to write TensorBoard logs
        if trainer.is_global_zero:
            version_info = get_full_version_info()
            for key, value in version_info.items():
                tb_logger.experiment.add_text(f"version/{key}", str(value), global_step=0)
        
        # Train and evaluate model
        test_results = train_model(trainer, model, data_module)
        
        # Log hyperparameters in tensorboard
        # [Fix] Key: Similarly, only the master process logs hyperparameters
        if trainer.is_global_zero:
            hparam_dict = get_hparam_dict(config)
            hparam_dict['version'] = get_version() 
            metric_dict = {}
            for result_dict in test_results:
                metric_dict.update(result_dict)
            tb_logger.experiment.add_hparams(hparam_dict, metric_dict)
    
    # Testing/prediction stage
    elif config.setup.stage == 'test':
        # Get warmup parameters with defaults
        warmup_steps = getattr(config.optim_params, 'warmup_steps', 0)
        warmup_epochs = getattr(config.optim_params, 'warmup_epochs', 0)
        
        # Load model from checkpoint
        model = Model.load_from_checkpoint(
            checkpoint_path=config.setup.checkpoint_path,
            representation=graph_representation,
            output=output_module,
            post_processing=post_processing_utility,
            losses=losses,
            validation_metrics=metrics,
            lr=config.optim_params.lr,
            lr_decay=config.optim_params.lr_decay,
            lr_patience=config.optim_params.lr_patience,
            warmup_steps=warmup_steps,
            warmup_epochs=warmup_epochs
        )
        
        # Setup trainer for testing (with minimal callbacks)
        trainer, _ = setup_trainer(config, callbacks=None)
        
        # Test model
        test_model(trainer, model, data_module)


def HamGNN():
    #torch.autograd.set_detect_anomaly(True)
    pl.utilities.seed.seed_everything(666)
    
    # [Fix] Print control at entry point
    is_master = int(os.environ.get("LOCAL_RANK", 0)) == 0
    
    # Print version info on master process
    if is_master:
        print(soft_logo)
        version_info = get_full_version_info()
        print(f"Build timestamp: {version_info['timestamp']}")
        if version_info['is_dirty']:
            print("WARNING: This version was built with uncommitted changes")
    
    # Parse command-line arguments
    parser = argparse.ArgumentParser(description='Hamiltonian Graph Neural Network')
    parser.add_argument('--config', default='config.yaml', type=str, metavar='N')
    args = parser.parse_args()

    # Read configuration file
    config = load_config(config_file_path=args.config)
    hostname = socket.getfqdn(socket.gethostname())
    config.setup.hostname = hostname
    
    # Print configuration information on master process
    # Only let the master process print config; otherwise you would see hundreds of lines repeated 8 times
    if is_master:
        pprint.pprint(config)
    
    # Ignore warnings if specified  
    if config.setup.ignore_warnings:
        warnings.filterwarnings('ignore')
    
    train_and_evaluate(config)

if __name__ == '__main__':
    HamGNN()
