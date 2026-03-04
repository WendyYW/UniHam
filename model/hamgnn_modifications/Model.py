"""
/*
 * @Author: Yang Zhong 
 * @Date: 2021-10-09 13:46:53 
 * @Last Modified by: Yang Zhong
 * @Last Modified time: 2021-10-29 21:09:02
 */
"""
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.nn import functional as F
import pytorch_lightning as pl
from typing import List, Dict, Union, Callable, Optional, Any
import json
import time

from ..utils.visualization import scatter_plot

# #region agent log
_DEBUG_LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".debug_logs")
def _debug_log(location, message, data=None, hypothesis_id=""):
    try:
        rank = int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", -1)))
        log_entry = {"timestamp": time.time(), "location": location, "message": message, "data": data or {}, "rank": rank, "hypothesisId": hypothesis_id, "sessionId": "debug-session"}
        os.makedirs(_DEBUG_LOG_DIR, exist_ok=True)
        # 每个rank写入单独的文件，避免并发写入冲突
        log_filename = f"debug_rank{rank}.log" if rank >= 0 else "debug.log"
        log_path = os.path.join(_DEBUG_LOG_DIR, log_filename)
        with open(log_path, "a") as f:
            f.write(json.dumps(log_entry) + "\n")
    except: pass
# #endregion


class Model(pl.LightningModule):
    """
    A PyTorch Lightning module for scientific machine learning models.
    
    This class implements a modular architecture with representation and output components,
    handles training, validation, and testing with customizable losses and metrics, and
    supports gradient-based computations.
    
    Parameters
    ----------
    representation : nn.Module
        Neural network module that computes feature representations from input data
    output : nn.Module
        Neural network module that transforms representations into predictions
    losses : List[Dict]
        List of dictionaries defining loss functions, their targets, predictions, and weights
    validation_metrics : List[Dict]
        List of dictionaries defining metrics to track during validation
    lr : float, default=1e-3
        Initial learning rate for optimizer
    lr_decay : float, default=0.1
        Factor by which learning rate is reduced on plateau
    lr_patience : int, default=100
        Number of steps with no improvement after which learning rate is reduced
    lr_monitor : str, default="training/total_loss"
        Metric to monitor for learning rate scheduling
    epsilon : float, default=1e-8
        Small constant for numerical stability in optimizer
    beta1 : float, default=0.99
        Exponential decay rate for first moment estimates in Adam optimizer
    beta2 : float, default=0.999
        Exponential decay rate for second moment estimates in Adam optimizer
    amsgrad : bool, default=True
        Whether to use AMSGrad variant of Adam optimizer
    max_points_to_scatter : int, default=100000
        Maximum number of points to include in scatter plots
    post_processing : callable, optional
        Function for calculating additional physical quantities that may require gradient backpropagation
    warmup_steps : int, default=0
        Number of warmup steps for learning rate warmup (0 means no warmup)
    warmup_epochs : int, default=0
        Number of warmup epochs (alternative to warmup_steps, 0 means disabled)
    """

    def __init__(
            self,
            representation: nn.Module,
            output: nn.Module,
            losses: List[Dict],
            validation_metrics: List[Dict],
            lr: float = 1e-3,
            lr_decay: float = 0.1,
            lr_patience: int = 100,
            lr_monitor: str = "training/total_loss",
            epsilon: float = 1e-8,
            beta1: float = 0.99,
            beta2: float = 0.999,
            amsgrad: bool = True,
            max_points_to_scatter: int = 100000,
            post_processing: Optional[Callable] = None,
            warmup_steps: int = 0,
            warmup_epochs: int = 0
    ):
        super().__init__()
        self.representation = representation
        self.output_module = output
        self.losses = losses
        self.metrics = validation_metrics
        
        # Optimizer parameters
        self.lr = lr
        self.lr_decay = lr_decay
        self.lr_patience = lr_patience
        self.lr_monitor = lr_monitor
        self.epsilon = epsilon
        self.beta1 = beta1
        self.beta2 = beta2
        self.amsgrad = amsgrad
        
        # Warmup parameters
        self.warmup_steps = warmup_steps
        self.warmup_epochs = warmup_epochs
        
        # Visualization parameters
        self.max_points_to_scatter = max_points_to_scatter
        
        # Post-processing for gradient-dependent physical quantities
        self.post_processing = post_processing
        
        # Track if derivatives are required
        self.requires_derivatives = self.output_module.derivative

    def calculate_loss(self, batch: Dict[str, torch.Tensor], 
                       predictions: Dict[str, torch.Tensor], 
                       mode: str,
                       sync_dist: Optional[bool] = None) -> torch.Tensor:
        """
        Calculate the total loss by summing weighted individual loss components.
        
        Parameters
        ----------
        batch : Dict[str, torch.Tensor]
            Dictionary containing input data and target values
        predictions : Dict[str, torch.Tensor]
            Dictionary containing model predictions
        mode : str
            Current mode ('training', 'validation', or 'test')
        sync_dist : bool, optional
            Whether to synchronize metrics across distributed processes.
            If None, defaults to True for training/validation, False for test.
            
        Returns
        -------
        torch.Tensor
            Total weighted loss
        """
        total_loss = torch.tensor(0.0, device=self.device)
        
        # [DDP修复] 测试模式默认禁用分布式同步
        if sync_dist is None:
            sync_dist = (mode != 'test')
        
        for loss_dict in self.losses:
            loss_fn = loss_dict["metric"]
            
            if "target" in loss_dict:
                prediction = predictions[loss_dict["prediction"]]
                target = batch[loss_dict["target"]]
                component_loss = loss_fn(prediction, target)
                
                # #region agent log
                if torch.isnan(component_loss).item() or torch.isinf(component_loss).item():
                    _debug_log("Model.py:calculate_loss:nan_detected", f"NaN/Inf in {mode}", {"mode": mode, "prediction_key": loss_dict["prediction"], "pred_has_nan": bool(torch.isnan(prediction).any()), "target_has_nan": bool(torch.isnan(target).any())}, "C")
                # #endregion
                
                if component_loss > 1000:
                    print(f"检测到异常 Loss! 样本索引可能是: {batch.indices if hasattr(batch, 'indices') else 'unknown'}")
                    print(f"预测值 Max: {prediction.max()}, 真值 Max: {target.max()}")
                
                # Apply sparsity correction if available and applicable
                if ('sparsity_ratio' in predictions and 
                    loss_dict["prediction"].lower() in ['hamiltonian', 'hamiltonian_real', 'hamiltonian_imag']):
                    sparsity_ratio = predictions['sparsity_ratio']
                    component_loss = component_loss * sparsity_ratio
            else:
                component_loss = loss_fn(predictions[loss_dict["prediction"]])
                
            # Weight and add the loss component
            total_loss += loss_dict["loss_weight"] * component_loss
            
            # [DDP修复] 测试模式完全跳过 self.log()，避免 PyTorch Lightning 内部的 metrics 同步
            # 这是解决 NCCL 超时死锁的关键
            if mode != 'test':
                # Log the individual loss component (only for training/validation)
                loss_name = getattr(loss_fn, "name", type(loss_fn).__name__.split(".")[-1])
                self.log(
                    f"{mode}/{loss_name}_{loss_dict['prediction']}",
                    component_loss,
                    on_step=False,
                    on_epoch=True,
                    sync_dist=sync_dist,
                )
            
        return total_loss

    def training_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        """
        Perform a single training step.
        
        Parameters
        ----------
        batch : Dict[str, torch.Tensor]
            Dictionary containing training data
        batch_idx : int
            Index of the current batch
            
        Returns
        -------
        torch.Tensor
            Training loss for this step
        """
        self._enable_position_gradients(batch)
        predictions = self(batch)
        loss = self.calculate_loss(batch, predictions, 'training')
        # 每隔 1 个 step (即每个 batch) 往控制台强行打印一行
        # 这样 tee 出来的文件就会每一行都有一个 loss 值
        if self.global_step % 1 == 0: 
            print(f"Step: {self.global_step} | Train Loss: {loss.item():.6f}")
        self.log("training/total_loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> Dict:
        """
        Perform a single validation step.
        
        Parameters
        ----------
        batch : Dict[str, torch.Tensor]
            Dictionary containing validation data
        batch_idx : int
            Index of the current batch
            
        Returns
        -------
        Dict
            Dictionary containing predictions and targets for logging
        """
        # #region agent log
        _debug_log("Model.py:validation_step:entry", f"batch_idx={batch_idx}", {"batch_idx": batch_idx, "global_step": self.global_step}, "A")
        # #endregion
        
        # Enable gradients if required for derivatives
        torch.set_grad_enabled(self.requires_derivatives)
        
        self._enable_position_gradients(batch)
        predictions = self(batch)
        
        val_loss = self.calculate_loss(batch, predictions, 'validation')
        
        # #region agent log
        is_nan = torch.isnan(val_loss).item()
        _debug_log("Model.py:validation_step:loss", f"val_loss computed", {"batch_idx": batch_idx, "val_loss": float(val_loss) if not is_nan else "NaN", "is_nan": is_nan}, "C")
        # #endregion
        
        self.log("validation/total_loss", val_loss, on_step=False, on_epoch=True, prog_bar=False)
        self.log_metrics(batch, predictions, 'validation')
        
        # Collect outputs for epoch-end processing
        outputs_pred, outputs_target = {}, {}
        for loss_dict in self.losses:
            if "target" in loss_dict:
                outputs_pred[loss_dict["prediction"]] = predictions[loss_dict["prediction"]].detach().cpu().numpy()  
                outputs_target[loss_dict["target"]] = batch[loss_dict["target"]].detach().cpu().numpy()
        
        # #region agent log
        _debug_log("Model.py:validation_step:exit", f"batch_idx={batch_idx} done", {"batch_idx": batch_idx}, "A")
        # #endregion
                
        return {'pred': outputs_pred, 'target': outputs_target}

    def validation_epoch_end(self, validation_step_outputs: List[Dict]) -> None:
        """
        Process and log validation results at the end of an epoch.
        
        Parameters
        ----------
        validation_step_outputs : List[Dict]
            List of outputs from all validation steps in the epoch
        """
        # #region agent log
        _debug_log("Model.py:validation_epoch_end:entry", "Entering validation_epoch_end", {"num_outputs": len(validation_step_outputs), "is_global_zero": self.trainer.is_global_zero}, "B")
        # #endregion
        
        # [NCCL修复] 移除手动 barrier 和绘图操作，避免 DDP 超时
        # Lightning 内部已经处理了必要的同步，手动 barrier 会导致：
        # - rank 0 执行绘图时其他 rank 在 barrier 处等待
        # - 如果绘图超过 NCCL 超时阈值（默认600秒），会触发超时错误
        #
        # 原代码（已注释）：
        # if torch.distributed.is_initialized():
        #     torch.distributed.barrier()
        # if self.trainer.is_global_zero:
        #     self._plot_prediction_vs_target(validation_step_outputs, mode='validation')
        # if torch.distributed.is_initialized():
        #     torch.distributed.barrier()
        
        # 现在直接返回，不执行任何可能导致 rank 不同步的操作
        # 验证 loss 和 metrics 已经在 validation_step 中通过 self.log() 记录到 TensorBoard
        
        # #region agent log
        _debug_log("Model.py:validation_epoch_end:exit", "Exiting validation_epoch_end", {"num_outputs": len(validation_step_outputs)}, "B")
        # #endregion

    def on_test_start(self) -> None:
        """
        在测试开始时初始化累积列表。
        此方法在所有 rank 上都会被调用。
        """
        self._test_outputs_accumulated = []
        self._test_losses = []  # [DDP修复] 手动记录 loss，避免 PyTorch Lightning 同步
        
        # 获取分布式信息
        if torch.distributed.is_initialized():
            self._ddp_rank = torch.distributed.get_rank()
            self._ddp_world_size = torch.distributed.get_world_size()
        else:
            self._ddp_rank = 0
            self._ddp_world_size = 1

    def test_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> Dict:
        """
        Perform a single test step.
        
        Parameters
        ----------
        batch : Dict[str, torch.Tensor]
            Dictionary containing test data
        batch_idx : int
            Index of the current batch
            
        Returns
        -------
        Dict
            Dictionary containing predictions, targets, and processed values
        """
        # Enable gradients if required for derivatives
        torch.set_grad_enabled(self.requires_derivatives)
        
        self._enable_position_gradients(batch)
        
        processed_values = None
        if self.post_processing is not None:
            predictions = self.post_processing(batch)
            post_processing_name = type(self.post_processing).__name__.split(".")[-1].lower()
            
            if post_processing_name == 'epc_output':
                processed_values = {'epc_mat': predictions['epc_mat'].detach().cpu().numpy()}
            else:
                raise NotImplementedError(f"Post-processing type {post_processing_name} not implemented")
        else:
            predictions = self(batch)
        
        # [DDP修复] 完全禁用测试阶段的 self.log() 调用
        # 原因：即使设置 sync_dist=False，PyTorch Lightning 内部仍会在 on_epoch_end 时
        # 尝试同步 ResultMetric，导致 NCCL 超时死锁。
        # 解决方案：不使用 self.log()，而是将 loss 手动保存，最后在 on_test_end 中处理
        test_loss = self.calculate_loss(batch, predictions, 'test', sync_dist=False)
        
        # 手动记录 loss 到内部列表，避免 PyTorch Lightning 的 metrics 同步机制
        if not hasattr(self, '_test_losses'):
            self._test_losses = []
        self._test_losses.append(test_loss.detach().cpu().item())
        
        # Collect outputs for epoch-end processing
        outputs_pred, outputs_target = {}, {}
        for loss_dict in self.losses:
            if "target" in loss_dict:
                outputs_pred[loss_dict["prediction"]] = predictions[loss_dict["prediction"]].detach().cpu().numpy()  
                outputs_target[loss_dict["target"]] = batch[loss_dict["target"]].detach().cpu().numpy()
        
        output = {
            'pred': outputs_pred, 
            'target': outputs_target, 
            'processed_values': processed_values
        }
        
        # [DDP] 累积每个 rank 的输出数据
        if hasattr(self, '_test_outputs_accumulated'):
            self._test_outputs_accumulated.append(output)
                
        return output
    
    def on_test_end(self) -> None:
        """
        在测试结束时保存每个 rank 的数据。
        此方法在所有 rank 上都会被调用。
        """
        rank = getattr(self, '_ddp_rank', 0)
        world_size = getattr(self, '_ddp_world_size', 1)
        
        # 获取日志目录 - 需要在所有 rank 之间同步以避免版本号不一致
        log_dir = self.trainer.logger.log_dir
        
        # [DDP修复] 同步 log_dir：使用 rank 0 的 log_dir 广播给所有 rank
        # 注意：broadcast_object_list 是集体操作，必须在 early return 之前执行
        # 否则某些 rank 提前 return 会导致其他 rank 死锁
        if world_size > 1:
            import torch.distributed as dist
            if dist.is_initialized():
                # 使用 broadcast 同步 log_dir
                log_dir_list = [log_dir]
                dist.broadcast_object_list(log_dir_list, src=0)
                log_dir = log_dir_list[0]
                if rank != 0:
                    print(f"[Rank {rank}] Using synchronized log_dir from rank 0: {log_dir}")
        
        # 现在可以安全地检查是否有数据需要保存
        if not hasattr(self, '_test_outputs_accumulated') or not self._test_outputs_accumulated:
            print(f"[Rank {rank}] No test outputs to save, skipping...")
            return
        
        os.makedirs(log_dir, exist_ok=True)
        
        # [DDP修复] 打印该 rank 的测试 loss 统计
        if hasattr(self, '_test_losses') and self._test_losses:
            avg_loss = np.mean(self._test_losses)
            print(f"[Rank {rank}] Test Loss (avg): {avg_loss:.6f} (from {len(self._test_losses)} batches)")
        
        print(f"[Rank {rank}] Saving {len(self._test_outputs_accumulated)} batches...")
        
        # 每个 rank 保存自己的数据到带 rank 后缀的文件
        for loss_dict in self.losses:
            if "target" in loss_dict:
                pred_key = loss_dict["prediction"]
                target_key = loss_dict["target"]
                
                if not all(pred_key in out['pred'] and target_key in out['target'] 
                          for out in self._test_outputs_accumulated):
                    continue
                
                pred = np.concatenate([out['pred'][pred_key] for out in self._test_outputs_accumulated])
                target = np.concatenate([out['target'][target_key] for out in self._test_outputs_accumulated])
                
                # 保存到带 rank 后缀的文件
                np.save(os.path.join(log_dir, f'prediction_{pred_key}_rank{rank}.npy'), pred)
                np.save(os.path.join(log_dir, f'target_{target_key}_rank{rank}.npy'), target)
                print(f"[Rank {rank}] Saved {pred_key}: {pred.shape}")
        
        # 保存 post-processed values (如果有)
        if self.post_processing is not None:
            post_processing_name = type(self.post_processing).__name__.split(".")[-1].lower()
            if post_processing_name == 'epc_output':
                epc_data = [out['processed_values']["epc_mat"] 
                           for out in self._test_outputs_accumulated 
                           if out['processed_values'] is not None]
                if epc_data:
                    processed_values = np.concatenate(epc_data)
                    np.save(os.path.join(log_dir, f'processed_values_epc_mat_rank{rank}.npy'), processed_values)
        
        # 写入完成标记文件
        with open(os.path.join(log_dir, f'.rank{rank}_done'), 'w') as f:
            f.write('done')
        
        print(f"[Rank {rank}] Data saved to {log_dir}")

        # DDP: rank0 等待所有 rank 保存完成后合并并绘图
        if world_size > 1:
            if rank == 0:
                import time
                print(f"[Rank 0] Waiting for all {world_size} ranks to finish saving...")
                max_wait_time = 600  # 最多等待 10 分钟
                wait_interval = 1  # 每秒检查一次
                waited = 0

                while waited < max_wait_time:
                    all_done = all(
                        os.path.exists(os.path.join(log_dir, f'.rank{r}_done'))
                        for r in range(world_size)
                    )
                    if all_done:
                        break
                    time.sleep(wait_interval)
                    waited += wait_interval
                    if waited % 30 == 0:
                        done_ranks = [
                            r for r in range(world_size)
                            if os.path.exists(os.path.join(log_dir, f'.rank{r}_done'))
                        ]
                        print(f"[Rank 0] Waiting... ({waited}s) Done ranks: {done_ranks}")

                if waited >= max_wait_time:
                    print("[Rank 0] Warning: Timeout waiting for all ranks. Proceeding with available data.")

                print(f"[Rank 0] Merging data from {world_size} ranks...")
                self._merge_all_ranks_data(log_dir, world_size)

                # 清理标记文件
                for r in range(world_size):
                    done_file = os.path.join(log_dir, f'.rank{r}_done')
                    if os.path.exists(done_file):
                        os.remove(done_file)

                # [NCCL修复] 禁用测试阶段绘图，避免潜在的超时问题
                # 原代码（已注释）：
                # merged_outputs = self._load_merged_data(log_dir)
                # if merged_outputs and self.trainer.is_global_zero:
                #     self._plot_prediction_vs_target(merged_outputs, mode='test')
                pass
        else:
            # [NCCL修复] 单卡模式也禁用绘图，保持一致性
            # 原代码（已注释）：
            # if self.trainer.is_global_zero:
            #     self._plot_prediction_vs_target(self._test_outputs_accumulated, mode='test')
            pass

        if self.trainer.is_global_zero:
            print(f"[Test] All results saved to {log_dir}")

    def test_epoch_end(self, test_step_outputs: List[Dict]) -> None:
        """
        Process and log test results at the end of testing.
        在 DDP 测试模式下，只有 rank 0 会调用此方法。
        我们在这里等待所有 rank 完成保存，然后合并数据。
        """
        # 注意：DDP 模式下每个 rank 的保存发生在 on_test_end()，并且 rank0 的合并/绘图
        # 也发生在 on_test_end()（避免在 test_epoch_end 里等待尚未生成的 .rank*_done 导致假死）。
        return
    
    def _merge_all_ranks_data(self, log_dir: str, world_size: int) -> None:
        """
        合并所有 rank 的预测数据。
        """
        for loss_dict in self.losses:
            if "target" in loss_dict:
                pred_key = loss_dict["prediction"]
                target_key = loss_dict["target"]
                
                all_preds = []
                all_targets = []
                
                for r in range(world_size):
                    pred_file = os.path.join(log_dir, f'prediction_{pred_key}_rank{r}.npy')
                    target_file = os.path.join(log_dir, f'target_{target_key}_rank{r}.npy')
                    
                    if os.path.exists(pred_file) and os.path.exists(target_file):
                        all_preds.append(np.load(pred_file))
                        all_targets.append(np.load(target_file))
                        # 删除临时的 rank 文件
                        os.remove(pred_file)
                        os.remove(target_file)
                
                if all_preds and all_targets:
                    merged_pred = np.concatenate(all_preds)
                    merged_target = np.concatenate(all_targets)
                    np.save(os.path.join(log_dir, f'prediction_{pred_key}.npy'), merged_pred)
                    np.save(os.path.join(log_dir, f'target_{target_key}.npy'), merged_target)
                    print(f"[Merge] {pred_key}: {merged_pred.shape} (from {len(all_preds)} ranks)")
        
        # 合并 EPC 数据
        if self.post_processing is not None:
            all_epc = []
            for r in range(world_size):
                epc_file = os.path.join(log_dir, f'processed_values_epc_mat_rank{r}.npy')
                if os.path.exists(epc_file):
                    all_epc.append(np.load(epc_file))
                    os.remove(epc_file)
            
            if all_epc:
                merged_epc = np.concatenate(all_epc)
                np.save(os.path.join(log_dir, 'processed_values_epc_mat.npy'), merged_epc)
    
    def _load_merged_data(self, log_dir: str) -> List[Dict]:
        """
        加载合并后的数据用于绘图。
        """
        outputs = []
        for loss_dict in self.losses:
            if "target" in loss_dict:
                pred_key = loss_dict["prediction"]
                target_key = loss_dict["target"]
                
                pred_file = os.path.join(log_dir, f'prediction_{pred_key}.npy')
                target_file = os.path.join(log_dir, f'target_{target_key}.npy')
                
                if os.path.exists(pred_file) and os.path.exists(target_file):
                    outputs.append({
                        'pred': {pred_key: np.load(pred_file)},
                        'target': {target_key: np.load(target_file)}
                    })
        return outputs

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Forward pass through the model.
        
        Parameters
        ----------
        batch : Dict[str, torch.Tensor]
            Dictionary containing input data
            
        Returns
        -------
        Dict[str, torch.Tensor]
            Dictionary containing model predictions
        """
        self._enable_position_gradients(batch)
        representation = self.representation(batch)
        predictions = self.output_module(batch, representation)
        return predictions

    def log_metrics(self, batch: Dict[str, torch.Tensor], 
                   predictions: Dict[str, torch.Tensor], 
                   mode: str,
                   sync_dist: bool = True) -> None:
        """
        Log evaluation metrics for the current batch.
        
        Parameters
        ----------
        batch : Dict[str, torch.Tensor]
            Dictionary containing input data and target values
        predictions : Dict[str, torch.Tensor]
            Dictionary containing model predictions
        mode : str
            Current mode ('validation' or 'test')
        sync_dist : bool, default=True
            Whether to synchronize metrics across distributed processes.
            Set to False for test mode to avoid deadlocks when data is unevenly distributed.
        """
        for metric_dict in self.metrics:
            metric_fn = metric_dict["metric"]
            
            if "target" in metric_dict:
                prediction = predictions[metric_dict["prediction"]]
                target = batch[metric_dict["target"]]
                metric_value = metric_fn(prediction, target).detach().item()
            else:
                metric_value = metric_fn(predictions[metric_dict["prediction"]]).detach().item()
                
            # Get metric name
            metric_name = getattr(metric_fn, "name", type(metric_fn).__name__.split(".")[-1])
            
            # Log the metric
            self.log(
                f"{mode}/{metric_name}_{metric_dict['prediction']}",
                metric_value,
                on_step=False,
                on_epoch=True,
                sync_dist=sync_dist,
            )

    def configure_optimizers(self) -> Dict:
        """
        Configure optimizers and learning rate schedulers.
        
        Returns
        -------
        Dict
            Configuration dictionary for PyTorch Lightning
            
        Notes
        -----
        When warmup is enabled (warmup_steps > 0 or warmup_epochs > 0):
        - Learning rate starts from a small value (lr / warmup_steps or lr / warmup_epochs)
        - Linearly increases to the target lr during the warmup period
        - After warmup, uses ReduceLROnPlateau for learning rate decay
        
        The ReduceLROnPlateau scheduler is step-based:
        - lr_patience: number of steps with no improvement before reducing lr
        - cooldown: number of steps to wait after a lr reduction (= lr_patience // 2)
        """
        optimizer = optim.AdamW(
            self.parameters(),
            lr=self.lr,
            eps=self.epsilon,
            betas=(self.beta1, self.beta2),
            weight_decay=0.0,
            amsgrad=self.amsgrad
        )
        
        schedulers = []
        
        # Calculate effective warmup steps
        effective_warmup_steps = self.warmup_steps
        if self.warmup_epochs > 0 and hasattr(self.trainer, 'datamodule') and self.trainer.datamodule is not None:
            # Estimate steps per epoch
            try:
                train_dataloader = self.trainer.datamodule.train_dataloader()
                steps_per_epoch = len(train_dataloader)
                effective_warmup_steps = self.warmup_epochs * steps_per_epoch
            except:
                # Fallback: if we can't get the dataloader, use warmup_epochs * 1000 as estimate
                effective_warmup_steps = self.warmup_epochs * 1000
        
        # Setup warmup scheduler if warmup is enabled
        if effective_warmup_steps > 0:
            # Linear warmup scheduler
            def warmup_lambda(current_step):
                if current_step < effective_warmup_steps:
                    # Linear warmup: start from 1/warmup_steps, end at 1.0
                    return float(current_step + 1) / float(max(1, effective_warmup_steps))
                return 1.0
            
            warmup_scheduler = {
                "scheduler": optim.lr_scheduler.LambdaLR(
                    optimizer,
                    lr_lambda=warmup_lambda
                ),
                "interval": "step",
                "frequency": 1,
                "name": "warmup_scheduler"
            }
            schedulers.append(warmup_scheduler)
            
            # Print warmup info
            if int(os.environ.get("LOCAL_RANK", 0)) == 0:
                print(f"[Warmup] Enabled with {effective_warmup_steps} warmup steps")
                print(f"[Warmup] Learning rate will linearly increase from {self.lr/effective_warmup_steps:.2e} to {self.lr:.2e}")
        
        # ReduceLROnPlateau scheduler (always enabled, step-based)
        plateau_scheduler = {
            "scheduler": optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                factor=self.lr_decay,
                patience=self.lr_patience,
                threshold=1e-6,
                cooldown=self.lr_patience // 2,
                min_lr=1e-6,
            ),
            "monitor": self.lr_monitor,
            "interval": "step",
            "frequency": 1,
            "strict": True,
            "name": "plateau_scheduler"
        }
        schedulers.append(plateau_scheduler)
        
        return [optimizer], schedulers

    def _enable_position_gradients(self, batch: Dict[str, torch.Tensor]) -> None:
        """
        Enable gradients for position vectors if derivatives are required.
        
        Parameters
        ----------
        batch : Dict[str, torch.Tensor]
            Dictionary containing input data including position vectors
        """
        if self.requires_derivatives and hasattr(batch, 'pos'):
            batch.pos.requires_grad_()

    def _prepare_data_for_scatter_plot(self, pred: np.ndarray, target: np.ndarray) -> tuple:
        """
        Prepare complex data for scatter plotting and handle subsampling.
        
        Parameters
        ----------
        pred : np.ndarray
            Array of prediction values
        target : np.ndarray
            Array of target values
            
        Returns
        -------
        tuple
            Processed prediction and target arrays ready for scatter plotting
        """
        # Handle complex data
        if (pred.dtype == np.complex64) and (target.dtype == np.complex64):
            # Check if we need absolute values or real/imag components
            for loss_dict in self.losses:
                if hasattr(loss_dict.get('metric', None), 'name'):
                    lossname = loss_dict['metric'].name
                elif loss_dict.get('metric', None) is not None:
                    lossname = type(loss_dict['metric']).__name__.split(".")[-1]
                else:
                    lossname = ""
                    
                if lossname.lower() == 'abs_mae':
                    pred = np.absolute(pred)
                    target = np.absolute(target)
                    break
            else:
                # Default handling for complex numbers
                pred = np.concatenate([pred.real, pred.imag], axis=-1)
                target = np.concatenate([target.real, target.imag], axis=-1)
        
        # Subsample if too many points
        if pred.size > self.max_points_to_scatter:
            random_state = np.random.RandomState(seed=42)
            perm = random_state.permutation(np.arange(pred.size))
            pred = pred.reshape(-1)[perm[:self.max_points_to_scatter]]
            target = target.reshape(-1)[perm[:self.max_points_to_scatter]]
            
        return pred.reshape(-1), target.reshape(-1)

    def _plot_prediction_vs_target(self, step_outputs: List[Dict], mode: str) -> None:
        """
        Create and log scatter plots comparing predictions to targets.
        
        Parameters
        ----------
        step_outputs : List[Dict]
            List of outputs from validation or test steps
        mode : str
            Current mode ('validation' or 'test')
        """
        # #region agent log
        _debug_log("Model.py:_plot_prediction_vs_target:entry", f"mode={mode}", {"mode": mode, "num_outputs": len(step_outputs), "is_global_zero": self.trainer.is_global_zero}, "B")
        # #endregion
        
        # [修复] 只有 rank 0 执行绘图和日志记录，避免DDP同步问题
        if not self.trainer.is_global_zero:
            # #region agent log
            _debug_log("Model.py:_plot_prediction_vs_target:skip", f"Skipping plot (not global_zero)", {"mode": mode}, "B")
            # #endregion
            return
        
        for loss_dict in self.losses:
            if "target" in loss_dict:
                pred_key = loss_dict["prediction"]
                target_key = loss_dict["target"]
                
                # Skip if this prediction or target isn't in the outputs
                if not all(pred_key in out['pred'] and target_key in out['target'] for out in step_outputs):
                    continue
                
                # Concatenate predictions and targets from all batches
                pred = np.concatenate([out['pred'][pred_key] for out in step_outputs])
                target = np.concatenate([out['target'][target_key] for out in step_outputs])
                
                # Prepare data for plotting
                plot_pred, plot_target = self._prepare_data_for_scatter_plot(pred, target)
                
                # Create and log the scatter plot
                figure = scatter_plot(plot_pred, plot_target)
                figname = f'PredVSTarget_{pred_key}'
                self.logger.experiment.add_figure(
                    f'{mode}/{figname}', figure, global_step=self.global_step
                )
        
        # #region agent log
        _debug_log("Model.py:_plot_prediction_vs_target:exit", f"mode={mode} done", {"mode": mode}, "B")
        # #endregion

    def _save_predictions_and_targets(self, test_outputs: List[Dict], log_dir: str) -> None:
        """
        Save prediction and target arrays to disk.
        
        Parameters
        ----------
        test_outputs : List[Dict]
            List of outputs from test steps
        log_dir : str
            Directory to save the arrays
        """
        for loss_dict in self.losses:
            if "target" in loss_dict:
                pred_key = loss_dict["prediction"]
                target_key = loss_dict["target"]
                
                # Skip if this prediction or target isn't in the outputs
                if not all(pred_key in out['pred'] and target_key in out['target'] for out in test_outputs):
                    continue
                
                # Concatenate predictions and targets from all batches
                pred = np.concatenate([out['pred'][pred_key] for out in test_outputs])
                target = np.concatenate([out['target'][target_key] for out in test_outputs])
                
                # Save to disk
                np.save(os.path.join(log_dir, f'prediction_{pred_key}.npy'), pred)
                np.save(os.path.join(log_dir, f'target_{target_key}.npy'), target)
