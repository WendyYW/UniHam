"""
/*
 * @Author: Yang Zhong 
 * @Date: 2021-10-07 20:44:01 
 * @Last Modified by: Gemini
 * @Last Modified time: 2025-11-12
 * @Refactored for: Smart Heuristic Indexing (Safe & Instant)
 */
"""
import pytorch_lightning as pl
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from typing import Union, Callable, Optional, List
import numpy as np
from torch.utils.data import random_split, Subset, Dataset
import os
import lmdb
import pickle
import torch
import math
from tqdm import tqdm
import glob
import natsort
import bisect
import json
import time as _time

# #region agent log
_DEBUG_LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".debug_logs")
def _debug_log(location, message, data=None, hypothesis_id=""):
    try:
        rank = int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", -1)))
        log_entry = {"timestamp": _time.time(), "location": location, "message": message, "data": data or {}, "rank": rank, "hypothesisId": hypothesis_id, "sessionId": "debug-session"}
        os.makedirs(_DEBUG_LOG_DIR, exist_ok=True)
        # 每个rank写入单独的文件，避免并发写入冲突
        log_filename = f"debug_rank{rank}.log" if rank >= 0 else "debug.log"
        log_path = os.path.join(_DEBUG_LOG_DIR, log_filename)
        with open(log_path, "a") as f:
            f.write(json.dumps(log_entry) + "\n")
    except: pass
# #endregion

# ==============================================================================
# 辅助函数
# ==============================================================================
def get_npz_length_safe(file_path):
    """
    安全读取单个 NPZ 文件的图数量 (IO 操作)
    """
    try:
        with np.load(file_path, allow_pickle=True) as data:
            if 'graph' in data:
                content = data['graph'].item()
                return len(content)
            else:
                return len(data.files)
    except Exception as e:
        # 如果读取失败，抛出异常阻断训练，避免静默错误
        raise RuntimeError(f"Critical error reading {file_path}: {str(e)}")

# ==============================================================================
# Dataset 类定义
# ==============================================================================

class LMDBGraphDataset(Dataset):
    # ... (LMDB 代码保持不变) ...
    def __init__(self, lmdb_path: str, indices: List[int] = None, 
                 transform: Callable = None, preload: int = 0):
        super(LMDBGraphDataset, self).__init__()
        self.lmdb_path = lmdb_path
        self.transform = transform
        self.preload = preload
        self.preloaded_data = {}
        env = lmdb.open(lmdb_path, readonly=True, lock=False)
        with env.begin() as txn:
            self.total_length = int(txn.get('num_graphs'.encode()).decode())
        self.indices = indices if indices is not None else list(range(self.total_length))
        if self.preload > 0:
            n_preload = min(self.preload, len(self.indices))
            indices_to_preload = self.indices[:n_preload]
            with env.begin() as txn:
                for idx in tqdm(indices_to_preload, desc="Preloading data"):
                    data_bytes = txn.get(f'graph_{idx}'.encode())
                    if data_bytes is not None:
                        self.preloaded_data[idx] = pickle.loads(data_bytes)
        env.close()
        self.env = None
    def __len__(self): return len(self.indices)
    def __getitem__(self, idx):
        if isinstance(idx, list): return [self[i] for i in idx]
        real_idx = self.indices[idx]
        if real_idx in self.preloaded_data: data = self.preloaded_data[real_idx]
        else:
            if self.env is None:
                self.env = lmdb.open(self.lmdb_path, readonly=True, lock=False, readahead=False, meminit=False)
            with self.env.begin() as txn:
                data_bytes = txn.get(f'graph_{real_idx}'.encode())
                if data_bytes is None: raise IndexError(f"Index {real_idx} out of bounds")
                data = pickle.loads(data_bytes)
        if self.transform is not None: data = self.transform(data)
        return data
    def __del__(self):
        if self.env is not None: self.env.close()


class MultiLMDBGraphDataset(Dataset):
    """
    支持多个LMDB文件的Dataset，用于处理超大数据集分散存储的情况。
    例如：将8.7TB的训练数据分成7.5TB(本地盘) + 1.2TB(网络存储)
    
    用法:
        lmdb_paths = ['/local_ssd/train_part1.lmdb', '/network/train_part2.lmdb']
        dataset = MultiLMDBGraphDataset(lmdb_paths, sequential_file_access=True)
    
    参数:
        sequential_file_access: 是否按LMDB文件顺序访问数据
            - True: 先用完第一个LMDB的所有数据，再用第二个LMDB的数据
                    适用于DDP训练，避免不同存储速度造成的同步等待
            - False: 随机混合访问所有LMDB文件（默认行为）
        
        shuffle_within_file: 是否在文件内部shuffle数据 (仅当sequential_file_access=True时有效)
            - True: 每个LMDB内部的数据顺序是随机的
            - False: 保持原始顺序
    """
    def __init__(self, lmdb_paths: List[str], indices: List[int] = None,
                 transform: Callable = None, preload: int = 0,
                 sequential_file_access: bool = False,
                 shuffle_within_file: bool = True,
                 seed: int = 42):
        super(MultiLMDBGraphDataset, self).__init__()
        
        if isinstance(lmdb_paths, str):
            lmdb_paths = [lmdb_paths]
        
        self.lmdb_paths = lmdb_paths
        self.transform = transform
        self.preload = preload
        self.preloaded_data = {}
        self.sequential_file_access = sequential_file_access
        self.shuffle_within_file = shuffle_within_file
        self.seed = seed
        
        # 统计每个LMDB的长度，构建累积索引
        self.file_lengths = []
        self.cumulative_lengths = [0]
        
        for path in self.lmdb_paths:
            env = lmdb.open(path, readonly=True, lock=False)
            with env.begin() as txn:
                length = int(txn.get('num_graphs'.encode()).decode())
            env.close()
            self.file_lengths.append(length)
            self.cumulative_lengths.append(self.cumulative_lengths[-1] + length)
        
        self.total_length = self.cumulative_lengths[-1]
        print(f"[MultiLMDB] Loaded {len(lmdb_paths)} LMDB files, total graphs: {self.total_length}")
        for i, (path, length) in enumerate(zip(self.lmdb_paths, self.file_lengths)):
            print(f"  [{i}] {os.path.basename(path)}: {length} graphs")
        
        if sequential_file_access:
            print(f"[MultiLMDB] 🚀 Sequential file access ENABLED - 按LMDB文件顺序访问")
            print(f"[MultiLMDB]    先用完本地盘数据，再用网络存储数据，避免DDP同步等待")
        
        # 构建索引
        if indices is not None:
            self.indices = indices
        else:
            self.indices = self._build_indices()
        
        # 预加载逻辑（可选）
        if self.preload > 0:
            n_preload = min(self.preload, len(self.indices))
            print(f"[MultiLMDB] Preloading {n_preload} samples...")
            for idx in tqdm(range(n_preload), desc="Preloading"):
                real_idx = self.indices[idx]
                file_idx, local_idx = self._get_file_and_local_idx(real_idx)
                env = lmdb.open(self.lmdb_paths[file_idx], readonly=True, lock=False)
                with env.begin() as txn:
                    data_bytes = txn.get(f'graph_{local_idx}'.encode())
                    if data_bytes is not None:
                        self.preloaded_data[real_idx] = pickle.loads(data_bytes)
                env.close()
        
        # 延迟初始化环境句柄
        self.envs = [None] * len(self.lmdb_paths)
    
    def _build_indices(self):
        """
        构建索引列表
        - sequential_file_access=True: 按文件顺序排列索引
        - sequential_file_access=False: 全局随机排列
        """
        if self.sequential_file_access:
            # 按LMDB文件顺序构建索引，文件内部可选shuffle
            all_indices = []
            rng = np.random.RandomState(self.seed)
            
            for file_idx, length in enumerate(self.file_lengths):
                # 该文件的全局索引范围
                start_idx = self.cumulative_lengths[file_idx]
                file_indices = list(range(start_idx, start_idx + length))
                
                if self.shuffle_within_file:
                    rng.shuffle(file_indices)
                
                all_indices.extend(file_indices)
            
            return all_indices
        else:
            # 默认：全局索引列表
            return list(range(self.total_length))
    
    def _get_file_and_local_idx(self, global_idx: int):
        """根据全局索引找到对应的文件索引和文件内局部索引"""
        file_idx = bisect.bisect_right(self.cumulative_lengths, global_idx) - 1
        local_idx = global_idx - self.cumulative_lengths[file_idx]
        return file_idx, local_idx
    
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        if isinstance(idx, list):
            return [self[i] for i in idx]
        
        real_idx = self.indices[idx]
        
        # 检查预加载缓存
        if real_idx in self.preloaded_data:
            data = self.preloaded_data[real_idx]
        else:
            file_idx, local_idx = self._get_file_and_local_idx(real_idx)
            
            # 延迟打开LMDB环境
            if self.envs[file_idx] is None:
                self.envs[file_idx] = lmdb.open(
                    self.lmdb_paths[file_idx], 
                    readonly=True, lock=False, readahead=False, meminit=False
                )
            
            with self.envs[file_idx].begin() as txn:
                data_bytes = txn.get(f'graph_{local_idx}'.encode())
                if data_bytes is None:
                    raise IndexError(f"Index {local_idx} out of bounds in {self.lmdb_paths[file_idx]}")
                data = pickle.loads(data_bytes)
        
        if self.transform is not None:
            data = self.transform(data)
        return data
    
    def __del__(self):
        for env in self.envs:
            if env is not None:
                try:
                    env.close()
                except:
                    pass

class NPZGraphDataset(Dataset):
    # ... (单文件 NPZ 代码保持不变) ...
    def __init__(self, npz_path: str, indices: List[int] = None, 
                 transform: Callable = None, preload: int = 0):
        super(NPZGraphDataset, self).__init__()
        self.npz_path = npz_path
        self.transform = transform
        self.preload = preload
        self.preloaded_data = {}
        try:
            with np.load(npz_path, allow_pickle=True) as data:
                if 'graph' in data:
                    graph_data = data['graph'].item()
                    if isinstance(graph_data, dict): self.data_list = list(graph_data.values())
                    else: self.data_list = graph_data
                    self.total_length = len(self.data_list)
                else:
                    keys = list(data.keys())
                    self.data_list = [data[key] for key in keys]
                    self.total_length = len(self.data_list)
                print(f"Loaded {self.total_length} graphs from NPZ file")
        except Exception as e: raise RuntimeError(f"Failed to load NPZ file: {e}")
        self.indices = indices if indices is not None else list(range(self.total_length))
        if self.preload > 0:
            n_preload = min(self.preload, len(self.indices))
            indices_to_preload = self.indices[:n_preload]
            for idx in tqdm(indices_to_preload, desc="Preloading data"):
                real_idx = self.indices[idx]
                self.preloaded_data[real_idx] = self._process_graph(self.data_list[real_idx])
    def _process_graph(self, data):
        if isinstance(data, Data): return data
        if isinstance(data, dict) and 'edge_index' in data:
            processed_data = {}
            for key, value in data.items():
                if isinstance(value, np.ndarray): processed_data[key] = torch.from_numpy(value)
                else: processed_data[key] = value
            return Data(**processed_data)
        return data
    def __len__(self): return len(self.indices)
    def __getitem__(self, idx):
        if isinstance(idx, list): return [self[i] for i in idx]
        real_idx = self.indices[idx]
        if real_idx in self.preloaded_data: data = self.preloaded_data[real_idx]
        else: data = self._process_graph(self.data_list[real_idx])
        if self.transform is not None: data = self.transform(data)
        return data

# ==============================================================================
# [MultiPartNPZDataset] 智能推断版 (Zero-IO)
# ==============================================================================
class MultiPartNPZDataset(Dataset):
    """
    Dataset that handles multiple .npz files.
    Optimization: Assumes all files except the very last one contain 'generation_batch_size' graphs.
    This avoids reading files during initialization, preventing OOM errors and reducing startup time.
    """
    def __init__(self, data_dir: str, indices: List[int] = None, transform: Callable = None,
                 generation_batch_size: int = 200):
        super(MultiPartNPZDataset, self).__init__()
        self.data_dir = data_dir
        self.transform = transform
        self.generation_batch_size = generation_batch_size
        
        # 1. 扫描所有 .npz 文件
        # natsort 非常重要，它保证了 batch_0, batch_1 的正确顺序
        self.file_paths = natsort.natsorted(glob.glob(os.path.join(data_dir, "*.npz")))
        if not self.file_paths:
            raise FileNotFoundError(f"No .npz files found in {data_dir}")
        
        # 缓存文件路径
        cache_path = os.path.join(data_dir, "dataset_index_cache.pkl")
        
        loaded_from_cache = False
        if os.path.exists(cache_path):
            try:
                with open(cache_path, 'rb') as f:
                    cache_data = pickle.load(f)
                    if (len(cache_data['file_paths']) == len(self.file_paths) and 
                        cache_data['file_paths'][0] == self.file_paths[0]):
                        
                        self.cumulative_sizes = cache_data['cumulative_sizes']
                        self.file_sizes = cache_data['file_sizes']
                        print(f"Loaded cached index from {cache_path} (Instant Load!)")
                        loaded_from_cache = True
            except Exception:
                pass # 缓存加载失败则重新扫描

        # 3. 如果没有缓存，执行智能推断
        if not loaded_from_cache:
            self._smart_scan_and_cache(cache_path)
        
        self.total_length = self.cumulative_sizes[-1]
        print(f"Total graphs found: {self.total_length}")
        
        self.indices = indices if indices is not None else list(range(self.total_length))
        self.current_file_idx = -1
        self.current_file_data = None

    def _smart_scan_and_cache(self, cache_path):
        """
        基于文件名的智能扫描：
        - 前 N-1 个文件：直接信任大小为 generation_batch_size (200)。
        - 第 N 个文件：读取真实大小。
        """
        self.cumulative_sizes = [0]
        self.file_sizes = []
        
        total_files = len(self.file_paths)
        print(f"Smart Scanning {total_files} files (Assumed Batch Size: {self.generation_batch_size})...")
        
        for i, p in enumerate(tqdm(self.file_paths, desc="Smart Indexing")):
            # 这里的 i 是全局索引
            # 如果不是列表中的最后一个文件，直接赋值，不进行 IO 操作
            if i < total_files - 1:
                count = self.generation_batch_size
            else:
                # 只有最后一个文件，真正读取硬盘
                print(f"Reading actual size of the LAST file: {os.path.basename(p)}")
                count = get_npz_length_safe(p)
            
            self.file_sizes.append(count)
            self.cumulative_sizes.append(self.cumulative_sizes[-1] + count)

        # 保存缓存
        try:
            with open(cache_path, 'wb') as f:
                pickle.dump({
                    'cumulative_sizes': self.cumulative_sizes,
                    'file_sizes': self.file_sizes,
                    'file_paths': self.file_paths
                }, f)
            print(f"Index cached to {cache_path}")
        except Exception as e:
            print(f"Warning: Could not save index cache: {e}")

    def _process_graph(self, data):
        if isinstance(data, Data): return data
        if isinstance(data, dict) and 'edge_index' in data:
            processed_data = {}
            for key, value in data.items():
                if isinstance(value, np.ndarray): processed_data[key] = torch.from_numpy(value)
                else: processed_data[key] = value
            return Data(**processed_data)
        return data

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        if isinstance(idx, list): return [self[i] for i in idx]
            
        global_idx = self.indices[idx]
        file_idx = bisect.bisect_right(self.cumulative_sizes, global_idx) - 1
        local_idx_in_file = global_idx - self.cumulative_sizes[file_idx]
        
        if self.current_file_idx != file_idx:
            self.current_file_idx = file_idx
            self.current_file_data = None 
            
            file_path = self.file_paths[file_idx]
            try:
                with np.load(file_path, allow_pickle=True) as data:
                    if 'graph' in data:
                        raw_data = data['graph'].item()
                        if isinstance(raw_data, dict): self.current_file_data = list(raw_data.values())
                        else: self.current_file_data = raw_data
                    else:
                        keys = natsort.natsorted(list(data.keys()))
                        self.current_file_data = [data[k] for k in keys]
            except Exception as e:
                raise RuntimeError(f"Failed to load file {file_path}: {e}")
        
        try:
            graph_data = self.current_file_data[local_idx_in_file]
        except IndexError:
             # 这通常意味着 generation_batch_size 设置错误，导致索引计算偏差
             raise IndexError(f"Index error in {self.file_paths[file_idx]}: requested {local_idx_in_file}, but file has {len(self.current_file_data)} items. Check generation_batch_size!")

        graph_data = self._process_graph(graph_data)
        if self.transform is not None: graph_data = self.transform(graph_data)
        return graph_data


# ==============================================================================
# LightningDataModule
# ==============================================================================
class graph_data_module(pl.LightningDataModule):
    def __init__(self, 
                 dataset: Union[list, tuple, np.array, str] = None,
                 train_ratio: float = 0.6,
                 val_ratio: float = 0.2,
                 test_ratio: float = 0.2,
                 batch_size: int = 64,
                 generation_batch_size: int = 200, 
                 val_batch_size: int = None,
                 test_batch_size: int = None,
                 split_file: str = None,
                 num_workers: int = 4,
                 prefetch_factor: int = 2,
                 cache_size: int = 100,
                 transform: Callable = None,
                 persistent_workers: bool = True,
                 preload: int = 0,
                 test_mode: bool = False,
                 data_format: str = 'auto',
                 # === [新增] ===
                 train_path: str = None,
                 val_path: str = None,
                 test_path: str = None,
                 # === [新增] 多LMDB顺序访问优化 ===
                 sequential_file_access: bool = False,  # 按LMDB文件顺序访问，避免DDP同步等待
                 # =============
                 ):
        super(graph_data_module, self).__init__()
        self.dataset_input = dataset
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.batch_size = batch_size
        self.generation_batch_size = generation_batch_size
        self.split_file = split_file
        self.val_batch_size = val_batch_size or batch_size
        self.test_batch_size = test_batch_size or self.val_batch_size
        self.num_workers = num_workers
        self.prefetch_factor = prefetch_factor
        self.cache_size = cache_size
        self.transform = transform
        self.persistent_workers = persistent_workers
        self.preload = preload
        self.test_mode = test_mode
        self.data_format = data_format

        # === [新增] 保存独立路径 ===
        self.custom_train_path = train_path
        self.custom_val_path = val_path
        self.custom_test_path = test_path
        # === [新增] 多LMDB顺序访问 ===
        self.sequential_file_access = sequential_file_access
        # ========================
        
    # 定义一个辅助函数来探测单个路径的格式
    def _detect_format(self, path):
        # 支持多LMDB路径（列表形式）
        if isinstance(path, (list, tuple)):
            # 如果是列表，检查第一个元素
            if len(path) > 0 and path[0].endswith('.lmdb'):
                return 'multi_lmdb'
            return 'unknown'
        if path.endswith('.lmdb'): return 'lmdb'
        if os.path.isdir(path): return 'multipart_npz'
        return 'npz'

    # 定义一个辅助函数来实例化 Dataset
    def _create_dataset_from_path(self, path, indices=None):
        # 自动探测该路径的格式
        fmt = self.data_format
        if fmt == 'auto':
            fmt = self._detect_format(path)
        
        # 支持多LMDB路径（列表形式）
        if fmt == 'multi_lmdb' or (isinstance(path, (list, tuple)) and len(path) > 0):
            print(f"[DataModule] Using MultiLMDBGraphDataset with {len(path)} LMDB files")
            print(f"[DataModule] sequential_file_access={self.sequential_file_access}")
            return MultiLMDBGraphDataset(
                path, 
                indices=indices, 
                transform=self.transform, 
                preload=self.preload,
                sequential_file_access=self.sequential_file_access,  # 传递顺序访问参数
                shuffle_within_file=True  # 文件内部仍然shuffle
            )
        elif fmt == 'lmdb':
            # 如果 indices 是 None，LMDBGraphDataset 默认读取全部
            return LMDBGraphDataset(path, indices=indices, transform=self.transform, preload=self.preload)
        elif fmt == 'multipart_npz':
            return MultiPartNPZDataset(path, indices=indices, transform=self.transform, generation_batch_size=self.generation_batch_size)
        else:
            return NPZGraphDataset(path, indices=indices, transform=self.transform, preload=self.preload)
    
    # def prepare_data(self):
    #     # 简化版检查
    #     if isinstance(self.dataset_input, str) and not os.path.exists(self.dataset_input):
    #          raise FileNotFoundError(f"Path does not exist: {self.dataset_input}")
    def prepare_data(self):
        # 简单的存在性检查，支持多LMDB路径（列表形式）
        def check_path(p):
            if isinstance(p, (list, tuple)):
                for sub_p in p:
                    if not os.path.exists(sub_p):
                        raise FileNotFoundError(f"Path not found: {sub_p}")
            elif isinstance(p, str) and not os.path.exists(p):
                raise FileNotFoundError(f"Path not found: {p}")
        
        if self.custom_train_path:
            check_path(self.custom_train_path)
        elif self.dataset_input:
            check_path(self.dataset_input)

    def get_dataset_length(self):
        if isinstance(self.dataset_input, str):
            if self.dataset_input.endswith('.lmdb'):
                # LMDB logic: 读取真实长度
                try:
                    env = lmdb.open(self.dataset_input, readonly=True, lock=False)
                    with env.begin() as txn:
                        # 确保之前的转换脚本写入了 'num_graphs' key
                        length_bytes = txn.get('num_graphs'.encode())
                        if length_bytes:
                            length = int(length_bytes.decode())
                        else:
                            # 如果没写入 num_graphs，尝试遍历 (较慢但安全)
                            length = int(txn.stat()['entries'])
                    env.close()
                    return length
                except Exception as e:
                    print(f"Warning: Failed to read LMDB length: {e}")
                    return 0
            elif os.path.isdir(self.dataset_input):
                # Multipart NPZ logic
                temp_ds = MultiPartNPZDataset(self.dataset_input, 
                                              generation_batch_size=self.generation_batch_size)
                return temp_ds.total_length
            # ... 其他格式逻辑
        return 0 # Fallback
            
    def setup(self, stage=None):
        """Set dataset split"""

        # === [修改逻辑] 优先检查是否提供了独立的路径 ===
        if self.custom_train_path and self.custom_val_path and self.custom_test_path:
            print(f"Loading independent datasets from:\n  Train: {self.custom_train_path}\n  Val:   {self.custom_val_path}\n  Test:  {self.custom_test_path}")
            
            # 直接加载独立文件，不需要切分 indices (传入 indices=None 代表全量读取)
            if stage == 'fit' or stage is None:
                self.train_data = self._create_dataset_from_path(self.custom_train_path, indices=None)
                self.val_data = self._create_dataset_from_path(self.custom_val_path, indices=None)
            
            if stage == 'test' or stage is None:
                self.test_data = self._create_dataset_from_path(self.custom_test_path, indices=None)
                
            return # 处理完毕，直接返回
        # ============================================
        # === 修复核心逻辑开始 ===
        if isinstance(self.dataset_input, str):
             # 优先级 1: 明确是 LMDB
             if self.dataset_input.endswith('.lmdb'): 
                 self.data_format = 'lmdb'
             # 优先级 2: 是文件夹但不是 LMDB -> Multipart NPZ
             elif os.path.isdir(self.dataset_input): 
                 self.data_format = 'multipart_npz'
             # 优先级 3: 单个文件 -> NPZ
             else: 
                 self.data_format = 'npz'
        # === 修复核心逻辑结束 ===
        
        # 获取长度 (会触发 MultiPartNPZDataset 的初始化和扫描)
        if self.data_format == 'multipart_npz':
             # 直接实例化一个对象来获取 total_length，它会自动缓存索引
             temp_ds = MultiPartNPZDataset(self.dataset_input, generation_batch_size=self.generation_batch_size)
             dataset_length = temp_ds.total_length
        else:
             # 兼容旧逻辑
             dataset_length = self.get_dataset_length()

        # 定义创建数据集的 helper
        def create_dataset_instance(indices):
            if self.data_format == 'lmdb':
                return LMDBGraphDataset(self.dataset_input, indices=indices, transform=self.transform, preload=self.preload)
            elif self.data_format == 'npz':
                return NPZGraphDataset(self.dataset_input, indices=indices, transform=self.transform, preload=self.preload)
            elif self.data_format == 'multipart_npz':
                return MultiPartNPZDataset(self.dataset_input, indices=indices, transform=self.transform,
                                           generation_batch_size=self.generation_batch_size)
            else:
                return Subset(self.dataset, indices=indices)

        # Split 逻辑 (保持不变)
        if self.test_mode:
            print("Test mode: Use the entire dataset as the test set")
            all_indices = list(range(dataset_length))
            self.test_data = create_dataset_instance(all_indices)
            self.train_data = create_dataset_instance([])
            self.val_data = create_dataset_instance([])
        else:
            if self.split_file is not None and os.path.exists(self.split_file):
                print(f"Load the split index from {self.split_file}")
                split_data = np.load(self.split_file)
                train_indices = split_data["train_idx"].tolist()
                val_indices = split_data["val_idx"].tolist()
                test_indices = split_data["test_idx"].tolist()
            else:
                print("Create a new dataset split")
                random_state = np.random.RandomState(seed=42)
                indices = list(range(dataset_length))
                random_state.shuffle(indices)
                num_train = round(self.train_ratio * dataset_length)
                num_val = round(self.val_ratio * dataset_length)
                train_indices = indices[:num_train]
                val_indices = indices[num_train:num_train+num_val]
                test_indices = indices[num_train+num_val:]
                if self.split_file is not None:
                    np.savez(self.split_file, train_idx=np.array(train_indices), val_idx=np.array(val_indices), test_idx=np.array(test_indices))
                    print(f"The split index has been saved to {self.split_file}")

            if stage == 'fit' or stage is None:
                self.train_data = create_dataset_instance(train_indices)
                self.val_data = create_dataset_instance(val_indices)
            if stage == 'test' or stage is None:
                self.test_data = create_dataset_instance(test_indices)

    def train_dataloader(self):
        # [核心修复] 在 DDP 子进程中强制将策略改为 file_system
        # 这行代码必须放在这里，才能确保在 Worker 启动前生效
        # try:
        #     torch.multiprocessing.set_sharing_strategy('file_system')
        # except RuntimeError:
        #     pass # 如果已经设置过，忽略错误

        # return DataLoader(self.train_data, batch_size=self.batch_size, shuffle=True, pin_memory=True, num_workers=self.num_workers, prefetch_factor=self.prefetch_factor, persistent_workers=self.persistent_workers)
        return DataLoader(self.train_data, batch_size=self.batch_size, shuffle=True, pin_memory=True, num_workers=self.num_workers, prefetch_factor=self.prefetch_factor, persistent_workers=True)
    def val_dataloader(self):
        # try:
        #     torch.multiprocessing.set_sharing_strategy('file_system')
        # except RuntimeError:
        #     pass # 如果已经设置过，忽略错误
        # #region agent log
        _debug_log("graph_data.py:val_dataloader", "Creating val_dataloader", {"val_data_len": len(self.val_data), "batch_size": self.val_batch_size, "num_workers": self.num_workers}, "A")
        # #endregion
        
        # [DDP修复] 使用 DistributedSampler 确保所有 rank 收到相同数量的样本
        # 这可以避免 validation epoch 结束时的 metrics 同步死锁
        import torch.distributed as dist
        from torch.utils.data.distributed import DistributedSampler
        
        sampler = None
        shuffle = False
        if dist.is_initialized():
            sampler = DistributedSampler(
                self.val_data, 
                shuffle=False,
                drop_last=True  # 关键：丢弃不能被 world_size 整除的样本，确保各 rank 样本数一致
            )
            # 当使用 sampler 时，shuffle 必须为 False
            shuffle = False
        
        return DataLoader(
            self.val_data, 
            batch_size=self.val_batch_size, 
            shuffle=shuffle, 
            sampler=sampler,
            pin_memory=True, 
            num_workers=self.num_workers, 
            prefetch_factor=self.prefetch_factor, 
            persistent_workers=self.persistent_workers
        )
    
    def test_dataloader(self):
        # try:
        #     torch.multiprocessing.set_sharing_strategy('file_system')
        # except RuntimeError:
        #     pass # 如果已经设置过，忽略错误
        
        # [DDP修复] 使用 DistributedSampler 确保所有 rank 收到相同数量的样本
        import torch.distributed as dist
        from torch.utils.data.distributed import DistributedSampler
        
        sampler = None
        shuffle = False
        if dist.is_initialized():
            sampler = DistributedSampler(
                self.test_data, 
                shuffle=False,
                drop_last=True  # 关键：丢弃不能被 world_size 整除的样本
            )
        
        return DataLoader(
            self.test_data, 
            batch_size=self.test_batch_size, 
            shuffle=shuffle, 
            sampler=sampler,
            pin_memory=True, 
            num_workers=self.num_workers, 
            prefetch_factor=self.prefetch_factor, 
            persistent_workers=self.persistent_workers
        )
        
    def save_split(self, split_file):
        if not hasattr(self, 'train_data'): raise RuntimeError("Dataset not set up")
        np.savez(split_file, train_idx=np.array(self.train_data.indices), val_idx=np.array(self.val_data.indices), test_idx=np.array(self.test_data.indices))
        print(f"Split indices saved to {split_file}")