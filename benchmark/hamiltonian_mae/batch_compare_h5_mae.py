#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
batch_compare_h5_mae.py -- 批量计算预测 H5 文件与基准 H5 文件之间的 Hamiltonian MAE

功能说明:
  遍历预测目录与基准目录下同名结构子文件夹, 逐结构对比 Hamiltonian 矩阵,
  分别计算实部 MAE、虚部 MAE 以及 val_loss = (MAE_real + MAE_imag) / 2,
  最终输出逐结构的 CSV 文件并打印汇总统计信息。

用法示例:
  python batch_compare_h5_mae.py \
      --pred-dir /path/to/predictions \
      --ref-dir  /path/to/benchmark \
      --output   /path/to/result.csv \
      --workers 32 --limit 0
"""

import argparse
import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import h5py
import numpy as np

# ---------------------------------------------------------------------------
# 常量: 预测文件可能的文件名, 以及基准文件名
# ---------------------------------------------------------------------------
PRED_FILENAMES = ["hamiltonian_pred.h5", "prediction_hamiltonian.h5"]
BM_FILENAME = "hamiltonian.h5"


# ---------------------------------------------------------------------------
# 核心计算函数
# ---------------------------------------------------------------------------
def compute_mae_one_structure(struct_name: str,
                              pred_dir: str,
                              bm_dir: str) -> dict:
    """计算单个结构的 Hamiltonian MAE。

    Parameters
    ----------
    struct_name : str
        结构子目录名称。
    pred_dir : str
        预测 H5 文件所在的顶层目录。
    bm_dir : str
        基准 H5 文件所在的顶层目录。

    Returns
    -------
    dict
        包含 structure, MAE_real, MAE_imag, val_loss 的字典;
        如果出错则包含 error 字段。
    """
    result = {"structure": struct_name}

    # 定位预测文件
    pred_h5_path = None
    for fname in PRED_FILENAMES:
        candidate = os.path.join(pred_dir, struct_name, fname)
        if os.path.isfile(candidate):
            pred_h5_path = candidate
            break
    if pred_h5_path is None:
        result["error"] = "预测 H5 文件不存在"
        return result

    # 定位基准文件
    bm_h5_path = os.path.join(bm_dir, struct_name, BM_FILENAME)
    if not os.path.isfile(bm_h5_path):
        result["error"] = "基准 H5 文件不存在"
        return result

    try:
        with h5py.File(pred_h5_path, "r") as pred_f, \
             h5py.File(bm_h5_path, "r") as bm_f:

            all_abs_real = []
            all_abs_imag = []

            # 遍历基准文件中所有 atom_pair 键
            for key in bm_f.keys():
                if key not in pred_f:
                    continue

                bm_data = bm_f[key][()]       # numpy array
                pred_data = pred_f[key][()]

                if bm_data.shape != pred_data.shape:
                    result["error"] = (
                        f"形状不匹配: key={key}, "
                        f"pred={pred_data.shape}, bm={bm_data.shape}"
                    )
                    return result

                # 实部与虚部误差
                diff_real = np.abs(pred_data.real - bm_data.real)
                diff_imag = np.abs(pred_data.imag - bm_data.imag)

                all_abs_real.append(diff_real.ravel())
                all_abs_imag.append(diff_imag.ravel())

            if not all_abs_real:
                result["error"] = "无匹配的 atom_pair 键"
                return result

            mae_real = float(np.mean(np.concatenate(all_abs_real)))
            mae_imag = float(np.mean(np.concatenate(all_abs_imag)))
            val_loss = (mae_real + mae_imag) / 2.0

            result["MAE_real"] = mae_real
            result["MAE_imag"] = mae_imag
            result["val_loss"] = val_loss

    except Exception as exc:
        result["error"] = str(exc)

    return result


# ---------------------------------------------------------------------------
# 主函数
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="批量计算预测 H5 与基准 H5 之间的 Hamiltonian MAE"
    )
    parser.add_argument(
        "--pred-dir", required=True,
        help="预测 H5 文件所在的顶层目录"
    )
    parser.add_argument(
        "--ref-dir", required=True,
        help="基准 H5 文件所在的顶层目录"
    )
    parser.add_argument(
        "--output", required=True,
        help="输出 CSV 文件路径"
    )
    parser.add_argument(
        "--workers", type=int, default=64,
        help="并行进程数 (默认: 64)"
    )
    parser.add_argument(
        "--limit", type=int, default=0,
        help="仅处理前 N 个结构, 0 表示全部 (默认: 0)"
    )
    args = parser.parse_args()

    pred_dir = os.path.abspath(args.pred_dir)
    bm_dir = os.path.abspath(args.ref_dir)
    output_csv = args.output
    workers = args.workers
    limit = args.limit

    # 校验目录是否存在
    if not os.path.isdir(pred_dir):
        print(f"[错误] 预测目录不存在: {pred_dir}", file=sys.stderr)
        sys.exit(1)
    if not os.path.isdir(bm_dir):
        print(f"[错误] 基准目录不存在: {bm_dir}", file=sys.stderr)
        sys.exit(1)

    # 获取基准目录下所有结构子目录
    struct_names = sorted([
        d for d in os.listdir(bm_dir)
        if os.path.isdir(os.path.join(bm_dir, d))
    ])

    if limit > 0:
        struct_names = struct_names[:limit]

    total = len(struct_names)
    print(f"共发现 {total} 个结构, 使用 {workers} 个进程并行计算 ...")

    # 并行计算
    results = []
    errors = []
    t0 = time.time()

    with ProcessPoolExecutor(max_workers=workers) as executor:
        future_map = {
            executor.submit(
                compute_mae_one_structure, name, pred_dir, bm_dir
            ): name
            for name in struct_names
        }

        for i, future in enumerate(as_completed(future_map), start=1):
            res = future.result()
            if "error" in res:
                errors.append(res)
            else:
                results.append(res)

            if i % 200 == 0 or i == total:
                elapsed = time.time() - t0
                print(f"  进度: {i}/{total}  耗时: {elapsed:.1f}s")

    # 写入 CSV
    fieldnames = ["structure", "MAE_real(eV)", "MAE_imag(eV)", "val_loss(eV)"]
    os.makedirs(os.path.dirname(os.path.abspath(output_csv)), exist_ok=True)

    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in sorted(results, key=lambda x: x["structure"]):
            writer.writerow({
                "structure": r["structure"],
                "MAE_real(eV)": r["MAE_real"],
                "MAE_imag(eV)": r["MAE_imag"],
                "val_loss(eV)": r["val_loss"],
            })

    # 汇总统计
    print(f"\n===== 计算完成 =====")
    print(f"成功: {len(results)}  |  失败: {len(errors)}  |  总计: {total}")
    print(f"结果已写入: {output_csv}")

    if results:
        mae_reals = [r["MAE_real"] for r in results]
        mae_imags = [r["MAE_imag"] for r in results]
        val_losses = [r["val_loss"] for r in results]
        print(f"\n--- 汇总 (eV) ---")
        print(f"MAE_real  均值: {np.mean(mae_reals):.6e}  "
              f"中位数: {np.median(mae_reals):.6e}")
        print(f"MAE_imag  均值: {np.mean(mae_imags):.6e}  "
              f"中位数: {np.median(mae_imags):.6e}")
        print(f"val_loss  均值: {np.mean(val_losses):.6e}  "
              f"中位数: {np.median(val_losses):.6e}")

    if errors:
        print(f"\n--- 失败结构 (前 20 条) ---")
        for e in errors[:20]:
            print(f"  {e['structure']}: {e.get('error', '未知错误')}")


if __name__ == "__main__":
    main()
