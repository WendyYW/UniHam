#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
cal_h5_mae_avg.py -- 从 CSV 文件中计算 Hamiltonian MAE 各列的均值

功能说明:
  读取 batch_compare_h5_mae.py 生成的逐结构 CSV 文件,
  对 MAE_real(eV)、MAE_imag(eV)、val_loss(eV) 三列分别计算均值并输出。

用法示例:
  python cal_h5_mae_avg.py --csv /path/to/result.csv
"""

import argparse
import sys

import pandas as pd


def main():
    parser = argparse.ArgumentParser(
        description="计算 Hamiltonian MAE CSV 文件中各指标的均值"
    )
    parser.add_argument(
        "--csv", required=True,
        help="输入的 CSV 文件路径 (由 batch_compare_h5_mae.py 生成)"
    )
    args = parser.parse_args()

    # 读取 CSV
    try:
        df = pd.read_csv(args.csv)
    except FileNotFoundError:
        print(f"[错误] 文件不存在: {args.csv}", file=sys.stderr)
        sys.exit(1)
    except Exception as exc:
        print(f"[错误] 读取 CSV 失败: {exc}", file=sys.stderr)
        sys.exit(1)

    # 需要计算均值的列
    columns = ["MAE_real(eV)", "MAE_imag(eV)", "val_loss(eV)"]

    # 检查列是否存在
    missing = [c for c in columns if c not in df.columns]
    if missing:
        print(f"[错误] CSV 中缺少以下列: {missing}", file=sys.stderr)
        print(f"       CSV 实际列名: {list(df.columns)}", file=sys.stderr)
        sys.exit(1)

    print(f"读取 {len(df)} 条记录, 来自: {args.csv}\n")

    # 计算并输出均值
    for col in columns:
        mean_val = df[col].mean()
        print(f"{col}  均值: {mean_val:.6e}")


if __name__ == "__main__":
    main()
