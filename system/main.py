# system/main.py
#!/usr/bin/env python
import copy
import argparse
import os
import time
import warnings
import numpy as np
import logging

import torch
import torch.nn as nn
import torchvision

from flcore.servers.serveravg import FedAvg
from flcore.servers.serverlocal import Local
from flcore.servers.serverper import FedPer
from flcore.servers.servercac import FedCAC
from flcore.servers.servermd import FedMD  # <-- FedMD 入口

from flcore.trainmodel.models import *
from flcore.trainmodel.resnet import *
from flcore.trainmodel.transformer import *

from utils.result_utils import average_data
from utils.mem_utils import MemReporter

logger = logging.getLogger()
logger.setLevel(logging.ERROR)

warnings.simplefilter("ignore")
torch.manual_seed(0)


def str2bool(v):
    """Robust bool parser: supports True/False, 1/0, yes/no, and bare flags via nargs='?' const=True."""
    if isinstance(v, bool):
        return v
    if v is None:
        return True
    s = str(v).strip().lower()
    if s in ("1", "true", "t", "yes", "y", "on"):
        return True
    if s in ("0", "false", "f", "no", "n", "off"):
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {v}")


def run(args):
    time_list = []
    reporter = MemReporter()
    model_str = args.model

    for i in range(args.prev, args.times):
        print(f"\n============= Running time: {i}th =============")
        print("Creating server and clients ...")
        start = time.time()

        # Generate args.model
        if model_str == "MLR":  # convex
            if "MNIST" in args.dataset:
                args.model = Mclr_Logistic(1 * 28 * 28, num_classes=args.num_classes).to(args.device)
            elif "Cifar10" in args.dataset:
                args.model = Mclr_Logistic(3 * 32 * 32, num_classes=args.num_classes).to(args.device)
            else:
                args.model = Mclr_Logistic(60, num_classes=args.num_classes).to(args.device)

        elif model_str == "CNN":  # non-convex
            if "MNIST" in args.dataset:
                args.model = FedAvgCNN(in_features=1, num_classes=args.num_classes, dim=1024).to(args.device)
            elif "Cifar10" in args.dataset:
                args.model = FedAvgCNN(in_features=3, num_classes=args.num_classes, dim=1600).to(args.device)
            elif "Omniglot" in args.dataset:
                args.model = FedAvgCNN(in_features=1, num_classes=args.num_classes, dim=33856).to(args.device)
            elif "Digit5" in args.dataset:
                args.model = Digit5CNN().to(args.device)
            else:
                args.model = FedAvgCNN(in_features=3, num_classes=args.num_classes, dim=10816).to(args.device)

        elif model_str == "ResNet18":
            args.model = torchvision.models.resnet18(pretrained=False, num_classes=args.num_classes).to(args.device)

        elif model_str == "ResNet10":
            args.model = resnet10(num_classes=args.num_classes).to(args.device)

        else:
            raise NotImplementedError

        print(args.model)

        # select algorithm
        if args.algorithm == "FedAvg":
            args.head = copy.deepcopy(args.model.fc)
            args.model.fc = nn.Identity()
            args.model = BaseHeadSplit(args.model, args.head)
            server = FedAvg(args, i)

        elif args.algorithm == "Local":
            server = Local(args, i)

        elif args.algorithm == "FedPer":
            args.head = copy.deepcopy(args.model.fc)
            args.model.fc = nn.Identity()
            args.model = BaseHeadSplit(args.model, args.head)
            server = FedPer(args, i)

        elif args.algorithm == 'FedCAC':
            server = FedCAC(args, i)

        elif args.algorithm == "FedMD":
            server = FedMD(args, i)

        else:
            raise NotImplementedError

        server.train()
        time_list.append(time.time() - start)

    print(f"\nAverage time cost: {round(np.average(time_list), 2)}s.")

    # Global average
    average_data(dataset=args.dataset, algorithm=args.algorithm, goal=args.goal, times=args.times)

    print("All done!")
    reporter.report()


if __name__ == "__main__":
    total_start = time.time()

    parser = argparse.ArgumentParser()
    # general
    parser.add_argument('-go', "--goal", type=str, default="test", help="本次实验的目标")
    parser.add_argument('-dev', "--device", type=str, default="cuda", choices=["cpu", "cuda"])
    parser.add_argument('-did', "--device_id", type=str, default="0")
    parser.add_argument('-data', "--dataset", type=str, default="Cifar10")
    parser.add_argument('-ncl', "--num_classes", type=int, default=10)
    parser.add_argument('-m', "--model", type=str, default="CNN")
    parser.add_argument('-lbs', "--batch_size", type=int, default=10)
    parser.add_argument('-lr', "--local_learning_rate", type=float, default=0.005, help="本地学习率")

    parser.add_argument('-ld', "--learning_rate_decay", type=str2bool, nargs='?', const=True, default=False)
    parser.add_argument('-ldg', "--learning_rate_decay_gamma", type=float, default=0.99)

    parser.add_argument('-gr', "--global_rounds", type=int, default=200)
    parser.add_argument('-tc', "--top_cnt", type=int, default=100, help="用于 auto_break 的计数阈值")
    parser.add_argument('-ls', "--local_epochs", type=int, default=1, help="每个本地 epoch 内的多步更新次数")
    parser.add_argument('-algo', "--algorithm", type=str, default="FedMD")
    parser.add_argument('-jr', "--join_ratio", type=float, default=1.0, help="每轮参与训练的客户端比例")
    parser.add_argument('-rjr', "--random_join_ratio", type=str2bool, nargs='?', const=True, default=False,
                        help="每轮随机采样参与比例")
    parser.add_argument('-nc', "--num_clients", type=int, default=10, help="客户端总数量")
    parser.add_argument('-pv', "--prev", type=int, default=0, help="从第几次运行开始（用于续跑/跳过前面次数）")
    parser.add_argument('-t', "--times", type=int, default=1, help="重复运行次数")
    parser.add_argument('-eg', "--eval_gap", type=int, default=1, help="评估间隔（每隔多少轮评估一次）")
    parser.add_argument('-sfn', "--save_folder_name", type=str, default='items')

    parser.add_argument('-ab', "--auto_break", type=str2bool, nargs='?', const=True, default=False)
    parser.add_argument('-dlg', "--dlg_eval", type=str2bool, nargs='?', const=True, default=False)
    parser.add_argument('-dlgg', "--dlg_gap", type=int, default=100)
    parser.add_argument('-bnpc', "--batch_num_per_client", type=int, default=2)
    parser.add_argument('-nnc', "--num_new_clients", type=int, default=0)
    parser.add_argument('-ften', "--fine_tuning_epoch_new", type=int, default=0)
    parser.add_argument('-fd', "--feature_dim", type=int, default=512)
    parser.add_argument('-vs', "--vocab_size", type=int, default=80,
                        help="文本任务词表大小：Shakespeare 用 80；AG_News / SogouNews 用 32000")
    parser.add_argument('-ml', "--max_len", type=int, default=200)
    parser.add_argument('-fs', "--few_shot", type=int, default=0)

    # practical
    parser.add_argument('-cdr', "--client_drop_rate", type=float, default=0.0, help="客户端掉线比例：参与训练但中途退出的概率")
    parser.add_argument('-tsr', "--train_slow_rate", type=float, default=0.0, help="本地训练变慢客户端比例")
    parser.add_argument('-ssr', "--send_slow_rate", type=float, default=0.0, help="上传全局模型变慢客户端比例")
    parser.add_argument('-ts', "--time_select", type=str2bool, nargs='?', const=True, default=False,
                        help="是否按时间开销对客户端分组并在每轮选择")
    parser.add_argument('-tth', "--time_threthold", type=float, default=10000, help="剔除慢客户端的时间阈值")

    # FedCAC
    parser.add_argument('-bt', "--beta", type=float, default=100)
    parser.add_argument('-tau', "--tau", type=float, default=0.5)

    # FedMD
    parser.add_argument('--fedmd_forward_steps', type=int, default=250, help="前向扩散过程的总时间步数")
    parser.add_argument('--fedmd_reverse_steps', type=int, default=25, help="反向生成时的去噪步数")
    parser.add_argument('--fedmd_beta_start', type=float, default=1e-4, help="噪声调度 beta 的起始值")
    parser.add_argument('--fedmd_beta_end', type=float, default=2e-2, help="噪声调度 beta 的结束值")
    parser.add_argument('--fedmd_beta_schedule', type=str, default="linear", choices=["linear", "cosine"],
                        help="噪声调度策略：linear=线性，cosine=余弦")
    parser.add_argument('--fedmd_diffusion_lr', type=float, default=1e-4, help="扩散模型学习率")
    parser.add_argument('--fedmd_train_iters', type=int, default=25, help="服务端每轮训练扩散模型的迭代次数")
    parser.add_argument('--fedmd_train_batch_size', type=int, default=10, help="扩散模型训练批次大小")

    parser.add_argument('--fedmd_mask_ratio_min', type=float, default=0.5, help="掩码比例下限")
    parser.add_argument('--fedmd_mask_ratio_max', type=float, default=0.6, help="掩码比例上限")
    parser.add_argument('--fedmd_ema_gamma', type=float, default=0.3, help="EMA 平滑权重（gamma）")

    parser.add_argument('--fedmd_unet_hidden_dim', type=int, default=16,
                        help="扩散模型 U-Net 的隐藏层维度（作为 1D U-Net base channels）")
    parser.add_argument('--fedmd_unet_channel_mults', type=str, default="1,2",
                        help="1D U-Net 各层通道倍数，如 '1,2,4' 或 '1,2,4,8'（越长越大）")
    parser.add_argument('--fedmd_unet_num_res_blocks', type=int, default=1,
                        help="每个 U-Net level 的 ResBlock 数（越大越深）")
    parser.add_argument('--fedmd_unet_time_dim', type=int, default=64,
                        help="时间步 embedding 维度（越大越重）")
    parser.add_argument('--fedmd_unet_dropout', type=float, default=0.0,
                        help="ResBlock 中 dropout（不改变参数量，但影响训练）")
    parser.add_argument(
        '--fedmd_denoise_parallel', type=str2bool, nargs='?', const=True, default=False,
        help="服务端 denoiser 训练是否使用 batch 向量化并行（True=并行，False=保持旧的逐样本串行）"
    )

    args = parser.parse_args()

    # device resolve: keep CLI choices, but set final device string to 'cuda:{id}'
    if args.device == "cuda":
        if not torch.cuda.is_available():
            print("\ncuda is not avaiable.\n")
            args.device = "cpu"
        else:
            did = int(args.device_id)
            args.device = f"cuda:{did}"

    print("=" * 50)
    for arg in vars(args):
        print(arg, '=', getattr(args, arg))
    print("=" * 50)

    run(args)
