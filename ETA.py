from __future__ import print_function
import os
import math
import time
import torch
import argparse
import logging
from utils import *
import torch.nn as nn
from tqdm import tqdm
from torch.nn import functional as F
logger = logging.getLogger('logger')


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch-size', default=128, type=int)
    parser.add_argument('--epochs', default=110, type=int)
    parser.add_argument('--data-dir', default='dataset', type=str)
    parser.add_argument('--data', type=str, default='CIFAR10', choices=['CIFAR10', 'CIFAR100', 'TinyIN'])
    parser.add_argument('--lr-max', default=0.1, type=float)
    parser.add_argument('--weight-decay', default=5e-4, type=float)
    parser.add_argument('--momentum', default=0.9, type=float)
    parser.add_argument('--epsilon', default=8., type=float, help='Perturbation budget')
    parser.add_argument('--alpha', default=8., type=float, help='Step size')
    # TDAT
    parser.add_argument('--gamma', default=0.2, type=float, help='Label relaxation factor')
    parser.add_argument('--beta', default=0.6, type=float)
    parser.add_argument('--lamda', default=0.8, type=float, help='Penalize regularization term')
    parser.add_argument('--batch-m', default=0.75, type=float)
    # COLA
    parser.add_argument('--cola_df', default=0.7, type=float, help='COLA factor for correctly classified samples')
    parser.add_argument('--cola_if', default=1.0, type=float, help='COLA factor for misclassified samples')

    parser.add_argument('--eval-interval', default=1, type=int, help='Evaluate every N epochs')
    parser.add_argument('--out-dir', default='Results/Train/ETA', type=str, help='Output directory')
    parser.add_argument('--seed', default=0, type=int, help='Random seed')
    arguments = parser.parse_args()
    return arguments

args = get_args()
if args.data == 'CIFAR10':
    from models.CIFAR10.resnet import ResNet18
    num_classes = 10
elif args.data == 'CIFAR100':
    from models.CIFAR100.resnet import ResNet18
    num_classes = 100
elif args.data == 'TinyIN':
    from models.TinyIN.resnet import ResNet18
    args.data_dir = '/home/jiangchengze/Dataset'
    num_classes = 200
else:
    raise ValueError

output_path = os.path.join(args.out_dir, args.data)
output_path = os.path.join(output_path, f'ETA_ep_{args.epochs}_LS_{args.gamma}_lam_{args.lamda}_beta_{args.beta}_bm_{args.batch_m}_df_{args.cola_df}_if_{args.cola_if}')
if not os.path.exists(output_path):
    os.makedirs(output_path)
logfile = os.path.join(output_path, f'train_info.log')
if os.path.exists(logfile):
    os.remove(logfile)
logging.basicConfig(
    format='[%(asctime)s] - %(message)s',
    datefmt='%Y/%m/%d %H:%M:%S',
    level=logging.INFO,
    filename=os.path.join(output_path, f'train_info.log'))
logger.info(args)

np.random.seed(args.seed)
torch.manual_seed(args.seed)
torch.cuda.manual_seed(args.seed)

epsilon = (args.epsilon / 255.) / std
alpha = (args.alpha / 255.) / std

if args.data == 'CIFAR10':
    train_loader, test_loader = get_loaders(args.data_dir, args.batch_size)
    model = ResNet18(num_classes)
elif args.data == 'CIFAR100':
    train_loader, test_loader = get_loaders_CIFAR100(args.data_dir, args.batch_size)
    model = ResNet18()
elif args.data == 'TinyIN':
    train_loader, test_loader = get_loaders_TinyIN(args.data_dir, args.batch_size)
    model = ResNet18()
else:
    raise ValueError

target_model = model.cuda()
opt = torch.optim.SGD(target_model.parameters(), lr=args.lr_max, momentum=args.momentum, weight_decay=args.weight_decay)
decay_arr = [0, args.epochs-10, args.epochs-5, args.epochs]
lr_steps = decay_arr[3] * len(train_loader)
scheduler = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[lr_steps * decay_arr[1]/decay_arr[3], lr_steps * decay_arr[2] / decay_arr[3]], gamma=0.1)


@torch.no_grad()
def smooth_labels(y: torch.Tensor, factor: float, num_classes: int):
    one_hot = F.one_hot(y, num_classes=num_classes).float()
    return one_hot * factor + (1.0 - one_hot) * ((1.0 - factor) / (num_classes - 1))

def LabelSmoothLoss(logits: torch.Tensor, soft_targets: torch.Tensor):
    log_prob = F.log_softmax(logits, dim=-1)
    return torch.mean(torch.sum(-soft_targets * log_prob, dim=-1))

def Atk_FGSM(model, x, soft_y, eps, alpha, init_momentum):
    delta = init_momentum.detach().clone()
    delta.requires_grad_(True)

    output = model(x + delta)
    loss = LabelSmoothLoss(output, soft_y)
    loss.backward()

    with torch.no_grad():
        grad = delta.grad
        d = torch.clamp(delta + alpha * torch.sign(grad), min=-eps, max=eps)
        d = torch.clamp(d, lower_limit - x, upper_limit - x)
    return d.detach()


def perturbation_init(batch, epsilon, alpha):
    if args.data == 'CIFAR10' or args.data == 'CIFAR100':
        delta_init = torch.empty(batch, 3, 32, 32, device='cuda').uniform_(-1.0, 1.0)
    elif args.data == 'TinyIN':
        delta_init = torch.empty(batch, 3, 64, 64, device='cuda').uniform_(-1.0, 1.0)
    delta_init = torch.clamp(alpha * torch.sign(delta_init), -epsilon, epsilon)
    return delta_init

def train(args, model, train_loader, opt, scheduler, epoch, init_momentum):
    model.train()
    epoch_time = 0.0
    train_loss = 0.0
    train_acc = 0
    train_n = 0

    gamma = math.tan(1 - (epoch / args.epochs)) * args.beta
    gamma = max(gamma, args.gamma)

    for _, (x, y) in enumerate(tqdm(train_loader, ncols=80)):
        x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
        B = x.size(0)
        
        if init_momentum is None or init_momentum.size(0) != B:
            init_momentum = perturbation_init(B, epsilon, alpha)
        else:
            init_momentum = init_momentum.detach()

        batch_start_time = time.time()

        soft_y = smooth_labels(y, gamma, num_classes)
        output_nat = model(x)
        delta = Atk_FGSM(model, x, soft_y, epsilon, alpha, init_momentum)

        init_momentum = args.batch_m * init_momentum + (1.0 - args.batch_m) * delta
        init_momentum = torch.clamp(init_momentum, -epsilon, epsilon)
        init_momentum = torch.clamp(delta, lower_limit - x, upper_limit - x)

        x_adv = x + delta
        output_adv = model(x_adv)

        # ================= Taxonomy Driven Loss =================
        loss_adv_per_sample = nn.CrossEntropyLoss(label_smoothing=(1.0 - gamma), reduction='none')(output_adv, y)
        nat_probs = F.softmax(output_nat, dim=1)
        true_probs = nat_probs.gather(1, y.view(-1, 1)).squeeze(1)
        weight = torch.tanh(1.0000001 - true_probs)
        loss_MSE_per_sample = torch.sum((output_nat - output_adv) ** 2, dim=1) * weight
        total_loss_per_sample = loss_adv_per_sample + args.lamda * loss_MSE_per_sample
        # ===================================================================================

        # ================= Catastrophic Overfitting Aware Loss Adaptation (COLA) =================
        with torch.no_grad():
            clean_preds = output_nat.max(1)[1]
            correctly_classified_mask = (clean_preds == y)
            cola_weights = torch.full_like(y, args.cola_if, dtype=torch.float)
            cola_weights[correctly_classified_mask] = args.cola_df
        
        loss = (total_loss_per_sample * cola_weights).mean()
        # =====================================================================================================

        opt.zero_grad(set_to_none=True)
        model.zero_grad()
        loss.backward()
        opt.step()
        scheduler.step()

        train_loss += loss.detach().item() * B
        train_acc  += (output_adv.max(1)[1] == y).sum().item()
        train_n    += B
        epoch_time += time.time() - batch_start_time

    lr = opt.param_groups[0]['lr']
    return lr, train_loss / max(1, train_n), epoch_time, init_momentum


def main():
    best_result = 0.0
    epoch_clean_list, epoch_pgd_list, epoch_loss_list = [], [], []

    init_momentum = perturbation_init(args.batch_size, epsilon, alpha)

    logger.info('Epoch \t Seconds \t LR \t Test Acc \t PGD Acc')
    for epoch in range(args.epochs):
        lr, train_loss, epoch_time, init_momentum = train(args, target_model, train_loader, opt, scheduler, epoch, init_momentum)
        
        do_eval = (epoch % args.eval_interval == 0) or (epoch >= args.epochs - 10)
        test_acc, adv_acc = None, None
        
        if do_eval:
            if args.data == 'CIFAR10':
                model_test = ResNet18(num_classes).cuda().eval()
            elif args.data == 'CIFAR100':
                model_test = ResNet18().cuda().eval()
            elif args.data == 'TinyIN':
                model_test = ResNet18().cuda().eval()
            else:
                raise ValueError
            model_test.load_state_dict(target_model.state_dict())
            model_test.float()
            _, adv_acc  = evaluate_pgd(test_loader, model_test, 10, 1, epsilon)
            _, test_acc = evaluate_standard(test_loader, model_test)

        epoch_clean_list.append(test_acc)
        epoch_pgd_list.append(adv_acc)
        epoch_loss_list.append(train_loss)

        test_str = f'{test_acc:.4f}' if test_acc is not None else '-'
        adv_str  = f'{adv_acc:.4f}'  if adv_acc  is not None else '-'
        logger.info('%d \t %.1f \t %.3f \t %s \t %s', epoch, epoch_time, lr, test_str, adv_str)

        if adv_acc is not None and (best_result <= adv_acc):
            best_result = adv_acc
            torch.save(target_model.state_dict(), os.path.join(output_path, 'best_model.pth'))
        torch.save(target_model.state_dict(), os.path.join(output_path, 'final_model.pth'))

    logger.info(epoch_clean_list)
    logger.info(epoch_pgd_list)
    logger.info(epoch_loss_list)

main()

