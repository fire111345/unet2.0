import torch
import torch.nn.functional as F
from tqdm import tqdm

def dice_coeff_per_class(pred, target, num_classes=4, eps=1e-6):
    """
    pred: [B, C, D, H, W] logits
    target: [B, D, H, W] int64
    return: mean dice of all classes
    """
    pred_soft = F.softmax(pred, dim=1)
    dices = []

    for c in range(num_classes):
        pred_c = pred_soft[:, c]                       # [B, D, H, W]
        target_c = (target == c).float()               # one-class mask

        intersection = torch.sum(pred_c * target_c)
        union = torch.sum(pred_c) + torch.sum(target_c)

        dice = (2 * intersection + eps) / (union + eps)
        dices.append(dice.item())

    return sum(dices) / num_classes      # 返回平均 dice


@torch.no_grad()
def eval_net(net, loader, device):
    """
    计算验证集的 mean Dice。
    """
    net.eval()
    total_dice = 0
    count = 0

    with tqdm(loader, desc='Validation', unit='batch') as pbar:
        for batch in pbar:
            imgs = batch['image'].to(device=device, dtype=torch.float32)
            masks = batch['mask'].to(device=device, dtype=torch.long)

            pred = net(imgs)

            dice = dice_coeff_per_class(pred, masks, num_classes=4)
            total_dice += dice
            count += 1

            pbar.set_postfix({'dice': f'{dice:.4f}'})

    return total_dice / count