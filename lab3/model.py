"""ResNet-18, режими навчання й перевірка checkpoint для ЛР4."""

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from data import CLASSES, IMG_SIZE

REGIMES = ("scratch", "frozen", "unfreeze")
RUNS = (("scratch", 1), ("frozen", 1), ("frozen", 2), ("frozen", 3),
        ("unfreeze", 1), ("unfreeze", 2), ("unfreeze", 3))
TRAINABLE = {"scratch": 11179590, "frozen": 3078, "unfreeze": 8396806}
MODULES = ("conv1", "bn1", "layer1", "layer2", "layer3", "layer4", "fc")
EPOCHS = 8
STEPS_PER_EPOCH = 38


def choose_device(requested: str | None = None) -> torch.device:
    if requested:
        device = torch.device(requested)
        if device.type not in ("cpu", "cuda", "mps"):
            raise ValueError(f"Непідтримуваний пристрій: {requested}")
        if device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA недоступна")
        if device.type == "mps" and not torch.backends.mps.is_available():
            raise ValueError("MPS недоступний")
        return device
    return torch.device("cuda" if torch.cuda.is_available() else
                        "mps" if torch.backends.mps.is_available() else "cpu")


def configure_runtime() -> None:
    # TF32 вимкнено, щоб згортки й матричні добутки використовували float32.
    torch.set_default_dtype(torch.float32)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(4)
    torch.hub.set_dir(str(Path(__file__).resolve().parent / ".cache" / "torch"))


def frozen_modules(regime: str) -> tuple[str, ...]:
    if regime not in REGIMES:
        raise ValueError(f"Невідомий режим: {regime}")
    return MODULES[:-1] if regime == "frozen" else MODULES[:-2] if regime == "unfreeze" else ()


def set_train_mode(model: nn.Module, regime: str) -> None:
    model.train()
    for name in frozen_modules(regime):
        getattr(model, name).eval()


def make_experiment(regime: str, seed: int, device: torch.device):
    if regime not in REGIMES:
        raise ValueError(f"Невідомий режим: {regime}")
    torch.manual_seed(seed)
    np.random.seed(seed)
    weights = None if regime == "scratch" else ResNet18_Weights.IMAGENET1K_V1
    model = resnet18(weights=weights)
    model.fc = nn.Linear(512, 6)
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(regime == "scratch" or name.startswith("fc.")
                                 or (regime == "unfreeze" and name.startswith("layer4.")))
    model = model.to(device)
    if regime == "scratch":
        groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": 3e-3}]
    else:
        groups = [{"params": list(model.fc.parameters()), "lr": 3e-3}]
        if regime == "unfreeze":
            groups.append({"params": list(model.layer4.parameters()), "lr": 3e-4})
    optimizer = torch.optim.AdamW(groups, weight_decay=1e-4)
    return model, optimizer


def optimizer_metadata(model, optimizer) -> list[dict]:
    names = {id(p): name for name, p in model.named_parameters()}
    return [{"parameters": [names[id(p)] for p in group["params"]],
             "numel": sum(p.numel() for p in group["params"]),
             "options": {k: v for k, v in group.items() if k != "params"}}
            for group in optimizer.param_groups]


def validate_model(model, optimizer, regime: str) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if total != 11179590 or trainable != TRAINABLE[regime]:
        raise ValueError(f"{regime}: неправильна кількість параметрів {total}/{trainable}")
    actual = [id(p) for g in optimizer.param_groups for p in g["params"]]
    expected = {id(p) for p in model.parameters() if p.requires_grad}
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise ValueError(f"{regime}: дублікати, пропущені або frozen-параметри в AdamW")
    groups = optimizer_metadata(model, optimizer)
    target = [(11179590, 3e-3)] if regime == "scratch" else [(3078, 3e-3)]
    if regime == "unfreeze":
        target.append((8393728, 3e-4))
    if [(g["numel"], g["options"]["lr"]) for g in groups] != target:
        raise ValueError(f"{regime}: неправильні групи AdamW")
    for index, group in enumerate(groups):
        prefixes = (None if regime == "scratch" else "fc." if index == 0 else "layer4.")
        if prefixes and not all(n.startswith(prefixes) for n in group["parameters"]):
            raise ValueError(f"{regime}: неправильний склад групи {index}")
        if group["options"]["weight_decay"] != 1e-4:
            raise ValueError("Неправильний weight_decay")
    set_train_mode(model, regime)
    for name, module in model.named_modules():
        should_train = name.split(".")[0] not in frozen_modules(regime)
        if module.training != should_train:
            raise ValueError(f"{regime}: неправильний train/eval для {name}")
        if isinstance(module, nn.BatchNorm2d) and (module.eps != 1e-5 or module.momentum != 0.1):
            raise ValueError(f"Змінені параметри BN: {name}")
    return {"total_parameters": total, "trainable_parameters": trainable,
            "optimizer_groups": groups, "module_modes_passed": True}


def load_checkpoint(path: Path, expected: tuple[str, int] | None = None):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if set(checkpoint) != {"state_dict", "regime", "seed", "classes", "img_size"}:
        raise ValueError(f"{path}: ключі checkpoint; очікуване: state_dict, regime, seed, classes, img_size; "
                         f"фактичне: {list(checkpoint)}")
    selected = (checkpoint["regime"], checkpoint["seed"])
    if selected not in RUNS or (expected is not None and selected != expected):
        raise ValueError(f"{path}: checkpoint не відповідає вибору; "
                         f"очікуване: {expected if expected is not None else RUNS}; фактичне: {selected}")
    if tuple(checkpoint["classes"]) != CLASSES or checkpoint["img_size"] != IMG_SIZE:
        raise ValueError(f"{path}: classes/img_size у checkpoint; очікуване: {(CLASSES, IMG_SIZE)}; "
                         f"фактичне: {(checkpoint['classes'], checkpoint['img_size'])}")
    model = resnet18(weights=None)
    model.fc = nn.Linear(512, 6)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    with torch.no_grad():
        result = model(torch.zeros(1, 3, IMG_SIZE, IMG_SIZE))
    if result.shape != (1, 6) or not torch.isfinite(result).all():
        raise ValueError(f"{path}: пробний прохід checkpoint; очікуване: форма (1, 6), скінченні логіти; "
                         f"фактичне: форма {tuple(result.shape)}, скінченність={bool(torch.isfinite(result).all())}")
    return model, checkpoint
