import platform
import sys
import time

import torch
import torchvision
import transformers
import ultralytics


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def main() -> None:
    print(f"python        {sys.version.split()[0]} ({platform.platform()})")
    print(f"torch         {torch.__version__}")
    print(f"torchvision   {torchvision.__version__}")
    print(f"transformers  {transformers.__version__}")
    print(f"ultralytics   {ultralytics.__version__}")

    device = pick_device()
    print(f"device        {device}")
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(0)
        print(f"gpu           {props.name}, {props.total_memory / 1e9:.1f} GB, CUDA {torch.version.cuda}")

    a = torch.randn(2048, 2048, device=device)
    b = torch.randn(2048, 2048, device=device)
    for _ in range(3):
        a @ b
    sync(device)
    t0 = time.perf_counter()
    n = 20
    for _ in range(n):
        a @ b
    sync(device)
    dt = (time.perf_counter() - t0) / n
    tflops = 2 * 2048**3 / dt / 1e12
    print(f"matmul 2048²  {dt * 1e3:.2f} ms/iter, {tflops:.2f} TFLOP/s (fp32)")

    boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0], [1.0, 1.0, 11.0, 11.0], [50.0, 50.0, 60.0, 60.0]], device=device)
    scores = torch.tensor([0.9, 0.8, 0.7], device=device)
    keep = torchvision.ops.nms(boxes.cpu(), scores.cpu(), iou_threshold=0.5).tolist()
    print(f"nms keep      {keep} (expected [0, 2])")


if __name__ == "__main__":
    main()
