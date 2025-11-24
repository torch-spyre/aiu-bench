import math
import time
from typing import Callable
import torch

def swiglu(x: torch.Tensor, w1: torch.Tensor, wg: torch.Tensor, w2: torch.Tensor):
    out = torch.nn.functional.silu(torch.matmul(x, wg)) * torch.matmul(x, w1)
    return torch.matmul(out, w2)

def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
    scale_factor = 1 / math.sqrt(q.size(-1)) 

    attn_weight = q @ k.transpose(-2, -1) * scale_factor
    attn_weight = torch.softmax(attn_weight, dim=-1)
    return attn_weight @ v

def rmsnorm(x: torch.Tensor, w: torch.Tensor):
    return torch.nn.functional.rms_norm(x, x.shape[1:], w, 1e-5)

function_list = [
    "mlp",
    "attention",
    "rmsnorm",
]

function_map = {
    "mlp": swiglu,
    "attention": attention,
    "rmsnorm": rmsnorm,
}

args_map = {
    "mlp": [
        torch.randn((2, 1024, 4096), dtype=torch.float16),  # x
        torch.randn((4096, 12800), dtype=torch.float16),  # w1
        torch.randn((4096, 12800), dtype=torch.float16),  # wg
        torch.randn((12800, 4096), dtype=torch.float16),  # w2
    ],
    "attention": [
        torch.randn((2, 32, 1024, 128), dtype=torch.float16),  # q
        torch.randn((2, 32, 1024, 128), dtype=torch.float16),  # k
        torch.randn((2, 32, 1024, 128), dtype=torch.float16),  # v
    ],
    "rmsnorm": [
        torch.randn((2, 1024, 4096), dtype=torch.float16),  # x
        torch.randn((4096,), dtype=torch.float16),  # w
    ]
}

def torch_spyre_singlecore(function: Callable):
    return torch.compile(function)

def torch_spyre_multicore(function: Callable):
    return torch.compile(function)

def torch_spyre_singlecore_spad(function: Callable):
    return torch.compile(function)

def torch_spyre_multicore_spad(function: Callable):
    return torch.compile(function)

def torch_sendnn(function: Callable):
    return torch.compile(function, backend="sendnn")

backend_list = [
    "spyre_singlecore",
    "spyre_multicore",
    "spyre_singlecore_spad",
    "spyre_multicore_spad",
    "sendnn",
]

backend_map = {
    "spyre_singlecore": torch_spyre_singlecore,
    "spyre_multicore": torch_spyre_multicore,
    "spyre_singlecore_spad": torch_spyre_singlecore_spad,
    "spyre_multicore_spad": torch_spyre_multicore_spad,
    "sendnn": torch_sendnn,
}

def main():
    bench_matrix = {}
    for function_name in function_list:
        bench_matrix[function_name] = {}
        for backend_name in backend_list:
            bench_matrix[function_name][backend_name] = {}
            backend = backend_map[backend_name]
            function = function_map[function_name]
            arguments = args_map[function_name]

            bench_function = backend(function)

            bench_times = []
            for _ in range(10):
                time_0 = time.time()
                bench_function(*arguments)
                time_1 = time.time()
                bench_times = time_1 - time_0

            bench_matrix[function_name][backend_name]["times"] = bench_times
            

if __name__ == "__main__":
    main()