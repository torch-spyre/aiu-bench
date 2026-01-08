import math
import os
import time
from typing import Callable
import torch
import statistics

torch.manual_seed(0xAFFE)


class MM(torch.nn.Module):
    def __init__(self, x: torch.Tensor, y: torch.Tensor):
        super(MM, self).__init__()
        self.x = x
        self.y = y

    def forward(self):
        return torch.mm(self.x, self.y)


def mm(m: MM):
    return m()


class Swiglu(torch.nn.Module):
    def __init__(self, w1: torch.Tensor, wg: torch.Tensor, w2: torch.Tensor):
        super(Swiglu, self).__init__()
        self.w1 = w1
        self.wg = wg
        self.w2 = w2

    def forward(self, x: torch.Tensor):
        out = torch.nn.functional.silu(torch.matmul(x, self.wg)) * torch.matmul(
            x, self.w1
        )
        return torch.matmul(out, self.w2)


def swiglu(m: Swiglu, x: torch.Tensor):
    return m(x)


class Attention(torch.nn.Module):
    def __init__(
        self, wq: torch.Tensor, wk: torch.Tensor, wv: torch.Tensor, wo: torch.Tensor
    ):
        super(Attention, self).__init__()
        self.wq = wq
        self.wk = wk
        self.wv = wv
        self.wo = wo

    def forward(self, x: torch.Tensor, scale_factor: torch.Tensor):
        q = torch.matmul(x, self.wq)
        k = torch.matmul(x, self.wk)
        v = torch.matmul(x, self.wv)

        attn_weight = q @ k.transpose(-1, -2).contiguous()
        attn_weight = attn_weight * scale_factor
        attn_scores = attn_weight.softmax(dim=-1)
        attn = attn_scores @ v
        return torch.matmul(attn, self.wo)


def attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale_factor: torch.Tensor
):
    # TODO: Truly do BMM with 4d when possible
    attn_weight = q @ k.transpose(-1, -2).contiguous()
    attn_weight = attn_weight * scale_factor
    attn_scores = attn_weight.softmax(dim=-1)
    return attn_scores @ v


def attention_mod(m: Attention, x: torch.Tensor, scale_factor: torch.Tensor):
    return m(x, scale_factor)


def rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: torch.Tensor, dim: torch.Tensor):
    x_sq = x * x
    x_mean_sq = x_sq.mean(dim=0)
    return (
        x  # [D, T]
        * torch.rsqrt(x_mean_sq + eps)[None, :]  # [D, T]
        * w
    )  # [D, T]


function_list = [
    "mm",
    "swiglu",
    "attention",
    "attention_mod",
    "rmsnorm",
]

function_map = {
    "mm": mm,
    "swiglu": swiglu,
    "attention": attention,
    "attention_mod": attention_mod,
    "rmsnorm": rmsnorm,
}

module_map = {
    "mm": MM,
    "swiglu": Swiglu,
    "attention_mod": Attention,
    # "rmsnorm": rmsnorm,
}

args_map = {
    "swiglu": [
        torch.randn((1024, 4096), dtype=torch.float16),  # x
    ],
    "attention": [
        torch.randn((1024, 128), dtype=torch.float16),  # q
        torch.randn((1024, 128), dtype=torch.float16),  # k
        torch.randn((1024, 128), dtype=torch.float16),  # v
        torch.tensor(1 / math.sqrt(128), dtype=torch.float16).repeat(
            1024
        ),  # scale_factor
    ],
    "attention_mod": [
        torch.randn((1024, 4096), dtype=torch.float16),  # x
        torch.tensor(1 / math.sqrt(128), dtype=torch.float16).repeat(
            1024
        ),  # scale_factor
    ],
    "rmsnorm": [
        torch.randn((4096, 1024), dtype=torch.float16),  # x.t
        torch.randn((4096,), dtype=torch.float16)
        .reshape(4096, 1)
        .expand(4096, 1024)
        .contiguous(),  # w
        torch.full([1024], 1e-6, dtype=torch.float16),  # [T,] # broadcasted scalar
        torch.full([1024], 4096, dtype=torch.float16),  # [T,] # broadcasted scalar
    ],
    "mm": [],
}

module_args_map = {
    "mm": [
        torch.randn((4096, 12800), dtype=torch.float16),  # x
        torch.randn((12800, 4096), dtype=torch.float16),  # y
    ],
    "swiglu": [
        torch.randn((4096, 12800), dtype=torch.float16),  # w1
        torch.randn((4096, 12800), dtype=torch.float16),  # wg
        torch.randn((12800, 4096), dtype=torch.float16),  # w2
    ],
    "attention_mod": [
        torch.randn((4096, 128), dtype=torch.float16),  # wq
        torch.randn((4096, 128), dtype=torch.float16),  # wk
        torch.randn((4096, 128), dtype=torch.float16),  # wv
        torch.randn((128, 4096), dtype=torch.float16),  # wo
    ],
}


def torch_spyre_singlecore(function: Callable):
    os.environ["SENCORES"] = "1"
    os.environ["SENCORELETS"] = "1"
    torch._dynamo.reset()
    return torch.compile(function)


def torch_spyre_multicore(function: Callable):
    os.environ["SENCORES"] = "32"
    os.environ["SENCORELETS"] = "2"
    torch._dynamo.reset()
    return torch.compile(function)


def torch_spyre_singlecore_spad(function: Callable):
    return torch.compile(function)


def torch_spyre_multicore_spad(function: Callable):
    return torch.compile(function)


def torch_sendnn(function: Callable):
    os.environ["SENCORES"] = "32"
    os.environ["SENCORELETS"] = "2"
    torch._dynamo.reset()
    return torch.compile(function, backend="sendnn")


def torch_sendnn_single(function: Callable):
    os.environ["SENCORES"] = "1"
    os.environ["SENCORELETS"] = "1"
    torch._dynamo.reset()
    return torch.compile(function, backend="sendnn")


backend_list = [
    "spyre_singlecore",
    "spyre_multicore",
    # "spyre_singlecore_spad",
    # "spyre_multicore_spad",
    "sendnn",
    "sendnn_single",
]

backend_map = {
    "spyre_singlecore": torch_spyre_singlecore,
    "spyre_multicore": torch_spyre_multicore,
    "spyre_singlecore_spad": torch_spyre_singlecore_spad,
    "spyre_multicore_spad": torch_spyre_multicore_spad,
    "sendnn": torch_sendnn,
    "sendnn_single": torch_sendnn_single,
}

backend_device_map = {
    "spyre_singlecore": "spyre",
    "spyre_multicore": "spyre",
    "spyre_singlecore_spad": "spyre",
    "spyre_multicore_spad": "spyre",
    "sendnn": "cpu",
    "sendnn_single": "cpu",
}


def main():
    bench_matrix = {}
    for function_name in function_list:
        bench_matrix[function_name] = {}
        for backend_name in backend_list:
            bench_matrix[function_name][backend_name] = {}
            backend = backend_map[backend_name]
            backend_device = backend_device_map[backend_name]

            function = function_map[function_name]
            arguments = args_map[function_name]
            device_arguments = []
            for arg in arguments:
                device_arguments.append(arg.to(device=backend_device))

            has_module = function_name in module_map
            if has_module:
                module_args = module_args_map[function_name]
                module_device_args = []
                for arg in module_args:
                    module_device_args.append(arg.to(device=backend_device))
                module = module_map[function_name](*module_device_args)
                device_arguments.insert(0, module)

            bench_function = backend(function)

            bench_times = []
            for _ in range(10):
                time_0 = time.time()
                try:
                    bench_function(*device_arguments)
                except Exception as e:
                    print(f"{e}")
                    time_0 = time.time() + 1
                finally:
                    time_1 = time.time()
                bench_times.append(time_1 - time_0)

            bench_matrix[function_name][backend_name]["times"] = bench_times

    print(bench_matrix)

    for op in bench_matrix:
        for backend in bench_matrix[op]:
            times = bench_matrix[op][backend]["times"]
            mean_runtime = statistics.fmean(times[1:])
            print(
                f"{op} - {backend}: Compilation time: {times[0] - mean_runtime:.2f}s, average runtime: {mean_runtime * 1000:.2f}ms"
            )


if __name__ == "__main__":
    main()
