import torch
import torch_sdaa
import sys
from typing import Any, Dict, Iterable, Optional
from .global_var import config
import os
import ctypes

ALIGN = 4
ROW_WIDTH = 60
def check_torch_version(version_str):
    """
    Checks if the current torch version is greater than or equal to the given version.
    version_str (str): The version to compare with, in the format of "x.y.z" ,and the func will convert it into a int value of x*100+y*10+z.
    """
    version_int_arr = [int(v) for v in version_str.split(".")]

    version_int = version_int_arr[0] * 10000 + version_int_arr[1] * 100 + version_int_arr[2]
    torch_version = torch.__version__.split("+")[0]
    current_version_int_arr = [int(v) for v in torch_version.split(".")]
    current_version_int = current_version_int_arr[0] * 10000 + current_version_int_arr[1] * 100 + current_version_int_arr[2]
    return current_version_int - version_int

def load_tccl_pypi():
    pass


def round_up(x, d):
    return (x + d - 1) // d * d

def print_dict(title : str, content : Dict[str, Any], file=sys.stdout):
    max_kw_len = max([ len(kw) for kw in content.keys() ])
    max_kw_len = round_up(max_kw_len + 3, 4)

    raw_content = ""

    for kw, val in content.items():
        raw_content += kw + " :" + " " * (max_kw_len - len(kw) - 2)
        raw_val = "%s" % val

        len_val_row = ROW_WIDTH - max_kw_len
        st = 0
        if len(raw_val) == 0:
            raw_val = " "
        while st < len(raw_val):
            if st > 0:
                raw_content += " " * max_kw_len
            raw_content += raw_val[st: st + len_val_row] + "\n"
            st += len_val_row

    print_block(title, raw_content, file)


def print_block(title : str, content : Optional[str] = None, file=sys.stdout):
    left_title = (ROW_WIDTH - len(title) - 2) // 2
    right_title = ROW_WIDTH - len(title) - 2 - left_title

    print("=" * left_title + " " + title + " " + "=" * right_title, file=file)
    if content is not None:
        print(content, file=file)

def print_rank(*args, rank=0, **kwargs):
    """
    Prints the message only on the `rank` of the process.

    Args:
        *args: The arguments to be printed.
        rank (int): The rank id of the process to print.
        **kwargs: The keyword arguments to be printed.

    """
    if config["rank"] == rank:
        print(*args, **kwargs)

def log_debug(*args, rank=-1, **kwargs):
    level = os.environ.get("BMTRAIN_DEBUG", "INFO")
    if level == "DEBUG" :
        if rank >= 0:
            print_rank(*args, rank=0, **kwargs)
        else:
            print(*args, **kwargs)

def see_memory(message, detail=False):
    """
    Outputs a message followed by GPU memory status summary on rank 0.
    At the end of the function, the starting point in tracking maximum GPU memory will be reset.

    Args:
        message (str): The message to be printed. It can be used to distinguish between other outputs.
        detail (bool): Whether to print memory status in a detailed way or in a concise way. Default to false.

    Example:
        >>> bmt.see_memory("before forward")
        >>> # forward_step()
        >>> bmt.see_memory("after forward")

    """
    print_rank(message)
    if detail:
        print_rank(torch.sdaa.memory_summary())
    else:
        print_rank(f"""
        =======================================================================================
        memory_allocated {round(torch.sdaa.memory_allocated() / (1024 * 1024 * 1024),2 )} GB
        max_memory_allocated {round(torch.sdaa.max_memory_allocated() / (1024 * 1024 * 1024),2)} GB
        =======================================================================================
        """)
    torch.sdaa.reset_peak_memory_stats()

def tp_split_tensor(tensor, split_dim):
    tensor_list = tensor.chunk(config['tp_size'], dim=split_dim)
    sub_tensor = tensor_list[config['topology'].tp_id].contiguous()
    tmp_tensor = torch.empty(sub_tensor.shape, device=sub_tensor.device, dtype=sub_tensor.dtype)
    tmp_tensor.copy_(sub_tensor)
    return tmp_tensor

class AverageRecorder:
    """A utility class to record the average value of a quantity over time.

    Args:
        alpha (float): The decay factor of the average.
        start_value (float): The initial value of the average.

    Use `.value` to get the current average value.
    It is calculated as `alpha * old_value + (1 - alpha) * new_value`.

    """
    def __init__(self, alpha = 0.9, start_value = 0):
        self._value = start_value
        self.alpha = alpha
        self._steps = 0

    def record(self, v):
        """Records a new value.
        Args:
            v (float): The new value.
        """
        self._value = self._value * self.alpha + v * (1 - self.alpha)
        self._steps += 1

    @property
    def value(self):
        if self._steps <= 0:
            return self._value
        return self._value / (1 - pow(self.alpha, self._steps))

def model_structure(model):

    print_rank('-' * 125)
    print_rank(f"| {'weight name'.ljust(80)} | {'weight shape'.ljust(35)} | {'number'.ljust(10)} |")
    print_rank('-' * 125)
    num_para = 0
    size_para = 0

    for index, (key, w_variable) in enumerate(model.named_parameters()):
        shape = str(w_variable.shape)
        each_para = 1
        for k in w_variable.shape:
            each_para *= k
        num_para += each_para
        size_para +=each_para*torch.empty(0,dtype=w_variable.dtype).element_size()
        str_num = str(each_para)

        print_rank('| {} | {} | {} |'.format(key.ljust(80), shape.ljust(35), str_num.ljust(10)))
    print_rank('-' * 100)
    print_rank(f'The total number of parameters: {num_para/1e9:2f} B')
    print_rank('The parameters of Model {}: {:2f}G'.format(model._get_name(),size_para /1e9))
    print_rank('-' * 100)
