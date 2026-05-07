from .. import cncl
from .shape import SHAPES
from ..global_var import config
from ..utils import print_rank
from .utils import format_size
import torch
import torch_mlu
def send_recv():
    current_stream = torch.mlu.current_stream()
    for shape in SHAPES:
        send_size = shape

        send_buffer = torch.empty( send_size // 2, dtype=torch.half, device="mlu" )
        recv_buffer = torch.empty( send_size // 2, dtype=torch.half, device="mlu" )
        
        start_evt = torch.mlu.Event(enable_timing=True)
        end_evt = torch.mlu.Event(enable_timing=True)

        current_stream.record_event(start_evt)
        cncl.groupStart()
        if config['rank'] in [0,2,4,6]:
            cncl.send(send_buffer.storage(), config['rank']+1, config['comm'])
        else:
            cncl.recv(recv_buffer.storage(), config['rank']-1, config['comm'])
        cncl.groupEnd()
        current_stream.record_event(end_evt)
        current_stream.synchronize()
        time_usage = start_evt.elapsed_time(end_evt)

        bw = shape / 1024 / 1024 / 1024 * 1000 / time_usage
        print_rank("Send Recv:\tsize {}\ttime: {:4.3f}\tbw: {:2.6f} GB/s".format(format_size(send_size), time_usage, bw))

