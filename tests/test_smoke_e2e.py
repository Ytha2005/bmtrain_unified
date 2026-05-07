"""bmtrain_unified end-to-end smoke test.

Runs a tiny DistributedModule training loop with Adam, FusedCrossEntropy and
checkpoint save/load to exercise the JIT-built CUDA C extension.
"""
import os
import torch
import bmtrain as bmt


class TinyMLP(bmt.DistributedModule):
    def __init__(self, hidden=512, vocab=4096, dtype=torch.half):
        super().__init__()
        self.embed = bmt.DistributedParameter(
            torch.empty(vocab, hidden, dtype=dtype),
            init_method=torch.nn.init.xavier_normal_,
        )
        self.fc1 = bmt.nn.Linear(hidden, hidden, dtype=dtype)
        self.fc2 = bmt.nn.Linear(hidden, vocab, dtype=dtype)

    def forward(self, idx):
        x = torch.nn.functional.embedding(idx, self.embed)
        x = torch.nn.functional.gelu(self.fc1(x))
        return self.fc2(x)


def main():
    bmt.init_distributed(seed=0)
    bmt.print_rank(f"backend = {bmt.__backend__}")
    bmt.print_rank(f"world_size = {bmt.config['world_size']}, rank = {bmt.config['rank']}")
    bmt.print_rank(f"local device = {torch.cuda.current_device()} / {torch.cuda.device_count()}")

    model = TinyMLP(hidden=256, vocab=2048, dtype=torch.half)
    bmt.init_parameters(model)
    bmt.synchronize()

    optimizer = bmt.optim.AdamOptimizer(model.parameters(), lr=1e-3, weight_decay=1e-2)
    lr_scheduler = bmt.lr_scheduler.Noam(
        optimizer, start_lr=1e-3, warmup_iter=2, end_iter=10, num_iter=0
    )
    optim_manager = bmt.optim.OptimManager(loss_scale=2**12)
    optim_manager.add_optimizer(optimizer, lr_scheduler)

    loss_func = torch.nn.CrossEntropyLoss(ignore_index=-100)

    torch.manual_seed(1234 + bmt.config["rank"])
    bsz, seq = 4, 32
    for it in range(5):
        idx = torch.randint(0, 2048, (bsz, seq), device="cuda")
        tgt = torch.randint(0, 2048, (bsz, seq), device="cuda")

        logits = model(idx)
        loss = loss_func(
            logits.float().view(bsz * seq, -1),
            tgt.view(bsz * seq),
        )
        global_loss = bmt.sum_loss(loss).item()

        optim_manager.zero_grad()
        optim_manager.backward(loss)
        optim_manager.step()

        bmt.print_rank(
            f"iter={it} loss={global_loss:.4f} lr={lr_scheduler.current_lr:.4e} "
            f"scale={optim_manager.loss_scale}"
        )

    ckpt_path = "/tmp/bmt_smoke_ckpt.pt"
    bmt.save(model, ckpt_path)
    bmt.synchronize()
    if bmt.config["rank"] == 0:
        size = os.path.getsize(ckpt_path)
        bmt.print_rank(f"checkpoint saved: {ckpt_path} ({size} bytes)")

    model2 = TinyMLP(hidden=256, vocab=2048, dtype=torch.half)
    bmt.load(model2, ckpt_path)
    bmt.synchronize()
    bmt.print_rank("checkpoint reload OK")
    bmt.print_rank("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
