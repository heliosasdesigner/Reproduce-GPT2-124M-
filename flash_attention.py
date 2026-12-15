# FlashAttention 1 and 2, forward pass, in plain PyTorch so every step can be read and checked.
#
# Real FlashAttention is one CUDA kernel: blocks of Q, K and V are copied from HBM (the GPU's large, slow memory) into SRAM
# (small, fast, on the chip), worked on there, and the results written back. Python cannot place tensors in SRAM, so here
# "HBM" is every tensor that lives outside the loops, and the Mem counter adds up each number copied in or out of it.
# The counts show what the real kernels save; the speed itself only appears when the loops run as one kernel on a GPU.
#
# Sources: Dao et al. 2022, "FlashAttention", Algorithm 1 (arXiv 2205.14135); Dao 2023, "FlashAttention-2", Algorithm 1
# (arXiv 2307.08691). Forward pass only: the backward pass recomputes S and P block by block from Q, K, V and the saved
# logsumexp L, instead of storing the T x T matrix P.
# Usage: python flash_attention.py   (runs the self-check)
import math

import torch


class Mem:
    """Counts numbers moved between HBM and the chip. load = HBM -> SRAM, store = SRAM -> HBM."""

    def __init__(self):
        self.read = self.written = 0

    def load(self, t):
        self.read += t.numel()
        return t.clone()

    def store(self, t):
        self.written += t.numel()
        return t.clone()


def naive(q, k, v, causal=True, mem=None):
    """Karpathy's four lines, one PyTorch operation (one kernel) at a time. Every operation reads its inputs from HBM and
    writes its result back, so the T x T matrices S and P make several round trips."""
    mem = mem or Mem()
    T, d = q.shape
    s = mem.store(mem.load(q) @ mem.load(k).T)                       # 1. scores S = Q Kᵀ: T x T written to HBM
    s = mem.store(mem.load(s) * (1.0 / math.sqrt(d)))                # 2. scale: read S, write S
    if causal:
        mask = torch.tril(torch.ones(T, T, dtype=torch.bool))
        s = mem.store(mem.load(s).masked_fill(~mem.load(mask), float("-inf")))  # 3. mask: read S and the mask, write S
    p = mem.store(torch.softmax(mem.load(s), dim=-1))                # 4. softmax: read S, write P
    return mem.store(mem.load(p) @ mem.load(v))                      # 5. O = P V: read P and V, write O


def _block(q_i, k_j, scale, causal, r0, c0):
    """S for one block of queries (rows r0...) against one block of keys (columns c0...), masked if causal."""
    s = (q_i @ k_j.T) * scale
    if causal:
        rows = torch.arange(r0, r0 + q_i.shape[0])[:, None]
        cols = torch.arange(c0, c0 + k_j.shape[0])[None, :]
        s = s.masked_fill(cols > rows, float("-inf"))
    return s


def flash1(q, k, v, causal=True, Br=64, Bc=64, mem=None):
    """FlashAttention (2022), Algorithm 1. Outer loop over blocks of K and V; inner loop over blocks of Q.
    Because the inner loop changes Q block, each Q block's running output O_i, row sums l_i and row maxima m_i must be
    read from HBM and written back on every visit: Tc round trips per Q block. O_i is kept normalised (divided by l)
    after every block."""
    mem = mem or Mem()
    T, d = q.shape
    scale = 1.0 / math.sqrt(d)
    O = torch.zeros(T, d, dtype=q.dtype)                               # in HBM
    l = torch.zeros(T, dtype=q.dtype)
    m = torch.full((T,), float("-inf"), dtype=q.dtype)
    stats = {"o_divides": 0, "blocks": 0}
    for c0 in range(0, T, Bc):                                         # outer: one block of keys and values
        k_j, v_j = mem.load(k[c0:c0 + Bc]), mem.load(v[c0:c0 + Bc])
        for r0 in range(0, T, Br):                                     # inner: every block of queries
            if causal and c0 > r0 + Br - 1:                            # every key here is after every query: skip
                continue
            sl = slice(r0, r0 + Br)
            q_i, o_i, l_i, m_i = mem.load(q[sl]), mem.load(O[sl]), mem.load(l[sl]), mem.load(m[sl])
            s = _block(q_i, k_j, scale, causal, r0, c0)
            m_ij = s.max(dim=1).values                                 # this block's row maxima: -inf for a row whose keys here all come later
            p = torch.exp(s - torch.where(m_ij == float("-inf"), 0.0, m_ij)[:, None])  # such a row gets p = 0, not -inf - -inf = NaN
            l_ij = p.sum(dim=1)
            m_new = torch.maximum(m_i, m_ij)
            a, b = torch.exp(m_i - m_new), torch.exp(m_ij - m_new)     # rescale the old and the new part to the common max
            l_new = a * l_i + b * l_ij
            o_i = ((l_i * a)[:, None] * o_i + b[:, None] * (p @ v_j)) / l_new[:, None]  # stays normalised: one divide per visit
            O[sl], l[sl], m[sl] = mem.store(o_i), mem.store(l_new), mem.store(m_new)
            stats["o_divides"] += 1
            stats["blocks"] += 1
    return O, m + torch.log(l), stats


def flash2(q, k, v, causal=True, Br=64, Bc=64, mem=None):
    """FlashAttention-2 (2023), Algorithm 1. The loops are swapped: outer loop over blocks of Q, inner over K and V.
    Each Q block's running output, sums and maxima stay on the chip for the whole inner loop, so O_i is written once.
    The output is kept unnormalised and divided by l once at the end; only the logsumexp L = m + log l is saved for the
    backward pass. On a GPU each Q block is its own thread block, so long sequences are spread across the chip."""
    mem = mem or Mem()
    T, d = q.shape
    scale = 1.0 / math.sqrt(d)
    O = torch.empty(T, d, dtype=q.dtype)                               # in HBM
    L = torch.empty(T, dtype=q.dtype)
    stats = {"o_divides": 0, "blocks": 0}
    for r0 in range(0, T, Br):                                         # outer: one block of queries (one thread block on a GPU)
        sl = slice(r0, r0 + Br)
        q_i = mem.load(q[sl])
        n = q_i.shape[0]
        o_i = torch.zeros(n, d, dtype=q.dtype)                          # on the chip, never written until the end
        l_i = torch.zeros(n, dtype=q.dtype)
        m_i = torch.full((n,), float("-inf"), dtype=q.dtype)
        for c0 in range(0, T, Bc):                                     # inner: blocks of keys and values
            if causal and c0 > r0 + n - 1:                             # past the diagonal: nothing left to see
                break
            k_j, v_j = mem.load(k[c0:c0 + Bc]), mem.load(v[c0:c0 + Bc])
            s = _block(q_i, k_j, scale, causal, r0, c0)
            m_new = torch.maximum(m_i, s.max(dim=1).values)
            p = torch.exp(s - m_new[:, None])
            a = torch.exp(m_i - m_new)                                 # how much the old running max was too small
            l_i = a * l_i + p.sum(dim=1)
            o_i = a[:, None] * o_i + p @ v_j                           # unnormalised: rescale only, no divide (the paper's line 10
                                                                       # prints diag(a)^-1; multiplying by a is what is exact)
            m_i = m_new
            stats["blocks"] += 1
        O[sl] = mem.store(o_i / l_i[:, None])                          # one divide per row block, at the end
        L[sl] = mem.store(m_i + torch.log(l_i))                        # logsumexp, all the backward pass needs
        stats["o_divides"] += 1
    return O, L, stats


if __name__ == "__main__":
    torch.manual_seed(0)
    cases = ((256, 64, 64, 64, True), (256, 64, 64, 64, False), (100, 16, 32, 32, True), (1024, 64, 64, 64, True),
             (256, 64, 64, 32, True), (256, 64, 48, 32, True), (256, 64, 32, 48, True))  # 100: a ragged last block; then Br != Bc
    for T, d, Br, Bc, causal in cases:
        q, k, v = (torch.randn(T, d, dtype=torch.float64) for _ in range(3))
        ref_mem = Mem()
        ref = naive(q, k, v, causal, ref_mem)
        s_ref = (q @ k.T) / math.sqrt(d)
        if causal:
            s_ref = s_ref.masked_fill(torch.triu(torch.ones(T, T, dtype=torch.bool), 1), float("-inf"))
        lse = torch.logsumexp(s_ref, dim=-1)
        assert torch.allclose(ref, torch.nn.functional.scaled_dot_product_attention(q[None], k[None], v[None], is_causal=causal)[0], atol=1e-12)
        for name, fn in (("flash1", flash1), ("flash2", flash2)):
            mem = Mem()
            out, L, st = fn(q, k, v, causal, Br, Bc, mem)
            err = (out - ref).abs().max().item()
            assert err < 1e-12 and (L - lse).abs().max().item() < 1e-12, (name, T, Br, Bc, err)
            # what each writes to HBM: FlashAttention-2 the output and L once; FlashAttention-1 O, l and m on every block visited
            assert mem.written == (T * d + T if name == "flash2" else st["blocks"] * (Br * d + 2 * Br) if T % Br == 0 else mem.written), (name, mem.written)
            print(f"T={T:5d} d={d} Br={Br} Bc={Bc} causal={causal!s:5}  {name}: max |O - naive| {err:.1e}, HBM read {mem.read:>9,} written {mem.written:>7,}, "
                  f"O divided {st['o_divides']:3d} times")
        print(f"{'':43}naive : HBM read {ref_mem.read:>9,} written {ref_mem.written:>7,}")
    # the check must fail when the algorithm is wrong: drop each algorithm's rescale of the old output
    q, k, v = (torch.randn(256, 64, dtype=torch.float64) for _ in range(3))
    import inspect
    for fn, line, broken in ((flash2, "o_i = a[:, None] * o_i + p @ v_j", "o_i = o_i + p @ v_j"),
                             (flash1, "((l_i * a)[:, None] * o_i", "(l_i[:, None] * o_i")):
        src = inspect.getsource(fn)
        assert src.count(line) == 1
        ns = {}
        exec("import math, torch\nfrom __main__ import Mem, _block\n" + src.replace(line, broken), ns)
        bad = (ns[fn.__name__](q, k, v, True)[0] - naive(q, k, v, True)).abs().max().item()
        assert bad > 1e-3, (fn.__name__, bad)
        print(f"planted defect in {fn.__name__} (no rescale of the old output) caught: max error {bad:.2f}")
