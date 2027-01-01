from __future__ import annotations
import torch
import configs as C


class LM:

    def __init__(self, model_path: str, device: int = 0, dtype=torch.bfloat16):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(model_path)
        self._manual = False
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, dtype=dtype, device_map={"": device}
        ).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.device = torch.device("cuda", device)
        cfg = self.model.config
        self.cfg = cfg
        self.n_layers = cfg.num_hidden_layers
        self.n_kv_heads = cfg.num_key_value_heads
        self.head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
        self.name = model_path.rstrip("/").split("/")[-1]
        if not self._tpl_ok():
            mt = str(getattr(cfg, "model_type", ""))
            if mt != "mistral":
                raise RuntimeError(
                    f"chat template is not prefix-stable for model_type={mt!r} and no renderer is defined"
                )
            self._manual = True
            print(
                f"[lm] {mt}: shipped chat template is not prefix-stable with a system turn -> using the manual [INST] renderer (system on the first user turn, official Mistral format)",
                flush=True,
            )
        self.bytes_per_token = 2 * self.n_layers * self.n_kv_heads * self.head_dim * 2

    def ids(self, msgs: list[dict], gen: bool = False) -> torch.Tensor:
        text = (
            self._manual_text(msgs)
            if self._manual
            else self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=gen)
        )
        return self.tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"]

    def _manual_text(self, msgs: list[dict]) -> str:
        parts = ["<s>"]
        sys_msg = ""
        rest = list(msgs)
        if rest and rest[0].get("role") == "system":
            sys_msg = str(rest[0].get("content", ""))
            rest = rest[1:]
        for m in rest:
            content = str(m.get("content", ""))
            if m.get("role") == "user":
                head = "[INST] " + (sys_msg + "\n\n" if sys_msg else "") + content + " [/INST]"
                parts.append(head)
                sys_msg = ""
            else:
                parts.append(" " + content.strip() + "</s>")
        return "".join(parts)

    def _tpl_ok(self) -> bool:
        try:
            h = [
                {"role": "system", "content": "S"},
                {"role": "user", "content": "alpha"},
                {"role": "assistant", "content": "beta"},
            ]
            t1 = self.tok.apply_chat_template(h, tokenize=False, add_generation_prompt=False)
            t2 = self.tok.apply_chat_template(
                h + [{"role": "user", "content": "gamma"}],
                tokenize=False,
                add_generation_prompt=True,
            )
            return isinstance(t1, str) and isinstance(t2, str) and t2.startswith(t1)
        except Exception:
            return False

    def history_and_question(self, msgs: list[tuple[str, str]], question: str):
        hist = [{"role": "system", "content": C.SYS}] + [{"role": r, "content": t} for r, t in msgs]
        h_ids = self.ids(hist, gen=False)
        q_ids = self.ids(hist + [{"role": "user", "content": question}], gen=True)
        n = h_ids.shape[1]
        if q_ids.shape[1] < n or not torch.equal(q_ids[0, :n], h_ids[0]):
            raise RuntimeError("chat template is not prefix-stable for this model")
        return (h_ids, q_ids[:, n:])

    def prefill_chunked(
        self, ids: torch.Tensor, chunk: int = C.CHUNK, capture_hidden: bool = False
    ):
        from paged_kv import KVPager

        p = KVPager(self.model)
        n = ids.shape[1]
        hs, hook = ([], None)
        if capture_hidden:
            base = self.model
            while not hasattr(base, "norm") and hasattr(base, "model"):
                base = base.model
            if not hasattr(base, "norm"):
                raise AttributeError("model has no final .norm layer to tap")
            hook = base.norm.register_forward_hook(
                lambda m, args, out: hs.append(out[0] if isinstance(out, tuple) else out)
            )
        try:
            with torch.no_grad():
                for a in range(0, n, chunk):
                    p.prefill(ids[:, a : min(a + chunk, n)].to(self.device), label="ctx")
        finally:
            if hook is not None:
                hook.remove()
        if hs and p.cache is not None:
            p.cache.gist_h = torch.cat([h[0] for h in hs], 0).unsqueeze(0)
        return p

    def ask(self, pager, q_ids: torch.Tensor, max_new: int = C.MAX_NEW):
        with torch.no_grad():
            lg = pager.prefill(q_ids.to(self.device), label="q")
            out = []
            for _ in range(max_new):
                nxt = lg.argmax(-1, keepdim=True)
                tid = int(nxt.item())
                if tid == self.tok.eos_token_id:
                    break
                out.append(tid)
                lg = pager.step(nxt)
        return (self.tok.decode(out, skip_special_tokens=True).strip(), len(out))


def _rotary(model):
    base = getattr(model, "model", model)
    rot = getattr(base, "rotary_emb", None)
    if rot is None:
        for m in base.modules():
            if "rotary" in m.__class__.__name__.lower():
                return m
        raise RuntimeError("model exposes no rotary embedding module")
    return rot


def cos_sin(model, positions: torch.Tensor, head_dim: int):
    rot = _rotary(model)
    pos = positions.reshape(1, -1).to(torch.long)
    x = torch.zeros(1, pos.shape[1], head_dim, device=pos.device, dtype=torch.float32)
    out = rot(x, pos)
    return (out[0].float(), out[1].float())


def rotate_half(x):
    x1, x2 = (x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :])
    return torch.cat((-x2, x1), dim=-1)


def rope(x, cos, sin):
    if cos.dim() == 3:
        cos, sin = (cos.unsqueeze(1), sin.unsqueeze(1))
    return x * cos + rotate_half(x) * sin


def rope_inv(x, cos, sin):
    if cos.dim() == 3:
        cos, sin = (cos.unsqueeze(1), sin.unsqueeze(1))
    return x * cos - rotate_half(x) * sin
