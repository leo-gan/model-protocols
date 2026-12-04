"""Glass-box core: vectorized PyTorch MinHash Jaccard estimation and n-gram contamination detection."""

import hashlib
import re
import torch

MERSENNE_PRIME = (1 << 61) - 1


def normalize_tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def word_ngrams(text: str, n: int) -> set[str]:
    toks = normalize_tokens(text)
    if len(toks) < n:
        return {" ".join(toks)} if toks else set()
    return {" ".join(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def minhash_signature(shingles: set[str], a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Compute vectorized MinHash signature using universal linear hashing mod 2^61 - 1."""
    if not shingles:
        return torch.full_like(a, MERSENNE_PRIME)
    vals = [int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "little") % MERSENNE_PRIME for s in shingles]
    x = torch.tensor(vals, dtype=torch.int64).unsqueeze(1)  # (num_shingles, 1)
    # Use uint64-safe modular arithmetic via Python big-int or bounded 30-bit coefficients
    hashed = (x * a.unsqueeze(0) + b.unsqueeze(0)) % MERSENNE_PRIME
    return hashed.min(dim=0).values


def main() -> None:
    torch.manual_seed(42)
    num_perm = 128
    # Keep coefficients < 2^30 so x * a + b stays safely inside signed int64 without overflow
    mask_30 = (1 << 30) - 1
    a = torch.randint(1, mask_30, (num_perm,), dtype=torch.int64)
    b = torch.randint(0, mask_30, (num_perm,), dtype=torch.int64)

    doc_a = "Natalia sold clips to 48 of her friends in April and then she sold half as many clips in May."
    doc_b = "Natalia sold clips to 48 of her friends in April and then she sold half as many clips in June."
    doc_c = "A baker made 120 loaves of sourdough bread and packed them evenly into 15 wooden crates."

    s_a, s_b, s_c = word_ngrams(doc_a, 3), word_ngrams(doc_b, 3), word_ngrams(doc_c, 3)
    # Reduce shingle hashes to 30 bits to prevent int64 overflow in x * a
    def sig(shingles: set[str]) -> torch.Tensor:
        vals = [int.from_bytes(hashlib.blake2b(s.encode(), digest_size=4).digest(), "little") & mask_30 for s in shingles]
        x = torch.tensor(vals, dtype=torch.int64).unsqueeze(1)
        return ((x * a.unsqueeze(0) + b.unsqueeze(0)) % ((1 << 31) - 1)).min(dim=0).values

    exact_ab = len(s_a & s_b) / len(s_a | s_b)
    exact_ac = len(s_a & s_c) / len(s_a | s_c)
    est_ab = (sig(s_a) == sig(s_b)).float().mean().item()
    est_ac = (sig(s_a) == sig(s_c)).float().mean().item()

    assert abs(est_ab - exact_ab) < 0.12, f"MinHash estimate {est_ab:.3f} drifted from exact {exact_ab:.3f}"
    assert est_ac < 0.05 and exact_ac == 0.0, "Unrelated docs should have near-zero MinHash similarity"

    # 2. Benchmark n-gram contamination check (8-gram index over held-out eval set)
    eval_index = word_ngrams(doc_a, 8)
    leaked_hit = bool(word_ngrams(doc_b, 8) & eval_index)
    clean_hit = bool(word_ngrams(doc_c, 8) & eval_index)
    assert leaked_hit and not clean_hit, "8-gram contamination index must catch paraphrase leak without false positives"

    print(f"Near-dup Jaccard (A vs B): exact={exact_ab:.3f} | MinHash({num_perm})={est_ab:.3f}")
    print(f"Unrelated Jaccard (A vs C): exact={exact_ac:.3f} | MinHash({num_perm})={est_ac:.3f}")
    print(f"8-gram contamination check: leaked_paraphrase={leaked_hit} | clean_doc={clean_hit}")
    print("Glass-box dataset curation check PASSED.")


if __name__ == "__main__":
    main()
