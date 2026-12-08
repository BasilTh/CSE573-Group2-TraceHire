"""LightGCN on the document and skill graph (He et al., SIGIR 2020).

Nodes are documents (resumes and job postings) and skills; an edge joins a document to
each skill it names. Every node gets a 64 number vector. One layer replaces each vector
by the normalised sum of its neighbours' vectors, with no weights and no activation;
the final vector is the mean over layers 0 to 3. Training uses BPR: a skill a document
names must score higher than a random skill it does not name.

A resume that was not in training (an unseen resume, or a test resume in E2 and E3) is
represented by the mean final vector of its skills ("fold-in"). Its score for a skill or
a posting is the dot product with that skill's or posting's final vector.

    python CODE/lightgcn.py     # a small check on made-up data
"""
import numpy as np
import torch

DIM, LAYERS, EPOCHS, BATCH, LR, DECAY, SEED = 64, 3, 60, 2048, 0.01, 1e-4, 573


def train(docs, epochs=EPOCHS, quiet=True):
    """docs: {doc key: set of skills}. Returns (doc vectors, skill vectors, doc index, skill index)."""
    torch.manual_seed(SEED)
    # Several threads add numbers up in a different order each run, and the tiny differences
    # change the ranking after 60 epochs. One thread gives the same vectors every run.
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    rng = np.random.default_rng(SEED)
    keys = sorted(docs)
    skills = sorted({s for v in docs.values() for s in v})
    di, si = {k: i for i, k in enumerate(keys)}, {s: i for i, s in enumerate(skills)}
    n_d, n_s = len(keys), len(skills)
    edges = np.array([(di[k], si[s]) for k in keys for s in sorted(docs[k])])  # sorted: a set's order changes every run

    # Symmetric normalised adjacency of the bipartite graph: documents first, then skills.
    rows = np.concatenate([edges[:, 0], edges[:, 1] + n_d])
    cols = np.concatenate([edges[:, 1] + n_d, edges[:, 0]])
    deg = np.bincount(rows, minlength=n_d + n_s).astype(np.float32)
    vals = 1 / np.sqrt(deg[rows] * deg[cols])
    adj = torch.sparse_coo_tensor(np.vstack([rows, cols]), vals.astype(np.float32), (n_d + n_s, n_d + n_s),
                                  check_invariants=False).coalesce()

    emb = torch.nn.Parameter(torch.randn(n_d + n_s, DIM) * 0.1)
    opt = torch.optim.Adam([emb], lr=LR)

    def propagate():
        layers, x = [emb], emb
        for _ in range(LAYERS):
            x = torch.sparse.mm(adj, x)
            layers.append(x)
        return torch.stack(layers).mean(0)

    named = [set() for _ in range(n_d)]
    for d, s in edges:
        named[d].add(s)
    for epoch in range(epochs):
        order, total = rng.permutation(len(edges)), 0.0
        for start in range(0, len(edges), BATCH):
            batch = edges[order[start:start + BATCH]]
            neg = rng.integers(0, n_s, len(batch))
            for i, (d, _) in enumerate(batch):  # resample negatives the document does name
                while neg[i] in named[d]:
                    neg[i] = rng.integers(0, n_s)
            out = propagate()
            d, p, q = torch.tensor(batch[:, 0]), torch.tensor(batch[:, 1] + n_d), torch.tensor(neg + n_d)
            score = (out[d] * out[p]).sum(1) - (out[d] * out[q]).sum(1)
            reg = DECAY * (emb[d].pow(2).sum() + emb[p].pow(2).sum() + emb[q].pow(2).sum()) / len(batch)
            loss = -torch.nn.functional.logsigmoid(score).mean() + reg
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(batch)
        if not quiet and (epoch % 10 == 0 or epoch == epochs - 1):
            print(f"epoch {epoch}: BPR loss {total / len(edges):.4f}")
    with torch.no_grad():
        out = propagate().numpy()
    torch.set_num_threads(threads)
    return out[:n_d], out[n_d:], di, si


def fold_in(have, skill_vecs, si):
    """The vector of a document that was not in training: the mean of its known skills' vectors."""
    known = [si[s] for s in have if s in si]
    return skill_vecs[known].mean(0) if known else np.zeros(skill_vecs.shape[1])


if __name__ == "__main__":
    # Two kinds of documents that never share a skill. After training, a new document with
    # two "web" skills must rank the third web skill above every "hardware" skill.
    web, hw = ["html", "css", "javascript", "react"], ["verilog", "fpga", "pcb design", "soldering"]
    rng = np.random.default_rng(1)
    docs = {f"w{i}": set(rng.choice(web, 3, replace=False)) for i in range(40)}
    docs |= {f"h{i}": set(rng.choice(hw, 3, replace=False)) for i in range(40)}
    _, svec, _, si = train(docs, epochs=40)
    v = fold_in({"html", "css"}, svec, si)
    score = {s: float(svec[si[s]] @ v) for s in si if s not in {"html", "css"}}
    best = max(score, key=score.get)
    assert best in web and min(score[s] for s in web if s in score) > max(score[s] for s in hw), score
    print("check passed:", best)
